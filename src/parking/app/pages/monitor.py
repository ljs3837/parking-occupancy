"""여러 CCTV 영상을 재생하고, 고정 슬롯 + 차량 YOLO로 점유를 보여 준다."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PyQt6.QtCore import QSignalBlocker, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from parking.app.paths import OBSERVE_DIR, VIDEO_EXTS
from parking.app.pages.layout_editor import LayoutEditPanel
from parking.fusion.resolver import SpaceFusion, merge_space_states
from parking.perception.layouts import (
    assign_class_names,
    delete_layout,
    is_layout_confirmed,
    load_layout_for_video,
    save_layout,
    space_name_prefix,
    spaces_from_polygons,
    stream_id_from_video,
)
from parking.perception.live import (
    LiveDetector,
    draw_detections,
    draw_occupancy,
    space_polygons,
)
from parking.perception.occupancy import OccupancyFilter, assign_occupancy, summarize_occupancy

DETECTOR = LiveDetector()
# 관제 추론 주기 (프레임). 4화면이 YOLO 1대를 공유하므로 6보다 크게.
DETECT_EVERY_N = 15


def grid_columns(count: int) -> int:
    if count <= 1:
        return 1
    if count <= 4:
        return 2
    return 3


def default_videos() -> list[Path]:
    numbered = [OBSERVE_DIR / f"{index}.mp4" for index in range(1, 5)]
    if all(path.is_file() for path in numbered):
        return numbered
    merged = [OBSERVE_DIR / "merged" / f"{index}.mp4" for index in range(1, 5)]
    if all(path.is_file() for path in merged):
        return merged
    return list_videos()[:4]


def carla_recordings() -> list[list[Path]]:
    """완료 시각이 최신인 순서로, 네 영상이 모두 있는 녹화를 반환한다."""
    sessions = []
    for session in (OBSERVE_DIR / "carla").glob("*"):
        if session.name.startswith(".") or not session.is_dir():
            continue
        manifest = session / "session.json"
        try:
            if manifest.is_file():
                recorded_at = manifest.stat().st_mtime
            else:
                # The recorder publishes a completed folder under its timestamp.
                recorded_at = datetime.strptime(session.name, "%Y%m%d-%H%M%S-%f").timestamp()
            first_cameras = [session / "CAM01.mp4", *sorted(session.glob("*주차장1.mp4"))]
            for first in first_cameras:
                prefix = first.stem[:-1]
                videos = [session / f"{prefix}{index}.mp4" for index in range(1, 5)]
                if all(path.is_file() and path.stat().st_size for path in videos):
                    sessions.append((recorded_at, session.name, videos))
                    break
        except (FileNotFoundError, ValueError):
            continue
    return [videos for _, _, videos in sorted(sessions, reverse=True)]


def list_videos() -> list[Path]:
    OBSERVE_DIR.mkdir(parents=True, exist_ok=True)
    carla_root = OBSERVE_DIR / "carla"
    videos = [
        path
        for path in OBSERVE_DIR.rglob("*")
        if carla_root not in path.parents and path.is_file() and path.suffix.lower() in VIDEO_EXTS
    ]
    for recording in carla_recordings():
        videos.extend(recording)
    videos.sort()
    return videos


def format_clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remain = divmod(seconds, 3600)
    minutes, secs = divmod(remain, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def to_qimage(frame_bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    height, width, channels = rgb.shape
    image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
    return image.copy()


def capture_layout_from_video(video_path: str) -> tuple[str, Path, int]:
    """레이아웃 확정: 주차칸 1회 탐지 → confirmed 저장 → 슬롯 모델 언로드."""
    if DETECTOR.kind != "occupancy":
        raise RuntimeError("왼쪽에서 주차칸(.pt) 모델을 선택하세요")
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError("영상을 열 수 없습니다")
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise RuntimeError("프레임을 읽지 못했습니다")
    DETECTOR.ensure_space_model()
    try:
        boxes = DETECTOR.predict_spaces(frame)
        polygons = space_polygons(frame, boxes)
        stream_id = stream_id_from_video(video_path)
        spaces = assign_class_names(spaces_from_polygons(polygons), space_name_prefix(video_path))
    finally:
        DETECTOR.unload_space_model()
    if not spaces:
        raise RuntimeError("주차칸을 찾지 못했습니다. 모델·임계값을 확인하세요")
    try:
        rel = Path(video_path).resolve().relative_to(OBSERVE_DIR.resolve()).as_posix()
    except ValueError:
        rel = Path(video_path).name
    path = save_layout(stream_id, spaces, source_video=rel, confirmed=True)
    return stream_id, path, len(spaces)


class VideoWorker(QThread):
    frame_ready = pyqtSignal(int, QImage, str)
    failed = pyqtSignal(int, str)
    occupancy_ready = pyqtSignal(int, dict)

    def __init__(self, index: int, path: str, detect: bool):
        super().__init__()
        self.index = index
        self.path = path
        self._inference = (detect, True)
        self._running = True
        self._paused = False
        self._reload = False
        # 칸 편집에 쓸 그림 없는 원본 프레임(BGR).
        self.last_raw: np.ndarray | None = None

    @property
    def detect(self) -> bool:
        return self._inference[0]

    def pause(self, paused: bool):
        self._paused = paused

    def set_inference(self, detect: bool, *, vehicles: bool = True):
        # 새 요청이면 실패했던 모델도 다시 시도하고, 이전 모델의 박스는 버린다.
        self._inference = (detect, vehicles)

    def request_reload(self):
        """확정 레이아웃(칸 이름·모양)이 바뀌면 다음 프레임에 다시 읽는다."""
        self._reload = True

    def stop(self):
        self._running = False

    def run(self):
        capture = cv2.VideoCapture(self.path)
        if not capture.isOpened():
            self.failed.emit(self.index, "영상을 열 수 없습니다")
            return

        # 레이아웃 확정된 영상만 고정 슬롯 + 차량 YOLO. 그 전에는 학습 주차칸 모델을 계속 돌림.
        layout_locked = is_layout_confirmed(self.path)
        _stream_id, spaces = load_layout_for_video(self.path, confirmed_only=True)
        camera_id = f"CAM_{self.index + 1:02d}"
        vehicle_boxes: list[dict] = []
        space_boxes: list[dict] = []
        frame_index = 0
        frame = None
        fps = capture.get(cv2.CAP_PROP_FPS) or 30
        if fps < 1:
            fps = 30
        frame_interval = 1.0 / fps
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        total_seconds = frame_count / fps if fps else 0
        previous_request = None
        errors: dict[str, str] = {}

        while self._running:
            request = self._inference
            paused = self._paused
            if paused and (frame is None or (request is previous_request and not self._reload)):
                self.msleep(40)
                continue
            started = time.perf_counter()
            if not paused:
                ok, frame = capture.read()
                if not ok:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                frame_index += 1
                self.last_raw = frame
            height, width = frame.shape[:2]
            reload_layout = self._reload
            if reload_layout:
                self._reload = False
                layout_locked = is_layout_confirmed(self.path)
                _stream_id, spaces = load_layout_for_video(self.path, confirmed_only=True)
            detect, vehicles = request
            reset = request is not previous_request or reload_layout
            if reset:
                space_boxes = []
                vehicle_boxes = []
                space_states = spaces
                occ_filter = OccupancyFilter()
                fusion = SpaceFusion()
                errors = {}
                previous_request = request
            # 확정된 영상은 저장된 칸을 그대로 쓴다. 모델을 바꿔도 확정 칸은 바뀌지 않는다.
            find_spaces = DETECTOR.kind == "occupancy" and not layout_locked
            due = reset or frame_index % DETECT_EVERY_N == 1
            if detect and due:
                if find_spaces and "spaces" not in errors:
                    try:
                        space_boxes = DETECTOR.predict_spaces(frame)
                    except Exception as exc:
                        space_boxes = []
                        errors["spaces"] = f"주차칸 인식 실패 · {exc}"
                if vehicles and "vehicles" not in errors:
                    try:
                        vehicle_boxes = DETECTOR.predict(frame)
                        if layout_locked and spaces:
                            raw = assign_occupancy(spaces, vehicle_boxes, width=width, height=height)
                            filtered = occ_filter.update(raw)
                            space_states = fusion.update(camera_id, filtered)
                            occupied, vacant, _unknown = summarize_occupancy(space_states)
                            self.occupancy_ready.emit(
                                self.index,
                                {
                                    "states": {
                                        str(item.get("space_id")): item.get("state")
                                        for item in space_states
                                        if item.get("space_id")
                                    },
                                    "free": vacant,
                                    "total": len(space_states),
                                    "occupied": occupied,
                                },
                            )
                    except Exception as exc:
                        vehicle_boxes = []
                        errors["vehicles"] = f"차량 인식 실패 · {exc}"
            if request is not self._inference:
                continue
            view = frame
            if not detect:
                detail = "인식 표시 꺼짐"
            else:
                parts = []
                if layout_locked:
                    states = space_states if vehicles else spaces
                    view = draw_occupancy(frame, states, vehicle_boxes if vehicles else None)
                    parts.append(f"확정 · 칸 {len(spaces)}")
                    if vehicles and "vehicles" not in errors:
                        occupied, vacant, _unknown = summarize_occupancy(space_states)
                        parts.append(f"점유 {occupied} · 여유 {vacant}")
                else:
                    shown = (space_boxes if find_spaces else []) + (vehicle_boxes if vehicles else [])
                    view = draw_detections(frame, shown)
                    if find_spaces and "spaces" not in errors:
                        parts.append(f"{DETECTOR.label} · 주차칸 {len(space_boxes)}")
                    if vehicles and "vehicles" not in errors:
                        parts.append(f"차량 {len(vehicle_boxes)}")
                if not vehicles:
                    parts.append("차량 인식 꺼짐")
                parts.extend(errors.values())
                detail = " · ".join(parts)
            position = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            clock = f"{format_clock(position)} / {format_clock(total_seconds)}"
            self.frame_ready.emit(self.index, to_qimage(view), f"{clock}|{detail}")
            remain = frame_interval - (time.perf_counter() - started)
            if remain > 0:
                self.msleep(int(remain * 1000))
        capture.release()


PLAY_TEXT = "▶  재생"
PAUSE_TEXT = "❚❚  일시정지"
PLACEHOLDER = "이 화면을 클릭해 선택한 뒤\n오른쪽 ‘영상’ 목록에서 영상을 고르세요"
# 화면 위 색 범례. live.COLORS는 BGR이라 RGB로 바꿔 적는다.
LEGEND = (
    ("빈칸", "#50c850"),
    ("점유", "#e63c3c"),
    ("판정 전 · 미확정 칸", "#0080ff"),
    ("차량", "#00c8dc"),
)
BADGE_STYLE = {
    "confirmed": "background:rgba(46,196,182,0.18);color:#7ff5e9;border:1px solid rgba(46,196,182,0.45);",
    "pending": "background:rgba(255,183,77,0.14);color:#ffcf8a;border:1px solid rgba(255,183,77,0.4);",
    "empty": "background:#1b2330;color:#8b9bb0;border:1px solid #2a3545;",
}


def _badge(label: QLabel, kind: str, text: str) -> None:
    label.setText(text)
    label.setStyleSheet(f"{BADGE_STYLE[kind]}border-radius:9px;padding:1px 8px;font-size:11px;font-weight:600;")


# 영상 목록 폴더 줄에 그 폴더 영상 경로들을 담는 자리.
GROUP_ROLE = Qt.ItemDataRole.UserRole + 1
MAX_TILES = 9


def video_group(path: Path) -> str:
    """영상 목록 묶음 이름. CARLA 녹화는 폴더 시각을 사람이 읽는 형태로 바꾼다."""
    try:
        rel = path.relative_to(OBSERVE_DIR)
    except ValueError:
        return "기타"
    parts = rel.parts[:-1]
    if not parts:
        return "기본 영상"
    if parts[0] == "carla" and len(parts) >= 2:
        try:
            stamp = datetime.strptime(parts[1], "%Y%m%d-%H%M%S-%f")
            return f"CARLA 녹화 · {stamp:%m/%d %H:%M}"
        except ValueError:
            return f"CARLA 녹화 · {parts[1]}"
    return "/".join(parts)


def _section(title: str, *, action: QWidget | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("sideCard")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 12)
    layout.setSpacing(8)
    head = QHBoxLayout()
    label = QLabel(title)
    label.setStyleSheet("color:#e7eef7;font-size:13px;font-weight:700;")
    head.addWidget(label)
    head.addStretch(1)
    if action is not None:
        head.addWidget(action)
    layout.addLayout(head)
    return frame, layout


def _hint(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color:#8b9bb0;font-size:11px;")
    return label


def _divider() -> QFrame:
    line = QFrame()
    line.setFixedWidth(1)
    line.setStyleSheet("background:#2a3545;")
    return line


class CameraTile(QFrame):
    occupancy_ready = pyqtSignal(int, dict)
    picked = pyqtSignal(int)
    zoom_requested = pyqtSignal(int)
    edit_requested = pyqtSignal(int)
    edit_saved = pyqtSignal(int, list)
    edit_finished = pyqtSignal(int)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self.path: str | None = None
        self.worker: VideoWorker | None = None
        self.last_image: QImage | None = None
        self.editor: LayoutEditPanel | None = None
        self._zoomed = False
        self._resume_after_edit = False
        self.setObjectName("heroCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("클릭: 선택 · 더블클릭: 크게 보기 / 되돌리기")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.title = QLabel(f"CAM {index + 1:02d}")
        self.title.setStyleSheet("color:#e7eef7;font-size:12px;font-weight:700;")
        self.name_label = QLabel("영상 없음")
        self.name_label.setStyleSheet("color:#8b9bb0;font-size:11px;")
        self.name_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.badge = QLabel()
        _badge(self.badge, "empty", "비어 있음")
        self.clock = QLabel("--:-- / --:--")
        self.clock.setStyleSheet("color:#e7eef7;font-size:12px;")
        header.addWidget(self.title)
        header.addWidget(self.name_label, 1)
        header.addWidget(self.badge)
        self.edit_btn = QPushButton("✎ 칸 편집")
        self.edit_btn.setObjectName("smallBtn")
        self.edit_btn.setToolTip("이 화면에서 바로 칸 모양·이름을 고칩니다. 휠로 확대할 수 있습니다.")
        self.edit_btn.clicked.connect(lambda: self.edit_requested.emit(self.index))
        self.edit_btn.hide()
        header.addWidget(self.edit_btn)
        header.addWidget(self.clock)
        layout.addLayout(header)

        self.screen = QLabel(PLACEHOLDER)
        self.screen.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.screen.setMinimumSize(360, 220)
        self.screen.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.screen.setStyleSheet("background:#070b10;border:1px solid #2a3545;border-radius:8px;color:#5f6f84;")
        # 0: 영상, 1: 칸 편집
        self.view = QStackedWidget()
        self.view.addWidget(self.screen)
        layout.addWidget(self.view, 1)

        self.free_label = QLabel("여유 —")
        self.free_label.setStyleSheet("color:#8b9bb0;font-size:11px;")
        layout.addWidget(self.free_label)

    def mousePressEvent(self, event):
        self.picked.emit(self.index)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.editing:
            return
        self.zoom_requested.emit(self.index)
        super().mouseDoubleClickEvent(event)

    @property
    def editing(self) -> bool:
        return self.editor is not None

    def set_zoomed(self, zoomed: bool) -> None:
        self._zoomed = zoomed
        self._refresh_edit_button()

    def _refresh_edit_button(self) -> None:
        confirmed = bool(self.path) and is_layout_confirmed(self.path)
        self.edit_btn.setVisible(self._zoomed and confirmed and not self.editing)

    def raw_frame(self) -> np.ndarray | None:
        """칸 편집용 원본 프레임. 재생 전이면 영상 첫 프레임을 읽는다."""
        if self.worker is not None and self.worker.last_raw is not None:
            return self.worker.last_raw.copy()
        if not self.path:
            return None
        capture = cv2.VideoCapture(self.path)
        ok, frame = capture.read()
        capture.release()
        return frame if ok else None

    def begin_edit(self, frame_bgr: np.ndarray, spaces: list[dict], *, prefix: str = "") -> None:
        self.end_edit()
        self._resume_after_edit = bool(self.worker and self.worker.isRunning() and not self.worker._paused)
        if self.worker:
            self.worker.pause(True)
        self.editor = LayoutEditPanel(to_qimage(frame_bgr), spaces, self, prefix=prefix)
        self.editor.saved.connect(lambda spaces: self.edit_saved.emit(self.index, spaces))
        self.editor.cancelled.connect(self.end_edit)
        self.view.addWidget(self.editor)
        self.view.setCurrentWidget(self.editor)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.editor.canvas.setFocus()
        self._refresh_edit_button()

    def end_edit(self) -> None:
        if self.editor is None:
            return
        editor, self.editor = self.editor, None
        self.view.setCurrentWidget(self.screen)
        self.view.removeWidget(editor)
        editor.deleteLater()
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._resume_after_edit and self.worker:
            self.worker.pause(False)
        self._resume_after_edit = False
        self._refresh_edit_button()
        self.edit_finished.emit(self.index)

    def set_active(self, active: bool):
        color = "#2ec4b6" if active else "#2a3545"
        width = 2 if active else 1
        self.setStyleSheet(f"QFrame#heroCard {{ border: {width}px solid {color}; }}")

    def refresh_badge(self) -> None:
        if not self.path:
            _badge(self.badge, "empty", "비어 있음")
            return
        _stream_id, spaces = load_layout_for_video(self.path, confirmed_only=True)
        if spaces:
            _badge(self.badge, "confirmed", f"확정 · {len(spaces)}칸")
        else:
            _badge(self.badge, "pending", "미확정")
        self._refresh_edit_button()

    def set_video(self, path: str):
        self.end_edit()
        self.stop()
        self.path = path
        self.last_image = None
        self.clock.setText("--:-- / --:--")
        name = Path(path).name
        self.name_label.setText(name)
        self.name_label.setToolTip(str(path))
        self.screen.setText(f"{name}\n\n▶ 재생을 누르면 시작합니다")
        stream_id, spaces = load_layout_for_video(path, confirmed_only=True)
        if spaces:
            self.free_label.setText(f"확정됨 {stream_id} · 칸 {len(spaces)}")
        else:
            self.free_label.setText("미확정 · 학습 모델로 주차칸 탐색")
        self.refresh_badge()

    def play(self, detect: bool = True, *, vehicles: bool = True):
        if not self.path:
            self.clock.setText("영상을 선택")
            return
        if self.worker and self.worker.isRunning():
            self.worker.set_inference(detect, vehicles=vehicles)
            if self.editing:
                self._resume_after_edit = True
            else:
                self.worker.pause(False)
            return
        self.worker = VideoWorker(self.index, self.path, detect)
        self.worker.set_inference(detect, vehicles=vehicles)
        self.worker.frame_ready.connect(self._show_frame)
        self.worker.failed.connect(self._show_error)
        self.worker.occupancy_ready.connect(self.occupancy_ready.emit)
        self.worker.start()

    def pause(self):
        self._resume_after_edit = False
        if self.worker:
            self.worker.pause(True)

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
            self.worker = None

    def _paint_screen(self) -> None:
        if self.last_image is None or self.last_image.isNull():
            return
        self.screen.setPixmap(QPixmap.fromImage(self.last_image).scaled(
            self.screen.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event):
        # 크게 보기·되돌리기로 크기가 바뀌면 멈춘 화면도 새 크기로 다시 그린다.
        super().resizeEvent(event)
        self._paint_screen()

    def _show_frame(self, index: int, image: QImage, summary: str):
        if index != self.index:
            return
        self.last_image = image
        self._paint_screen()
        clock, _, detail = summary.partition("|")
        self.clock.setText(clock)
        self.clock.setToolTip(detail)
        self.free_label.setText(detail)

    def _show_error(self, index: int, message: str):
        if index == self.index:
            self.free_label.setText(message)


class MonitorPage(QWidget):
    status_message = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.tiles: list[CameraTile] = []
        self.selected_index = 0
        self._playing = False
        self._zoomed: int | None = None
        # 편집 때문에 자동으로 크게 띄웠으면, 편집이 끝나면 전체 화면으로 돌아간다.
        self._unzoom_after_edit = False

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 8)
        root.setSpacing(8)

        # ── 상단: 재생 · 화면 수 · 표시 옵션 · 전체 현황
        toolbar = QFrame()
        toolbar.setObjectName("sideCard")
        bar = QHBoxLayout(toolbar)
        bar.setContentsMargins(12, 8, 12, 8)
        bar.setSpacing(12)
        self.play_btn = QPushButton(PLAY_TEXT)
        self.play_btn.setObjectName("primaryBtn")
        self.play_btn.setMinimumWidth(120)
        self.play_btn.setToolTip("모든 화면을 함께 재생하거나 멈춥니다")
        self.play_btn.clicked.connect(self.toggle_all)
        bar.addWidget(self.play_btn)
        bar.addWidget(_divider())
        bar.addWidget(QLabel("화면 수"))
        self.count = QSpinBox()
        self.count.setRange(1, MAX_TILES)
        self.count.setValue(4)
        self.count.setToolTip("바꾸면 바로 적용됩니다. 넣어 둔 영상은 앞 화면부터 유지됩니다.")
        self.count.valueChanged.connect(self.apply_count)
        bar.addWidget(self.count)
        bar.addWidget(_divider())
        self.detect_box = QCheckBox("인식 표시")
        self.detect_box.setChecked(True)
        self.detect_box.setToolTip("끄면 영상만 보여 주고 모델을 돌리지 않습니다")
        self.detect_box.toggled.connect(self.update_inference)
        self.vehicle_box = QCheckBox("차량 인식 · 빈칸 판정")
        self.vehicle_box.setChecked(True)
        self.vehicle_box.setToolTip(
            "차량을 찾아 박스로 표시합니다. 주차칸을 확정한 화면은 이 결과로 빈칸/점유를 판정합니다."
        )
        self.vehicle_box.toggled.connect(self.update_inference)
        bar.addWidget(self.detect_box)
        bar.addWidget(self.vehicle_box)
        # 주차칸 버튼(확정·편집)은 아래에서 만든 뒤 이 자리에 넣는다.
        self._layout_bar = QHBoxLayout()
        self._layout_bar.setSpacing(8)
        bar.addLayout(self._layout_bar)
        bar.addStretch(1)
        self.total_free = QLabel("전체 여유 —")
        self.total_free.setToolTip("확정된 화면을 합친 현황입니다. 칸 이름이 같으면 한 칸으로 셉니다.")
        self.total_free.setStyleSheet(
            "color:#7ff5e9;font-size:14px;font-weight:700;padding:4px 12px;"
            "background:rgba(46,196,182,0.12);border:1px solid rgba(46,196,182,0.35);border-radius:10px;"
        )
        bar.addWidget(self.total_free)
        root.addWidget(toolbar)

        legend = QHBoxLayout()
        legend.setContentsMargins(4, 0, 4, 0)
        legend.setSpacing(14)
        for text, color in LEGEND:
            chip = QLabel(f"<span style='color:{color};font-size:14px'>■</span> {text}")
            chip.setStyleSheet("color:#8b9bb0;font-size:11px;")
            legend.addWidget(chip)
        legend.addStretch(1)
        legend_hint = _hint("클릭: 선택 · 더블클릭: 크게 보기 (칸 편집)")
        legend_hint.setWordWrap(False)
        legend.addWidget(legend_hint)
        root.addLayout(legend)

        # ── 가운데: 카메라 화면
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.grid_host)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        # ── 오른쪽: 선택한 화면 → 영상 → 주차칸 → 칸 이름 순서
        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(4, 0, 4, 0)
        side_layout.setSpacing(10)

        card, box = _section("선택한 화면")
        self.selected_title = QLabel("CAM 01")
        self.selected_title.setStyleSheet("color:#e7eef7;font-size:16px;font-weight:700;")
        self.selected_badge = QLabel()
        title_row = QHBoxLayout()
        title_row.addWidget(self.selected_title)
        title_row.addStretch(1)
        title_row.addWidget(self.selected_badge)
        box.addLayout(title_row)
        self.selected_info = _hint()
        self.guide = QLabel()
        self.guide.setWordWrap(True)
        self.guide.setStyleSheet(
            "color:#cfe9ff;font-size:12px;background:rgba(0,128,255,0.10);"
            "border:1px solid rgba(0,128,255,0.30);border-radius:8px;padding:8px;"
        )
        box.addWidget(self.selected_info)
        box.addWidget(self.guide)
        side_layout.addWidget(card)

        refresh_btn = QPushButton("새로고침")
        refresh_btn.setObjectName("smallBtn")
        refresh_btn.setToolTip(f"{OBSERVE_DIR} 폴더를 다시 읽습니다")
        refresh_btn.clicked.connect(self.refresh_videos)
        card, box = _section("영상", action=refresh_btn)
        self.video_list = QListWidget()
        self.video_list.setMinimumHeight(160)
        self.video_list.itemClicked.connect(self.assign_selected_video)
        box.addWidget(self.video_list, 1)
        self.video_hint = _hint()
        box.addWidget(self.video_hint)
        side_layout.addWidget(card, 2)

        self.layout_btn = QPushButton("주차칸 확정")
        self.layout_btn.setToolTip(
            "선택한 화면에서 왼쪽에서 고른 주차칸 모델로 첫 프레임의 칸을 찾아 저장합니다. "
            "저장한 뒤에는 모델을 바꿔도 칸이 바뀌지 않습니다."
        )
        self.layout_btn.clicked.connect(self.confirm_layout)
        self.edit_btn = QPushButton("✎ 칸 편집")
        self.edit_btn.setToolTip("칸 모양 편집 · 선택한 화면을 크게 띄우고 그 자리에서 칸 꼭짓점을 옮기거나 칸을 추가·삭제합니다")
        self.edit_btn.clicked.connect(self.edit_layout_polygons)
        self._layout_bar.addWidget(_divider())
        self._layout_bar.addWidget(QLabel("주차칸"))
        self._layout_bar.addWidget(self.layout_btn)
        self._layout_bar.addWidget(self.edit_btn)

        card, box = _section("칸 이름")
        self.space_list = QListWidget()
        self.space_list.setMinimumHeight(100)
        self.space_list.currentItemChanged.connect(self._fill_space_name)
        box.addWidget(self.space_list, 1)
        self.space_name = QLineEdit()
        self.space_name.setPlaceholderText("예: A-01 (Enter로 적용)")
        self.space_name.returnPressed.connect(self.rename_selected_space)
        box.addWidget(self.space_name)
        name_row = QHBoxLayout()
        self.name_btn = QPushButton("이름 바꾸기")
        self.name_btn.clicked.connect(self.rename_selected_space)
        self.delete_btn = QPushButton("칸 삭제")
        self.delete_btn.setObjectName("dangerBtn")
        self.delete_btn.clicked.connect(self.delete_selected_space)
        name_row.addWidget(self.name_btn, 1)
        name_row.addWidget(self.delete_btn)
        box.addLayout(name_row)
        self.delete_all_btn = QPushButton("칸 전체 삭제")
        self.delete_all_btn.setObjectName("dangerBtn")
        self.delete_all_btn.setToolTip("이 화면의 확정한 칸을 모두 지우고 미확정으로 되돌립니다. 지우기 전에 한 번 더 묻습니다.")
        self.delete_all_btn.clicked.connect(self.delete_all_spaces)
        box.addWidget(self.delete_all_btn)
        box.addWidget(_hint("이름은 확정할 때 ‘영상 파일 이름-순번’(예: 1-3)으로 붙습니다. 새로 그린 칸도 다음 번호를 받습니다."))
        side_layout.addWidget(card, 2)

        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setWidget(side)
        side_scroll.setFrameShape(QFrame.Shape.NoFrame)
        side_scroll.setMinimumWidth(280)
        side_scroll.setMaximumWidth(330)

        splitter = QSplitter()
        splitter.addWidget(scroll)
        splitter.addWidget(side_scroll)
        splitter.setStretchFactor(0, 8)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)
        self._tile_counts: dict[int, dict] = {}
        self._tile_states: dict[int, dict[str, str]] = {}
        self.apply_count()
        self.refresh_videos()

    def apply_count(self):
        paths = [tile.path for tile in self.tiles]
        if not any(paths):
            paths = [str(path) for path in default_videos()]
        self._set_tiles(paths)

    def _set_tiles(self, paths: list[str | None]):
        for tile in self.tiles:
            tile.occupancy_ready.disconnect(self._on_tile_occupancy)
        self._stop_videos()
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        count = self.count.value()
        self.tiles = []
        self._zoomed = None
        self._tile_counts = {}
        self._tile_states = {}
        self.total_free.setText("전체 여유 —")
        for index in range(count):
            tile = CameraTile(index)
            if index < len(paths) and paths[index]:
                tile.set_video(paths[index])
            tile.picked.connect(self.select_tile)
            tile.zoom_requested.connect(self.toggle_zoom)
            tile.edit_requested.connect(self.start_inline_edit)
            tile.edit_saved.connect(self._save_inline_edit)
            tile.edit_finished.connect(self._on_edit_finished)
            tile.occupancy_ready.connect(self._on_tile_occupancy)
            self.tiles.append(tile)
        self._arrange_tiles()
        self.select_tile(min(self.selected_index, count - 1))
        self.status_message.emit(f"CCTV {count}화면")

    def _arrange_tiles(self):
        """확대 중이면 한 화면만, 아니면 격자로 놓는다."""
        while self.grid.count():
            self.grid.takeAt(0)
        for index in range(4):
            self.grid.setRowStretch(index, 0)
            self.grid.setColumnStretch(index, 0)
        shown = [self.tiles[self._zoomed]] if self._zoomed is not None else self.tiles
        columns = grid_columns(len(shown))
        for tile in self.tiles:
            tile.setVisible(tile in shown)
            tile.set_zoomed(self._zoomed == tile.index)
        for position, tile in enumerate(shown):
            row, col = divmod(position, columns)
            self.grid.addWidget(tile, row, col)
            self.grid.setRowStretch(row, 1)
            self.grid.setColumnStretch(col, 1)

    def toggle_zoom(self, index: int):
        if self._editing_tile() is not None:
            self.status_message.emit("칸 편집 중입니다. 저장하거나 취소한 뒤 돌아가세요.")
            return
        self._zoomed = None if self._zoomed is not None else index
        self._arrange_tiles()
        self.select_tile(index)
        if self._zoomed is None:
            self.status_message.emit("전체 화면 보기")
        elif is_layout_confirmed(self.tiles[index].path or ""):
            self.status_message.emit(f"CAM {index + 1:02d} 크게 보기 · 위쪽 ‘✎ 칸 편집’으로 바로 고칠 수 있습니다")
        else:
            self.status_message.emit(f"CAM {index + 1:02d} 크게 보기 · 더블클릭하면 돌아갑니다")

    def _editing_tile(self) -> CameraTile | None:
        return next((tile for tile in self.tiles if tile.editing), None)

    def _lock_for_edit(self, editing: bool) -> None:
        """편집 중에는 화면 구성을 바꾸는 조작을 잠근다(편집 내용이 사라지지 않게)."""
        self.count.setEnabled(not editing)
        self.video_list.setEnabled(not editing)
        if not editing:
            return
        for widget in (
            self.layout_btn, self.edit_btn, self.space_list, self.space_name, self.name_btn, self.delete_btn,
            self.delete_all_btn,
        ):
            widget.setEnabled(False)
        self.guide.setText(
            "칸 편집 중 · 휠로 확대하고 빈 곳을 끌어 화면을 옮깁니다. "
            "칸을 누른 뒤 꼭짓점을 끌어 고치고, 화면 오른쪽 목록에서 이름을 바꾼 뒤 ‘저장’을 누르세요."
        )

    def on_model_selected(self, model: dict, *, show: bool = True):
        """모델을 바꾸면 미확정 화면만 새 모델로 다시 찾는다. 확정된 레이아웃은 그대로 둔다."""
        if show and model.get("kind") == "occupancy" and not self.detect_box.isChecked():
            self.detect_box.setChecked(True)
        else:
            self.update_inference()

    def update_inference(self):
        detect = self.detect_box.isChecked()
        self.vehicle_box.setEnabled(detect)
        self._tile_states.clear()
        self._tile_counts.clear()
        self.total_free.setText("전체 여유 —")
        for tile in self.tiles:
            if tile.worker and tile.worker.isRunning():
                tile.worker.set_inference(detect, vehicles=self.vehicle_box.isChecked())

    def refresh_videos(self):
        self.video_list.clear()
        videos = list_videos()
        # 경로 정렬 순서대로 두되, 같은 폴더 영상은 한 묶음으로 모은다.
        groups: dict[str, list[Path]] = {}
        for path in videos:
            groups.setdefault(video_group(path), []).append(path)
        for name, paths in groups.items():
            header = QListWidgetItem(f"▸ {name}  ({len(paths)})")
            header.setFlags(Qt.ItemFlag.ItemIsEnabled)
            header.setData(GROUP_ROLE, [str(path) for path in paths])
            header.setToolTip("클릭하면 이 폴더 영상을 화면에 전부 넣습니다")
            font = header.font()
            font.setBold(True)
            header.setFont(font)
            header.setForeground(QColor("#2ec4b6"))
            self.video_list.addItem(header)
            for path in paths:
                item = QListWidgetItem(f"   {path.name}")
                item.setData(Qt.ItemDataRole.UserRole, str(path))
                item.setToolTip(path.relative_to(OBSERVE_DIR).as_posix())
                self.video_list.addItem(item)
        if videos:
            self.video_hint.setText(
                f"{len(videos)}개 · 영상 클릭: 선택한 화면에 넣기 · 폴더 이름 클릭: 폴더 영상 전부 넣기"
            )
        else:
            self.video_hint.setText(f"영상이 없습니다. {OBSERVE_DIR} 에 넣어 주세요.")

    def select_tile(self, index: int):
        self.selected_index = index
        for tile in self.tiles:
            tile.set_active(tile.index == index)
        self._reload_space_list()

    def _selected_tile(self) -> CameraTile | None:
        if not self.tiles:
            return None
        return self.tiles[min(self.selected_index, len(self.tiles) - 1)]

    def _reload_space_list(self):
        self.space_list.clear()
        tile = self._selected_tile()
        confirmed = bool(tile and tile.path and is_layout_confirmed(tile.path))
        if confirmed:
            _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
            for index, space in enumerate(spaces):
                item = QListWidgetItem(str(space.get("space_id") or f"S{index + 1:03d}"))
                item.setData(Qt.ItemDataRole.UserRole, index)
                self.space_list.addItem(item)
            if self.space_list.count():
                self.space_list.setCurrentRow(0)
        else:
            self.space_name.clear()
        self._update_side(tile, confirmed)

    def _update_side(self, tile: CameraTile | None, confirmed: bool):
        """선택한 화면 상태에 맞춰 안내 문구와 버튼을 바꾼다."""
        if tile is None:
            return
        tile.refresh_badge()
        self.selected_title.setText(f"CAM {tile.index + 1:02d}")
        has_video = bool(tile.path)
        if not has_video:
            _badge(self.selected_badge, "empty", "비어 있음")
            self.selected_info.setText("영상 없음")
            self.guide.setText("① 아래 ‘영상’ 목록에서 이 화면에 넣을 영상을 클릭하세요.")
        elif confirmed:
            _badge(self.selected_badge, "confirmed", f"확정 · {self.space_list.count()}칸")
            self.selected_info.setText(Path(tile.path).name)
            self.guide.setText(
                "주차칸이 고정됐습니다. ‘차량 인식’을 켜면 칸마다 빈칸(초록)·점유(빨강)를 판정합니다. "
                "칸 모양은 화면을 더블클릭해 크게 본 뒤 위쪽 ‘✎ 칸 편집’으로 고칩니다."
            )
        else:
            _badge(self.selected_badge, "pending", "미확정")
            self.selected_info.setText(Path(tile.path).name)
            self.guide.setText(
                "② 재생하면 왼쪽에서 고른 주차칸 모델이 칸을 찾습니다(파랑). "
                "결과가 괜찮으면 위쪽 ‘주차칸 확정’을 누르세요."
            )
        self.layout_btn.setEnabled(has_video)
        self.layout_btn.setText("주차칸 다시 확정" if confirmed else "주차칸 확정")
        for widget in (
            self.edit_btn, self.space_list, self.space_name, self.name_btn, self.delete_btn, self.delete_all_btn
        ):
            widget.setEnabled(confirmed)
        self._lock_for_edit(self._editing_tile() is not None)

    def _fill_space_name(self, current, _previous):
        self.space_name.setText(current.text() if current is not None else "")

    def rename_selected_space(self):
        tile = self._selected_tile()
        item = self.space_list.currentItem()
        if tile is None or not tile.path or item is None:
            self.status_message.emit("확정된 화면의 칸을 선택하세요")
            return
        name = self.space_name.text().strip()
        if not name:
            return
        _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
        index = int(item.data(Qt.ItemDataRole.UserRole))
        if index < 0 or index >= len(spaces):
            return
        spaces[index]["space_id"] = name
        was_playing = bool(tile.worker and tile.worker.isRunning() and not tile.worker._paused)
        detect = tile.worker.detect if tile.worker else self.detect_box.isChecked()
        stream_id = stream_id_from_video(tile.path)
        try:
            rel = Path(tile.path).resolve().relative_to(OBSERVE_DIR.resolve()).as_posix()
        except ValueError:
            rel = Path(tile.path).name
        save_layout(stream_id, spaces, source_video=rel, confirmed=True)
        if tile.worker and tile.worker.isRunning():
            tile.worker.request_reload()
        else:
            tile.set_video(tile.path)
            if was_playing:
                tile.play(detect, vehicles=self.vehicle_box.isChecked())
        self._reload_space_list()
        self.status_message.emit(f"칸 이름 {name} · 같은 이름은 전체 현황에서 한 칸")

    def delete_selected_space(self):
        tile = self._selected_tile()
        item = self.space_list.currentItem()
        if tile is None or not tile.path or item is None:
            self.status_message.emit("삭제할 칸을 선택하세요")
            return
        _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
        index = int(item.data(Qt.ItemDataRole.UserRole))
        if index < 0 or index >= len(spaces):
            return
        removed = str(spaces[index].get("space_id") or index + 1)
        del spaces[index]
        stream_id = stream_id_from_video(tile.path)
        if spaces:
            try:
                rel = Path(tile.path).resolve().relative_to(OBSERVE_DIR.resolve()).as_posix()
            except ValueError:
                rel = Path(tile.path).name
            save_layout(stream_id, spaces, source_video=rel, confirmed=True)
            if tile.worker and tile.worker.isRunning():
                tile.worker.request_reload()
        else:
            self._clear_layout(tile)
        self._reload_space_list()
        # 연달아 지울 수 있게 지운 자리의 다음 칸을 고른다.
        if self.space_list.count():
            self.space_list.setCurrentRow(min(index, self.space_list.count() - 1))
        self.status_message.emit(f"칸 {removed} 삭제")

    def _clear_layout(self, tile: CameraTile) -> None:
        """확정 레이아웃 파일을 지우고 화면을 미확정 상태로 돌린다."""
        delete_layout(stream_id_from_video(tile.path))
        self._tile_states.pop(tile.index, None)
        self._tile_counts.pop(tile.index, None)
        if tile.worker and tile.worker.isRunning():
            tile.worker.request_reload()
        else:
            tile.set_video(tile.path)
        tile.refresh_badge()
        if self._tile_states:
            merged = merge_space_states(self._tile_states)
            self.total_free.setText(
                f"전체 여유 {merged['free']}/{merged['total']} · 점유 {merged['occupied']}"
            )
        else:
            self.total_free.setText("전체 여유 —")

    def delete_all_spaces(self):
        tile = self._selected_tile()
        if tile is None or not tile.path or not is_layout_confirmed(tile.path):
            self.status_message.emit("지울 확정 칸이 없습니다")
            return
        _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
        answer = QMessageBox.question(
            self,
            "칸 전체 삭제",
            f"CAM {tile.index + 1:02d} ({Path(tile.path).name})의 칸 {len(spaces)}개를 모두 지울까요?\n"
            "지우면 미확정 상태로 돌아가고, 되돌릴 수 없습니다.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._clear_layout(tile)
        self._reload_space_list()
        self.status_message.emit(f"CAM {tile.index + 1:02d} 칸 {len(spaces)}개 전체 삭제")

    def edit_layout_polygons(self):
        tile = self._selected_tile()
        if tile is None:
            return
        self.start_inline_edit(tile.index)

    def start_inline_edit(self, index: int):
        """화면을 크게 띄우고 그 자리에서 칸을 고친다."""
        if not (0 <= index < len(self.tiles)):
            return
        tile = self.tiles[index]
        if not tile.path:
            self.status_message.emit("먼저 화면에 영상을 넣으세요")
            return
        if not is_layout_confirmed(tile.path):
            QMessageBox.information(self, "칸 모양 편집", "주차칸을 확정한 뒤에 칸을 고칠 수 있습니다.")
            return
        if tile.editing:
            return
        frame = tile.raw_frame()
        if frame is None:
            self.status_message.emit("프레임을 읽지 못했습니다")
            return
        self._unzoom_after_edit = self._zoomed != index
        if self._unzoom_after_edit:
            self._zoomed = index
            self._arrange_tiles()
            self.select_tile(index)
        _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
        tile.begin_edit(frame, spaces, prefix=space_name_prefix(tile.path))
        self._reload_space_list()
        self.status_message.emit(f"CAM {index + 1:02d} 칸 편집 · 휠: 확대 · 빈 곳 끌기: 이동")

    def _on_edit_finished(self, index: int):
        if self._unzoom_after_edit and self._zoomed == index:
            self._zoomed = None
            self._arrange_tiles()
            self.select_tile(index)
        else:
            self._reload_space_list()
        self._unzoom_after_edit = False

    def _save_inline_edit(self, index: int, updated: list):
        tile = self.tiles[index]
        if not updated:
            QMessageBox.information(self, "칸 모양 편집", "칸이 하나도 없어 저장하지 않았습니다.")
            return
        stream_id = stream_id_from_video(tile.path)
        try:
            rel = Path(tile.path).resolve().relative_to(OBSERVE_DIR.resolve()).as_posix()
        except ValueError:
            rel = Path(tile.path).name
        save_layout(stream_id, updated, source_video=rel, confirmed=True)
        if tile.worker and tile.worker.isRunning():
            tile.worker.request_reload()
        tile.end_edit()
        self.status_message.emit(f"칸 {len(updated)}개 저장 · {stream_id}")

    def assign_selected_video(self, item: QListWidgetItem):
        group = item.data(GROUP_ROLE)
        if group:
            self.load_video_group(list(group), item.text().lstrip("▸ ").split("  (")[0])
            return
        if not self.tiles:
            return
        path = item.data(Qt.ItemDataRole.UserRole)
        if not path:
            return
        tile = self.tiles[min(self.selected_index, len(self.tiles) - 1)]
        tile.set_video(path)
        if self._playing:
            tile.play(self.detect_box.isChecked(), vehicles=self.vehicle_box.isChecked())
        self._reload_space_list()
        self.status_message.emit(f"CAM {tile.index + 1:02d} ← {Path(path).name}")

    def load_video_group(self, paths: list[str], name: str = "폴더"):
        """폴더 영상 수에 맞춰 화면 수를 바꾸고 앞 화면부터 차례로 넣는다."""
        if not paths or self._editing_tile() is not None:
            return
        shown = paths[:MAX_TILES]
        was_playing = self._playing
        with QSignalBlocker(self.count):
            self.count.setValue(len(shown))
        self.selected_index = 0
        self._set_tiles(shown)
        if was_playing:
            self.play_all()
        message = f"{name} · 영상 {len(shown)}개를 화면에 넣었습니다"
        if len(paths) > len(shown):
            message += f" (최대 {MAX_TILES}개라 {len(paths) - len(shown)}개는 뺐습니다)"
        self.status_message.emit(message)

    def confirm_layout(self):
        if not self.tiles:
            return
        tile = self.tiles[min(self.selected_index, len(self.tiles) - 1)]
        if not tile.path:
            self.status_message.emit("먼저 화면에 영상을 넣으세요")
            return
        if DETECTOR.kind != "occupancy":
            QMessageBox.information(
                self,
                "주차칸 확정",
                "왼쪽 모델 목록에서 주차칸 모델(yolo_spaces)을 선택한 뒤 다시 눌러 주세요.",
            )
            return
        if is_layout_confirmed(tile.path):
            _stream_id, spaces = load_layout_for_video(tile.path, confirmed_only=True)
            answer = QMessageBox.question(
                self, "주차칸 다시 확정",
                f"이미 확정된 칸 {len(spaces)}개와 칸 이름을 지우고 현재 모델 결과로 덮어씁니다. 계속할까요?",
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            was_playing = self._playing
            if was_playing:
                self.pause_all()
            _stream_id, path, count = capture_layout_from_video(tile.path)
            tile.set_video(tile.path)
            self.status_message.emit(f"레이아웃 확정 {path.name} · 칸 {count} · 이후 차량 YOLO 점유")
            self._reload_space_list()
            if was_playing:
                self.play_all()
        except Exception as exc:
            QMessageBox.warning(self, "주차칸 확정 실패", str(exc))
            self.status_message.emit(f"레이아웃 실패: {exc}")

    def toggle_all(self):
        if self._playing:
            self.pause_all()
        else:
            self.play_all()

    def play_all(self):
        detect = self.detect_box.isChecked()
        ready = [tile for tile in self.tiles if tile.path]
        if not ready:
            self.status_message.emit("오른쪽 목록에서 영상을 먼저 넣으세요")
            return
        for tile in ready:
            tile.play(detect, vehicles=self.vehicle_box.isChecked())
        self._playing = True
        self.play_btn.setText(PAUSE_TEXT)
        self.status_message.emit(f"{len(ready)}개 재생 · 인식 표시 {'켜짐' if detect else '꺼짐'}")

    def pause_all(self):
        for tile in self.tiles:
            tile.pause()
        self._playing = False
        self.play_btn.setText(PLAY_TEXT)
        self.status_message.emit("일시정지")

    def stop_all(self):
        self._stop_videos()

    def _stop_videos(self):
        for tile in self.tiles:
            tile.stop()
        self._playing = False
        if hasattr(self, "play_btn"):
            self.play_btn.setText(PLAY_TEXT)

    def _on_tile_occupancy(self, index: int, counts: dict):
        if not self.detect_box.isChecked() or not self.vehicle_box.isChecked():
            return
        self._tile_counts[index] = counts
        if "states" in counts:
            self._tile_states[index] = dict(counts.get("states") or {})
        merged = merge_space_states(self._tile_states)
        self.total_free.setText(
            f"전체 여유 {merged['free']}/{merged['total']} · 점유 {merged['occupied']}"
        )
