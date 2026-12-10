"""Operator-facing live parking monitor. Launch from the sibling application folder."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
from app_paths import APP_DIR, PROJECT
user_data = Path(os.getenv("PARKING_USER_DATA_DIR") or Path(os.environ["LOCALAPPDATA"]) / "ParkingUserApp")
os.environ["YOLO_CONFIG_DIR"] = str(user_data / "Ultralytics")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressDialog, QPushButton,
    QSizePolicy, QToolButton, QVBoxLayout, QWidget,
)

from profiles import load_model_name, load_urls, save_model_name, save_urls
from ground_map import merge_review_slots
from layout_editor import LayoutEditor
from parking.app.annotator.canvas import Canvas
from recognition import DEFAULT_MODEL, available_models
from session import FRAME_TIMEOUT, Session
from sources import camera_urls, recordings


MONITOR_NOTE = (
    '같은 번호는 한 자리로 집계합니다. &nbsp;&nbsp;·&nbsp;&nbsp; '
    '<span style="color:#157256">●</span> 빈자리 &nbsp;&nbsp; '
    '<span style="color:#b53746">●</span> 점유 &nbsp;&nbsp; '
    '<span style="color:#65748b">●</span> 미확인 &nbsp;&nbsp; '
    '<span style="color:#087aaf">●</span> 차량'
)

MONITOR_STYLE = """
    QWidget { font-family: 'Malgun Gothic'; font-size: 10pt; }
    QMainWindow#parkingMonitor { background: #edf3f9; }
    QLabel { color: #21344d; }
    QFrame#monitorHeader { background: #112a49; border-radius: 12px; }
    QLabel#title { color: #ffffff; font-size: 22pt; font-weight: 700; }
    QLabel#lotCounts {
        background: #203c5d; color: #f1f7ff; font-weight: 700;
        border: 1px solid #375472; border-radius: 8px; padding: 8px 12px;
    }
    QFrame#connectionBar, QFrame#actionBar, QFrame#camera, QFrame#vacancyPanel {
        background: #ffffff; border: 1px solid #d6e1ed; border-radius: 10px;
    }
    QLabel#cameraTitle { color: #143760; font-weight: 700; }
    QLabel#vacancyTitle { color: #146449; font-size: 12pt; font-weight: 700; }
    QLabel#cameraState, QLabel#legend { color: #52647b; }
    QLabel#cameraCounts, QLabel#connectionStatus {
        background: #edf4fd; color: #2d4e73; border-radius: 6px; padding: 3px 8px;
    }
    QLabel#cameraOnline { color: #12664f; font-weight: 700; }
    QLabel#vacancyEmpty { color: #52647b; padding: 4px 2px; }
    QListWidget#vacancyList {
        background: #f1f8f5; color: #1c503f; border: 1px solid #d6e7df;
        border-radius: 7px; outline: none; padding: 3px;
    }
    QListWidget#vacancyList::item { min-height: 21px; padding: 4px 6px; border-radius: 4px; }
    QListWidget#vacancyList::item:hover { background: #e0f1e8; }
    QListWidget#vacancyList::item:selected { background: #146b50; color: #ffffff; }
    QPushButton, QToolButton {
        background: #f5f8fc; color: #1f3958; border: 1px solid #d1ddeb;
        border-radius: 6px; padding: 4px 9px; min-height: 20px;
    }
    QToolButton { padding: 3px 6px; }
    QPushButton:hover, QToolButton:hover { background: #e5effd; border-color: #8cb2ec; }
    QPushButton:focus, QToolButton:focus, QComboBox:focus { border-color: #2563c9; }
    QPushButton:pressed, QToolButton:pressed { background: #d4e5fa; }
    QPushButton:checked { background: #dceafe; color: #16468b; border-color: #75a1e4; }
    QPushButton#vehicles:checked:enabled { background: #dcf3e8; color: #145e46; border-color: #9acdb8; }
    QPushButton#primary:enabled { background: #175ac4; color: white; border-color: #175ac4; font-weight: 700; }
    QPushButton#primary:hover:enabled { background: #124ba6; border-color: #124ba6; }
    QPushButton#primary:pressed:enabled { background: #103e86; border-color: #103e86; }
    QPushButton#groundLink:enabled { color: #16468b; border-color: #91b5eb; }
    QPushButton:disabled, QToolButton:disabled { background: #f2f5f8; color: #6b7d91; border-color: #e0e7ef; }
    QCheckBox { color: #213c5d; spacing: 6px; }
"""


def qimage(frame):
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


class Video(QWidget):
    spot_clicked = pyqtSignal(str)
    zoom_changed = pyqtSignal(float)
    MAX_ZOOM = 8.0
    ZOOM_STEP = 1.5

    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.message = "연결 대기"
        self.spaces = []
        self.valid_until = 0.0
        self.highlight_id = None
        self.pick_mode = False
        self.overlay_shown = False
        self.native_size = QSize()
        self.zoom = 1.0
        self.view_center = QPointF(.5, .5)
        self.press_position = None
        self.dragged = False
        self.setToolTip("마우스 휠로 확대·축소하고, 확대된 화면은 끌어서 이동하세요.")
        self.setMinimumSize(150, 82)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self):
        return QSize(400, 225)

    def clear_view(self):
        self.image = QImage()
        self.native_size = QSize()
        self.zoom = 1.0
        self.view_center = QPointF(.5, .5)
        self.press_position = None
        self.update_cursor()

    @staticmethod
    def _clamp_origin(start, extent, viewport):
        if extent <= viewport:
            return (viewport - extent) // 2
        return max(viewport - extent, min(0, round(start)))

    def image_rect(self):
        source = self.native_size if self.native_size.isValid() else self.image.size()
        fit = source.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        width = max(1, round(fit.width() * self.zoom))
        height = max(1, round(fit.height() * self.zoom))
        center = self.rect().center()
        left = self._clamp_origin(center.x() - self.view_center.x() * (width - 1), width, self.width())
        top = self._clamp_origin(center.y() - self.view_center.y() * (height - 1), height, self.height())
        return QRect(left, top, width, height)

    def _move_image(self, left, top, rect):
        left = self._clamp_origin(left, rect.width(), self.width())
        top = self._clamp_origin(top, rect.height(), self.height())
        center = self.rect().center()
        self.view_center = QPointF((center.x() - left) / max(1, rect.width() - 1),
                                   (center.y() - top) / max(1, rect.height() - 1))
        self.update()

    def set_zoom(self, value, anchor=None):
        if self.image.isNull():
            return
        value = min(self.MAX_ZOOM, max(1.0, value))
        if self.zoom == value:
            return
        old = self.image_rect()
        anchor = QPointF(self.rect().center()) if anchor is None else anchor
        x = (anchor.x() - old.left()) / max(1, old.width() - 1)
        y = (anchor.y() - old.top()) / max(1, old.height() - 1)
        self.zoom = value
        new = self.image_rect()
        self._move_image(anchor.x() - x * (new.width() - 1), anchor.y() - y * (new.height() - 1), new)
        self.press_position = None
        self.update_cursor()
        self.zoom_changed.emit(self.zoom)

    def update_cursor(self):
        if self.pick_mode:
            cursor = Qt.CursorShape.CrossCursor
        else:
            cursor = Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor
        self.setCursor(cursor)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            delta = event.pixelDelta().y()
        if not delta or self.image.isNull() or not self.image_rect().contains(event.position().toPoint()):
            return super().wheelEvent(event)
        self.set_zoom(self.zoom * self.ZOOM_STEP ** max(-4., min(4., delta / 120.)), event.position())
        event.accept()

    def mousePressEvent(self, event):
        if (event.button() != Qt.MouseButton.LeftButton or self.image.isNull()
                or not (self.pick_mode or self.zoom > 1)
                or not self.image_rect().contains(event.position().toPoint())):
            return super().mousePressEvent(event)
        self.press_position = event.position()
        self.press_rect = self.image_rect()
        self.dragged = False
        event.accept()

    def _drag_to(self, position):
        delta = position - self.press_position
        if delta.manhattanLength() >= QApplication.startDragDistance():
            self.dragged = True
        if self.dragged and self.zoom > 1:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._move_image(self.press_rect.left() + delta.x(), self.press_rect.top() + delta.y(), self.press_rect)

    def mouseMoveEvent(self, event):
        if self.press_position is None:
            return super().mouseMoveEvent(event)
        self._drag_to(event.position())
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self.press_position is None:
            return super().mouseReleaseEvent(event)
        self._drag_to(event.position())
        self.press_position = None
        self.update_cursor()
        if self.dragged or not self.pick_mode or self.image.isNull() or time.monotonic() >= self.valid_until:
            return
        target = self.image_rect()
        position = event.position()
        if not target.contains(position.toPoint()) or target.width() < 2 or target.height() < 2:
            return
        point = ((position.x() - target.left()) / (target.width() - 1),
                 (position.y() - target.top()) / (target.height() - 1))
        hits = []
        for space in self.spaces:
            contour = np.asarray(space["points"], dtype=np.float32)
            if cv2.pointPolygonTest(contour, point, False) >= 0:
                hits.append((cv2.contourArea(contour), space["space_id"]))
        if hits:
            self.spot_clicked.emit(min(hits)[1])

    def _paint_spaces(self, painter, target):
        show_candidates = self.pick_mode and not self.overlay_shown
        if (not self.highlight_id and not show_candidates) or time.monotonic() >= self.valid_until:
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setClipRect(target)
        selected = None
        painter.setPen(QPen(QColor("#ffffff"), 1.5))
        for space in self.spaces:
            if not show_candidates and space["space_id"] != self.highlight_id:
                continue
            polygon = QPolygonF([QPointF(target.left() + x * (target.width() - 1),
                                         target.top() + y * (target.height() - 1)) for x, y in space["points"]])
            if space["space_id"] == self.highlight_id:
                selected = polygon
            else:
                painter.drawPolygon(polygon)
        visible = target.intersected(self.rect())
        if selected is None or not selected.boundingRect().toAlignedRect().intersects(visible):
            return
        painter.setBrush(QColor(255, 208, 46, 60))
        painter.setPen(QPen(QColor("#202015"), 6))
        painter.drawPolygon(selected)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#ffda37"), 3))
        painter.drawPolygon(selected)
        metrics = painter.fontMetrics()
        label = metrics.elidedText(self.highlight_id, Qt.TextElideMode.ElideRight, max(1, visible.width() - 10))
        badge = QRect(0, 0, metrics.horizontalAdvance(label) + 8, metrics.height() + 4)
        bounds = selected.boundingRect()
        badge.moveLeft(max(visible.left(), min(round(bounds.center().x() - badge.width() / 2),
                                               visible.right() - badge.width() + 1)))
        badge.moveTop(max(visible.top(), round(bounds.top()) - badge.height()))
        painter.fillRect(badge, QColor("#ffda37"))
        painter.setPen(QColor("#202015"))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, label)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#17212c"))
        if self.image.isNull():
            painter.setPen(QColor("#c1cbd6"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
        else:
            target = self.image_rect()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self.image)
            self._paint_spaces(painter, target)


class CameraTile(QFrame):
    spot_clicked = pyqtSignal(int, str)

    def __init__(self, camera, edit, add):
        super().__init__()
        self.setObjectName("camera")
        self.key = None
        self.latest_display = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 7)
        layout.setSpacing(4)
        header = QHBoxLayout()
        title = QLabel(f"CCTV {camera:02d}")
        title.setObjectName("cameraTitle")
        header.addWidget(title)
        self.state = QLabel()
        self.state.setObjectName("cameraState")
        self.state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.state, 1)
        self.video = Video()
        footer = QHBoxLayout()
        self.zoom_out = QToolButton()
        self.zoom_in = QToolButton()
        self.fit_view = QToolButton()
        for button, label, hint in ((self.zoom_out, "−", "화면 축소"), (self.zoom_in, "+", "화면 확대"),
                                    (self.fit_view, "맞춤", "전체 화면에 맞추기")):
            button.setText(label)
            button.setToolTip(hint)
            button.setAccessibleName(hint)
            footer.addWidget(button)
        self.zoom_out.clicked.connect(lambda: self.video.set_zoom(self.video.zoom / self.video.ZOOM_STEP))
        self.zoom_in.clicked.connect(lambda: self.video.set_zoom(self.video.zoom * self.video.ZOOM_STEP))
        self.fit_view.clicked.connect(lambda: self.video.set_zoom(1.0))
        self.video.zoom_changed.connect(self._zoom_changed)
        self.edit = QPushButton("주차면 편집")
        self.edit.setEnabled(False)
        self.edit.clicked.connect(lambda: edit(camera))
        header.addWidget(self.edit)
        self.add = QPushButton("주차면 추가")
        self.add.clicked.connect(lambda: add(camera))
        header.addWidget(self.add)
        layout.addLayout(header)
        self.video.spot_clicked.connect(lambda identifier: self.spot_clicked.emit(camera, identifier))
        layout.addWidget(self.video, 1)
        self.counts = QLabel()
        self.counts.setObjectName("cameraCounts")
        footer.insertWidget(0, self.counts, 1)
        layout.addLayout(footer)
        self.waiting("연결 대기")

    def set_pick_mode(self, enabled):
        if self.video.pick_mode != enabled:
            self.video.pick_mode = enabled
            self.video.press_position = None
            self.video.update_cursor()
            self.video.update()

    def _zoom_controls(self):
        available = not self.video.image.isNull()
        self.zoom_in.setEnabled(available and self.video.zoom < self.video.MAX_ZOOM)
        self.zoom_out.setEnabled(available and self.video.zoom > 1)
        self.fit_view.setEnabled(self.zoom_out.isEnabled())

    def _zoom_changed(self, _zoom):
        if self.latest_display is not None:
            self.display(*self.latest_display)
        self._zoom_controls()

    def waiting(self, message):
        self.edit.setEnabled(False)
        self.add.setEnabled(False)
        if self.key == message:
            return
        self.key = message
        self.state.clear()
        self.counts.setText("빈자리 —     점유 —")
        self.latest_display = None
        self.video.clear_view()
        self._zoom_controls()
        self.video.spaces = []
        self.video.highlight_id = None
        self.video.valid_until = 0.0
        self.video.message = message
        self.video.update()

    def display(self, sample, result_pair, show_overlay, vehicles, highlight_id=None):
        self.edit.setEnabled(result_pair is not None)
        self.add.setEnabled(True)
        self.latest_display = (sample, result_pair, show_overlay, vehicles, highlight_id)
        result = result_pair[1] if result_pair else None
        # A different camera may change this polygon's color between local frames.
        polygons = tuple((s["space_id"], s["state"], s["points"]) for s in result.spaces) if result else ()
        key = (sample.number, result_pair[0] if result_pair else None, polygons, show_overlay,
               vehicles, highlight_id, self.video.zoom > 1)
        if key == self.key:
            return
        self.key = key
        self.state.setText(f"수신 중 · 프레임 {sample.number:,}")
        frame = sample.image
        self.video.native_size = QSize(frame.shape[1], frame.shape[0])
        if result and show_overlay:
            # Keep fit-view labels readable; zoom needs the original camera pixels.
            if self.video.zoom == 1:
                width = min(frame.shape[1], max(480, self.video.width()))
                height = max(1, round(width * frame.shape[0] / frame.shape[1]))
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frame = result.render(frame, show_vehicles=vehicles)
        self.video.image = qimage(frame)
        self.video.spaces = result.spaces if result else []
        self.video.valid_until = min(sample.received, result_pair[0]) + FRAME_TIMEOUT if result_pair else 0.0
        if self.video.zoom > 1 and highlight_id and highlight_id != self.video.highlight_id:
            # Finding a spot from the vacancy list should also work after panning away.
            target = self.video.image_rect()
            for space in self.video.spaces:
                if space["space_id"] == highlight_id:
                    x, y = np.asarray(space["points"]).mean(axis=0)
                    center = QPointF(target.left() + x * (target.width() - 1),
                                     target.top() + y * (target.height() - 1))
                    if not self.video.rect().contains(center.toPoint()):
                        self.video.view_center = QPointF(x, y)
                    break
        self.video.highlight_id = highlight_id
        self.video.overlay_shown = show_overlay
        self._zoom_controls()
        self.video.update()
        if result is None:
            label = "빈자리 —     점유 —     ·     인식 대기"
        elif not result.spaces:
            label = "인식된 주차면 없음"
        elif not vehicles:
            label = f"주차면 {len(result.spaces)}면     ·     차량 인식 꺼짐"
        else:
            label = f"빈자리 {result.vacant}면     점유 {result.occupied}면     미확인 {result.unknown}면"
        self.counts.setText(label)


class CameraLayoutEditor(LayoutEditor):
    def __init__(self, camera, image, spaces, parent):
        self.camera = camera
        super().__init__(image, spaces, parent)

    def _sync_list(self):
        # Assign a local ID when a polygon is drawn, before the user can rename it.
        used = set(self._names.values())
        number = 1
        for polygon in self.canvas.polygons:
            if polygon["id"] in self._names:
                continue
            while f"C{self.camera}-{number:02d}" in used:
                number += 1
            name = f"C{self.camera}-{number:02d}"
            self._names[polygon["id"]] = name
            used.add(name)
        super()._sync_list()


class CameraDialog(QDialog):
    def __init__(self, initial, remembered, parent):
        super().__init__(parent)
        self.setWindowTitle("내 CCTV 연결")
        self.setMinimumWidth(530)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("사용할 카메라에 RTSP 또는 HTTP(S) 영상 주소를 입력하세요."))
        form = QFormLayout()
        self.fields = {}
        for camera in range(1, 5):
            entry = QLineEdit(initial.get(camera, ""))
            entry.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
            entry.setPlaceholderText("영상 주소")
            form.addRow(f"CCTV {camera:02d}", entry)
            self.fields[camera] = entry
        layout.addLayout(form)
        self.remember = QCheckBox("이 Windows 계정에 연결 주소 기억")
        self.remember.setChecked(remembered)
        layout.addWidget(self.remember)
        self.error = QLabel()
        self.error.setStyleSheet("color:#a73428")
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("연결")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            self.urls = camera_urls({c: field.text() for c, field in self.fields.items()})
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("내 주차장 · CCTV 모니터")
        self.setObjectName("parkingMonitor")
        self.resize(1120, 780)
        self.session = None
        self.closing = False
        self.disconnecting = False
        self.urls = {}
        self.remembered = False
        self.pick_mode = None
        self.selected_spots = {}
        self.ground_progress = None
        self.vacancy_rows = ()

        content = QWidget()
        self.setCentralWidget(content)
        page = QVBoxLayout(content)
        page.setContentsMargins(12, 12, 12, 8)
        page.setSpacing(8)
        header = QFrame()
        header.setObjectName("monitorHeader")
        title = QLabel("내 주차장")
        title.setObjectName("title")
        heading = QHBoxLayout(header)
        heading.setContentsMargins(14, 9, 14, 9)
        logo = QLabel()
        logo.setPixmap(QIcon(str(APP_DIR / "앱이미지.png")).pixmap(38, 38))
        heading.addWidget(logo)
        heading.addWidget(title)
        heading.addStretch()
        self.lot_counts = QLabel("전체 주차면 —")
        self.lot_counts.setObjectName("lotCounts")
        self.lot_counts.setToolTip("동일한 주차면 번호는 한 번만 셉니다. 어느 CCTV에서든 점유로 확인되면 점유로 표시합니다.")
        heading.addWidget(self.lot_counts)
        page.addWidget(header)
        connection_bar = QFrame()
        connection_bar.setObjectName("connectionBar")
        toolbar = QHBoxLayout(connection_bar)
        toolbar.setContentsMargins(8, 6, 8, 6)
        self.demo = QPushButton("CARLA 시연 시작")
        self.demo.setObjectName("primary")
        self.demo.clicked.connect(lambda: self.start(None))
        self.connect_camera = QPushButton("내 CCTV 연결")
        self.connect_camera.clicked.connect(self.configure)
        self.play_recording = QPushButton("녹화본 재생")
        self.play_recording.clicked.connect(self.choose_recording)
        self.disconnect = QPushButton("연결 종료")
        self.disconnect.clicked.connect(self.stop)
        for button in (self.demo, self.connect_camera, self.play_recording, self.disconnect):
            toolbar.addWidget(button)
        model_label = QLabel("주차면 모델")
        self.models = QComboBox()
        model_label.setBuddy(self.models)
        self.models.setMaxVisibleItems(14)
        names = available_models()
        self.models.addItems(names)
        try:
            previous_model = load_model_name()
        except (OSError, ValueError):
            previous_model = None
        self.models.setCurrentText(previous_model if previous_model in names else DEFAULT_MODEL)
        self.models.currentTextChanged.connect(self.select_model)
        toolbar.addSpacing(9)
        toolbar.addWidget(model_label)
        toolbar.addWidget(self.models)
        toolbar.addStretch()
        self.online = QLabel()
        self.online.setObjectName("cameraOnline")
        toolbar.addWidget(self.online)
        page.addWidget(connection_bar)
        self.status = QLabel("CARLA로 시연하거나 주차장 CCTV를 연결하세요.")
        self.status.setObjectName("connectionStatus")
        self.status.setWordWrap(True)
        page.addWidget(self.status)
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self.tiles = {c: CameraTile(c, self.edit_layout, self.add_space) for c in range(1, 5)}
        for tile in self.tiles.values():
            tile.spot_clicked.connect(self.pick_spot)
        middle = QHBoxLayout()
        middle.addLayout(self.grid, 1)
        panel = QFrame()
        panel.setObjectName("vacancyPanel")
        panel.setFixedWidth(190)
        vacancy_box = QVBoxLayout(panel)
        vacancy_title = QLabel("빈자리 목록")
        vacancy_title.setObjectName("vacancyTitle")
        vacancy_box.addWidget(vacancy_title)
        self.vacancy_empty = QLabel("영상 연결 대기")
        self.vacancy_empty.setObjectName("vacancyEmpty")
        self.vacancy_empty.setWordWrap(True)
        vacancy_box.addWidget(self.vacancy_empty)
        self.vacancies = QListWidget()
        self.vacancies.setObjectName("vacancyList")
        self.vacancies.setAccessibleName("빈자리 위치 선택")
        self.vacancies.setToolTip("번호를 누르면 해당 주차면이 보이는 모든 CCTV에 위치를 표시합니다.")
        self.vacancies.currentItemChanged.connect(lambda *_: self.refresh())
        vacancy_box.addWidget(self.vacancies, 1)
        middle.addWidget(panel)
        page.addLayout(middle, 1)
        self.arrange(range(1, 5))

        action_bar = QFrame()
        action_bar.setObjectName("actionBar")
        tools = QHBoxLayout(action_bar)
        tools.setContentsMargins(8, 6, 8, 6)
        self.overlay = QCheckBox("인식 표시")
        self.vehicles = QPushButton("차량 인식 켜짐")
        self.vehicles.setObjectName("vehicles")
        self.vehicles.setCheckable(True)
        self.vehicles.setToolTip("차량 탐지와 점유 판정을 켜거나 끕니다. 주차면 경계와 번호는 계속 표시됩니다.")
        for option in (self.overlay, self.vehicles):
            option.setChecked(True)
            tools.addWidget(option)
        self.vehicles.toggled.connect(self.toggle_vehicles)
        tools.addStretch()
        self.pick_link = QPushButton("클릭으로 연결")
        self.pick_unlink = QPushButton("연결 해제")
        self.confirm_link = QPushButton("연결 확인")
        self.confirm_link.setToolTip("선택한 2~4개 주차면을 첫 번째 칸의 번호로 저장합니다.")
        self.confirm_link.clicked.connect(self.confirm_spots)
        for mode, button in (("link", self.pick_link), ("unlink", self.pick_unlink)):
            button.setCheckable(True)
            button.clicked.connect(lambda checked, mode=mode: self.change_pick_mode(mode if checked else None))
            tools.addWidget(button)
            if mode == "link":
                tools.addWidget(self.confirm_link)
        self.link = QPushButton("자동 ID 연결")
        self.link.clicked.connect(lambda: self.session.command("link") if self.session else None)
        self.reset = QPushButton("주차면 다시 찾기")
        self.reset.clicked.connect(self.rediscover)
        tools.addWidget(self.link)
        self.ground_link = QPushButton("공통 지도 자동 연결")
        self.ground_link.setObjectName("groundLink")
        self.ground_link.setToolTip("각 화면에서 같은 기준 주차면을 하나씩 고른 뒤 다른 칸의 연결 후보를 찾습니다.")
        self.ground_link.clicked.connect(self.select_ground_seed)
        tools.addWidget(self.ground_link)
        tools.addWidget(self.reset)
        page.addWidget(action_bar)
        self.note = QLabel(MONITOR_NOTE)
        self.note.setObjectName("legend")
        self.note.setTextFormat(Qt.TextFormat.RichText)
        self.note.setWordWrap(True)
        page.addWidget(self.note)
        self.controls(False)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(100)

    def arrange(self, cameras):
        cameras = tuple(cameras)
        for tile in self.tiles.values():
            self.grid.removeWidget(tile)
            tile.hide()
        for index, camera in enumerate(cameras):
            tile = self.tiles[camera]
            self.grid.addWidget(tile, index // 2, index % 2)
            tile.show()
        for i in range(2):
            self.grid.setColumnStretch(i, int(i < len(cameras)))
            self.grid.setRowStretch(i, int(i * 2 < len(cameras)))

    def controls(self, running):
        self._set_pick_mode(None)
        self.demo.setEnabled(not running)
        self.connect_camera.setEnabled(not running)
        self.play_recording.setEnabled(not running)
        self.disconnect.setEnabled(running and not self.disconnecting)
        self.models.setEnabled(bool(self.models.count()) and not (running and self.disconnecting))
        self.reset.setEnabled(False)
        self.link.setEnabled(False)
        self.ground_link.setEnabled(False)
        self.pick_link.setEnabled(False)
        self.pick_unlink.setEnabled(False)

    def change_pick_mode(self, mode):
        self._set_pick_mode(mode)
        self.refresh()

    def _set_pick_mode(self, mode):
        self.pick_mode = mode
        self.selected_spots.clear()
        self.pick_link.setChecked(mode == "link")
        self.pick_link.setText("연결 취소" if mode == "link" else "클릭으로 연결")
        self.confirm_link.setVisible(mode == "link")
        self.confirm_link.setEnabled(False)
        self.pick_unlink.setChecked(mode == "unlink")
        self.vacancies.setEnabled(mode is None)
        for tile in self.tiles.values():
            tile.set_pick_mode(mode is not None)

    def pick_spot(self, camera, identifier):
        session = self.session
        if not self.pick_mode or not session or session.stop_event.is_set() or session.link_pending:
            return
        if self.pick_mode == "unlink":
            session.command("unlink_spot", camera, identifier)
            self.change_pick_mode(None)
        else:
            self.selected_spots[camera] = identifier
            self.refresh()

    def confirm_spots(self):
        session = self.session
        if not session or session.stop_event.is_set() or self.pick_mode != "link":
            return
        self.refresh()
        if not self.confirm_link.isEnabled():
            return
        session.command("link_spots", *self.selected_spots.items())
        self.change_pick_mode(None)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and self.pick_mode:
            self.change_pick_mode(None)
            event.accept()
        else:
            super().keyPressEvent(event)

    def update_vacancies(self, states, results, empty_message):
        cameras = {name: [] for name, state in states.items() if state == "vacant"}
        for camera, (_, result) in sorted(results.items()):
            for space in result.spaces:
                if space["space_id"] in cameras:
                    cameras[space["space_id"]].append(camera)
        rows = tuple((name, tuple(views)) for name, views in sorted(cameras.items()) if views)
        if rows != self.vacancy_rows:
            self.vacancy_rows = rows
            self.vacancies.blockSignals(True)
            try:
                current = self.vacancies.currentItem()
                selected = current.data(Qt.ItemDataRole.UserRole) if current else None
                scrollbar = self.vacancies.verticalScrollBar()
                position = scrollbar.value()
                self.vacancies.clear()
                for name, views in rows:
                    visible = ", ".join(str(camera) for camera in views)
                    item = QListWidgetItem(f"{name}   ·   CCTV {visible}", self.vacancies)
                    item.setData(Qt.ItemDataRole.UserRole, name)
                    item.setToolTip(f"{name}  ·  CCTV {visible}")
                    if name == selected:
                        self.vacancies.setCurrentItem(item)
                if selected not in cameras:
                    self.vacancies.setCurrentRow(-1)
                scrollbar.setValue(position)
            finally:
                self.vacancies.blockSignals(False)
        self.vacancy_empty.setText(empty_message)
        self.vacancy_empty.setVisible(not rows)

    def configure(self):
        if not self.urls:
            try:
                self.urls = load_urls()
                self.remembered = bool(self.urls)
            except (OSError, ValueError) as exc:
                QMessageBox.information(self, "CCTV 주소", str(exc))
        dialog = CameraDialog(self.urls, self.remembered, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        remember = dialog.remember.isChecked()
        try:
            if remember or self.remembered:
                save_urls(dialog.urls if remember else {})
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "주소 저장 실패", str(exc))
        else:
            self.remembered = remember
        self.urls = dialog.urls
        self.start(self.urls)

    def choose_recording(self):
        choices = {f"{name} · {paths[0].parent.name}": paths
                   for name, paths in recordings(PROJECT / "data" / "observe" / "carla")}
        custom = "내 CCTV 녹화 파일 선택…"
        options = [*choices, custom]
        name, accepted = QInputDialog.getItem(self, "녹화본 재생", "주차장 녹화본", options, editable=False)
        if not accepted:
            return
        if name == custom:
            paths, _ = QFileDialog.getOpenFileNames(self, "같은 시각에 촬영한 CCTV 녹화 2~4개 선택",
                                                    str(PROJECT), "영상 (*.mp4 *.mkv *.avi *.mov)")
            if not paths:
                return
            if not 2 <= len(paths) <= 4:
                QMessageBox.information(self, "녹화본 재생", "영상 파일을 2~4개 선택해 주세요.")
                return
            self.start(None, recording=tuple(sorted(map(Path, paths))))
        else:
            self.start(None, recording=choices[name])

    def start(self, urls, *, recording=None):
        if self.session is not None:
            return
        self.session = Session(urls, self.models.currentText() or DEFAULT_MODEL, recording=recording)
        self.session.enable_vehicles(self.vehicles.isChecked())
        self.disconnecting = False
        self.arrange(self.session.cameras)
        for tile in self.tiles.values():
            tile.waiting("영상 연결 중")
        self.note.setText(MONITOR_NOTE)
        self.controls(True)
        self.session.start()
        self.refresh()

    def stop(self):
        if self.session:
            self.disconnecting = True
            self.session.stop()
            self.controls(True)
            self.refresh()

    def refresh(self):
        session = self.session
        if session is None:
            return
        now = time.monotonic()
        frames, results, source_status, analysis_status, notice, states = session.monitor_snapshot(now)
        if session.stop_event.is_set():
            if self.ground_progress is not None:
                self.ground_progress.close()
                self.ground_progress = None
            self.status.setText(source_status if not self.disconnecting else "연결 종료 중…")
            self.online.clear()
            self.lot_counts.setText("전체 주차면 —")
            self.reset.setEnabled(False)
            self.link.setEnabled(False)
            self.ground_link.setEnabled(False)
            self.pick_link.setEnabled(False)
            self.pick_unlink.setEnabled(False)
            if self.pick_mode:
                self._set_pick_mode(None)
            self.update_vacancies({}, {}, "영상 연결 대기")
            for tile in self.tiles.values():
                tile.waiting("연결 종료")
            if not session.alive():
                self.session = None
                self.controls(False)
                self.note.setText(MONITOR_NOTE)
                if self.disconnecting:
                    self.status.setText("연결을 종료했습니다.")
                elif "실패" not in source_status:
                    self.status.setText("영상 연결이 종료되었습니다.")
                if self.closing:
                    self.close()
            return
        if states or results:
            vacant = sum(state == "vacant" for state in states.values())
            occupied = sum(state == "occupied" for state in states.values())
            unknown = len(states) - vacant - occupied
            self.lot_counts.setText(f"전체 주차면 {len(states)}면    빈자리 {vacant}면    점유 {occupied}면    미확인 {unknown}면")
        else:
            self.lot_counts.setText("전체 주차면 —")
        if not self.vehicles.isChecked():
            empty_message = "차량 인식을 켜면 빈자리를 볼 수 있습니다."
        elif not results:
            empty_message = "빈자리 확인 대기"
        else:
            empty_message = "현재 확인된 빈자리가 없습니다."
        self.update_vacancies(states, results, empty_message)
        names_by_camera = {c: {s["space_id"] for s in result.spaces}
                           for c, (_, result) in results.items() if result.spaces}
        ready = not session.link_pending
        can_pick = ready and len(names_by_camera) >= 2
        shared = session.shared_space_ids()
        can_unlink = ready and any(names & shared for names in names_by_camera.values())
        self.pick_link.setEnabled(can_pick)
        self.pick_unlink.setEnabled(can_unlink)
        if (self.pick_mode == "link" and not can_pick) or (self.pick_mode == "unlink" and not can_unlink):
            self._set_pick_mode(None)
        for camera, identifier in list(self.selected_spots.items()):
            if identifier not in names_by_camera.get(camera, ()):
                self.selected_spots.clear()
                break
        count = len(self.selected_spots)
        can_merge = len(set(self.selected_spots.values())) >= 2
        self.confirm_link.setEnabled(self.pick_mode == "link" and ready and can_merge)
        current = self.vacancies.currentItem()
        highlighted = current.data(Qt.ItemDataRole.UserRole) if current and not self.pick_mode else None
        online = 0
        for camera in session.cameras:
            tile = self.tiles[camera]
            sample = frames.get(camera)
            if sample is None or now - sample.received >= FRAME_TIMEOUT:
                tile.waiting("영상 수신 지연 · 상태 미확인" if sample else "영상 연결 중")
                continue
            online += 1
            pair = results.get(camera)
            tile.display(sample, pair, self.overlay.isChecked(), self.vehicles.isChecked(),
                         highlight_id=self.selected_spots.get(camera, highlighted))
        self.reset.setEnabled(bool(online))
        self.link.setEnabled(not self.pick_mode and online == len(session.cameras) and can_pick)
        self.ground_link.setEnabled(not self.pick_mode and ready and can_pick)
        self.online.setText(f"CCTV {online} / {len(session.cameras)}대 수신")
        self.status.setText("   ·   ".join(filter(None, [source_status, analysis_status])))
        if self.pick_mode == "unlink":
            message = "연결에서 뺄 CCTV의 주차면을 클릭하세요. 이 화면의 칸에 새 번호가 붙습니다. (Esc로 취소)"
        elif self.pick_mode == "link":
            picks = " / ".join(f"CCTV {camera} [{name}]" for camera, name in self.selected_spots.items())
            if count < 2:
                message = f"{picks} · " if picks else ""
                message += "서로 다른 CCTV에서 같은 자리를 2~4개 선택하세요. (Esc)"
            elif can_merge:
                message = f"{picks} · 더 선택하거나 연결 확인을 누르세요."
            else:
                message = f"{picks} · 이미 같은 자리입니다. 다른 칸을 선택하세요."
        else:
            message = notice or MONITOR_NOTE
        self.note.setText(message)
        if self.ground_progress is not None and not session.link_pending:
            self.ground_progress.close()
            self.ground_progress = None
            preview = session.take_ground_preview()
            if preview is not None and preview[0] == session.profile:
                self.show_ground_preview(session, preview)
            else:
                message = session.snapshot()[-1]
                QMessageBox.information(self, "공통 지도 비교 결과",
                                        message or "연결할 주차면 후보를 찾지 못했습니다.")

    def select_ground_seed(self):
        session = self.session
        if not session or session.link_pending:
            return
        frames, results, *_ = session.monitor_snapshot()
        cameras = [c for c in sorted(results) if results[c][1].spaces]
        if len(cameras) < 2:
            return
        profile = session.profile
        images = {c: frames[c].image for c in cameras}
        originals = {c: [{"space_id": s["space_id"], "points": s["points"]}
                         for s in results[c][1].spaces] for c in cameras}
        dialog = QDialog(self)
        dialog.setWindowTitle("공통 지도 · 같은 기준 주차면 선택")
        available = self.screen().availableGeometry().size()
        dialog.resize(min(1150, available.width() - 60), min(780, available.height() - 80))
        layout = QVBoxLayout(dialog)
        hint = QLabel("정지된 화면마다 같은 실제 주차면을 하나씩 클릭하세요. 기준 칸이 안 보이는 화면은 건너뛸 수 있습니다.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        grid = QGridLayout()
        layout.addLayout(grid, 1)
        selected = {}
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        proceed = buttons.button(QDialogButtonBox.StandardButton.Ok)
        proceed.setText("이 칸을 기준으로 비교")
        proceed.setEnabled(False)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)

        def pick(camera, identifier, view):
            if selected.get(camera) == identifier:
                selected.pop(camera)
            else:
                selected[camera] = identifier
            view.highlight_id = selected.get(camera)
            view.update()
            proceed.setEnabled(len(selected) >= 2)
            choices = ", ".join(f"CCTV {c} · {name}" for c, name in sorted(selected.items()))
            hint.setText(choices or "각 화면에서 같은 기준 주차면을 클릭하세요.")

        for index, camera in enumerate(cameras):
            panel = QVBoxLayout()
            panel.addWidget(QLabel(f"CCTV {camera}"))
            view = Video()
            view.image = qimage(images[camera])
            view.spaces = originals[camera]
            view.pick_mode = True
            view.valid_until = float("inf")
            view.update_cursor()
            view.spot_clicked.connect(lambda identifier, c=camera, v=view: pick(c, identifier, v))
            panel.addWidget(view, 1)
            grid.addLayout(panel, index // 2, index % 2)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.session is session and not session.stop_event.is_set():
            session.command("link_ground_map", profile, originals, images, selected.copy())
            progress = QProgressDialog("기준 주차면과 주변 칸을 비교하고 있습니다…", "", 0, 0, self)
            progress.setWindowTitle("공통 지도 비교 중")
            progress.setCancelButton(None)
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.show()
            self.ground_progress = progress

    def show_ground_preview(self, session, preview):
        profile, originals, updated, links, aligned, frames = preview
        names = {new["space_id"] for c, spaces in updated.items()
                 for old, new in zip(originals[c], spaces) if old["space_id"] != new["space_id"]}
        dialog = QDialog(self)
        dialog.setWindowTitle("공통 지도 · 주차면 연결 확인")
        layout = QVBoxLayout(dialog)
        summary = QLabel(f"정렬된 CCTV 조합 {aligned}쌍 · 새 연결 {links}건")
        layout.addWidget(summary)
        hint = QLabel("놓친 연결은 서로 다른 화면에서 같은 칸을 클릭한 뒤 ‘선택한 칸 묶기’를 누르세요.")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        grid = QGridLayout()
        layout.addLayout(grid, 1)
        available = self.screen().availableGeometry().size()
        dialog.resize(min(1160, available.width() - 60), min(760, available.height() - 100))
        proposed = {**originals, **updated}
        selected = {}
        views = {}
        merge = QPushButton("선택한 칸 묶기")
        merge.setEnabled(False)

        def pick(camera, identifier):
            if selected.get(camera) == identifier:
                selected.pop(camera)
            else:
                selected[camera] = identifier
            views[camera].highlight_id = selected.get(camera)
            views[camera].update()
            merge.setEnabled(len(set(selected.values())) >= 2)
            hint.setText(", ".join(f"CCTV {c} · {name}" for c, name in selected.items())
                         or "서로 다른 화면에서 같은 칸을 선택하세요.")

        def render():
            for camera, view in views.items():
                image = qimage(frames[camera])
                painter = QPainter(image)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setPen(QPen(QColor("#ffda37"), 3))
                for slot in proposed[camera]:
                    if slot["space_id"] not in names:
                        continue
                    polygon = QPolygonF([QPointF(x * image.width(), y * image.height()) for x, y in slot["points"]])
                    painter.drawPolygon(polygon)
                    painter.drawText(polygon.boundingRect().center(), slot["space_id"])
                painter.end()
                view.spaces = proposed[camera]
                view.image = image
                view.highlight_id = None
                view.update()

        def merge_picks():
            nonlocal links
            try:
                target, changes, added = merge_review_slots(proposed, selected)
            except ValueError as exc:
                hint.setText(str(exc))
                return
            proposed.update(changes)
            updated.update(changes)
            names.add(target)
            links += added
            selected.clear()
            merge.setEnabled(False)
            summary.setText(f"정렬된 CCTV 조합 {aligned}쌍 · 새 연결 {links}건")
            hint.setText(f"{target}으로 묶었습니다. 다음 칸을 선택하거나 저장하세요.")
            render()

        merge.clicked.connect(merge_picks)
        for index, (camera, frame) in enumerate(sorted(frames.items())):
            panel = QVBoxLayout()
            panel.addWidget(QLabel(f"CCTV {camera}"))
            view = Video()
            view.pick_mode = True
            view.valid_until = float("inf")
            view.update_cursor()
            view.spot_clicked.connect(lambda identifier, c=camera: pick(c, identifier))
            views[camera] = view
            panel.addWidget(view, 1)
            grid.addLayout(panel, index // 2, index % 2)
        render()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("연결 확인 및 저장")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("취소")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        buttons.addButton(merge, QDialogButtonBox.ButtonRole.ActionRole)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted and self.session is session and not session.stop_event.is_set():
            session.command("confirm_ground_map", profile, originals, updated, links)

    def toggle_vehicles(self, enabled):
        self.vehicles.setText("차량 인식 켜짐" if enabled else "차량 인식 꺼짐")
        if self.session:
            self.session.enable_vehicles(enabled)
            self.refresh()

    def select_model(self, name):
        self._set_pick_mode(None)
        if self.session and not self.session.stop_event.is_set():
            self.session.select_model(name)
            self.refresh()
        try:
            save_model_name(name)
        except (OSError, ValueError):
            self.note.setText("선택한 모델은 이번 실행에 적용했습니다. 다음 실행을 위한 설정 저장에 실패했습니다.")

    def add_space(self, camera):
        session = self.session
        if not session or session.stop_event.is_set():
            return
        frames, *_ = session.snapshot()
        sample = frames.get(camera)
        if not sample or time.monotonic() - sample.received >= FRAME_TIMEOUT:
            return
        self._set_pick_mode(None)
        model_name = session.model_name
        dialog = QDialog(self)
        dialog.setWindowTitle(f"CCTV {camera:02d} · 주차면 추가")
        dialog.resize(960, 630)
        layout = QVBoxLayout(dialog)
        hint = QLabel("주차면의 꼭짓점 네 개를 테두리 순서대로 클릭하세요. 네 번째 점에서 자동 저장됩니다.")
        layout.addWidget(hint)
        canvas = Canvas()
        canvas.load_qimage(qimage(sample.image), [])
        canvas.mode = "draw"
        layout.addWidget(canvas, 1)
        cancel = QPushButton("취소")
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)

        def finish():
            polygons = canvas.export_polygons()
            if not polygons:
                return
            points = np.asarray(polygons[-1]["points"], dtype=np.float32)
            if len(points) == 4 and cv2.isContourConvex(points) and cv2.contourArea(points) > 1e-8:
                dialog.points = points.tolist()
                dialog.accept()
            else:
                canvas.polygons.clear()
                canvas.update()
                hint.setText("네 점이 볼록한 사각형을 이루도록 테두리 순서대로 다시 클릭하세요.")

        canvas.changed.connect(finish)
        QTimer.singleShot(0, canvas.fit)
        if (dialog.exec() == QDialog.DialogCode.Accepted and self.session is session
                and session.model_name == model_name and not session.stop_event.is_set()):
            session.command("add_space", camera, dialog.points)

    def edit_layout(self, camera):
        session = self.session
        if not session or session.stop_event.is_set():
            return
        frames, results, *_ = session.snapshot()
        sample = frames.get(camera)
        if not sample or time.monotonic() - sample.received >= FRAME_TIMEOUT:
            return
        pair = results.get(camera)
        if pair is None or time.monotonic() - pair[0] >= FRAME_TIMEOUT:
            return
        self._set_pick_mode(None)
        spaces = pair[1].spaces
        dialog = CameraLayoutEditor(camera, qimage(sample.image), spaces, self)
        delete = QPushButton("선택한 칸 삭제")
        delete.clicked.connect(dialog._delete)
        dialog.layout().insertWidget(dialog.layout().count() - 1, delete)
        dialog.setWindowTitle(f"CCTV {camera:02d} · 주차면과 번호 편집")
        for label in dialog.findChildren(QLabel):
            if label.text() == "클래스명":
                label.setText("주차면 번호")
            elif "선택 모드" in label.text():
                label.setText("꼭짓점을 끌어 경계를 고치거나 그리기로 칸을 추가하세요. "
                              "여러 CCTV에 같은 번호를 입력하면 한 자리로 집계합니다. 선택한 칸은 Delete로 지울 수 있습니다.")
        dialog.name_edit.setPlaceholderText("주차면 번호")
        if dialog.exec() == QDialog.DialogCode.Accepted and session is self.session and not session.stop_event.is_set():
            session.command("edit", camera, dialog.result_spaces())

    def rediscover(self):
        session = self.session
        if not session:
            return
        answer = QMessageBox.question(self, "주차면 다시 찾기",
                                      "이 연결에 저장한 주차면과 번호를 지우고 현재 영상에서 다시 찾을까요?")
        if answer == QMessageBox.StandardButton.Yes and self.session is session:
            self._set_pick_mode(None)
            session.command("reset")

    def closeEvent(self, event):
        if self.session:
            event.ignore()
            self.closing = True
            self.stop()
        else:
            event.accept()


def main():
    os.chdir(APP_DIR)
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(APP_DIR / "앱이미지.png")))
    app.setStyle("Fusion")
    app.setStyleSheet(MONITOR_STYLE)
    window = Window()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
