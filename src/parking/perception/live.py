"""CCTV 프레임 위 주차면/차량 인식."""

from __future__ import annotations

import threading
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from parking.app.paths import ROOT
from parking.common.device import yolo_device
from parking.perception.lines import refine_spaces, straightened_outline
from parking.perception.tiling import tiled_candidates

MODELS_DIR = ROOT / "models"
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_LABELS = set(VEHICLE_CLASSES.values())
SPACE_LABELS = {"parking_space", "empty", "occupied", "vacant", "not occupied"}
# OpenCV BGR — 관제 점유: 빈=초록, 점유=빨강, 차량=시안
COLORS = {
    "parking_space": (255, 128, 0),  # 탐색 중(확정 전) 파랑
    "empty": (80, 200, 80),
    "vacant": (80, 200, 80),
    "occupied": (60, 60, 230),
    "unknown": (160, 160, 160),
    "car": (220, 200, 0),
    "motorcycle": (220, 200, 0),
    "bus": (220, 200, 0),
    "truck": (220, 200, 0),
}
# 칸 이름 글자(BGR 노랑) + 검은 테두리. 칸 색(초록·빨강·파랑)과 겹치지 않는다.
SPACE_ID_COLOR = (77, 225, 255)
SPACE_ID_OUTLINE = (12, 8, 5)
VEHICLE_WEIGHTS = "yolov8n.pt"
# 차량 탐지 임계값. 관제 좌측 임계값(주차칸 모델용)과 분리한다.
VEHICLE_CONF = 0.35
SPACE_CONF = 0.375


def load_space_inference(model_path: str | Path) -> dict:
    """모델 옆 JSON에 기록된 추론 설정(입력 크기·타일·사각형 근사)을 읽는다. 없으면 기본값."""
    options = {"imgsz": 640, "tiled": False, "stage": "raw", "snap_lines": False, "quad_fit": "conservative"}
    meta_path = Path(model_path).with_suffix(".json")
    if not meta_path.is_file():
        return options
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return options
    stage = str(meta.get("selected_stage") or "raw")
    options.update(
        imgsz=int(meta.get("inference_imgsz") or 640),
        tiled=bool(meta.get("tiled", False)),
        stage=stage if stage in {"raw", "quad_only", "refined"} else "raw",
        snap_lines=bool(meta.get("snap_lines", stage == "refined")),
        quad_fit=str(meta.get("quad_fit") or "conservative"),
    )
    return options


def list_models() -> list[dict]:
    """관제에서 고를 수 있는 모델 목록."""
    preferred_path = None
    preference = MODELS_DIR / "preferred_parking_model.json"
    if preference.is_file():
        try:
            preferred_path = (ROOT / json.loads(preference.read_text(encoding="utf-8"))["model"]).resolve()
        except (OSError, ValueError, KeyError, TypeError):
            pass
    items = [
        {
            "label": "YOLOv8n 차량만",
            "kind": "coco",
            "path": VEHICLE_WEIGHTS,
        }
    ]
    if MODELS_DIR.is_dir():
        for path in sorted(MODELS_DIR.rglob("*.pt")):
            if "_runs" in path.parts:
                continue
            rel = path.relative_to(MODELS_DIR).as_posix()
            kind = "cnn" if "cnn" in rel.lower() else "occupancy"
            items.append({"label": rel, "kind": kind, "path": str(path),
                          "preferred": path.resolve() == preferred_path})
    return items


def _draw_color(label: str) -> tuple[int, int, int]:
    if label in VEHICLE_LABELS:
        return COLORS["car"]
    if label in SPACE_LABELS:
        return COLORS["parking_space"]
    return COLORS.get(label, COLORS["parking_space"])


def _display_label(label: str) -> str:
    if label in VEHICLE_LABELS:
        return "vehicle" if label == "car" else label
    if label in {"empty", "occupied", "vacant", "not occupied", "parking_space"}:
        return "parking"
    return label


class LiveDetector:
    def __init__(self):
        self._space_model = None
        self._vehicle_model = None
        self._ready = False
        self.kind = "coco"
        self.path = VEHICLE_WEIGHTS
        self.label = "YOLOv8n 차량만"
        self._lock = threading.Lock()
        # 관제 좌측에서 고른 주차칸 모델 임계값. 학습 설정이 아니라 추론 필터다.
        self._inference = {"conf": SPACE_CONF}
        self._space_options = load_space_inference(self.path)

    def use(self, kind: str, path: str, label: str):
        with self._lock:
            self.kind = kind
            self.path = path
            self.label = label
            self._space_model = None
            self._vehicle_model = None
            self._ready = False
            self._space_options = load_space_inference(path)

    def set_inference(self, *, conf: float | None = None) -> None:
        """관제 좌측 임계값을 다음 추론부터 바로 반영한다."""
        with self._lock:
            if conf is not None:
                self._inference["conf"] = min(0.99, max(0.01, float(conf)))

    def inference_options(self) -> dict:
        with self._lock:
            return dict(self._inference)

    def _ensure_vehicle_unlocked(self) -> None:
        if self._vehicle_model is not None:
            self._ready = True
            return
        from ultralytics import YOLO

        weights = ROOT / VEHICLE_WEIGHTS
        self._vehicle_model = YOLO(str(weights) if weights.is_file() else VEHICLE_WEIGHTS)
        self._ready = True

    def ensure(self) -> str:
        """관제 루프용: 차량 YOLO만 올린다."""
        with self._lock:
            self._ensure_vehicle_unlocked()
            return self.label

    def ensure_space_model(self) -> str:
        """레이아웃 확정용: 주차칸 모델을 필요할 때만 올린다."""
        with self._lock:
            if self.kind != "occupancy":
                raise RuntimeError("주차칸 모델을 선택한 뒤 레이아웃을 확정하세요")
            self._ensure_space_unlocked()
            return self.label

    def _ensure_space_unlocked(self) -> None:
        if self._space_model is None:
            from ultralytics import YOLO

            self._space_model = YOLO(self.path)

    def unload_space_model(self) -> None:
        """레이아웃 확정 후 주차칸 가중치를 내린다."""
        with self._lock:
            self._space_model = None

    def predict(self, frame_bgr: np.ndarray) -> list[dict]:
        """관제 루프: 차량만 탐지한다. 슬롯은 고정 레이아웃을 쓴다."""
        return self.predict_views([frame_bgr], "coco")[0]

    def predict_spaces(self, frame_bgr: np.ndarray) -> list[dict]:
        """선택된 주차칸 모델만 추론한다. 차량 모델은 돌리지 않는다."""
        return self.predict_views([frame_bgr], "occupancy")[0]

    def predict_views(self, frames: list[np.ndarray], kind: str) -> list[list[dict]]:
        """같은 시각의 여러 카메라 영상을 한 모델로 추론하고 입력 순서대로 돌려준다."""
        if not frames:
            return []
        with self._lock:
            if kind == "coco":
                self._ensure_vehicle_unlocked()
                return self._yolo_batch(frames, self._vehicle_model, kind, conf=VEHICLE_CONF)
            if kind != "occupancy":
                raise ValueError(f"Unknown detection kind: {kind}")
            if self.kind != "occupancy":
                return [[] for _ in frames]

            self._ensure_space_unlocked()
            options = self._space_options
            conf = self._inference["conf"]
            if options["tiled"]:
                detections = [
                    self.predict_space_candidates(
                        frame, self._space_model, imgsz=options["imgsz"], tiled=True, conf=conf
                    )
                    for frame in frames
                ]
            else:
                detections = self._yolo_batch(frames, self._space_model, kind, imgsz=options["imgsz"], conf=conf)
            if options["stage"] == "raw":
                return detections
            return [
                refine_spaces(frame, boxes, snap_lines=options["snap_lines"], quad_fit=options["quad_fit"])
                for frame, boxes in zip(frames, detections, strict=True)
            ]

    def predict_space_candidates(self, frame_bgr, model, *, imgsz=640, tiled=False, conf=None):
        predict = lambda image: self._yolo_boxes(image, model, "occupancy", imgsz=imgsz, conf=conf)
        return tiled_candidates(frame_bgr, predict) if tiled else predict(frame_bgr)

    def _yolo_boxes(
        self,
        frame_bgr: np.ndarray,
        model,
        kind: str,
        *,
        imgsz=640,
        conf: float | None = None,
    ) -> list[dict]:
        return self._yolo_batch([frame_bgr], model, kind, imgsz=imgsz, conf=conf)[0]

    def _yolo_batch(self, frames, model, kind, *, imgsz=640, conf=None) -> list[list[dict]]:
        if conf is None:
            conf = SPACE_CONF if kind == "occupancy" else VEHICLE_CONF
        results = model.predict(
            frames[0] if len(frames) == 1 else frames,
            verbose=False,
            imgsz=imgsz,
            conf=float(conf),
            device=yolo_device(),
        )
        if len(results) != len(frames):
            raise RuntimeError(f"Expected {len(frames)} camera results, received {len(results)}")
        return [self._decode_boxes(result, kind) for result in results]

    @staticmethod
    def _decode_boxes(result, kind: str) -> list[dict]:
        boxes = []
        names = result.names or {}
        obb = getattr(result, "obb", None)
        if kind == "occupancy" and obb is not None and len(obb):
            corners = obb.xyxyxyxy
            if hasattr(corners, "cpu"):
                corners = corners.cpu().numpy()
            for index in range(len(obb)):
                cls_id = int(obb.cls[index])
                pts = corners[index]
                x1, y1 = int(pts[:, 0].min()), int(pts[:, 1].min())
                x2, y2 = int(pts[:, 0].max()), int(pts[:, 1].max())
                name = str(names.get(cls_id, "")).lower()
                if name in {"occupied", "empty", "vacant"}:
                    label = name
                else:
                    label = "parking_space"
                boxes.append(
                    {
                        "xyxy": (x1, y1, x2, y2),
                        "points": pts.tolist(),
                        "label": label,
                        "conf": float(obb.conf[index]),
                        "name": names.get(cls_id, label),
                    }
                )
            return boxes
        if result.boxes is None:
            return boxes
        mask_points = result.masks.xy if result.masks is not None else None
        corner_points = result.keypoints.xy if result.keypoints is not None else None
        for index, box in enumerate(result.boxes):
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if kind == "occupancy":
                name = str(names.get(cls_id, "")).lower()
                if name in {"occupied", "empty", "vacant"}:
                    label = name
                elif name == "parking_space" or len(names) <= 1:
                    label = "parking_space"
                else:
                    label = "parking_space"
            else:
                label = VEHICLE_CLASSES.get(cls_id)
                if not label:
                    continue
            points = None
            if mask_points is not None and index < len(mask_points):
                points = mask_points[index].tolist()
            elif kind == "occupancy" and corner_points is not None and index < len(corner_points):
                candidate = corner_points[index].cpu().numpy()
                if candidate.shape == (4, 2) and np.isfinite(candidate).all():
                    points = candidate.tolist()
            boxes.append(
                {
                    "xyxy": (x1, y1, x2, y2),
                    "points": points,
                    "label": label,
                    "conf": float(box.conf[0]),
                    "name": names.get(cls_id, label),
                }
            )
        return boxes


# cv2.putText는 ASCII만 그린다(한글은 ?). 한글이 섞이면 시스템 한글 글꼴로 그린다.
KOREAN_FONTS = (
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"),
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
)


@lru_cache(maxsize=8)
def _unicode_font(pixels: int):
    from PIL import ImageFont

    for path in KOREAN_FONTS:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, pixels)
            except OSError:
                continue
    return None


def _font_pixels(scale: float) -> int:
    # FONT_HERSHEY_SIMPLEX 대문자 높이(약 22px × scale)와 비슷한 크기.
    return max(10, round(scale * 30))


@lru_cache(maxsize=1024)
def _text_sprite(text: str, scale: float, color: tuple, outline: tuple | None):
    """글자 그림(BGR)과 투명도. 같은 이름은 매 프레임 다시 그리지 않는다."""
    from PIL import Image, ImageDraw

    font = _unicode_font(_font_pixels(scale))
    if font is None:
        return None
    stroke = 2 if outline is not None else 0
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox(
        (0, 0), text, font=font, stroke_width=stroke
    )
    image = Image.new("RGBA", (max(1, right - left), max(1, bottom - top)), (0, 0, 0, 0))
    ImageDraw.Draw(image).text(
        (-left, -top), text, font=font, fill=tuple(color[::-1]) + (255,),
        stroke_width=stroke, stroke_fill=tuple((outline or color)[::-1]) + (255,),
    )
    rgba = np.asarray(image)
    return rgba[..., 2::-1].astype(np.float32), rgba[..., 3:].astype(np.float32) / 255.0


def text_size(text: str, scale: float, thickness: int = 1) -> tuple[int, int]:
    """put_text로 그릴 글자의 (너비, 높이)."""
    if not text.isascii():
        sprite = _text_sprite(text, scale, (255, 255, 255), None)
        if sprite is not None:
            height, width = sprite[1].shape[:2]
            return width, height
    (width, height), _base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    return width, height


def put_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple,
    thickness: int = 1,
    outline: tuple | None = None,
) -> None:
    """cv2.putText처럼 왼쪽 아래(origin) 기준으로 쓴다. 한글도 그린다. outline이면 테두리를 두른다."""
    sprite = None if text.isascii() else _text_sprite(text, scale, tuple(color), tuple(outline) if outline else None)
    if sprite is None:
        if outline is not None:
            cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, outline, thickness + 2, cv2.LINE_AA)
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        return
    pixels, alpha = sprite
    height, width = alpha.shape[:2]
    x0, y0 = int(origin[0]), int(origin[1]) - height
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(canvas.shape[1], x0 + width), min(canvas.shape[0], y0 + height)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx, sy = cx0 - x0, cy0 - y0
    a = alpha[sy:sy + cy1 - cy0, sx:sx + cx1 - cx0]
    region = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    blended = pixels[sy:sy + cy1 - cy0, sx:sx + cx1 - cx0] * a + region * (1 - a)
    canvas[cy0:cy1, cx0:cx1] = blended.astype(canvas.dtype)


def draw_detections(frame_bgr: np.ndarray, boxes: list[dict]) -> np.ndarray:
    canvas = frame_bgr.copy()
    for box in boxes:
        label = box["label"]
        color = _draw_color(label)
        points = box.get("points")
        if points is not None and len(points) >= 3:
            polygon = np.array(points, dtype=np.int32)
            outline = straightened_outline(polygon).astype(np.int32) if label in SPACE_LABELS else polygon
            cv2.polylines(canvas, [outline], True, color, 2)
            x1, y1 = int(polygon[:, 0].min()), int(polygon[:, 1].min())
        else:
            x1, y1, x2, y2 = box["xyxy"]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = f"{_display_label(label)} {box['conf']:.2f}"
        put_text(canvas, text, (x1, max(16, y1 - 6)), 0.5, color)
    return canvas


def _draw_space_id(canvas: np.ndarray, polygon: np.ndarray, text: str) -> None:
    """칸 이름을 칸 가운데에 노랑 글자 + 검은 테두리로 쓴다."""
    if not text:
        return
    scale = 0.45
    text_w, text_h = text_size(text, scale)
    cx, cy = polygon.mean(axis=0)
    origin = (int(cx - text_w / 2), int(cy + text_h / 2))
    put_text(canvas, text, origin, scale, SPACE_ID_COLOR, outline=SPACE_ID_OUTLINE)


def draw_occupancy(
    frame_bgr: np.ndarray,
    space_states: list[dict],
    vehicle_boxes: list[dict] | None = None,
) -> np.ndarray:
    """고정 슬롯 점유 색 + 차량 박스."""
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    for space in space_states:
        state = str(space.get("state") or "unknown")
        # 점유 판정이 없는 칸(차량 인식 꺼짐·실패)은 회색이면 바닥과 섞여 안 보인다. 확정 전과 같은 파랑으로 그린다.
        color = COLORS["parking_space"] if state == "unknown" else COLORS.get(state, COLORS["parking_space"])
        points = space.get("points") or []
        if len(points) < 3:
            continue
        polygon = np.asarray(
            [[float(x) * width, float(y) * height] for x, y in points],
            dtype=np.int32,
        )
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [polygon], color)
        cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, canvas)
        outline = straightened_outline(polygon).astype(np.int32)
        cv2.polylines(canvas, [outline], True, color, 2)
        # 빈칸·점유는 칸 색으로 보이므로 글자는 칸 이름만 쓴다.
        _draw_space_id(canvas, polygon, str(space.get("space_id") or ""))
    if vehicle_boxes:
        canvas = draw_detections(canvas, vehicle_boxes)
    return canvas


def space_polygons(frame_bgr: np.ndarray, boxes: list[dict]) -> list[dict]:
    """주차칸 마스크를 0~1 폴리곤으로 단순화한다. 꼭짓점은 3개 이상이면 된다."""
    height, width = frame_bgr.shape[:2]
    if width <= 0 or height <= 0:
        return []
    polygons = []
    for box in boxes:
        if box.get("label") not in SPACE_LABELS:
            continue
        raw = box.get("points")
        if not raw or len(raw) < 3:
            x1, y1, x2, y2 = box["xyxy"]
            raw = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        contour = np.asarray(raw, dtype=np.float32).reshape(-1, 1, 2)
        if len(contour) > 8:
            perimeter = cv2.arcLength(contour, True)
            simplified = cv2.approxPolyDP(contour, max(1.5, 0.012 * perimeter), True)
            if len(simplified) >= 3:
                contour = simplified
        points = []
        for x, y in contour.reshape(-1, 2):
            points.append([
                min(1.0, max(0.0, float(x) / width)),
                min(1.0, max(0.0, float(y) / height)),
            ])
        if len(points) < 3:
            continue
        label = str(box.get("label") or "parking_space")
        if label in {"empty", "vacant", "not occupied"}:
            tags = ["empty"]
        elif label == "occupied":
            tags = ["occupied"]
        else:
            tags = ["unknown"]
        polygons.append(
            {
                "points": points,
                "tags": tags,
                "label": "parking_space",
                "source_name": "model",
            }
        )
    return polygons


def summarize(boxes: list[dict]) -> str:
    if not boxes:
        return "인식 없음"
    vehicles = sum(1 for box in boxes if box["label"] in VEHICLE_LABELS)
    spaces = sum(1 for box in boxes if box["label"] in SPACE_LABELS)
    parts = []
    if vehicles:
        parts.append(f"차량 {vehicles}")
    if spaces:
        parts.append(f"주차칸 {spaces}")
    return " · ".join(parts) if parts else "인식 없음"
