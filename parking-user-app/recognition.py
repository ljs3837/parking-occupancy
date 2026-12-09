"""Live parking-space discovery and occupancy for fixed CCTV cameras."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# Inference imports the existing project and its environment read-only.
sys.dont_write_bytecode = True
from app_paths import PROJECT
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(os.getenv("LOCALAPPDATA") or Path.home()) / "ParkingUserApp" / "Ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from auto_ids import assign_ids
from ground_map import match_calibrated, match_seeded
from parking.perception.layouts import assign_class_names
from parking.perception.live import COLORS, VEHICLE_WEIGHTS, LiveDetector, space_polygons
from parking.perception.occupancy import OccupancyFilter, assign_occupancy


MODEL_DIRECTORY = PROJECT / "models" / "yolo_spaces"
DEFAULT_MODEL = "yolo_rtx-4060-ti_13.pt"


def available_models() -> list[str]:
    directory = MODEL_DIRECTORY.resolve()
    names = [path.name for path in directory.glob("*.pt")
             if path.is_file() and path.resolve().parent == directory]
    return sorted(names, key=lambda name: (name != DEFAULT_MODEL, name.casefold()))


@lru_cache(maxsize=1)
def _label_font():
    return ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"), 15)


@dataclass
class CameraAnalysis:
    spaces: list[dict]
    vehicles: list[dict]
    width: int
    height: int

    @property
    def occupied(self) -> int:
        return sum(space["state"] == "occupied" for space in self.spaces)

    @property
    def vacant(self) -> int:
        return sum(space["state"] == "vacant" for space in self.spaces)

    @property
    def unknown(self) -> int:
        return len(self.spaces) - self.occupied - self.vacant

    def render(self, frame: np.ndarray, *, show_vehicles: bool = True) -> np.ndarray:
        """Draw on a separate canvas so the same raw frame can be used to edit or match IDs."""
        height, width = frame.shape[:2]
        canvas = frame.copy()
        shapes = []
        for space in self.spaces:
            points = np.asarray(space["points"]) * [width - 1, height - 1]
            polygon = np.rint(points).astype(np.int32)
            shapes.append((polygon, COLORS[space["state"]], space["space_id"]))
        if shapes:
            overlay = canvas.copy()
            for polygon, color, _ in shapes:
                cv2.fillPoly(overlay, [polygon], color)
            cv2.addWeighted(overlay, 0.20, canvas, 0.80, 0, dst=canvas)
        unicode_labels = []
        for polygon, color, identifier in shapes:
            cv2.polylines(canvas, [polygon], True, color, 2, cv2.LINE_AA)
            x, y = polygon.mean(axis=0).astype(int)
            position = (max(0, x - 12), max(12, y))
            if identifier.isascii():
                cv2.putText(canvas, identifier, position, cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, identifier, position, cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                unicode_labels.append((identifier, position))
        if unicode_labels:
            # White ink and black outline have identical RGB and BGR values.
            image = Image.fromarray(canvas)
            painter = ImageDraw.Draw(image)
            for identifier, position in unicode_labels:
                painter.text(position, identifier, anchor="ls", font=_label_font(),
                             fill="white", stroke_width=2, stroke_fill="black")
            canvas = np.array(image)
        if show_vehicles and self.vehicles:
            scale = [width / self.width, height / self.height] * 2
            for box in self.vehicles:
                x1, y1, x2, y2 = np.rint(np.asarray(box["xyxy"]) * scale).astype(int)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 220, 0), max(1, round(width / 800)), cv2.LINE_AA)
        return canvas


def _clean_layout(camera: int, spaces: list[dict]) -> list[dict]:
    cleaned = []
    assigned = set()
    reserved = {str(s.get("space_id") or "").strip() for s in spaces}
    next_number = 1
    for space in spaces:
        identifier = str(space.get("space_id") or "").strip()
        if not identifier:
            while f"C{camera}-{next_number:02d}" in reserved:
                next_number += 1
            identifier = f"C{camera}-{next_number:02d}"
            next_number += 1
        if identifier in assigned:
            raise ValueError(f"같은 카메라에 중복된 주차면 ID가 있습니다. {identifier}")
        points = np.asarray(space.get("points"), dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any()
                or cv2.contourArea(points.astype(np.float32)) <= 1e-8):
            raise ValueError(f"주차면 {identifier}의 꼭짓점을 확인하세요.")
        assigned.add(identifier)
        cleaned.append({"space_id": identifier, "points": points.tolist()})
    return cleaned


class ParkingAnalyzer:
    """Use one instance on one analysis worker thread for each camera group."""

    def __init__(self, model_name: str | None = None):
        selected = DEFAULT_MODEL if model_name is None else model_name
        if selected not in available_models():
            raise ValueError(f"설치된 주차면 모델 목록에서 선택해 주세요. 요청한 모델: {selected}")
        self.model_path = MODEL_DIRECTORY / selected
        self._detector = LiveDetector()
        self._detector.use("occupancy", str(self.model_path), self.model_path.stem)
        self._layouts: dict[int, list[dict]] = {}
        self._filters: dict[int, OccupancyFilter] = {}
        self._retry: dict[int, float] = {}

    def layout(self, camera: int) -> list[dict]:
        return deepcopy(self._layouts.get(camera, []))

    def has_layout(self, camera: int) -> bool:
        return camera in self._layouts

    def set_layout(self, camera: int, spaces: list[dict]) -> None:
        """An explicitly empty camera stays empty until rediscovery is requested."""
        self._layouts[camera] = _clean_layout(camera, spaces)
        self._filters[camera] = OccupancyFilter()
        self._retry.pop(camera, None)

    def reset(self, camera: int | None = None) -> None:
        for cache in (self._layouts, self._filters, self._retry):
            if camera is None:
                cache.clear()
            else:
                cache.pop(camera, None)

    def _discover(self, frames: dict[int, np.ndarray]) -> None:
        now = time.monotonic()
        cameras = [c for c in frames if c not in self._layouts and now >= self._retry.get(c, 0)]
        if not cameras:
            return
        results = self._detector.predict_views([frames[c] for c in cameras], "occupancy")
        for camera, detections in zip(cameras, results, strict=True):
            polygons = space_polygons(frames[camera], detections)
            ordered = assign_class_names(polygons, f"C{camera}")
            candidates = [{"points": s["points"]} for s in ordered
                          if cv2.contourArea(np.float32(s["points"])) > 1e-8]
            if candidates:
                self.set_layout(camera, candidates)
            else:
                self._retry[camera] = time.monotonic() + 5

    def analyze(self, frames: dict[int, np.ndarray], *, vehicles: bool = True) -> dict[int, CameraAnalysis]:
        """Discover fixed polygons once, then update their occupancy on each sampled frame."""
        self._discover(frames)
        cameras = list(frames)
        if vehicles and cameras:
            if not (PROJECT / VEHICLE_WEIGHTS).is_file():
                raise FileNotFoundError(f"차량 모델을 찾을 수 없습니다. {VEHICLE_WEIGHTS}")
            boxes_by_view = self._detector.predict_views([frames[c] for c in cameras], "coco")
        else:
            boxes_by_view = [[] for _ in cameras]

        result = {}
        for camera, boxes in zip(cameras, boxes_by_view, strict=True):
            height, width = frames[camera].shape[:2]
            spaces = self._layouts.get(camera, [])
            if vehicles and spaces:
                observations = assign_occupancy(spaces, boxes, width=width, height=height)
                states = self._filters[camera].update(observations)
            else:
                self._filters.pop(camera, None)
                if camera in self._layouts:
                    self._filters[camera] = OccupancyFilter()
                states = [{**space, "state": "unknown"} for space in spaces]
            result[camera] = CameraAnalysis(states, boxes, width, height)
        return result

    def link_ids(self, frames: dict[int, np.ndarray], history=None) -> tuple[int, int]:
        return self._match_images(frames, history)

    def _match_images(self, frames, history, *, proposals_only=False):
        """Match on raw views in pixels, retaining normalized layout geometry for rendering."""
        cameras = sorted(c for c in frames if self._layouts.get(c))
        if len(cameras) < 2:
            raise ValueError("주차면이 있는 카메라 영상을 두 대 이상 연결하세요.")
        if any(spaces and c not in frames for c, spaces in self._layouts.items()):
            raise ValueError("기존 주차면 ID를 함께 비교할 수 있도록 카메라를 다시 연결하세요.")
        images = [frames[c] for c in cameras]
        pixel_layouts = []
        for camera, frame in zip(cameras, images, strict=True):
            scale = [frame.shape[1], frame.shape[0]]
            pixel_layouts.append([{"points": (np.asarray(s["points"]) * scale).tolist()}
                                  for s in self._layouts[camera]])
        samples = [history.get(c, []) for c in cameras] if history is not None else None
        mapped, links, aligned = assign_ids(
            images, pixel_layouts, samples,
            detect_vehicles=lambda views: self._detector.predict_views(views, "coco"),
        )
        if proposals_only:
            updates, changes = self._apply_matched_ids(cameras, mapped, apply=False)
            return updates, changes, aligned
        if not links:
            return 0, aligned
        return self._apply_matched_ids(cameras, mapped), aligned

    def ground_proposals(self, frames, history, calibration_config):
        if not calibration_config:
            return self._match_images(frames, history, proposals_only=True)
        cameras = (1, 2, 3, 4)
        mapped, _ = match_calibrated(
            PROJECT / "configs" / calibration_config,
            [frames[c] for c in cameras],
            [self.layout(c) for c in cameras],
        )
        updates, links = self._apply_matched_ids(cameras, mapped, apply=False)
        return updates, links, 6

    def seeded_ground_proposals(self, selected, frames, calibration_config=None):
        cameras = tuple(sorted(selected))
        layouts = [self.layout(c) for c in cameras]
        indices = [next(i for i, space in enumerate(layout) if space["space_id"] == selected[c])
                   for c, layout in zip(cameras, layouts)]
        if calibration_config:
            calibrated, _ = match_calibrated(PROJECT / "configs" / calibration_config,
                                             [frames[c] for c in cameras], layouts, cameras)
            anchor_ids = {matches[index]["space_id"] for matches, index in zip(calibrated, indices)}
            if len(anchor_ids) == 1:
                updates, links = self._apply_matched_ids(cameras, calibrated, apply=False)
                return updates, links, len(cameras) * (len(cameras) - 1) // 2
        mapped, aligned = match_seeded(layouts, indices)
        updates, links = self._apply_matched_ids(cameras, mapped, apply=False)
        return updates, links, aligned

    def _apply_matched_ids(self, cameras, mapped, *, apply=True):
        proposals = defaultdict(list)
        owners = defaultdict(set)
        for camera, spaces in self._layouts.items():
            for space in spaces:
                owners[space["space_id"]].add(camera)
        for camera, matches in zip(cameras, mapped, strict=True):
            for index, (space, match) in enumerate(zip(self._layouts[camera], matches, strict=True)):
                identifier = space["space_id"]
                proposals[match["space_id"]].append((camera, index, identifier))

        # An established shared name takes precedence over a new geometric match.
        reserved = set(owners)
        next_number = 1
        additions = defaultdict(list)
        for group in proposals.values():
            names = {name for _, _, name in group}
            if len(names) < 2:
                continue
            anchors = [name for name in names if len(owners[name]) > 1]
            if len(anchors) > 1:
                continue
            if anchors:
                target = anchors[0]
            else:
                while f"P{next_number:03d}" in reserved:
                    next_number += 1
                target = f"P{next_number:03d}"
                reserved.add(target)
            additions[target].extend((c, i) for c, i, name in group if name != target)

        # Separate suggestions for the same camera may converge on one existing
        # name. Only add unambiguous observations from cameras still missing it.
        updates = {}
        links = 0
        for target, members in additions.items():
            camera_counts = Counter(c for c, _ in members)
            accepted = [(c, i) for c, i in members if c not in owners.get(target, ()) and camera_counts[c] == 1]
            links += len(accepted) if target in owners else max(0, len(accepted) - 1)
            for camera, index in accepted:
                if camera not in updates:
                    updates[camera] = self.layout(camera)
                updates[camera][index]["space_id"] = target
        if not apply:
            return updates, links
        for camera, layout in updates.items():
            self.set_layout(camera, layout)
        return links
