"""차량 박스와 고정 슬롯 폴리곤으로 점유를 판정한다."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# 슬롯 면적 대비 차량 겹침 비율(overlap_ratio용)
OCCUPANCY_RATIO = 0.18
# 차량 접지 띠 중 이 비율 이상이 한 칸 안에 있으면 그 칸을 점유로 본다.
FOOTPRINT_RATIO = 0.3
# 접지 띠 두께. 차량 박스 높이 대비 비율.
FOOTPRINT_BAND = 0.25
# 박스만 있을 때 좌우 끝을 이만큼씩 뺀다. 대각선 차는 박스 아래 양 끝이 빈 바닥이다.
FOOTPRINT_SIDE_TRIM = 0.15
# 같은 raw 상태가 이 횟수 연속이어야 확정 상태 전환
HOLD_HITS = 2


def _polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_poly_to_rect(points: np.ndarray, xyxy: tuple[float, float, float, float]) -> np.ndarray:
    """Sutherland–Hodgman으로 폴리곤을 축정렬 박스에 자른다."""
    x1, y1, x2, y2 = xyxy

    def clip_edge(poly: list[tuple[float, float]], edge: str) -> list[tuple[float, float]]:
        if not poly:
            return []
        out: list[tuple[float, float]] = []
        prev = poly[-1]
        for cur in poly:
            px, py = prev
            cx, cy = cur
            if edge == "left":
                pin, cin = px >= x1, cx >= x1
                ix = x1
                iy = py + (cy - py) * (x1 - px) / (cx - px) if cx != px else py
            elif edge == "right":
                pin, cin = px <= x2, cx <= x2
                ix = x2
                iy = py + (cy - py) * (x2 - px) / (cx - px) if cx != px else py
            elif edge == "top":
                pin, cin = py >= y1, cy >= y1
                iy = y1
                ix = px + (cx - px) * (y1 - py) / (cy - py) if cy != py else px
            else:
                pin, cin = py <= y2, cy <= y2
                iy = y2
                ix = px + (cx - px) * (y2 - py) / (cy - py) if cy != py else px
            if cin:
                if not pin:
                    out.append((ix, iy))
                out.append(cur)
            elif pin:
                out.append((ix, iy))
            prev = cur
        return out

    poly = [(float(x), float(y)) for x, y in points]
    for edge in ("left", "right", "top", "bottom"):
        poly = clip_edge(poly, edge)
        if not poly:
            return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(poly, dtype=np.float64)


def overlap_ratio(space_points_norm: list, vehicle_xyxy: tuple[int, int, int, int], width: int, height: int) -> float:
    """차량 박스 ∩ 슬롯 / 슬롯 면적."""
    if width <= 0 or height <= 0 or len(space_points_norm) < 3:
        return 0.0
    pts = np.asarray(
        [[float(x) * width, float(y) * height] for x, y in space_points_norm],
        dtype=np.float64,
    )
    slot_area = _polygon_area(pts)
    if slot_area <= 1e-6:
        return 0.0
    clipped = _clip_poly_to_rect(pts, tuple(float(v) for v in vehicle_xyxy))
    if len(clipped) < 3:
        return 0.0
    return min(1.0, _polygon_area(clipped) / slot_area)


def vehicle_footprint(box: dict, width: int, height: int) -> tuple[np.ndarray, int, int] | None:
    """차량이 바닥에 닿는 부분을 (마스크, x0, y0)로 돌려준다.

    차체는 화면에서 위로 솟아 뒤쪽 칸을 가린다. 그래서 박스 전체가 아니라
    열마다 차량 픽셀의 가장 아래(바퀴·범퍼)에서 위로 박스 높이의 FOOTPRINT_BAND만큼만 쓴다.
    세그 마스크가 있으면 차량 모양을 따라가므로 대각선 주차에서 박스 빈 모서리를 세지 않는다.
    """
    xyxy = box.get("xyxy")
    if not xyxy or len(xyxy) != 4:
        return None
    x1, y1, x2, y2 = (int(round(float(v))) for v in xyxy)
    x0, y0 = max(0, x1), max(0, y1)
    x3, y3 = min(width, x2 + 1), min(height, y2 + 1)
    if x3 - x0 < 2 or y3 - y0 < 2:
        return None
    crop_h, crop_w = y3 - y0, x3 - x0
    points = box.get("points")
    if points is not None and len(points) >= 3:
        body = np.zeros((crop_h, crop_w), np.uint8)
        polygon = np.round(np.asarray(points, dtype=np.float64) - (x0, y0)).astype(np.int32)
        cv2.fillPoly(body, [polygon], 1)
        body = body.astype(bool)
        if not body.any():
            body = np.ones((crop_h, crop_w), bool)
    else:
        body = np.ones((crop_h, crop_w), bool)
        trim = int(round((x2 - x1) * FOOTPRINT_SIDE_TRIM))
        if crop_w - 2 * trim >= 2:
            body[:, :trim] = False
            body[:, crop_w - trim:] = False
    columns = body.any(axis=0)
    bottom = crop_h - 1 - np.argmax(body[::-1], axis=0)
    band = max(2, int(round((y2 - y1) * FOOTPRINT_BAND)))
    rows = np.arange(crop_h)[:, None]
    footprint = body & columns[None, :] & (rows >= (bottom - band)[None, :])
    if not footprint.any():
        return None
    return footprint, x0, y0


def footprint_share(space_points_norm: list, footprint: tuple[np.ndarray, int, int], width: int, height: int) -> float:
    """차량 접지 띠 중 이 칸 안에 들어간 비율."""
    mask, x0, y0 = footprint
    if len(space_points_norm) < 3:
        return 0.0
    polygon = np.asarray(
        [[float(x) * width - x0, float(y) * height - y0] for x, y in space_points_norm],
        dtype=np.float64,
    )
    slot = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(slot, [np.round(polygon).astype(np.int32)], 1)
    total = int(mask.sum())
    return float((mask & slot.astype(bool)).sum()) / total if total else 0.0


def assign_occupancy(
    spaces: list[dict],
    vehicle_boxes: list[dict],
    *,
    width: int,
    height: int,
    ratio_threshold: float = FOOTPRINT_RATIO,
) -> list[dict]:
    """칸마다 occupied/vacant. 한 차는 접지 띠가 가장 많이 들어간 칸에만 배정.

    박스∩칸/칸 면적으로 재면 차체에 가려진 뒤쪽 좁은 칸이 100%가 되어 잘못 잡힌다.
    """
    best_for_vehicle: list[tuple[int, float, float]] = []
    for box in vehicle_boxes:
        footprint = vehicle_footprint(box, width, height)
        if footprint is None:
            continue
        scores = [
            footprint_share(space.get("points") or [], footprint, width, height)
            for space in spaces
        ]
        if not scores:
            continue
        best_i = int(max(range(len(scores)), key=scores.__getitem__))
        best_for_vehicle.append((best_i, scores[best_i], float(box.get("conf") or 0.0)))

    occupied: dict[int, float] = {}
    for space_i, score, conf in best_for_vehicle:
        if score < ratio_threshold:
            continue
        prev = occupied.get(space_i)
        if prev is None or conf > prev:
            occupied[space_i] = conf

    results = []
    for index, space in enumerate(spaces):
        space_id = str(space.get("space_id") or f"S{index + 1:03d}")
        if index in occupied:
            results.append(
                {
                    "space_id": space_id,
                    "state": "occupied",
                    "confidence": occupied[index],
                    "points": space.get("points") or [],
                }
            )
        else:
            results.append(
                {
                    "space_id": space_id,
                    "state": "vacant",
                    "confidence": 1.0,
                    "points": space.get("points") or [],
                }
            )
    return results


@dataclass
class OccupancyFilter:
    """연속 HOLD_HITS번 같아야 상태 전환."""

    hits_needed: int = HOLD_HITS
    _confirmed: dict[str, str] = field(default_factory=dict)
    _pending: dict[str, tuple[str, int]] = field(default_factory=dict)

    def update(self, observations: list[dict]) -> list[dict]:
        out = []
        for obs in observations:
            space_id = str(obs["space_id"])
            raw = str(obs.get("state") or "unknown")
            confirmed = self._confirmed.get(space_id, "unknown")
            if raw == confirmed:
                self._pending.pop(space_id, None)
                state = confirmed
            else:
                pending_state, count = self._pending.get(space_id, (raw, 0))
                if pending_state != raw:
                    count = 0
                count += 1
                if count >= self.hits_needed:
                    self._confirmed[space_id] = raw
                    self._pending.pop(space_id, None)
                    state = raw
                else:
                    self._pending[space_id] = (raw, count)
                    state = confirmed if confirmed != "unknown" else raw
            out.append({**obs, "state": state})
        return out


def summarize_occupancy(states: list[dict]) -> tuple[int, int, int]:
    """occupied, vacant, unknown 개수."""
    occupied = sum(1 for s in states if s.get("state") == "occupied")
    vacant = sum(1 for s in states if s.get("state") == "vacant")
    unknown = sum(1 for s in states if s.get("state") == "unknown")
    return occupied, vacant, unknown
