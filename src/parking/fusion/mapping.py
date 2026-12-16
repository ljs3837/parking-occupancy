"""여러 CCTV 화면에서 같은 주차칸을 찾아 같은 이름(space_id)을 붙인다.

카메라 쌍마다 쓸 수 있는 방법을 앞에서부터 고른다.
1. 카메라 위치·각도를 알면(CARLA 녹화 session.json 등): 칸을 실제 바닥 좌표로 옮겨 겹친다.
2. 이름이 같은 칸이 이미 있으면(사람이 한 칸 맞춤): 그 칸의 네 꼭짓점으로 두 화면을 겹쳐 주변 칸을 찾는다.
3. 둘 다 아니면: 바닥 특징점(SuperPoint + LightGlue)으로 두 화면을 겹쳐 찾는다. lightglue가 없으면 건너뛴다.

겹친 뒤 많이 포개지는 칸끼리 짝짓고, 한 묶음에는 카메라마다 칸이 최대 하나만 들어간다.
parking-user-app/auto_ids.py · ground_map.py 의 매칭 방식을 관제 레이아웃(정규화 좌표)에 맞춘 것이다.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from parking.app.paths import ROOT

# session.json 이 없던 초기 CARLA 녹화: 폴더 이름 → (영상 이름 앞부분, configs 파일)
KNOWN_RECORDINGS = {
    "20261202-213602-939944": ("중앙주차장", "carla_town04_cctv.json"),
    "20261203-102144-250700": ("도심안뜰주차장", "carla_neighborhood_cctv.json"),
}

# 두 칸을 같은 칸으로 볼 최소 IoU, 그리고 2등 후보보다 앞서야 하는 차이.
MATCH_IOU = 0.45
MATCH_MARGIN = 0.10
# 사람이 이름을 맞춘 칸은 기하 후보보다 항상 먼저 묶인다.
SEED_SCORE = 2.0

Pair = tuple[float, tuple[int, int], tuple[int, int]]  # (점수, (카메라, 칸), (카메라, 칸))


@dataclass
class MatchResult:
    renames: dict[tuple[int, int], str] = field(default_factory=dict)  # (카메라, 칸 번호) → 새 이름
    calibrated_pairs: int = 0  # 카메라 위치로 겹친 카메라 쌍
    seeded_pairs: int = 0  # 이름 맞춘 칸으로 겹친 카메라 쌍
    feature_pairs: int = 0  # 특징점으로 겹친 카메라 쌍
    feature_available: bool = True


def feature_matching_available() -> bool:
    return find_spec("lightglue") is not None and find_spec("torch") is not None


# ── 칸 짝짓기 ────────────────────────────────────────────────────────────


def assign_polygons(scores: np.ndarray) -> list[tuple[float, int, int]]:
    """IoU 표에서 1:1로 짝짓는다. 애매한 짝(2등과 차이가 작음)은 버린다."""
    if scores.size == 0:
        return []
    eligible = np.where(scores >= MATCH_IOU, scores, 0)
    # 가짜 열을 붙여 어떤 칸이든 짝 없이 남을 수 있게 한다.
    dummy = np.zeros((scores.shape[0], scores.shape[0]))
    rows, columns = linear_sum_assignment(np.column_stack((eligible, dummy)), maximize=True)
    accepted = []
    for i, j in zip(rows, columns):
        if j >= scores.shape[1] or eligible[i, j] == 0:
            continue
        alternate = max(
            np.delete(scores[i], j).max(initial=0),
            np.delete(scores[:, j], i).max(initial=0),
        )
        if scores[i, j] >= alternate + MATCH_MARGIN:
            accepted.append((float(scores[i, j]), int(i), int(j)))
    return accepted


def projected_iou(
    first: Sequence[np.ndarray],
    second: Sequence[np.ndarray],
    matrix: np.ndarray,
    *,
    bounds: tuple[float, float],
    skip: tuple[int, int] | None = None,
) -> np.ndarray:
    """first 칸들을 matrix로 second 화면에 옮겨 칸끼리 IoU를 잰다. 화면 밖으로 나가면 0."""
    width, height = bounds
    # intersectConvexConvex는 0~1 좌표처럼 작은 값에서 거의 같은 두 칸을 0으로 잘못 낸다.
    # IoU는 배율과 무관하므로 긴 변을 1000으로 맞춰 잰다.
    scale = 1000.0 / max(width, height)
    second_hulls = [cv2.convexHull(np.float32(points) * scale) for points in second]
    second_areas = [cv2.contourArea(hull) for hull in second_hulls]
    scores = np.zeros((len(first), len(second)))
    for i, points in enumerate(first):
        if skip is not None and i == skip[0]:
            continue
        projected = cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)
        if not np.isfinite(projected).all() or (projected < 0).any() or (projected > [width, height]).any():
            continue
        hull = cv2.convexHull((projected * scale).astype(np.float32))
        area = cv2.contourArea(hull)
        for j, other in enumerate(second_hulls):
            if skip is not None and j == skip[1]:
                continue
            intersection, _ = cv2.intersectConvexConvex(hull, other)
            scores[i, j] = intersection / max(area + second_areas[j] - intersection, 1e-9)
    return scores


def group_pairs(sizes: Sequence[int], candidates: Sequence[Pair]) -> list[list[tuple[int, int]]]:
    """점수 높은 짝부터 묶는다. 한 묶음에 같은 카메라 칸이 둘 들어가면 그 짝은 버린다."""
    parent = {(c, i): (c, i) for c, size in enumerate(sizes) for i in range(size)}
    cameras = {node: {node[0]} for node in parent}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for _score, a, b in sorted(candidates, key=lambda item: item[0], reverse=True):
        ra, rb = root(a), root(b)
        if ra == rb or cameras[ra] & cameras[rb]:
            continue
        parent[rb] = ra
        cameras[ra] |= cameras.pop(rb)
    groups: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for node in parent:
        groups[root(node)].append(node)
    return [sorted(members) for members in groups.values() if len(members) > 1]


def shared_names(layouts: Sequence[Sequence[dict]], groups: Sequence[Sequence[tuple[int, int]]]) -> dict:
    """묶음마다 붙일 이름을 정한다. 이미 여러 화면이 쓰는 이름이 있으면 그 이름, 없으면 앞 카메라 칸 이름."""
    owners: dict[str, set[int]] = defaultdict(set)
    for camera, spaces in enumerate(layouts):
        for space in spaces:
            owners[str(space["space_id"])].add(camera)
    renames: dict[tuple[int, int], str] = {}
    for group in groups:
        names = {str(layouts[c][i]["space_id"]) for c, i in group}
        if len(names) < 2:
            continue
        anchors = sorted(name for name in names if len(owners[name]) > 1)
        if len(anchors) > 1:
            continue  # 사람이 서로 다른 이름으로 맞춰 둔 칸끼리 충돌하면 건드리지 않는다
        first_camera, first_index = group[0]
        target = anchors[0] if anchors else str(layouts[first_camera][first_index]["space_id"])
        for camera, index in group:
            if str(layouts[camera][index]["space_id"]) == target or camera in owners[target]:
                continue
            renames[(camera, index)] = target
            owners[target].add(camera)
    return renames


# ── 카메라 위치로 바닥에 옮기기 ────────────────────────────────────────────


def camera_calibration(video_path: str | Path) -> dict | None:
    """영상의 카메라 위치·각도. CARLA 녹화 폴더의 session.json 또는 알려진 configs 파일에서 읽는다.

    돌려주는 dict: world(같은 바닥인지 가르는 키), location, look_at, fov, ground_z
    """
    video = Path(video_path)
    folder = video.parent
    try:
        manifest = folder / "session.json"
        if manifest.is_file():
            config = json.loads(manifest.read_text(encoding="utf-8"))
            names = [key for key, name in (config.get("videos") or {}).items() if name == video.name]
            if not names:
                return None
            camera = next(c for c in config["cameras"] if c.get("name") == names[0])
            world = str(manifest.resolve())
        elif folder.name in KNOWN_RECORDINGS:
            prefix, filename = KNOWN_RECORDINGS[folder.name]
            suffix = video.stem.removeprefix(prefix)
            if not suffix.isdigit():
                return None
            path = ROOT / "configs" / filename
            config = json.loads(path.read_text(encoding="utf-8"))
            camera = config["cameras"][int(suffix) - 1]
            world = f"{path.resolve()}::{folder.name}"
        else:
            return None
        location = np.asarray(camera["location"], dtype=float)
        look_at = np.asarray(camera["look_at"], dtype=float)
        fov = float(config["horizontal_fov"])
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration):
        return None
    if location.shape != (3,) or look_at.shape != (3,) or not np.isfinite([location, look_at]).all():
        return None
    if not 0 < fov < 180 or np.linalg.norm((look_at - location)[:2]) < 1e-6:
        return None
    ground_z = config.get("ground_z")
    return {
        "world": world,
        "location": location,
        "look_at": look_at,
        "fov": fov,
        "ground_z": float(look_at[2] if ground_z is None else ground_z),
    }


def _ground_view(spaces: Sequence[dict], size: tuple[int, int], calibration: dict):
    """칸(정규화 좌표)을 바닥 평면(미터)으로 옮긴다. 하늘을 보는 꼭짓점이 있으면 None."""
    width, height = size
    focal = width / (2 * np.tan(np.deg2rad(calibration["fov"] / 2)))
    principal = np.array([width, height]) / 2
    origin = calibration["location"]
    forward = calibration["look_at"] - origin
    forward = forward / np.linalg.norm(forward)
    right = np.cross([0, 0, 1], forward)
    right = right / np.linalg.norm(right)
    axes = np.stack((right, -np.cross(forward, right), forward))
    polygons = []
    for space in spaces:
        pixel = np.asarray(space["points"], dtype=float) * [width, height]
        rays = np.column_stack(((pixel - principal) / focal, np.ones(len(pixel)))) @ axes
        depth = (calibration["ground_z"] - origin[2]) / np.minimum(rays[:, 2], -1e-9)
        polygon = origin + rays * depth[:, None]
        polygons.append(polygon[:, :2] if (rays[:, 2] < -1e-6).all() else None)

    def visible(polygon: np.ndarray) -> bool:
        points = np.column_stack((polygon, np.full(len(polygon), calibration["ground_z"])))
        local = (points - origin) @ axes.T
        if (local[:, 2] <= 0).any():
            return False
        pixels = focal * local[:, :2] / local[:, 2:] + principal
        return bool(((pixels >= 0) & (pixels < [width, height])).all())

    return polygons, visible


def calibrated_pairs(first, second) -> list[tuple[float, int, int]]:
    """두 카메라 칸을 바닥 좌표로 옮겨 짝짓는다. 두 화면 모두에 온전히 보이는 칸만 비교한다.

    first, second: (spaces, (width, height), calibration)
    """
    polys_a, visible_a = _ground_view(*first)
    polys_b, visible_b = _ground_view(*second)
    both = lambda poly: poly is not None and visible_a(poly) and visible_b(poly)
    # 바닥 좌표(미터)를 cm로 키워 intersectConvexConvex 오차를 피한다.
    hulls_a = [cv2.convexHull(np.float32(p * 100)) if both(p) else None for p in polys_a]
    hulls_b = [cv2.convexHull(np.float32(p * 100)) if both(p) else None for p in polys_b]
    scores = np.zeros((len(polys_a), len(polys_b)))
    for i, hull in enumerate(hulls_a):
        if hull is None:
            continue
        area = cv2.contourArea(hull)
        for j, other in enumerate(hulls_b):
            if other is None:
                continue
            intersection, _ = cv2.intersectConvexConvex(hull, other)
            scores[i, j] = intersection / max(area + cv2.contourArea(other) - intersection, 1e-6)
    return assign_polygons(scores)


# ── 이름 맞춘 칸 하나로 겹치기 ─────────────────────────────────────────────


def _corners(points) -> np.ndarray | None:
    hull = cv2.convexHull(np.float32(points))
    perimeter = cv2.arcLength(hull, True)
    for fraction in (0.015, 0.025, 0.04, 0.06):
        corners = cv2.approxPolyDP(hull, fraction * perimeter, True).reshape(-1, 2)
        if len(corners) == 4 and abs(cv2.contourArea(corners)) > 1e-5:
            return corners.astype(np.float32)
    return None


def seeded_pairs(first: Sequence[dict], second: Sequence[dict], a_seed: int, b_seed: int) -> list:
    """같은 칸(seed)의 꼭짓점 순서 8가지를 다 해 보고, 이웃 칸이 확실히 잘 맞는 순서만 쓴다."""
    anchor_a = _corners(first[a_seed]["points"])
    anchor_b = _corners(second[b_seed]["points"])
    if anchor_a is None or anchor_b is None:
        return []
    first_points = [space["points"] for space in first]
    second_points = [space["points"] for space in second]
    choices: dict[tuple, tuple[float, list]] = {}
    for order in (anchor_b, anchor_b[::-1]):
        for offset in range(4):
            matrix = cv2.getPerspectiveTransform(anchor_a, np.roll(order, offset, axis=0))
            scores = projected_iou(first_points, second_points, matrix, bounds=(1.0, 1.0), skip=(a_seed, b_seed))
            matches = assign_polygons(scores)
            key = tuple(sorted((i, j) for _, i, j in matches))
            total = sum(value for value, _, _ in matches)
            if key not in choices or total > choices[key][0]:
                choices[key] = (total, matches)
    ranked = sorted(choices.values(), key=lambda item: item[0], reverse=True)
    best, matches = ranked[0]
    alternative = ranked[1][0] if len(ranked) > 1 else 0
    if len(matches) < 3 or best - alternative < 0.65:
        return []
    return matches


# ── 바닥 특징점으로 겹치기 (LightGlue) ────────────────────────────────────


@lru_cache(maxsize=1)
def _feature_models():
    import torch
    from lightglue import LightGlue, SuperPoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return (
        SuperPoint(max_num_keypoints=2048).eval().to(device),
        LightGlue(features="superpoint").eval().to(device),
        device,
    )


def _ground_features(detector, device, image: np.ndarray, pixel_layout, vehicles):
    """주차칸이 있는 바닥에서만 특징점을 뽑는다. 차량은 움직이므로 가린다."""
    import torch

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    points = np.float32([point for points in pixel_layout for point in points])
    cv2.fillConvexPoly(mask, cv2.convexHull(points.astype(np.int32)), 255)
    margin = max(5, image.shape[1] // 32)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin)))
    for box in vehicles:
        x1, y1, x2, y2 = map(int, box["xyxy"])
        cv2.rectangle(mask, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), 0, cv2.FILLED)
    pixels = torch.from_numpy(gray).to(device=device, dtype=torch.float32).div_(255)
    with torch.inference_mode():
        features = detector.extract(pixels[None])
        xy = features["keypoints"][0].round().long().cpu().numpy()
        keep = mask[xy[:, 1].clip(0, gray.shape[0] - 1), xy[:, 0].clip(0, gray.shape[1] - 1)] != 0
        keep = torch.from_numpy(keep).to(device)
        for key in ("keypoints", "keypoint_scores", "descriptors"):
            features[key] = features[key][:, keep]
    return features


def _feature_homography(matcher, first, second) -> np.ndarray | None:
    import torch

    if min(first["keypoints"].shape[1], second["keypoints"].shape[1]) < 12:
        return None
    with torch.inference_mode():
        pairs = matcher({"image0": first, "image1": second})["matches"][0]
        source = first["keypoints"][0, pairs[:, 0]].cpu().numpy()
        target = second["keypoints"][0, pairs[:, 1]].cpu().numpy()
    if len(pairs) < 12:
        return None
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4)
    if matrix is None or inliers is None or inliers.sum() < 12 or inliers.mean() < 0.35:
        return None
    # 맞은 점이 한쪽에 몰려 있으면 넓은 바닥을 겹칠 수 없다.
    for points in (source, target):
        if cv2.contourArea(cv2.convexHull(points[inliers.ravel() != 0])) < 400:
            return None
    return matrix


def _to_pixels(spaces: Sequence[dict], image: np.ndarray) -> list[np.ndarray]:
    height, width = image.shape[:2]
    return [np.float32(space["points"]) * [width, height] for space in spaces]


# ── 전체 ─────────────────────────────────────────────────────────────────


def find_duplicate_spaces(
    images: Sequence[np.ndarray],
    layouts: Sequence[Sequence[dict]],
    *,
    calibrations: Sequence[dict | None] | None = None,
    detect_vehicles: Callable[[list[np.ndarray]], list[list[dict]]] | None = None,
    use_features: bool = True,
) -> MatchResult:
    """카메라별 프레임과 확정 레이아웃(정규화 좌표)을 받아 같은 칸에 붙일 이름을 돌려준다.

    calibrations: 카메라별 camera_calibration() 결과(없으면 None). 같은 world끼리만 바닥 좌표로 겹친다.
    """
    if len(images) != len(layouts):
        raise ValueError("images와 layouts 개수가 다릅니다")
    calibrations = list(calibrations) if calibrations is not None else [None] * len(layouts)
    result = MatchResult(feature_available=feature_matching_available())
    candidates: list[Pair] = []
    feature_cameras: list[tuple[int, int]] = []

    for a, b in itertools.combinations(range(len(layouts)), 2):
        names_b = {str(space["space_id"]): j for j, space in enumerate(layouts[b])}
        seeds = [(i, names_b[str(space["space_id"])]) for i, space in enumerate(layouts[a])
                 if str(space["space_id"]) in names_b]
        for a_seed, b_seed in seeds:
            candidates.append((SEED_SCORE, (a, a_seed), (b, b_seed)))
        calib_a, calib_b = calibrations[a], calibrations[b]
        if calib_a and calib_b and calib_a["world"] == calib_b["world"]:
            size_a = images[a].shape[1::-1]
            size_b = images[b].shape[1::-1]
            # 사람이 맞춘 칸(SEED_SCORE)이 먼저 묶이므로 어긋나는 계산 결과는 group_pairs에서 버려진다.
            matches = calibrated_pairs((layouts[a], size_a, calib_a), (layouts[b], size_b, calib_b))
            result.calibrated_pairs += bool(matches)
            candidates.extend((score, (a, i), (b, j)) for score, i, j in matches)
            continue
        used = False
        if seeds:
            for a_seed, b_seed in seeds:
                neighbors = seeded_pairs(layouts[a], layouts[b], a_seed, b_seed)
                used |= bool(neighbors)
                candidates.extend((score, (a, i), (b, j)) for score, i, j in neighbors)
            result.seeded_pairs += used
            if used:
                continue
        # 맞춘 칸이 없거나 그 칸만으로는 이웃이 확실하지 않으면 특징점으로 겹친다.
        feature_cameras.append((a, b))

    if feature_cameras and use_features and result.feature_available:
        detector, matcher, device = _feature_models()
        needed = sorted({c for pair in feature_cameras for c in pair})
        vehicles = detect_vehicles([images[c] for c in needed]) if detect_vehicles else [[] for _ in needed]
        pixel_layouts = {c: _to_pixels(layouts[c], images[c]) for c in needed}
        features = {
            c: _ground_features(detector, device, images[c], pixel_layouts[c], boxes)
            for c, boxes in zip(needed, vehicles)
        }
        for a, b in feature_cameras:
            matrix = _feature_homography(matcher, features[a], features[b])
            if matrix is None:
                continue
            height, width = images[b].shape[:2]
            scores = projected_iou(pixel_layouts[a], pixel_layouts[b], matrix, bounds=(width, height))
            matches = assign_polygons(scores)
            result.feature_pairs += bool(matches)
            candidates.extend((score, (a, i), (b, j)) for score, i, j in matches)

    groups = group_pairs([len(spaces) for spaces in layouts], candidates)
    result.renames = shared_names(layouts, groups)
    return result
