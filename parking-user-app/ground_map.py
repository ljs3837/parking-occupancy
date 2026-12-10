"""Project calibrated camera views onto a shared ground plane."""

import itertools
import json

import cv2
import numpy as np

from auto_ids import _assign_polygons, group_candidates


def calibrated_recording(paths):
    if not paths or len(paths) != 4:
        return None
    recordings = {
        "20261202-213602-939944": ("중앙주차장", "carla_town04_cctv.json"),
        "20261203-102144-250700": ("도심안뜰주차장", "carla_neighborhood_cctv.json"),
    }
    folder = paths[0].parent
    if folder.name in recordings:
        name, config = recordings[folder.name]
        if all(path.parent == folder and path.name == f"{name}{i}.mp4" for i, path in enumerate(paths, 1)):
            return config
    if any(path.parent != folder for path in paths):
        return None
    manifest = folder / "session.json"
    try:
        config = json.loads(manifest.read_text(encoding="utf-8"))
        expected = [config["videos"][f"CAM{i:02d}"] for i in range(1, 5)]
        if expected != [path.name for path in paths]:
            return None
        if not (len(config["cameras"]) == 4 and 0 < float(config["horizontal_fov"]) < 180
                and np.isfinite(float(config["ground_z"]))):
            return None
        for camera in config["cameras"]:
            origin = np.asarray(camera["location"], dtype=float)
            target = np.asarray(camera["look_at"], dtype=float)
            if (origin.shape != (3,) or target.shape != (3,) or not np.isfinite([origin, target]).all()
                    or np.linalg.norm((target - origin)[:2]) < 1e-6):
                return None
        return manifest.resolve()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _camera_axes(camera):
    origin = np.asarray(camera["location"], dtype=float)
    forward = np.asarray(camera["look_at"], dtype=float) - origin
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 0, 1], forward)
    right /= np.linalg.norm(right)
    return origin, np.stack((right, -np.cross(forward, right), forward))


def _view(frame, spaces, camera, fov, ground_z=None):
    height, width = frame.shape[:2]
    focal = width / (2 * np.tan(np.deg2rad(fov / 2)))
    principal = np.array([width, height]) / 2
    origin, axes = _camera_axes(camera)
    plane_height = camera["look_at"][2] if ground_z is None else ground_z
    polygons = []
    for space in spaces:
        pixel = np.asarray(space["points"]) * [width, height]
        rays = np.column_stack(((pixel - principal) / focal, np.ones(len(pixel)))) @ axes
        depth = (plane_height - origin[2]) / np.minimum(rays[:, 2], -1e-9)
        polygon = origin + rays * depth[:, None]
        polygons.append(polygon if (rays[:, 2] < -1e-6).all() else None)

    def contains(polygon):
        local = (polygon - origin) @ axes.T
        if (local[:, 2] <= 0).any():
            return False
        pixels = focal * local[:, :2] / local[:, 2:] + principal
        return bool(((pixels >= 0) & (pixels < [width, height])).all())

    return polygons, contains


def match_calibrated(config_path, frames, layouts, cameras=(1, 2, 3, 4), *, seeds=None):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    views = [_view(frame, layout, camera, config["horizontal_fov"], config.get("ground_z"))
             for frame, layout, camera in zip(frames, layouts, (config["cameras"][c - 1] for c in cameras), strict=True)]
    candidates = []
    for a, b in itertools.combinations(range(len(views)), 2):
        first, in_first = views[a]
        second, in_second = views[b]
        scores = np.zeros((len(first), len(second)))
        for i, p in enumerate(first):
            if (seeds is not None and i == seeds[a]) or p is None or not (in_first(p) and in_second(p)):
                continue
            hull = cv2.convexHull(p[:, :2].astype(np.float32))
            area = cv2.contourArea(hull)
            for j, q in enumerate(second):
                if (seeds is not None and j == seeds[b]) or q is None or not (in_first(q) and in_second(q)):
                    continue
                other = cv2.convexHull(q[:, :2].astype(np.float32))
                intersection, _ = cv2.intersectConvexConvex(hull, other)
                scores[i, j] = intersection / max(area + cv2.contourArea(other) - intersection, 1e-6)
        candidates.extend((score, (a, i), (b, j)) for score, i, j in _assign_polygons(scores))
        if seeds is not None:
            # The chosen reference can be clipped or have a noisy mask. Keep it
            # shared without discarding the calibrated projection of other bays.
            candidates.append((2.0, (a, seeds[a]), (b, seeds[b])))
    return group_candidates(layouts, candidates)


def _corners(space):
    hull = cv2.convexHull(np.float32(space["points"]))
    perimeter = cv2.arcLength(hull, True)
    for fraction in (.015, .025, .04, .06):
        corners = cv2.approxPolyDP(hull, fraction * perimeter, True).reshape(-1, 2)
        if len(corners) == 4 and abs(cv2.contourArea(corners)) > 1e-5:
            return corners
    return None


def _neighbor_pairs(first, second, a_seed, b_seed):
    """Resolve the seed's corner order only when neighboring slots support it."""
    anchor_a, anchor_b = _corners(first[a_seed]), _corners(second[b_seed])
    if anchor_a is None or anchor_b is None:
        return []
    first_hulls = [cv2.convexHull(np.float32(s["points"])) for s in first]
    second_hulls = [cv2.convexHull(np.float32(s["points"])) for s in second]
    choices = {}
    for order in (anchor_b, anchor_b[::-1]):
        for offset in range(4):
            matrix = cv2.getPerspectiveTransform(anchor_a, np.roll(order, offset, axis=0))
            scores = np.zeros((len(first), len(second)))
            for i, points in enumerate(first_hulls):
                if i == a_seed:
                    continue
                projected = cv2.perspectiveTransform(points, matrix)
                if not np.isfinite(projected).all() or (projected < 0).any() or (projected > 1).any():
                    continue
                hull = cv2.convexHull(projected)
                area = cv2.contourArea(hull)
                for j, other in enumerate(second_hulls):
                    if j != b_seed:
                        intersection, _ = cv2.intersectConvexConvex(hull, other)
                        scores[i, j] = intersection / max(area + cv2.contourArea(other) - intersection, 1e-9)
            matches = _assign_polygons(scores)
            key = tuple(sorted((i, j) for _, i, j in matches))
            score = sum(value for value, _, _ in matches)
            if key not in choices or score > choices[key][0]:
                choices[key] = (score, matches)
    ranked = sorted(choices.values(), key=lambda item: item[0], reverse=True)
    best, matches = ranked[0]
    alternative = ranked[1][0] if len(ranked) > 1 else 0
    if len(matches) < 3 or best - alternative < .65:
        return []
    return matches


def match_seeded(layouts, seeds):
    candidates = []
    aligned = 0
    for a, b in itertools.combinations(range(len(layouts)), 2):
        candidates.append((2.0, (a, seeds[a]), (b, seeds[b])))
        neighbors = _neighbor_pairs(layouts[a], layouts[b], seeds[a], seeds[b])
        aligned += bool(neighbors)
        candidates.extend((score, (a, i), (b, j)) for score, i, j in neighbors)
    mapped, _ = group_candidates(layouts, candidates)
    return mapped, aligned


def merge_review_slots(layouts, selected):
    """Merge preview groups while keeping at most one observation per camera."""
    target = next(iter(selected.values()))
    names = set(selected.values())
    if len(names) < 2:
        raise ValueError("이미 같은 번호로 묶인 주차면입니다.")
    if any(not any(s["space_id"] == name for s in layouts[camera])
           for camera, name in selected.items()):
        raise ValueError("선택한 주차면이 변경됐습니다. 다시 선택하세요.")
    updates = {}
    for camera, slots in layouts.items():
        matches = [slot for slot in slots if slot["space_id"] in names]
        if len(matches) > 1:
            raise ValueError(f"CCTV {camera}의 서로 다른 두 칸이 포함되어 묶을 수 없습니다.")
        if matches and matches[0]["space_id"] != target:
            updates[camera] = [{**s, "space_id": target} if s["space_id"] in names else s for s in slots]
    return target, updates, len(names) - 1
