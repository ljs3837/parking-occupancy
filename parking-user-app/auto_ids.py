"""Match ground-plane parking polygons across camera images."""
import copy
import uuid
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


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


def _ground_features(detector, device, image, layout, vehicles=(), rotate=False):
    import torch

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    points = np.float32([point for space in layout for point in space["points"]])
    cv2.fillConvexPoly(mask, cv2.convexHull(points.astype(np.int32)), 255)
    margin = max(5, image.shape[1] // 32)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin, margin)))
    for box in vehicles:
        x1, y1, x2, y2 = map(int, box["xyxy"])
        cv2.rectangle(mask, (x1 - 8, y1 - 8), (x2 + 8, y2 + 8), 0, cv2.FILLED)
    if rotate:
        gray = cv2.rotate(gray, cv2.ROTATE_180)
        mask = cv2.rotate(mask, cv2.ROTATE_180)
    pixels = torch.from_numpy(gray).to(device=device, dtype=torch.float32).div_(255)
    with torch.inference_mode():
        features = detector.extract(pixels[None])
        xy = features["keypoints"][0].round().long().cpu().numpy()
        keep = mask[xy[:, 1].clip(0, gray.shape[0] - 1), xy[:, 0].clip(0, gray.shape[1] - 1)] != 0
        keep = torch.from_numpy(keep).to(device)
        for key in ("keypoints", "keypoint_scores", "descriptors"):
            features[key] = features[key][:, keep]
    return features


def _homography(matcher, first, second):
    import torch

    if min(first["keypoints"].shape[1], second["keypoints"].shape[1]) < 12:
        return None
    with torch.inference_mode():
        pairs = matcher({"image0": first, "image1": second})["matches"][0]
        source = first["keypoints"][0, pairs[:, 0]].cpu().numpy()
        target = second["keypoints"][0, pairs[:, 1]].cpu().numpy()
    if len(pairs) < 12:
        return None
    matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 4)
    if matrix is None or mask is None or mask.sum() < 12 or mask.mean() < .35:
        return None
    for points in (source, target):
        spread = cv2.convexHull(points[mask.ravel() != 0])
        if cv2.contourArea(spread) < 400:
            return None
    return matrix


def _assign_polygons(scores):
    # Dummy columns let every source slot remain unmatched.
    eligible = np.where(scores >= .45, scores, 0)
    dummy = np.zeros((scores.shape[0], scores.shape[0]))
    rows, columns = linear_sum_assignment(np.column_stack((eligible, dummy)), maximize=True)
    accepted = []
    for i, j in zip(rows, columns):
        if j >= scores.shape[1] or eligible[i, j] == 0:
            continue
        alternate = max(np.delete(scores[i], j).max(initial=0),
                        np.delete(scores[:, j], i).max(initial=0))
        if scores[i, j] >= alternate + .10:
            accepted.append((scores[i, j], i, j))
    return accepted


def assign_ids(images, layouts, samples=None, detect_vehicles=None):
    detector, matcher, device = _feature_models()
    backgrounds = [None] * len(images)
    if samples is not None:
        for i, (image, history) in enumerate(zip(images, samples)):
            compatible = [frame for frame in history if frame.shape == image.shape]
            if len(compatible) >= 3:
                backgrounds[i] = np.median(compatible, axis=0).astype(np.uint8)

    def extract(views):
        present = [image for image in views if image is not None]
        boxes = iter(detect_vehicles(present) if detect_vehicles and present else [[] for _ in present])
        result = []
        for image, layout in zip(views, layouts):
            if image is None:
                result.append(None)
                continue
            vehicles = next(boxes)
            result.append(_ground_features(detector, device, image, layout, vehicles))
        return result

    features = extract(images)
    reference_features = extract(backgrounds)
    candidates = []
    aligned = 0
    for a in range(len(images)):
        for b in range(a + 1, len(images)):
            matrix = _homography(matcher, features[a], features[b])
            if matrix is None:
                continue
            if samples is not None:
                if reference_features[a] is None or reference_features[b] is None:
                    continue
                reference = _homography(matcher, reference_features[a], reference_features[b])
                if reference is None:
                    continue
                centers = np.float32([np.mean(space["points"], axis=0) for space in layouts[a]]).reshape(-1, 1, 2)
                shifts = cv2.perspectiveTransform(centers, matrix) - cv2.perspectiveTransform(centers, reference)
                limit = max(6, images[b].shape[1] * .008)
                if not np.isfinite(shifts).all() or np.percentile(np.linalg.norm(shifts, axis=2), 90) > limit:
                    continue
            try:
                inverse = np.linalg.inv(matrix)
            except np.linalg.LinAlgError:
                continue
            aligned += 1
            scores = np.zeros((len(layouts[a]), len(layouts[b])))
            for i, first in enumerate(layouts[a]):
                points = np.float32(first['points']).reshape(-1, 1, 2)
                projected = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
                if not np.isfinite(projected).all():
                    continue
                hull = cv2.convexHull(projected)
                area = cv2.contourArea(hull)
                height, width = images[b].shape[:2]
                if (projected < 0).any() or (projected >= [width, height]).any():
                    continue
                for j, second in enumerate(layouts[b]):
                    points_b = np.float32(second['points'])
                    if (points_b < 0).any() or (points_b >= [width, height]).any():
                        continue
                    reverse = cv2.perspectiveTransform(points_b.reshape(-1, 1, 2), inverse).reshape(-1, 2)
                    height_a, width_a = images[a].shape[:2]
                    if not np.isfinite(reverse).all() or (reverse < 0).any() or (reverse >= [width_a, height_a]).any():
                        continue
                    other = cv2.convexHull(points_b)
                    other_area = cv2.contourArea(other)
                    intersection, _ = cv2.intersectConvexConvex(hull, other)
                    score = intersection / max(area + other_area - intersection, 1e-6)
                    scores[i, j] = score
            candidates.extend((score, (a, i), (b, j)) for score, i, j in _assign_polygons(scores))
    result, links = group_candidates(layouts, candidates)
    return result, links, aligned


def group_candidates(layouts, candidates):
    """Merge confirmed pair proposals without repeating a camera in a group."""
    result = copy.deepcopy(layouts)
    nodes = [(c, i) for c, spaces in enumerate(layouts) for i in range(len(spaces))]
    parent = {node: node for node in nodes}

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    links = 0
    for _, a, b in sorted(candidates, reverse=True):
        ra, rb = root(a), root(b)
        if ra == rb:
            continue
        ca = {n[0] for n in nodes if root(n) == ra}
        cb = {n[0] for n in nodes if root(n) == rb}
        if ca & cb:
            continue
        parent[rb] = ra
        links += 1
    prefix = uuid.uuid4().hex[:6]
    names = {}
    for camera, index in nodes:
        group = root((camera, index))
        if group not in names:
            names[group] = f'{prefix}-P{len(names)+1:03d}'
        result[camera][index]['space_id'] = names[group]
    return result, links
