"""Match ground-plane parking polygons across camera images."""
import copy
import uuid

import cv2
import numpy as np


def assign_ids(images, layouts):
    result = copy.deepcopy(layouts)
    nodes = [(c, i) for c, spaces in enumerate(layouts) for i in range(len(spaces))]
    parent = {node: node for node in nodes}

    def root(node):
        while parent[node] != node:
            node = parent[node]
        return node

    detector = cv2.SIFT_create(nfeatures=6000)
    features = [detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None) for im in images]
    candidates = []
    aligned = 0
    for a in range(len(images)):
        for b in range(a + 1, len(images)):
            ka, da = features[a]
            kb, db = features[b]
            if da is None or db is None or min(len(da), len(db)) < 12:
                continue
            matches = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .7 * pair[1].distance]
            if len(good) < 12:
                continue
            source = np.float32([ka[m.queryIdx].pt for m in good])
            target = np.float32([kb[m.trainIdx].pt for m in good])
            matrix, mask = cv2.findHomography(source, target, cv2.RANSAC, 4)
            if matrix is None or mask.sum() < 12 or mask.mean() < .35:
                continue
            aligned += 1
            for i, first in enumerate(layouts[a]):
                points = np.float32(first['points']).reshape(-1, 1, 2)
                projected = cv2.perspectiveTransform(points, matrix).reshape(-1, 2)
                if not np.isfinite(projected).all():
                    continue
                hull = cv2.convexHull(projected)
                area = cv2.contourArea(hull)
                for j, second in enumerate(layouts[b]):
                    other = cv2.convexHull(np.float32(second['points']))
                    other_area = cv2.contourArea(other)
                    intersection, _ = cv2.intersectConvexConvex(hull, other)
                    score = intersection / max(area + other_area - intersection, 1e-6)
                    if score >= .45:
                        candidates.append((score, (a, i), (b, j)))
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
    return result, links, aligned
