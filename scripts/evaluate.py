"""Evaluate fixed-slot detection and cross-camera IDs on the held-out CARLA lots."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "parking-user-app")]

from ground_map import _camera_axes, match_calibrated
from parking.backend.video.carla_neighborhood_scene import bay_centers
from recognition import ParkingAnalyzer
from sources import recordings


def truth_polygons(config):
    truth = {}
    centers = iter(bay_centers(config))
    for row in config["clusters"]:
        for _ in range(row["count"]):
            x, y, yaw = next(centers)
            angle = np.deg2rad(yaw)
            forward = np.array([np.cos(angle), np.sin(angle)]) * row["length"] / 2
            lateral = np.array([-np.sin(angle), np.cos(angle)]) * row["spacing"] / 2
            corners = np.array([x, y]) + np.array([
                -forward - lateral, forward - lateral, forward + lateral, -forward + lateral
            ])
            truth[len(truth)] = np.column_stack((corners, np.full(4, config["ground_z"])))
    return truth


def project_truth(frame, camera, fov, truth):
    height, width = frame.shape[:2]
    origin, axes = _camera_axes(camera)
    focal = .5 * width / np.tan(np.deg2rad(fov / 2))
    visible = {}
    for identifier, polygon in truth.items():
        local = (polygon - origin) @ axes.T
        if (local[:, 2] <= 0).any():
            continue
        pixels = focal * local[:, :2] / local[:, 2:] + [width / 2, height / 2]
        if ((pixels >= 0) & (pixels < [width, height])).all():
            visible[identifier] = cv2.convexHull((pixels / [width, height]).astype(np.float32))
    return visible


def match_truth(spaces, truth):
    scores = np.zeros((len(spaces), len(truth)))
    for i, space in enumerate(spaces):
        hull = cv2.convexHull(np.float32(space["points"]))
        for j, expected in enumerate(truth.values()):
            intersection, _ = cv2.intersectConvexConvex(hull, expected)
            union = cv2.contourArea(hull) + cv2.contourArea(expected) - intersection
            scores[i, j] = intersection / max(union, 1e-9)
    accepted = np.where(scores >= .5, scores, 0)
    # Prioritize the number of valid matches before total IoU.
    weight = accepted + (accepted > 0) * (min(accepted.shape) + 1)
    rows, cols = linear_sum_assignment(weight, maximize=True)
    keys = list(truth)
    return {int(i): keys[j] for i, j in zip(rows, cols) if accepted[i, j] > 0}


def evaluate_scene(paths, config_path, model):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frames = {}
    for camera, path in enumerate(paths, 1):
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        if not ok:
            raise RuntimeError(f"Could not decode {path}")
        frames[camera] = frame
    truth = truth_polygons(config)
    visible = {c: project_truth(frame, config["cameras"][c - 1], config["horizontal_fov"], truth)
               for c, frame in frames.items()}
    analyzer = ParkingAnalyzer(model)
    results = analyzer.analyze(frames, vehicles=False)
    layouts = {c: result.spaces for c, result in results.items()}
    matches = {c: match_truth(slots, visible[c]) for c, slots in layouts.items()}
    mapped, _ = match_calibrated(config_path, list(frames.values()), list(layouts.values()))
    detection = Counter(tp=sum(map(len, matches.values())))
    detection["fp"] = sum(map(len, layouts.values())) - detection["tp"]
    detection["fn"] = sum(map(len, visible.values())) - detection["tp"]
    association = Counter(tp=0, fp=0, fn=0, both_detected=0)
    for a, b in combinations(frames, 2):
        expected = visible[a].keys() & visible[b].keys()
        correctly_linked = set()
        association["both_detected"] += len(set(matches[a].values()) & set(matches[b].values()))
        second = {slot["space_id"]: j for j, slot in enumerate(mapped[b - 1])}
        for i, slot in enumerate(mapped[a - 1]):
            j = second.get(slot["space_id"])
            if j is None:
                continue
            key = matches[a].get(i)
            if key in expected and key == matches[b].get(j):
                correctly_linked.add(key)
            else:
                association["fp"] += 1
        association["tp"] += len(correctly_linked)
        association["fn"] += len(expected - correctly_linked)
    return detection, association


def summarize(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {**counts, "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=[f"yolo_rtx-4060-ti_{i}.pt" for i in (12, 13, 14)])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "final-validation.json")
    args = parser.parse_args()
    scenes = []
    for name, paths in recordings(ROOT / "data" / "observe" / "carla"):
        manifest = paths[0].parent / "session.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("intended_use") == "test_only":
            scenes.append((name, paths, manifest))
    if len(scenes) != 3:
        raise RuntimeError(f"Expected three held-out recording sets, found {len(scenes)}")
    report = {"method": "First frame per camera, authored rectangle GT, full visibility, polygon IoU >= 0.50.",
              "models": {}}
    for model in args.models:
        total_detection, total_association = Counter(), Counter()
        sites = {}
        for name, paths, manifest in scenes:
            detection, association = evaluate_scene(paths, manifest, model)
            total_detection.update(detection)
            total_association.update(association)
            sites[name] = {"detection": summarize(detection), "association": summarize(association)}
        report["models"][model] = {"detection": summarize(total_detection),
                                   "association": summarize(total_association), "sites": sites}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for model, result in report["models"].items():
        print(model, "detection", result["detection"], "association", result["association"])
    print(args.output)


if __name__ == "__main__":
    main()
