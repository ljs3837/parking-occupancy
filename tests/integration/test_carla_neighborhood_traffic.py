import json
import math
import unittest
from itertools import combinations
from pathlib import Path

import cv2

from parking.backend.video.carla_neighborhood_scene import bay_centers
from parking.backend.video.carla_neighborhood_traffic import BayDrive


class CourtyardTrafficTests(unittest.TestCase):
    def test_five_drivers_stop_in_separate_bays_and_park_continuously(self):
        config_path = Path(__file__).resolve().parents[2] / "configs/carla_neighborhood_cctv.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        bays = list(bay_centers(config))
        chosen = config["moving_bays"]
        self.assertEqual(len({item["bay"] for item in chosen}), 5)
        drives = [BayDrive(*bays[item["bay"]], item["side"], i, item.get("approach", 2.8))
                  for i, item in enumerate(chosen)]
        # Vehicle dimensions include the side mirrors and a clearance margin.
        sizes = [(3.90, 1.95), (4.12, 2.00), (4.13, 1.94), (4.01, 1.95), (4.45, 1.98)]
        visited = [set() for drive in drives]
        previous = [drive.sample(0) for drive in drives]
        for tick in range(1200):
            poses = [drive.sample(tick / 10) for drive in drives]
            boxes = []
            for i, (drive, pose, old, size) in enumerate(zip(drives, poses, previous, sizes, strict=True)):
                visited[i].add(pose.phase)
                self.assertLess(math.hypot(pose.x - old.x, pose.y - old.y), .35)
                if pose.phase == "parked":
                    self.assertAlmostEqual(pose.x, drive.x)
                    self.assertAlmostEqual(pose.y, drive.y)
                    self.assertAlmostEqual(pose.yaw, drive.yaw)
                boxes.append(((pose.x, pose.y), size, pose.yaw))
            for a, b in combinations(boxes, 2):
                self.assertEqual(cv2.rotatedRectangleIntersection(a, b)[0], cv2.INTERSECT_NONE)
            previous = poses
        self.assertTrue(all(phases == {"waiting", "entering", "parked", "reversing"} for phases in visited))
