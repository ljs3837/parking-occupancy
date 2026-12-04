import unittest
from unittest.mock import patch

import numpy as np

from parking.perception.live import LiveDetector


class LiveVehicleOverlayTests(unittest.TestCase):
    def test_live_views_respect_parking_settings_and_fixed_vehicle_threshold(self):
        detector = LiveDetector()
        detector.kind = "occupancy"
        detector._space_model = object()
        detector._vehicle_model = object()
        detector.set_inference(conf=0.73)
        detector._space_options.update(imgsz=960, tiled=True, stage="refined", snap_lines=True, quad_fit="enclosing")
        frames = [np.full((80, 100, 3), i, np.uint8) for i in range(4)]
        boxes = [[{"camera": i}] for i in range(4)]
        with (
            patch.object(detector, "predict_space_candidates", side_effect=boxes) as tiles,
            patch("parking.perception.live.refine_spaces", side_effect=lambda frame, rows, **kwargs: rows) as refine,
            patch.object(detector, "_yolo_batch", return_value=[[] for _ in frames]) as batch,
        ):
            self.assertEqual(detector.predict_views(frames, "occupancy"), boxes)
            for i, (candidates, refinement) in enumerate(zip(tiles.call_args_list, refine.call_args_list, strict=True)):
                self.assertIs(candidates.args[0], frames[i])
                self.assertEqual(candidates.kwargs, {"imgsz": 960, "tiled": True, "conf": 0.73})
                self.assertIs(refinement.args[0], frames[i])
                self.assertEqual(refinement.kwargs, {"snap_lines": True, "quad_fit": "enclosing"})
            self.assertEqual(refine.call_count, 4)
            detector.predict_views(frames, "coco")
            batch.assert_called_once_with(frames, detector._vehicle_model, "coco", conf=0.35)
