import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from parking.app.carla_live import CarlaLiveWorker
from parking.perception.live import COLORS, LiveDetector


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

    def run_stream(self, kind, *, vehicle_error=False):
        views = [np.full((80, 100, 3), i, np.uint8) for i in range(4)]
        calls = []

        @contextmanager
        def source(_stop):
            yield iter([(150, views), (151, views)])

        def detect(_detector, images, mode):
            self.assertIs(images, views)
            calls.append(mode)
            if mode == "coco":
                if vehicle_error:
                    raise OSError("vehicle weights unavailable")
                return [[dict(label="car", points=None, xyxy=(10, 45, 30, 65), conf=.9)] for _ in images]
            polygon = [[45, 40], [80, 40], [80, 70], [45, 70]]
            return [[dict(label="parking_space", points=polygon, xyxy=(45, 40, 80, 70), conf=.9)] for _ in images]

        detector = LiveDetector()
        detector.use(kind, "test.pt", "selected")
        worker = CarlaLiveWorker(source)
        worker.configure(True, detector)
        with patch.object(LiveDetector, "predict_views", detect):
            worker.run()
        self.assertEqual(worker.error, "")
        frame, rendered = worker.take_frame()
        self.assertEqual(frame, 151)
        self.assertEqual(len(rendered), 4)
        return rendered, calls

    def test_live_parking_and_vehicles_share_camera_batch_and_draw_both(self):
        rendered, calls = self.run_stream("occupancy")
        self.assertEqual(calls, ["occupancy", "coco"] * 2)
        for index, (image, detail) in enumerate(rendered):
            self.assertEqual(image[79, 0].tolist(), [index] * 3)
            self.assertEqual(tuple(image[45, 20]), COLORS["car"])
            self.assertEqual(tuple(image[40, 65]), COLORS["parking_space"])
            self.assertIn("주차칸 1 · 차량 1", detail)

    def test_vehicle_only_skips_parking_model(self):
        rendered, calls = self.run_stream("coco")
        self.assertEqual(calls, ["coco"] * 2)
        for index, (image, detail) in enumerate(rendered):
            self.assertEqual(tuple(image[45, 20]), COLORS["car"])
            self.assertEqual(image[40, 65].tolist(), [index] * 3)
            self.assertIn("차량 1", detail)
            self.assertNotIn("주차칸", detail)

    def test_vehicle_error_keeps_parking_boxes_without_reloading_each_frame(self):
        rendered, calls = self.run_stream("occupancy", vehicle_error=True)
        self.assertEqual(calls, ["occupancy", "coco", "occupancy"])
        for image, detail in rendered:
            self.assertEqual(tuple(image[40, 65]), COLORS["parking_space"])
            self.assertIn("주차칸 1", detail)
            self.assertIn("차량 인식 실패", detail)
