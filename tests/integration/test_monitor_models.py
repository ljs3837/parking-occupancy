import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from parking.app import shell
from parking.app.pages import monitor, train
from parking.perception import layouts, live


class MonitorModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.models = self.root / "models"
        self.observe = self.root / "observe"
        self.enterContext(patch.object(live, "MODELS_DIR", self.models))
        self.enterContext(patch.object(live, "ROOT", self.root))
        self.enterContext(patch.object(monitor, "OBSERVE_DIR", self.observe))
        self.enterContext(patch.object(layouts, "OBSERVE_DIR", self.observe))
        self.enterContext(patch.object(layouts, "LAYOUTS_DIR", self.observe / "layouts"))
        self.detector = live.LiveDetector()
        self.enterContext(patch.object(shell, "DETECTOR", self.detector))
        self.enterContext(patch.object(monitor, "DETECTOR", self.detector))
        self.enterContext(patch.object(self.detector, "ensure_space_model", return_value="ready"))
        self.enterContext(patch.object(train, "list_data_folders", return_value=[]))
        self.preferred = self.models / "yolo_spaces" / "1.pt"
        self.pose = self.models / "yolo_corners" / "2.pt"
        for path in (self.preferred, self.pose):
            path.parent.mkdir(parents=True)
            path.touch()
        self.preference = self.models / "preferred_parking_model.json"
        self.preference.write_text(json.dumps({"model": "models/yolo_spaces/1.pt"}), encoding="utf-8")

    def open_shell(self):
        window = shell.AppShell()
        self.addCleanup(window.close)
        window.show()
        window.goto("monitor")
        return window

    def write_video(self, name):
        self.observe.mkdir(exist_ok=True)
        path = self.observe / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (80, 60))
        try:
            self.assertTrue(writer.isOpened())
            for _ in range(8):
                writer.write(np.zeros((60, 80, 3), np.uint8))
        finally:
            writer.release()
        return path

    def wait_until(self, condition):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            if condition():
                return
            QTest.qWait(20)
        self.fail("Timed out waiting for the expected video frame or overlay")

    def test_new_checkpoint_applies_to_monitor_and_keyboard_changes_active_weights(self):
        window = self.open_shell()
        self.assertEqual(Path(self.detector.path), self.preferred)
        self.assertFalse(window.monitor.preview_spaces)
        window.monitor.detect_box.setChecked(False)
        trained = self.models / "yolo_spaces" / "yolo_gpu_1.pt"
        trained.touch()
        with patch.object(train.QMessageBox, "information"):
            window.train._on_done(str(trained))
        self.assertEqual(Path(self.detector.path), trained)
        self.assertEqual(Path(window.model_list.currentItem().toolTip()), trained)
        self.assertTrue(window.monitor.detect_box.isChecked())
        self.assertEqual(json.loads(self.preference.read_text())["model"], "models/yolo_spaces/1.pt")

        QTest.keyClick(window.model_list, Qt.Key.Key_Up)
        self.assertEqual(Path(self.detector.path), Path(window.model_list.currentItem().toolTip()))
        self.assertNotEqual(Path(self.detector.path), trained)

    def test_running_tiles_toggle_overlay_without_restarting_and_isolate_model_failures(self):
        self.write_video("1.mp4")
        locked = self.write_video("2.mp4")
        layouts.save_layout(layouts.stream_id_from_video(locked), [
            {"space_id": "A1", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        window = self.open_shell()
        page = window.monitor
        tile, confirmed_tile = page.tiles[:2]
        box = {"points": [[12, 20], [52, 20], [52, 50], [12, 50]],
               "label": "parking_space", "conf": .9, "xyxy": (12, 20, 52, 50)}
        self.enterContext(patch.object(self.detector, "predict_spaces", return_value=[box]))
        self.enterContext(patch.object(self.detector, "predict", side_effect=RuntimeError("vehicle unavailable")))
        page.detect_box.setChecked(False)
        page.play_all()
        self.addCleanup(page.stop_all)
        self.wait_until(lambda: tile.last_image is not None and confirmed_tile.last_image is not None)
        worker = tile.worker
        page.detect_box.click()
        self.wait_until(lambda: tile.last_image.pixelColor(32, 20).blue() > 200)
        self.wait_until(lambda: "vehicle unavailable" in confirmed_tile.clock.toolTip())
        self.assertIs(tile.worker, worker)
        self.assertTrue(tile.worker.isRunning())
        page.detect_box.click()
        self.wait_until(lambda: tile.last_image.pixelColor(32, 20).blue() < 10)
        self.assertIs(tile.worker, worker)

    def test_vehicle_switch_clears_occupancy_on_confirmed_camera(self):
        locked = self.write_video("1.mp4")
        layouts.save_layout(layouts.stream_id_from_video(locked), [
            {"space_id": "A1", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        box = dict(points=None, label="car", conf=.9, xyxy=(28, 28, 56, 44))
        predict = self.enterContext(patch.object(self.detector, "predict", return_value=[box]))
        page = self.open_shell().monitor
        page.play_all()
        self.addCleanup(page.stop_all)
        tile = page.tiles[0]
        worker = tile.worker
        self.wait_until(lambda: tile.last_image is not None and tile.last_image.pixelColor(42, 44).blue() == 220)
        page.pause_all()
        page.vehicle_box.click()
        self.wait_until(lambda: "차량 인식 꺼짐" in tile.free_label.text())
        self.assertEqual(tile.last_image.pixelColor(40, 12).getRgb()[:3], (160, 160, 160))
        self.assertNotEqual(tile.last_image.pixelColor(42, 44).blue(), 220)
        self.assertEqual(page.total_free.text(), "전체 여유 —")
        self.assertTrue(page.detect_box.isChecked())
        before = predict.call_count
        page.vehicle_box.click()
        self.wait_until(lambda: predict.call_count > before and tile.last_image.pixelColor(42, 44).blue() == 220)
        self.assertFalse(page._playing)
        self.assertIs(tile.worker, worker)


if __name__ == "__main__":
    unittest.main()
