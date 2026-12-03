import os
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton

from parking.app.pages import monitor
from parking.perception import layouts


class CarlaMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.observe = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(monitor, "OBSERVE_DIR", self.observe))
        self.enterContext(patch.object(layouts, "OBSERVE_DIR", self.observe))
        self.enterContext(patch.object(layouts, "LAYOUTS_DIR", self.observe / "layouts"))
        self.originals = [self.observe / f"{n}.mp4" for n in range(1, 5)]
        for path in self.originals:
            path.touch()

    def record(self, name, *, count=4, completed=None):
        directory = self.observe / "carla" / name
        directory.mkdir(parents=True)
        videos = []
        for index in range(1, count + 1):
            path = directory / f"CAM{index:02d}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 48))
            try:
                self.assertTrue(writer.isOpened())
                for _ in range(4):
                    writer.write(np.full((48, 64, 3), index * 35, dtype=np.uint8))
            finally:
                writer.release()
            videos.append(path)
        if completed is not None:
            manifest = directory / "session.json"
            manifest.write_text("{}", encoding="utf-8")
            os.utime(manifest, (completed, completed))
        return videos

    def test_latest_completed_session_and_original_defaults(self):
        older = self.record("older", completed=1000)
        newer = self.record("newer", completed=2000)
        self.record("missing-camera", count=3, completed=3000)
        self.record("recording")
        self.record(".publishing", completed=4000)
        self.assertEqual(monitor.carla_recordings(), [newer, older])
        self.assertEqual(set(monitor.list_videos()), set(self.originals + older + newer))
        self.assertEqual(monitor.default_videos(), self.originals)

    def test_exported_camera_files_are_listed_without_a_manifest(self):
        videos = self.record("20261202-213602-939944")
        self.record("20261203-110200-000000", count=3)
        self.assertEqual(monitor.carla_recordings(), [videos])
        self.assertEqual(set(monitor.list_videos()), set(self.originals + videos))

    def test_parking_lot_camera_names_keep_group_and_saved_layout(self):
        original = self.record("20261202-213602-939944")
        stream_id = layouts.stream_id_from_video(original[2])
        spaces = [{"space_id": "A", "label": "parking_space", "points": [[0, 0], [20, 0], [20, 10]]}]
        layouts.save_layout(stream_id, spaces)
        named = [p.rename(p.with_name(f"중앙주차장{i}.mp4")) for i, p in enumerate(original, 1)]
        mixed = self.record("20261203-102144-250700")
        for i, path in enumerate(mixed, 1):
            lot = "서쪽주차장" if i < 4 else "동쪽주차장"
            path.rename(path.with_name(f"{lot}{i}.mp4"))

        self.assertEqual(monitor.carla_recordings(), [named])
        self.assertEqual(set(monitor.list_videos()), set(self.originals + named))
        self.assertEqual(layouts.load_layout_for_video(named[2], confirmed_only=True), (stream_id, spaces))

    def select_video(self, page, path):
        label = path.relative_to(self.observe).as_posix()
        item, = page.video_list.findItems(label, Qt.MatchFlag.MatchExactly)
        page.video_list.scrollToItem(item)
        QTest.mouseClick(page.video_list.viewport(), Qt.MouseButton.LeftButton,
                         pos=page.video_list.visualItemRect(item).center())

    def test_video_list_plays_recordings_in_the_selected_tiles(self):
        videos = self.record("parking", completed=2000)
        page = self.open_page()
        buttons = [b.text() for b in page.findChildren(QPushButton)]
        self.assertIn("CARLA 라이브 연결", buttons)
        self.assertNotIn("CARLA 4대 열기", buttons)
        self.assertEqual([Path(tile.path) for tile in page.tiles], self.originals)
        for index, video in enumerate(videos):
            page.select_tile(index)
            self.select_video(page, video)
        self.assertEqual([Path(tile.path) for tile in page.tiles], videos)
        self.assertTrue(all(tile.worker is None for tile in page.tiles))
        page.play_btn.click()
        self.wait_for(lambda: all(tile.last_image is not None for tile in page.tiles))
        for index, tile in enumerate(page.tiles, start=1):
            self.assertAlmostEqual(tile.last_image.pixelColor(0, 0).red(), index * 35, delta=8)

    def wait_for(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            if time.monotonic() >= deadline:
                self.fail("Timed out waiting for the monitor to update")
            QTest.qWait(10)

    def live_source(self, closed):
        @contextmanager
        def open_cameras(stop_event, **kwargs):
            def frames():
                frame = 1024
                while not stop_event.wait(0.01):
                    frame += 1
                    yield frame, [
                        np.full((60, 80, 3), (0, frame % 256, n * 35), np.uint8)
                        for n in range(1, 5)
                    ]

            try:
                yield frames()
            finally:
                closed.set()

        return open_cameras

    def open_page(self):
        page = monitor.MonitorPage()
        self.addCleanup(page.close)
        self.addCleanup(page.stop_all)
        page.detect_box.setChecked(False)
        page.show()
        return page

    def test_live_displays_one_capture_per_camera_and_switches_to_selected_video(self):
        closed = threading.Event()
        self.enterContext(patch.object(monitor, "live_frames", self.live_source(closed)))
        model = monitor.LiveDetector()
        model.use("occupancy", "test-seg.pt", "test Seg")
        self.enterContext(patch.object(monitor, "DETECTOR", model))
        slot = {"points": [[12, 20], [52, 20], [52, 50], [12, 50]],
                "label": "parking_space", "conf": .9, "xyxy": (12, 20, 52, 50)}
        self.enterContext(patch.object(monitor.LiveDetector, "predict_views",
                                      side_effect=lambda views, kind: [[slot] if kind == "occupancy" else []
                                                                      for _ in views]))
        videos = self.record("parking", completed=1000)
        page = self.open_page()
        page.count.setValue(1)
        page.apply_count()
        page.live_btn.click()
        self.wait_for(lambda: all(t.last_image is not None for t in page.tiles))
        clocks = {t.clock.text() for t in page.tiles}
        self.assertEqual(len(clocks), 1)
        label = clocks.pop()
        self.assertIn("LIVE", label)
        frame_id = int(label.split()[-1])
        self.assertEqual(len(page.tiles), 4)
        for index, tile in enumerate(page.tiles, start=1):
            pixel = tile.last_image.pixelColor(0, 59)
            self.assertEqual((pixel.green(), pixel.red()), (frame_id % 256, index * 35))

        page.detect_box.click()
        self.wait_for(lambda: all(t.last_image.pixelColor(32, 20).blue() > 200 for t in page.tiles))
        page.detect_box.click()
        self.wait_for(lambda: all(t.last_image.pixelColor(32, 20).blue() == 0 for t in page.tiles))
        self.select_video(page, videos[2])
        self.wait_for(closed.is_set)
        self.assertEqual([t.path for t in page.tiles], [str(videos[2])])
        tile = page.tiles[0]
        self.wait_for(lambda: tile.last_image is not None)
        self.assertNotIn("LIVE", tile.clock.text())
        self.assertAlmostEqual(tile.last_image.pixelColor(0, 0).red(), 105, delta=8)

    def test_failed_live_connection_and_leaving_monitor_release_the_rig(self):
        page = self.open_page()
        messages = []
        page.status_message.connect(messages.append)
        with patch.object(monitor, "live_frames", side_effect=RuntimeError("RPC unavailable")):
            page.live_btn.click()
            self.wait_for(lambda: any("RPC unavailable" in message for message in messages))
            self.wait_for(lambda: page.live_btn.isEnabled() and page.live_btn.text() == "CARLA 라이브 연결")
        self.assertTrue(all(tile.last_image is None for tile in page.tiles))

        closed = threading.Event()
        with patch.object(monitor, "live_frames", self.live_source(closed)):
            page.live_btn.click()
            self.wait_for(lambda: all(t.last_image is not None for t in page.tiles))
            page.hide()
            self.wait_for(closed.is_set)

    def test_selected_scene_opens_its_config_for_all_four_live_tiles(self):
        from parking.backend.video import carla

        for scene, config in (("neighborhood", carla.NEIGHBORHOOD_CONFIG), ("market", carla.LARGE_CONFIG)):
            with self.subTest(scene=scene):
                page = self.open_page()
                closed = threading.Event()
                with patch.object(carla, "live_frames", side_effect=self.live_source(closed)) as frames:
                    page.live_scene.setCurrentIndex(page.live_scene.findData(scene))
                    page.live_btn.click()
                    self.wait_for(lambda: all(tile.last_image is not None for tile in page.tiles))
                    self.assertEqual(len(page.tiles), 4)
                    self.assertEqual(len({tile.clock.text() for tile in page.tiles}), 1)
                    self.assertEqual(frames.call_args.kwargs, {"config_path": config})
                    self.assertFalse(page.live_scene.isEnabled())
                    page.live_btn.click()
                    self.wait_for(closed.is_set)
                page.close()

    def test_vehicle_switch_controls_inference_and_boxes_on_running_live_tiles(self):
        closed = threading.Event()
        self.enterContext(patch.object(monitor, "live_frames", self.live_source(closed)))
        detector = monitor.LiveDetector()
        detector.use("occupancy", "test-seg.pt", "test Seg")
        self.enterContext(patch.object(monitor, "DETECTOR", detector))
        slot = dict(points=[[12, 20], [52, 20], [52, 50], [12, 50]], label="parking_space",
                    conf=.9, xyxy=(12, 20, 52, 50))
        car = dict(points=None, label="car", conf=.9, xyxy=(58, 35, 75, 52))
        modes = []

        def predict(views, kind):
            modes.append(kind)
            return [[slot if kind == "occupancy" else car] for _ in views]

        self.enterContext(patch.object(monitor.LiveDetector, "predict_views", side_effect=predict))
        page = self.open_page()
        page.detect_box.click()
        page.live_btn.click()
        worker = page._live_worker

        def overlays(slot_visible, car_visible):
            for tile in page.tiles:
                image = tile.last_image
                if image is None:
                    return False
                if (image.pixelColor(32, 20).blue() > 150) != slot_visible:
                    return False
                if (image.pixelColor(66, 52).blue() > 150) != car_visible:
                    return False
            return True

        self.wait_for(lambda: overlays(True, True))
        page.vehicle_box.click()
        self.wait_for(lambda: overlays(True, False))
        vehicle_calls = modes.count("coco")
        slot_calls = modes.count("occupancy")
        self.wait_for(lambda: modes.count("occupancy") >= slot_calls + 2)
        self.assertEqual(modes.count("coco"), vehicle_calls)
        page.vehicle_box.click()
        self.wait_for(lambda: overlays(True, True))
        detector.use("coco", "test-car.pt", "test car")
        page.on_model_selected(dict(kind="coco", path=detector.path, label=detector.label))
        self.wait_for(lambda: overlays(False, True))
        page.vehicle_box.click()
        self.wait_for(lambda: overlays(False, False))
        page.vehicle_box.click()
        self.wait_for(lambda: overlays(False, True))
        page.detect_box.click()
        self.wait_for(lambda: overlays(False, False))
        self.assertTrue(page.vehicle_box.isChecked())
        self.assertIs(page._live_worker, worker)
        self.assertFalse(closed.is_set())


if __name__ == "__main__":
    unittest.main()
