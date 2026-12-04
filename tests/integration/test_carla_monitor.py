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
        item, = [page.video_list.item(i) for i in range(page.video_list.count())
                 if page.video_list.item(i).data(Qt.ItemDataRole.UserRole) == str(path)]
        page.video_list.scrollToItem(item)
        QTest.mouseClick(page.video_list.viewport(), Qt.MouseButton.LeftButton,
                         pos=page.video_list.visualItemRect(item).center())

    def test_video_list_plays_recordings_in_the_selected_tiles(self):
        videos = self.record("parking", completed=2000)
        page = self.open_page()
        buttons = [b.text() for b in page.findChildren(QPushButton)]
        self.assertNotIn("CARLA 라이브 연결", buttons)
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

    def open_page(self):
        page = monitor.MonitorPage()
        self.addCleanup(page.close)
        self.addCleanup(page.stop_all)
        page.detect_box.setChecked(False)
        page.show()
        return page


if __name__ == "__main__":
    unittest.main()
