import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, Qt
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
        path = self.observe / name
        path.parent.mkdir(parents=True, exist_ok=True)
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
        self.assertEqual(tile.last_image.pixelColor(40, 12).getRgb()[:3], (0, 128, 255))
        self.assertNotEqual(tile.last_image.pixelColor(42, 44).blue(), 220)
        self.assertEqual(page.total_free.text(), "전체 여유 —")
        self.assertTrue(page.detect_box.isChecked())
        before = predict.call_count
        page.vehicle_box.click()
        self.wait_until(lambda: predict.call_count > before and tile.last_image.pixelColor(42, 44).blue() == 220)
        self.assertFalse(page._playing)
        self.assertIs(tile.worker, worker)


    def test_model_change_keeps_confirmed_layout(self):
        locked = self.write_video("1.mp4")
        layouts.save_layout(layouts.stream_id_from_video(locked), [
            {"space_id": "A1", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        other = dict(points=[[60, 5], [75, 5], [75, 15], [60, 15]], label="parking_space", conf=.9,
                     xyxy=(60, 5, 75, 15))
        spaces = self.enterContext(patch.object(self.detector, "predict_spaces", return_value=[other]))
        self.enterContext(patch.object(self.detector, "predict", return_value=[]))
        window = self.open_shell()
        page = window.monitor
        page.play_all()
        self.addCleanup(page.stop_all)
        tile = page.tiles[0]
        self.wait_until(lambda: "확정 · 칸 1" in tile.free_label.text())
        QTest.keyClick(window.model_list, Qt.Key.Key_Down)
        QTest.keyClick(window.model_list, Qt.Key.Key_Up)
        QTest.qWait(300)
        self.wait_until(lambda: "확정 · 칸 1" in tile.free_label.text())
        self.assertTrue(layouts.is_layout_confirmed(locked))
        spaces.assert_not_called()
        self.assertEqual([page.space_list.item(i).text() for i in range(page.space_list.count())], ["A1"])

    def test_vehicle_switch_adds_car_boxes_to_unconfirmed_camera(self):
        self.write_video("1.mp4")
        slot = dict(points=[[12, 20], [52, 20], [52, 50], [12, 50]], label="parking_space", conf=.9,
                    xyxy=(12, 20, 52, 50))
        car = dict(points=None, label="car", conf=.9, xyxy=(58, 35, 75, 52))
        self.enterContext(patch.object(self.detector, "predict_spaces", return_value=[slot]))
        predict = self.enterContext(patch.object(self.detector, "predict", return_value=[car]))
        page = self.open_shell().monitor
        page.play_all()
        self.addCleanup(page.stop_all)
        tile = page.tiles[0]
        car_pixel = lambda: tile.last_image.pixelColor(66, 52).blue() > 150
        self.wait_until(lambda: tile.last_image is not None and car_pixel()
                        and tile.last_image.pixelColor(32, 20).blue() > 150)
        self.assertIn("주차칸 1 · 차량 1", tile.free_label.text())
        page.vehicle_box.click()
        self.wait_until(lambda: "차량 인식 꺼짐" in tile.free_label.text() and not car_pixel())
        self.assertGreater(tile.last_image.pixelColor(32, 20).blue(), 150)
        before = predict.call_count
        QTest.qWait(300)
        self.assertEqual(predict.call_count, before)
        page.vehicle_box.click()
        self.wait_until(car_pixel)

    def test_zoomed_tile_edits_layout_in_place_with_zoom(self):
        video = self.write_video("1.mp4")
        stream_id = layouts.stream_id_from_video(video)
        layouts.save_layout(stream_id, [
            {"space_id": "A1", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        page = self.open_shell().monitor
        tile = page.tiles[0]
        self.assertTrue(tile.edit_btn.isHidden())
        page.toggle_zoom(0)
        self.assertFalse(tile.edit_btn.isHidden())
        tile.edit_btn.click()
        self.assertTrue(tile.editing)
        self.assertIs(tile.view.currentWidget(), tile.editor)
        self.assertFalse(page.count.isEnabled())
        self.assertFalse(page.video_list.isEnabled())
        page.toggle_zoom(0)
        self.assertEqual(page._zoomed, 0)

        editor = tile.editor
        canvas = editor.canvas
        scale = canvas.scale
        canvas.zoom_by(1.25)
        self.assertAlmostEqual(canvas.scale, min(12.0, scale * 1.25))
        self.assertEqual(canvas.names[canvas.polygons[0]["id"]], "A1")
        canvas.polygons[0]["points"][0] = QPointF(.1, .1)
        editor.space_list.setCurrentRow(0)
        editor.name_edit.setText("B7")
        editor._save()

        self.assertFalse(tile.editing)
        self.assertIs(tile.view.currentWidget(), tile.screen)
        # 크게 본 상태에서 편집에 들어갔으면 그대로 크게 남는다.
        self.assertEqual(page._zoomed, 0)
        self.assertTrue(page.count.isEnabled())
        _sid, spaces = layouts.load_layout_for_video(str(video), confirmed_only=True)
        self.assertEqual([space["space_id"] for space in spaces], ["B7"])
        self.assertEqual([round(v, 3) for v in spaces[0]["points"][0]], [.1, .1])
        self.assertEqual([page.space_list.item(i).text() for i in range(page.space_list.count())], ["B7"])

    def test_unchanged_edit_cancels_without_prompt(self):
        video = self.write_video("1.mp4")
        layouts.save_layout(layouts.stream_id_from_video(video), [
            {"space_id": "A1", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        page = self.open_shell().monitor
        page.start_inline_edit(0)
        tile = page.tiles[0]
        self.assertEqual(page._zoomed, 0)
        tile.editor._cancel()
        self.assertFalse(tile.editing)
        self.assertTrue(page.count.isEnabled())
        # 격자에서 바로 편집에 들어갔으면 끝난 뒤 전체 화면으로 돌아간다.
        self.assertIsNone(page._zoomed)
        self.assertTrue(all(not t.isHidden() for t in page.tiles))

    def test_new_slot_in_editor_gets_next_camera_number(self):
        video = self.write_video("1.mp4")
        layouts.save_layout(layouts.stream_id_from_video(video), [
            {"space_id": "1-1", "points": [[.1, .1], [.3, .1], [.3, .3], [.1, .3]]},
            {"space_id": "1-2", "points": [[.5, .5], [.7, .5], [.7, .7], [.5, .7]]},
        ])
        page = self.open_shell().monitor
        self.assertFalse(hasattr(page, "auto_id_btn"))
        page.start_inline_edit(0)
        editor = page.tiles[0].editor
        editor.canvas.mode = "draw"
        editor.canvas.draft = [QPointF(.75, .1), QPointF(.9, .1), QPointF(.9, .3), QPointF(.75, .3)]
        editor.canvas.close_draft()
        names = [space["space_id"] for space in editor.result_spaces()]
        self.assertEqual(sorted(names), ["1-1", "1-2", "1-3"])

    def test_clicking_folder_fills_screens_with_its_videos(self):
        self.write_video("1.mp4")
        folder = [self.write_video(f"lot/{name}.mp4") for name in ("a", "b", "c")]
        page = self.open_shell().monitor
        self.assertEqual(page.count.value(), 4)
        header = next(
            page.video_list.item(i) for i in range(page.video_list.count())
            if page.video_list.item(i).text().startswith("▸ lot")
        )
        page.assign_selected_video(header)
        self.assertEqual(page.count.value(), 3)
        self.assertEqual([tile.path for tile in page.tiles], [str(path) for path in folder])
        self.assertEqual(page.selected_index, 0)

    def test_confirmed_space_names_use_file_name_not_folder(self):
        video = self.write_video("carla/20261202-213602-939944/중앙주차장1.mp4")
        slots = [
            dict(points=[[10, 10], [30, 10], [30, 25], [10, 25]], label="parking_space", conf=.9, xyxy=(10, 10, 30, 25)),
            dict(points=[[40, 30], [60, 30], [60, 50], [40, 50]], label="parking_space", conf=.9, xyxy=(40, 30, 60, 50)),
        ]
        self.enterContext(patch.object(self.detector, "predict_spaces", return_value=slots))
        self.enterContext(patch.object(self.detector, "unload_space_model"))
        self.detector.use("occupancy", str(self.preferred), "1.pt")
        _sid, _path, count = monitor.capture_layout_from_video(str(video))
        self.assertEqual(count, 2)
        _sid, spaces = layouts.load_layout_for_video(str(video), confirmed_only=True)
        self.assertEqual([space["space_id"] for space in spaces], ["중앙주차장1-1", "중앙주차장1-2"])

    def test_delete_all_spaces_asks_first(self):
        video = self.write_video("1.mp4")
        layouts.save_layout(layouts.stream_id_from_video(video), [
            {"space_id": "1-1", "points": [[.1, .1], [.3, .1], [.3, .3], [.1, .3]]},
            {"space_id": "1-2", "points": [[.5, .5], [.7, .5], [.7, .7], [.5, .7]]},
        ])
        page = self.open_shell().monitor
        self.assertTrue(page.delete_all_btn.isEnabled())
        with patch.object(monitor.QMessageBox, "question", return_value=monitor.QMessageBox.StandardButton.Cancel) as ask:
            page.delete_all_btn.click()
        ask.assert_called_once()
        self.assertTrue(layouts.is_layout_confirmed(video))
        with patch.object(monitor.QMessageBox, "question", return_value=monitor.QMessageBox.StandardButton.Yes):
            page.delete_all_btn.click()
        self.assertFalse(layouts.is_layout_confirmed(video))
        self.assertEqual(page.space_list.count(), 0)
        self.assertFalse(page.delete_all_btn.isEnabled())
        self.assertEqual(page.tiles[0].badge.text(), "미확정")

    def test_space_id_is_written_inside_slot_in_its_own_color(self):
        frame = np.zeros((80, 120, 3), np.uint8)
        view = live.draw_occupancy(frame, [
            {"space_id": "A1", "state": "empty", "points": [[.2, .2], [.8, .2], [.8, .8], [.2, .8]]},
        ])
        b, g, r = live.SPACE_ID_COLOR
        inside = view[24:56, 36:84].astype(int)
        hits = (abs(inside[..., 0] - b) < 30) & (abs(inside[..., 1] - g) < 30) & (abs(inside[..., 2] - r) < 30)
        self.assertGreater(int(hits.sum()), 5)
        self.assertEqual(int(((abs(view[:16].astype(int) - (b, g, r)) < 30).all(axis=2)).sum()), 0)

    def test_korean_space_id_is_drawn_not_question_marks(self):
        frame = np.zeros((80, 160, 3), np.uint8)
        space = {"state": "empty", "points": [[.1, .1], [.9, .1], [.9, .9], [.1, .9]]}
        korean = live.draw_occupancy(frame, [{**space, "space_id": "주차"}])
        marks = live.draw_occupancy(frame, [{**space, "space_id": "??"}])
        self.assertFalse(np.array_equal(korean, marks))
        b, g, r = live.SPACE_ID_COLOR
        hits = (np.abs(korean.astype(int) - (b, g, r)) < 30).all(axis=2)
        self.assertGreater(int(hits.sum()), 5)

    def test_zoomed_tile_wheel_zooms_drags_and_resets(self):
        from PyQt6.QtCore import QPoint, QPointF
        from PyQt6.QtGui import QImage, QMouseEvent, QWheelEvent

        self.write_video("1.mp4")
        page = self.open_shell().monitor
        tile = page.tiles[0]
        image = QImage(400, 200, QImage.Format.Format_RGB888)
        image.fill(0)
        tile._show_frame(0, image, "00:00|")
        screen = tile.screen

        def wheel(up=True):
            pos = QPointF(screen.width() / 2, screen.height() / 2)
            event = QWheelEvent(pos, screen.mapToGlobal(pos), QPoint(), QPoint(0, 120 if up else -120),
                                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                                Qt.ScrollPhase.NoScrollPhase, False)
            QApplication.sendEvent(screen, event)

        wheel()
        self.assertEqual(screen.zoom, 1.0)  # 크게 보기 전에는 확대하지 않는다
        page.toggle_zoom(0)
        wheel()
        wheel()
        self.assertGreater(screen.zoom, 1.5)
        self.assertLess(screen._crop_rect().width(), 400)

        before = QPointF(screen.center)
        start = QPointF(screen.width() / 2, screen.height() / 2)
        for kind, pos, buttons in (
            (QMouseEvent.Type.MouseButtonPress, start, Qt.MouseButton.LeftButton),
            (QMouseEvent.Type.MouseMove, start + QPointF(-60, 0), Qt.MouseButton.LeftButton),
            (QMouseEvent.Type.MouseButtonRelease, start + QPointF(-60, 0), Qt.MouseButton.NoButton),
        ):
            QApplication.sendEvent(screen, QMouseEvent(kind, pos, screen.mapToGlobal(pos), Qt.MouseButton.LeftButton,
                                                       buttons, Qt.KeyboardModifier.NoModifier))
        self.assertGreater(screen.center.x(), before.x())

        page.toggle_zoom(0)
        self.assertEqual(screen.zoom, 1.0)

    def test_selected_space_blinks_on_every_camera_with_same_name(self):
        from PyQt6.QtGui import QImage

        first, second = self.write_video("1.mp4"), self.write_video("2.mp4")
        box = [[.2, .2], [.6, .2], [.6, .7], [.2, .7]]
        other = [[.65, .2], [.9, .2], [.9, .7], [.65, .7]]
        layouts.save_layout(layouts.stream_id_from_video(first),
                            [{"space_id": "1-1", "points": other}, {"space_id": "A-7", "points": box}])
        layouts.save_layout(layouts.stream_id_from_video(second),
                            [{"space_id": "A-7", "points": box}, {"space_id": "2-2", "points": other}])
        page = self.open_shell().monitor
        screens = [page.tiles[0].screen, page.tiles[1].screen]
        self.assertEqual([s.highlight for s in screens], [[], []])  # 자동으로 고른 첫 칸은 깜빡이지 않는다

        page.space_list.setCurrentRow(1)  # CAM01의 A-7
        self.assertEqual([len(s.highlight) for s in screens], [1, 1])
        self.assertTrue(screens[1]._pulse.isActive())

        image = QImage(200, 100, QImage.Format.Format_RGB888)
        image.fill(0)
        page.tiles[1]._show_frame(1, image, "00:00|")
        shot = screens[1].grab().toImage()
        magenta = sum(
            1 for x in range(0, shot.width(), 4) for y in range(0, shot.height(), 4)
            if (c := shot.pixelColor(x, y)).red() > 120 and c.blue() > 120 and c.green() < 120
        )
        self.assertGreater(magenta, 10)

        page.select_tile(1)  # 다른 화면을 골라도 같은 칸을 계속 고른다
        self.assertEqual(page.space_list.currentItem().text(), "A-7")
        self.assertEqual([len(s.highlight) for s in screens], [1, 1])

        page._highlight_space(None)
        self.assertEqual([s.highlight for s in screens], [[], []])
        self.assertFalse(screens[1]._pulse.isActive())

    def test_find_duplicates_button_renames_neighbors_after_asking(self):
        # 바닥의 칸 한 줄을 CAM1은 정면, CAM2는 비스듬히 본다. 사람이 1-1 하나만 맞춰 둔 상태.
        world = [[[0.05 + 0.15 * k, 0.3], [0.17 + 0.15 * k, 0.3], [0.17 + 0.15 * k, 0.7], [0.05 + 0.15 * k, 0.7]]
                 for k in range(5)]
        tilt = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]),
            np.float32([[0.1, 0.2], [0.9, 0.1], [0.95, 0.9], [0.05, 0.8]]),
        )
        tilted = [cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), tilt).reshape(-1, 2).tolist() for p in world]
        first, second = self.write_video("1.mp4"), self.write_video("2.mp4")
        layouts.save_layout(layouts.stream_id_from_video(first),
                            [{"space_id": f"1-{k + 1}", "points": p} for k, p in enumerate(world)])
        names = ["1-1", "2-2", "2-3", "2-4", "2-5"]
        layouts.save_layout(layouts.stream_id_from_video(second),
                            [{"space_id": n, "points": p} for n, p in zip(names, tilted)])
        page = self.open_shell().monitor
        self.assertTrue(page.dup_btn.isEnabled())

        with patch.object(monitor.QMessageBox, "question", return_value=monitor.QMessageBox.StandardButton.Yes) as ask:
            page.dup_btn.click()
            self.wait_until(lambda: page._dup_worker is None and ask.called)

        self.assertIn("2-2 → 1-2", ask.call_args.args[2])
        _sid, spaces = layouts.load_layout_for_video(second, confirmed_only=True)
        self.assertEqual([s["space_id"] for s in spaces], ["1-1", "1-2", "1-3", "1-4", "1-5"])
        self.assertTrue(page.dup_btn.isEnabled())
        self.assertEqual(page.dup_btn.text(), "중복 칸 찾기")


if __name__ == "__main__":
    unittest.main()
