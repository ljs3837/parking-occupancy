import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from parking.app.pages import train
from parking.training import yolo_ft


class TrainingStarterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        cls.app = QApplication.instance() or QApplication([])

    def test_main_and_ranked_weights_are_selectable_for_the_same_two_tasks(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        ranked_segment = root / "1.pt"
        ranked_pose = root / "2.pt"
        main_segment = root / "yolo_m1-pro_12.pt"
        main_segment.touch()
        self.enterContext(patch.object(yolo_ft, "SEGMENT_WEIGHTS", ranked_segment))
        self.enterContext(patch.object(yolo_ft, "POSE_WEIGHTS", ranked_pose))
        self.enterContext(patch.object(train, "list_data_folders", return_value=["cctv"]))
        page = train.TrainPage()
        self.addCleanup(page.close)
        card = page.yolo_card
        self.assertEqual(card.model.count(), 2)
        self.assertEqual(card.params()[2], str(main_segment))
        self.assertTrue(card.btn.isEnabled())

        card.model.setCurrentIndex(1)
        self.assertIn("기본 사전학습", card.model.currentText())
        with patch.object(train.TrainWorker, "start") as start:
            page._start()
        start.assert_called_once_with()
        self.assertEqual(page.worker.model_name, "yolo11s-pose.pt")

        page._set_busy(False)
        ranked_segment.touch()
        ranked_pose.touch()
        card.reload_models()
        self.assertEqual(card.params()[2], str(ranked_pose))
        self.assertEqual(card.model.itemData(0), str(ranked_segment))
