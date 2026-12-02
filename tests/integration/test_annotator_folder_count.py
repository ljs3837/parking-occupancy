import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from parking.app.annotator import page


class AnnotatorFolderCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        cls.app = QApplication.instance() or QApplication([])

    def test_selecting_subset_counts_images_in_all_camera_folders(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subset = root / "cnrpark_subset"
        for camera, filename in (("camera1", "frame.JPG"), ("camera2", "frame.png")):
            capture = subset / "cnrpark" / camera / "OVERCAST" / "2015-11-16"
            capture.mkdir(parents=True)
            (capture / filename).touch()
        (subset / "selection.json").touch()
        (subset / "folder.jpg").mkdir()
        (root / "outside.jpg").touch()

        self.enterContext(patch.object(page, "DATA_DIR", root))
        self.enterContext(patch.object(page, "ANNOT_DIR", root / "annotations"))
        editor = page.AnnotatorPage()
        self.addCleanup(editor.close)
        index = editor.file_proxy.mapFromSource(editor.fs_model.index(str(subset)))
        self.assertTrue(index.isValid())
        editor.file_tree.setCurrentIndex(index)
        self.assertEqual(editor.file_stats.text(), "cnrpark_subset · 사진 2장")
