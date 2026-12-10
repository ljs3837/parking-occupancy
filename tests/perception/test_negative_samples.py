import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from parking.app.annotator import io as annotation_io
from parking.training import prepare


class NegativeSampleTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.data = root / "data"
        self.runs = root / "runs"
        self.enterContext(patch.object(prepare, "DATA_DIR", self.data))
        self.enterContext(patch.object(prepare, "RUNS_DIR", self.runs))
        self.enterContext(patch.object(annotation_io, "DATA_DIR", self.data))
        self.enterContext(patch.object(annotation_io, "ANNOT_DIR", self.data / "annotations"))
        self.background = "Negative Sample/group/background.JPG"
        self.annotated = "Negative Sample/group/annotated.png"
        self.validation = "cctv/test/validation.png"
        self.unlabeled = "rois_gopro/test/unlabeled.png"
        for index, rel in enumerate((self.background, self.annotated, self.validation, self.unlabeled)):
            image = self.data / rel
            image.parent.mkdir(parents=True, exist_ok=True)
            pixels = np.full((32, 48, 3), 30 * index, dtype=np.uint8)
            cv2.imencode(image.suffix.lower(), pixels)[1].tofile(str(image))
        for rel in (self.annotated, self.validation):
            label = (self.data / "annotations" / rel).with_suffix(".json")
            label.parent.mkdir(parents=True, exist_ok=True)
            points = [[0.1, 0.2], [0.8, 0.2], [0.8, 0.7], [0.1, 0.7]]
            label.write_text(json.dumps({"filepath": rel, "polygons": [{"points": points}]}))

    def collect(self, folders):
        return prepare.collect_samples(lambda _: None, folders)

    def test_folder_selection_keeps_positive_annotations_and_ignores_unlabeled_sources(self):
        selected = self.collect({"Negative Sample", "rois_gopro"})
        self.assertCountEqual([sample["rel"] for sample in selected], [self.background, self.annotated])
        by_path = {sample["rel"]: sample for sample in selected}
        self.assertEqual(by_path[self.background]["polygons"], [])
        self.assertEqual(len(by_path[self.annotated]["polygons"]), 1)
        self.assertEqual([sample["rel"] for sample in self.collect({"cctv"})], [self.validation])

    def test_backgrounds_have_empty_paired_train_labels_for_each_task(self):
        samples = self.collect({"Negative Sample", "cctv", "rois_gopro"})
        for task in ("segment", "detect", "obb", "pose"):
            with self.subTest(task=task):
                output = self.runs / task
                prepare.build_yolo_dataset(
                    lambda _: None, samples=samples, output_dir=output, task=task, val_rels={self.validation}
                )
                train_images = list((output / "images/train").glob("*"))
                train_labels = list((output / "labels/train").glob("*.txt"))
                self.assertCountEqual([p.stem for p in train_images], [p.stem for p in train_labels])
                background_labels = [p for p in train_labels if not p.read_bytes() and not p.stem.endswith("_lowq")]
                self.assertEqual(len(background_labels), 1)
                # 배경 사진의 저화질 사본도 빈 라벨이다.
                low_quality = [p for p in train_labels if p.stem.endswith("_lowq")]
                self.assertTrue(low_quality)
                self.assertIn(background_labels[0].stem + "_lowq", [p.stem for p in low_quality])
                self.assertFalse((output / "labels/train" / f"{background_labels[0].stem}_lowq.txt").read_bytes())
                background_stem = background_labels[0].stem
                background_copy = next(image for image in train_images if image.stem == background_stem)
                self.assertEqual(background_copy.read_bytes(), (self.data / self.background).read_bytes())
                self.assertTrue(any(p.read_bytes() for p in train_labels))
                val_labels = list((output / "labels/val").glob("*.txt"))
                self.assertEqual(len(val_labels), 1)
                self.assertTrue(val_labels[0].read_bytes())

    def test_background_does_not_satisfy_pose_positive_requirement(self):
        samples = self.collect({"Negative Sample", "cctv"})
        for exclude, missing_split in ((self.annotated, "train"), (self.validation, "val")):
            with self.subTest(missing_split=missing_split), self.assertRaises(RuntimeError):
                prepare.build_yolo_dataset(
                    lambda _: None,
                    samples=[sample for sample in samples if sample["rel"] != exclude],
                    output_dir=self.runs / missing_split,
                    task="pose",
                    val_rels={self.validation},
                )
