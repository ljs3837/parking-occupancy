import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from parking.training import prepare

BIG = [[0.10, 0.10], [0.50, 0.10], [0.50, 0.60], [0.10, 0.60]]
SMALL = [[0.70, 0.70], [0.71, 0.70], [0.71, 0.715], [0.70, 0.715]]  # 1280x720 → 640x360에서 6.4x5.4px


def _slot(points, label="parking_space"):
    return {"points": points, "label": label}


class SmallSlotMaskTests(unittest.TestCase):
    def test_short_side_is_measured_at_training_resolution(self):
        side = prepare.slot_short_side(SMALL, 1280, 720, 640)
        self.assertAlmostEqual(side, 0.015 * 360, places=3)

    def test_small_slot_is_grayed_and_removed_big_slot_untouched(self):
        image = np.full((720, 1280, 3), 30, np.uint8)
        out, kept, n = prepare.mask_small_slots(image, [_slot(BIG), _slot(SMALL)], 8, 640)
        self.assertEqual(n, 1)
        self.assertEqual([p["points"] for p in kept], [BIG])
        self.assertTrue((out[int(0.7075 * 720), int(0.705 * 1280)] == prepare.SMALL_SLOT_FILL).all())
        self.assertTrue((out[int(0.3 * 720), int(0.3 * 1280)] == 30).all())
        self.assertTrue((image == 30).all(), "원본 배열은 바뀌지 않아야 한다")

    def test_off_or_no_small_slots_returns_input_unchanged(self):
        image = np.zeros((100, 100, 3), np.uint8)
        polys = [_slot(BIG)]
        for min_px in (0, 1):
            out, kept, n = prepare.mask_small_slots(image, polys, min_px, 640)
            self.assertIs(out, image)
            self.assertIs(kept, polys)
            self.assertEqual(n, 0)

    def test_occlusion_polygons_are_never_masked(self):
        image = np.full((720, 1280, 3), 30, np.uint8)
        out, kept, n = prepare.mask_small_slots(image, [_slot(SMALL, "occlusion")], 8, 640)
        self.assertEqual(n, 0)
        self.assertIs(out, image)

    def test_dataset_masks_train_and_val_and_drops_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_root = root / "runs"
            samples = []
            for i in range(2):
                path = root / f"img{i}.png"
                cv2.imencode(".png", np.full((720, 1280, 3), 30, np.uint8))[1].tofile(str(path))
                samples.append({"rel": f"cctv/x/img{i}.png", "path": path, "polygons": [_slot(BIG), _slot(SMALL)]})
            logs = []
            with patch.object(prepare, "RUNS_DIR", run_root), patch.object(
                prepare, "occlude_slots", lambda image, polygons, seed=42: (image, 0)
            ):
                out = run_root / "ds"
                prepare.build_yolo_dataset(
                    logs.append, samples=samples, output_dir=out, val_rels=[samples[0]["rel"]], min_slot_px=8
                )
            for split in ("train", "val"):
                labels = list((out / "labels" / split).glob("img*_?.txt"))
                self.assertEqual(len(labels), 1)
                self.assertEqual(len(labels[0].read_text().strip().splitlines()), 1)
                image_path = next((out / "images" / split).glob(labels[0].stem + ".png"))
                img = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
                self.assertTrue((img[int(0.7075 * 720), int(0.705 * 1280)] == prepare.SMALL_SLOT_FILL).all())
            lowq = list((out / "labels" / "train").glob("*_lowq.txt"))
            self.assertEqual(len(lowq[0].read_text().strip().splitlines()), 1)
            self.assertTrue(any("작은 칸 제외" in line and "학습 1칸" in line and "검증 1칸" in line for line in logs))
            # 원본 사진 파일은 건드리지 않는다.
            src = cv2.imdecode(np.fromfile(str(samples[0]["path"]), np.uint8), cv2.IMREAD_COLOR)
            self.assertTrue((src == 30).all())


if __name__ == "__main__":
    unittest.main()
