import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parking.app.annotator import io
from parking.training import prepare


class CnrAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.data = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(io, "DATA_DIR", self.data))
        self.enterContext(patch.object(io, "ANNOT_DIR", self.data / "annotations"))
        self.enterContext(patch.object(prepare, "DATA_DIR", self.data))

    def write_camera(self, location, camera, rows):
        """Each row describes a date and one spot in a frame with a repeated basename."""
        image_root = self.data / location
        images = []
        annotations = []
        rels = []
        for image_id, (date, left, category) in enumerate(rows, 1):
            filename = f"camera{camera}/OVERCAST/{date}/same.jpg"
            image = image_root / filename
            image.parent.mkdir(parents=True, exist_ok=True)
            image.touch()
            rels.append(image.relative_to(self.data).as_posix())
            images.append({"id": image_id, "file_name": f"CNRPark-EXT/{filename}", "width": 100, "height": 50})
            coords = [left, 5, left + 10, 5, left + 10, 20, left, 20]
            annotations.append({"image_id": image_id, "category_id": category, "segmentation": [coords]})
        source = image_root.parent / "annotations" / "cnrpark" / f"cnr-camera-{camera}_spots.json"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(json.dumps({"images": images, "annotations": annotations}), encoding="utf-8")
        return rels

    def assert_source_sample(self, rel, train_polygons, left, occupied):
        self.assertTrue(io.has_source_annotation(rel))
        right = round(left + 0.1, 2)
        expected_points = [[left, 0.1], [right, 0.1], [right, 0.4], [left, 0.4]]
        editor_polygons = io.load_annotation(rel)
        self.assertEqual(len(editor_polygons), 1)
        self.assertEqual(len(train_polygons), 1)
        self.assertEqual(editor_polygons[0]["points"], expected_points)
        self.assertEqual(train_polygons[0]["points"], expected_points)
        self.assertEqual(editor_polygons[0]["tags"], ["occupied" if occupied else "empty"])
        self.assertEqual(train_polygons[0]["status"], "occupied" if occupied else "not occupied")
        self.assertEqual(editor_polygons[0]["label"], "parking_space")
        self.assertEqual(train_polygons[0]["label"], "parking_space")

    def test_camera_and_date_disambiguate_identical_basenames_in_subset(self):
        location = "cnrpark_subset/cnrpark"
        first, second = self.write_camera(location, 1, [("2015-11-16", 20, 0), ("2015-11-17", 40, 1)])
        third, = self.write_camera(location, 2, [("2015-11-16", 60, 1)])
        rows = prepare.collect_samples(lambda _: None, {"cnrpark_subset"})
        samples = {row["rel"]: row["polygons"] for row in rows}
        self.assertEqual(set(samples), {first, second, third})
        self.assert_source_sample(first, samples[first], 0.2, False)
        self.assert_source_sample(second, samples[second], 0.4, True)
        self.assert_source_sample(third, samples[third], 0.6, True)
        missing = first.replace("2015-11-16", "2015-12-01")
        self.assertFalse(io.has_source_annotation(missing))
        self.assertEqual(io.load_annotation(missing), [])

    def test_subset_and_original_each_use_their_own_camera_json(self):
        original, = self.write_camera("cnrpark", 1, [("2015-11-16", 10, 0)])
        subset, = self.write_camera("cnrpark_subset/cnrpark", 1, [("2015-11-16", 70, 1)])
        for folder, rel, left, occupied in [
            ("cnrpark", original, 0.1, False),
            ("cnrpark_subset", subset, 0.7, True),
        ]:
            with self.subTest(folder=folder):
                row, = prepare.collect_samples(lambda _: None, {folder})
                self.assertEqual(row["rel"], rel)
                self.assert_source_sample(rel, row["polygons"], left, occupied)

    def test_manual_subset_edit_wins_over_both_original_copies(self):
        self.write_camera("cnrpark", 1, [("2015-11-16", 10, 0)])
        subset, = self.write_camera("cnrpark_subset/cnrpark", 1, [("2015-11-16", 10, 0)])
        edited = [[0.2, 0.1], [0.3, 0.1], [0.3, 0.4], [0.2, 0.4]]
        io.save_annotation(subset, [{"points": edited, "label": "parking_space", "tags": ["occupied"]}])
        row, = prepare.collect_samples(lambda _: None, {"cnrpark", "cnrpark_subset"})
        self.assertEqual(row["rel"], subset)
        self.assert_source_sample(subset, row["polygons"], 0.2, True)

    def test_saving_an_empty_subset_annotation_excludes_the_original_labels(self):
        original, = self.write_camera("cnrpark", 1, [("2015-11-16", 10, 0)])
        subset, = self.write_camera("cnrpark_subset/cnrpark", 1, [("2015-11-16", 10, 0)])
        io.save_annotation(subset, [])
        self.assertEqual(io.load_annotation(subset), [])
        for folders in [{"cnrpark_subset"}, {"cnrpark", "cnrpark_subset"}]:
            with self.subTest(folders=folders):
                self.assertEqual(prepare.collect_samples(lambda _: None, folders), [])
        row, = prepare.collect_samples(lambda _: None, {"cnrpark"})
        self.assertEqual(row["rel"], original)
        self.assert_source_sample(original, row["polygons"], 0.1, False)


if __name__ == "__main__":
    unittest.main()
