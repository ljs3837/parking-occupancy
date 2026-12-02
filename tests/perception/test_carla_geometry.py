import unittest

from parking.training.carla_geometry import project_slot


class CarlaProjectionTests(unittest.TestCase):
    # Camera at (2, 3, 2) in the world, looking along +Y.
    inverse_camera = ((0, 1, 0, -3), (-1, 0, 0, 2), (0, 0, 1, -2), (0, 0, 0, 1))
    bay = ((4, 13, 0), (0, 13, 0), (0, 23, 0), (4, 23, 0))

    def project(self, corners, counts):
        return project_slot(corners, self.inverse_camera, 800, 400, 90, counts=counts)

    def test_rotated_translated_camera_and_nonsquare_image(self):
        counts = {}
        points = self.project(self.bay, counts)
        expected = [[0.40, 0.70], [0.60, 0.70], [0.55, 0.60], [0.45, 0.60]]
        for actual, reference in zip(points, expected, strict=True):
            for value, target in zip(actual, reference, strict=True):
                self.assertAlmostEqual(value, target)
        self.assertEqual(self.project(self.bay[::-1], counts), points[::-1])
        self.assertEqual(counts, {"projected": 2})

    def test_skip_any_partial_or_invalid_bay_and_count_once(self):
        counts = {}
        for first, reason in [
            ((4, 2, 0), "near_plane"),     # Behind the camera
            ((4, 3.05, 0), "near_plane"),  # In front, before the near plane
            ((30, 13, 0), "outside_image"),
            (self.bay[1], "degenerate"),   # Two identical corners
            ((float("nan"), 13, 0), "degenerate"),
        ]:
            with self.subTest(first=first):
                self.assertIsNone(self.project((first,) + self.bay[1:], counts))
                self.assertIn(reason, counts)
        self.assertEqual(counts, {"near_plane": 2, "outside_image": 1, "degenerate": 2})

    def test_crossed_corner_order_is_rejected(self):
        a, b, c, d = self.bay
        counts = {}
        self.assertIsNone(self.project((a, c, b, d), counts))
        self.assertEqual(counts, {"degenerate": 1})
