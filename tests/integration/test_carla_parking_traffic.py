import itertools
import math
import unittest

from parking.backend.video.carla_traffic import PARKING_ROUTES, sample_loop, sample_route


# Surveyed Town04_Opt cars in the two rows facing the center aisle. The other
# parked rows sit behind these, outside the swept area of the five maneuvers.
PARKED = (
    (279.92, -229.37, 3.81, 1.97),
    (280.02, -187.99, 4.51, 2.01),
    (290.87, -217.34, 3.63, 1.85),
    (290.05, -194.90, 4.60, 1.93),
    (290.80, -207.35, 4.51, 2.01),
)


def footprint(x, y, yaw, length, width):
    angle = math.radians(yaw)
    u = math.cos(angle), math.sin(angle)
    v = -u[1], u[0]
    corners = [(x + a * u[0] + b * v[0], y + a * u[1] + b * v[1])
               for a in (-length / 2, length / 2) for b in (-width / 2, width / 2)]
    return corners, (u, v)


def separate(a, b):
    for x, y in a[1] + b[1]:
        first = [px * x + py * y for px, py in a[0]]
        second = [px * x + py * y for px, py in b[0]]
        if min(second) - max(first) > 0.25 or min(first) - max(second) > 0.25:
            return True
    return False


class ParkingTrafficTests(unittest.TestCase):
    def test_live_loop_retraces_smoothly_with_reverse_gear(self):
        for route in PARKING_ROUTES:
            for boundary in (60, 120):
                left = sample_loop(route, boundary - 1 / 15)
                right = sample_loop(route, boundary + 1 / 15)
                self.assertAlmostEqual(left.x, right.x)
                self.assertAlmostEqual(left.y, right.y)
                self.assertAlmostEqual(left.yaw, right.yaw)
            entered = (route.start + route.arrival) / 2
            self.assertEqual(sample_loop(route, 120 - entered).phase, "reversing")
            reversed_at = (route.leave + route.clear) / 2
            self.assertEqual(sample_loop(route, 120 - reversed_at).phase, "entering")

    def test_each_car_stops_in_its_bay_then_reverses_and_drives_on(self):
        self.assertEqual(len(PARKING_ROUTES), 5)
        for route in PARKING_ROUTES:
            with self.subTest(route=route):
                middle = sample_route(route, (route.arrival + route.leave) / 2)
                self.assertEqual(middle.phase, "parked")
                self.assertAlmostEqual(middle.x, route.bay_x)
                self.assertAlmostEqual(middle.y, route.bay_y)
                self.assertEqual(middle, sample_route(route, route.leave - 0.01))
                t = (route.leave + route.clear) / 2
                p = sample_route(route, t)
                q = sample_route(route, t + 0.05)
                heading = math.radians(p.yaw)
                self.assertLess((q.x - p.x) * math.cos(heading) + (q.y - p.y) * math.sin(heading), 0)
                end = sample_route(route, 60)
                self.assertAlmostEqual(end.x, route.destination[0])
                self.assertAlmostEqual(end.y, route.destination[1])

    def test_all_vehicle_footprints_clear_at_each_recorded_frame(self):
        parked = [footprint(x, y, 0, length, width) for x, y, length, width in PARKED]
        for tick in range(901):
            poses = [sample_route(route, tick / 15) for route in PARKING_ROUTES]
            moving = [footprint(p.x, p.y, p.yaw, 5.2, 2.2) for p in poses]
            for a, b in itertools.chain(itertools.combinations(moving, 2), itertools.product(moving, parked)):
                self.assertTrue(separate(a, b), f"Insufficient clearance at frame {tick}")
