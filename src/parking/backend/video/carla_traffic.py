"""Timed vehicle paths through the center aisle of the existing Town04 parking lot."""

from dataclasses import dataclass
import math


AISLE_X = 285.55
TURN_RADIUS = 4.7
APPROACH = 3.8


@dataclass(frozen=True)
class ParkingRoute:
    bay_x: float
    bay_y: float
    # Four cars move to a second vacant bay. The lead car leaves through the north gate.
    destination: tuple[float, float]
    start: float
    arrival: float
    leave: float
    clear: float
    finish: float


PARKING_ROUTES = (
    ParkingRoute(290.9, -229.53, (280.0, -223.43), 15.0, 25.5, 39.2, 47.5, 60.0),
    ParkingRoute(280.0, -220.23, (290.9, -214.03), 10.5, 20.5, 35.5, 43.0, 56.5),
    ParkingRoute(290.9, -210.73, (280.0, -204.23), 6.5, 17.0, 31.5, 39.0, 51.5),
    ParkingRoute(280.0, -201.03, (290.9, -188.20), 3.0, 13.0, 25.0, 32.5, 46.5),
    ParkingRoute(280.0, -191.53, (260.0, -172.54), 0.0, 10.5, 20.5, 28.0, 60.0),
)

SCENE_SECONDS = max(route.finish for route in PARKING_ROUTES)


@dataclass(frozen=True)
class RoutePose:
    x: float
    y: float
    yaw: float
    phase: str


def _travel_fraction(t, start, end):
    # Zero speed at stops and gear changes, with continuous velocity along the path.
    u = min(1.0, max(0.0, (t - start) / (end - start)))
    return u * u * (3.0 - 2.0 * u)


def _into_bay(bay_x, bay_y, approach, fraction, phase):
    side = 1 if bay_x > AISLE_X else -1
    arc_length = math.pi * TURN_RADIUS / 2
    inset = abs(bay_x - AISLE_X) - TURN_RADIUS
    distance = fraction * (approach + arc_length + inset)
    turn_y = bay_y - TURN_RADIUS
    if distance <= approach:
        return RoutePose(AISLE_X, turn_y - approach + distance, 90.0, phase)
    distance -= approach
    if distance < arc_length:
        angle = distance / TURN_RADIUS
        x = AISLE_X + side * TURN_RADIUS * (1.0 - math.cos(angle))
        y = turn_y + TURN_RADIUS * math.sin(angle)
        return RoutePose(x, y, 90.0 - side * math.degrees(angle), phase)
    x = AISLE_X + side * (TURN_RADIUS + distance - arc_length)
    return RoutePose(x, bay_y, 90.0 - side * 90.0, phase)


def sample_route(route, seconds):
    """Return a vehicle XY position, heading in CARLA degrees, and maneuver phase."""
    if seconds < route.start:
        return _into_bay(route.bay_x, route.bay_y, APPROACH, 0.0, "waiting")
    if seconds < route.arrival:
        progress = _travel_fraction(seconds, route.start, route.arrival)
        return _into_bay(route.bay_x, route.bay_y, APPROACH, progress, "entering")
    if seconds < route.leave:
        return _into_bay(route.bay_x, route.bay_y, 0.0, 1.0, "parked")
    if seconds < route.clear:
        progress = _travel_fraction(seconds, route.leave, route.clear)
        # Retrace the turn with the car still facing its original heading while backing up.
        return _into_bay(route.bay_x, route.bay_y, 0.0, 1.0 - progress, "reversing")
    progress = _travel_fraction(seconds, route.clear, route.finish)
    phase = "departing" if seconds < route.finish else "finished"
    dest_x, dest_y = route.destination
    return _into_bay(dest_x, dest_y, dest_y - route.bay_y, progress, phase)


def sample_loop(route, seconds):
    """Retrace the route from its stopped endpoint so position and heading stay continuous."""
    elapsed = seconds % (2 * SCENE_SECONDS)
    if elapsed <= SCENE_SECONDS:
        return sample_route(route, elapsed)
    pose = sample_route(route, 2 * SCENE_SECONDS - elapsed)
    if pose.phase in ("entering", "departing"):
        phase = "reversing"
    elif pose.phase == "reversing":
        phase = "entering"
    else:
        phase = "parked"
    return RoutePose(pose.x, pose.y, pose.yaw, phase)
