"""Place five CARLA vehicles on surveyed Town04 parking paths and verify their motion."""

from contextlib import ExitStack, contextmanager
from functools import lru_cache
import math

import carla

from .carla_traffic import PARKING_ROUTES, sample_loop, sample_route


VEHICLES = (
    ("vehicle.audi.a2", "190,25,23"),
    ("vehicle.mini.cooper_s", "242,181,22"),
    ("vehicle.citroen.c3", "30,100,195"),
    ("vehicle.nissan.micra", "65,165,97"),
    ("vehicle.seat.leon", "225,222,220"),
)


class ParkingTraffic:
    def __init__(self, client, world, ground_z=0.0):
        self.client = client
        self.world = world
        self.cars = []
        self.previous = {}
        self.light_states = {}
        self.telemetry = []

        @lru_cache(maxsize=4096)
        def ground_at(x, y):
            hits = world.cast_ray(carla.Location(x=x, y=y, z=ground_z + 3), carla.Location(x=x, y=y, z=ground_z - 2))
            asphalt = (carla.CityObjectLabel.Ground, carla.CityObjectLabel.Roads, carla.CityObjectLabel.RoadLines)
            for hit in hits:
                if hit.label in asphalt:
                    return hit.location.z
            # The driveway across the north gate is tagged as sidewalk in Town04.
            for hit in hits:
                if hit.label == carla.CityObjectLabel.Sidewalks:
                    return hit.location.z
            raise RuntimeError(f"Cannot locate the parking surface at ({x}, {y})")

        self.ground_at = ground_at

    def height(self, x, y):
        ix, iy = math.floor(x), math.floor(y)
        dx, dy = x - ix, y - iy
        return sum(self.ground_at(ix + i, iy + j) * wx * wy
                   for i, wx in enumerate((1 - dx, dx)) for j, wy in enumerate((1 - dy, dy)))

    def transform(self, pose, clearance):
        return carla.Transform(carla.Location(x=pose.x, y=pose.y, z=self.height(pose.x, pose.y) + clearance),
                               carla.Rotation(yaw=pose.yaw))

    def spawn(self, cleanup):
        library = self.world.get_blueprint_library()
        for i, (route, (model, color)) in enumerate(zip(PARKING_ROUTES, VEHICLES, strict=True), start=1):
            bp = library.find(model)
            bp.set_attribute("color", color)
            bp.set_attribute("role_name", f"parking_demo_{i}")
            pose = sample_route(route, 0)
            actor = self.world.try_spawn_actor(bp, self.transform(pose, 0.30))
            if actor is None:
                raise RuntimeError(f"Vehicle {i} could not spawn at ({pose.x:.1f}, {pose.y:.1f})")
            cleanup.callback(actor.destroy)
            actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self.cars.append((route, actor))
            self.telemetry.append(dict(vehicle=i, blueprint=model, color_rgb=color, actor_id=actor.id,
                                       bay_center=[route.bay_x, route.bay_y], distance_m=0.0,
                                       max_position_error_m=0.0, phases=[]))

    def calibrate(self):
        self.clearances = []
        for route, actor in self.cars:
            loc = actor.get_location()
            clearance = loc.z - self.height(loc.x, loc.y)
            if not -0.15 < clearance < 0.25:
                raise RuntimeError(f"{actor.type_id} did not settle onto the asphalt ({clearance:.2f} m)")
            self.clearances.append(clearance)
            actor.set_simulate_physics(False)

    def move(self, seconds, *, repeat=False):
        poses = [sample_loop(route, seconds) if repeat else sample_route(route, seconds)
                 for route, _ in self.cars]
        self.apply_poses(poses)
        return poses

    def apply_poses(self, poses):
        commands = []
        for (_, actor), clearance, pose in zip(self.cars, self.clearances, poses, strict=True):
            commands.append(carla.command.ApplyTransform(actor.id, self.transform(pose, clearance)))
            light = carla.VehicleLightState.NONE
            if pose.phase == "reversing":
                light = carla.VehicleLightState.Reverse
            elif pose.phase == "parked":
                light = carla.VehicleLightState.Brake
            if self.light_states.get(actor.id) != light:
                commands.append(carla.command.SetVehicleLightState(actor.id, int(light)))
                self.light_states[actor.id] = light
        for response in self.client.apply_batch_sync(commands, False):
            if response.has_error():
                raise RuntimeError(response.error)

    def observe(self, frame, seconds, poses):
        snapshot = self.world.get_snapshot()
        if snapshot.frame != frame:
            raise RuntimeError(f"Vehicle snapshot {snapshot.frame} differs from camera frame {frame}")
        for (_, actor), pose, log in zip(self.cars, poses, self.telemetry):
            observed = snapshot.find(actor.id)
            if observed is None:
                raise RuntimeError(f"Missing {actor.type_id} from frame {frame}")
            loc = observed.get_transform().location
            xy = (loc.x, loc.y)
            error = math.dist(xy, (pose.x, pose.y))
            if error > 0.20:
                raise RuntimeError(f"{actor.type_id} is {error:.2f} m off its intended path in frame {frame}")
            log["max_position_error_m"] = max(log["max_position_error_m"], round(error, 4))
            log["distance_m"] += math.dist(xy, self.previous.get(actor.id, xy))
            self.previous[actor.id] = xy
            if not log["phases"] or log["phases"][-1]["phase"] != pose.phase:
                log["phases"].append(dict(phase=pose.phase, seconds=round(seconds, 3), frame=frame))


@contextmanager
def parking_traffic(client, world):
    if world.get_map().name.rsplit("/", 1)[-1] != "Town04_Opt":
        raise ValueError("The five parking paths are defined for Town04_Opt")
    with ExitStack() as cleanup:
        traffic = ParkingTraffic(client, world)
        traffic.spawn(cleanup)
        yield traffic
