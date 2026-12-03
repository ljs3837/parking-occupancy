"""Drive vehicles into configured bays and animate pedestrians along footpaths."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math

from .carla_traffic import RoutePose


@dataclass(frozen=True)
class BayDrive:
    x: float
    y: float
    yaw: float
    side: int
    index: int
    approach: float = 2.8

    def sample(self, seconds):
        # Stagger maneuver phases, speeds and dwell times among the five drivers.
        duration = 10.5 + self.index % 3
        dwell = 13.0 + self.index * 2
        period = 2 * duration + dwell + 6
        elapsed = (seconds + (5.0, 17.5, 29.0, 0.0, 35.0)[self.index]) % period
        if elapsed < duration:
            u, phase = elapsed / duration, "entering"
        elif elapsed < duration + dwell:
            u, phase = 1.0, "parked"
        elif elapsed < 2 * duration + dwell:
            u, phase = 1 - (elapsed - duration - dwell) / duration, "reversing"
        else:
            u, phase = 0.0, "waiting"
        fraction = u * u * (3 - 2 * u)

        radius, inset, approach = 3.8, 2.1, self.approach
        arc = radius * math.pi / 2
        distance = fraction * (approach + arc + inset)
        if distance < approach:
            forward, transverse, heading = -inset - radius, radius + approach - distance, -math.pi / 2
        elif distance <= approach + arc:
            angle = (distance - approach) / radius
            forward = -inset - radius * math.cos(angle)
            transverse = radius * (1 - math.sin(angle))
            heading = angle - math.pi / 2
        else:
            forward, transverse, heading = distance - (approach + arc + inset), 0.0, 0.0
        yaw = math.radians(self.yaw)
        x = self.x + forward * math.cos(yaw) - self.side * transverse * math.sin(yaw)
        y = self.y + forward * math.sin(yaw) + self.side * transverse * math.cos(yaw)
        return RoutePose(x, y, self.yaw + self.side * math.degrees(heading), phase)


@dataclass
class Footpath:
    actor: object
    points: list
    speed: float
    target: int = 1
    step: int = 1

    def control(self, carla):
        location = self.actor.get_location()
        dx, dy = self.points[self.target][0] - location.x, self.points[self.target][1] - location.y
        if math.hypot(dx, dy) < 0.45:
            if self.target in (0, len(self.points) - 1):
                self.step = -self.step
            self.target += self.step
            dx, dy = self.points[self.target][0] - location.x, self.points[self.target][1] - location.y
        distance = math.hypot(dx, dy)
        control = carla.WalkerControl()
        if distance > 0.01:
            control.direction = carla.Vector3D(x=dx / distance, y=dy / distance)
            control.speed = self.speed
        return carla.command.ApplyWalkerControl(self.actor.id, control)


class CourtyardTraffic:
    def __init__(self, client, world, config, cleanup):
        import carla

        from .carla_actors import ParkingTraffic, VEHICLES
        from .carla_neighborhood_scene import bay_centers

        self.carla = carla
        self.client = client
        self.vehicles = ParkingTraffic(client, world, ground_z=config["ground_z"])
        self.telemetry = self.vehicles.telemetry
        self.walkers = []
        owned_ids = []

        def remove_actors():
            if owned_ids:
                client.apply_batch_sync([carla.command.DestroyActor(actor_id) for actor_id in owned_ids], False)

        cleanup.callback(remove_actors)
        library = world.get_blueprint_library()
        bays = list(bay_centers(config))
        for index, (choice, (model, color)) in enumerate(zip(config["moving_bays"], VEHICLES, strict=True)):
            drive = BayDrive(*bays[choice["bay"]], choice["side"], index, choice.get("approach", 2.8))
            bp = library.find(model)
            bp.set_attribute("color", color)
            bp.set_attribute("role_name", f"courtyard_car_{index + 1}")
            origin = self.vehicles.transform(drive.sample(0), 0.30)
            actor = world.try_spawn_actor(bp, origin)
            if actor is None:
                raise RuntimeError(f"Cannot spawn courtyard car {index + 1} at bay {choice['bay']}: {origin.location}")
            owned_ids.append(actor.id)
            actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))
            self.vehicles.cars.append((drive, actor))
            self.telemetry.append(dict(vehicle=index + 1, blueprint=model, actor_id=actor.id,
                                       bay_center=[drive.x, drive.y], distance_m=0.0,
                                       max_position_error_m=0.0, phases=[]))

        for index, bay in enumerate(config.get("parked_bays", [])):
            model, color = VEHICLES[index % len(VEHICLES)]
            bp = library.find(model)
            bp.set_attribute("color", color)
            bp.set_attribute("role_name", f"parked_bay_{bay}")
            x, y, yaw = bays[bay]
            pose = self.vehicles.transform(RoutePose(x, y, yaw, "parked"), 0.30)
            actor = world.spawn_actor(bp, pose)
            owned_ids.append(actor.id)
            actor.apply_control(carla.VehicleControl(brake=1.0, hand_brake=True))

        pedestrians = sorted(library.filter("walker.pedestrian.*"), key=lambda bp: bp.id)
        for index, points in enumerate(config["walker_paths"]):
            bp = pedestrians[(index * 7 + 3) % len(pedestrians)]
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "true")
            if bp.has_attribute("role_name"):
                bp.set_attribute("role_name", f"courtyard_walker_{index + 1}")
            x, y = points[0]
            z = self.vehicles.height(x, y)
            heading = math.degrees(math.atan2(points[1][1] - y, points[1][0] - x))
            origin = carla.Transform(carla.Location(x=x, y=y, z=z + 1.1), carla.Rotation(yaw=heading))
            actor = world.spawn_actor(bp, origin)
            owned_ids.append(actor.id)
            self.walkers.append(Footpath(actor, points, 1.1 + 0.12 * index))

    def calibrate(self):
        self.vehicles.calibrate()

    def move(self, seconds, *, repeat=False):
        poses = [drive.sample(seconds) for drive, _ in self.vehicles.cars]
        self.vehicles.apply_poses(poses)
        commands = [walker.control(self.carla) for walker in self.walkers]
        for result in self.client.apply_batch_sync(commands, False):
            if result.has_error():
                raise RuntimeError(result.error)
        return poses

    def observe(self, frame, seconds, poses):
        self.vehicles.observe(frame, seconds, poses)


@contextmanager
def neighborhood_traffic(client, world, config):
    with ExitStack() as cleanup:
        yield CourtyardTraffic(client, world, config, cleanup)
