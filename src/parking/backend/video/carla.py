"""Synchronized four-camera source shared by the monitor and CARLA recorder."""

from contextlib import closing, contextmanager, ExitStack
from dataclasses import dataclass
from itertools import count
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Queue
import tempfile
import time

import cv2
import numpy as np
from PyQt6.QtCore import QLockFile

from parking.app.paths import ROOT


NAMES = ("CAM01", "CAM02", "CAM03", "CAM04")
SIZE = (1280, 720)
DEFAULT_CONFIG = ROOT / "configs/carla_town04_cctv.json"
NEIGHBORHOOD_CONFIG = ROOT / "configs/carla_neighborhood_cctv.json"
LARGE_CONFIG = ROOT / "configs/carla_large_cctv.json"
RPC_TIMEOUT = 5.0


class _Stopped(Exception):
    """A live viewer released its source while it was starting or waiting for images."""


def _check_stop(event):
    if event is not None and event.is_set():
        raise _Stopped


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if [cam["name"] for cam in config["cameras"]] != list(NAMES):
        raise ValueError("The rig requires CAM01 through CAM04 in order")
    if not config["map"] or not 0 < config["horizontal_fov"] < 180:
        raise ValueError("Specify a map and a horizontal field of view between 0 and 180 degrees")
    for cam in config["cameras"]:
        for key in ("location", "look_at"):
            point = cam[key]
            if len(point) != 3 or not all(math.isfinite(n) for n in point):
                raise ValueError(f"{cam['name']} requires a finite XYZ {key}")
        if cam["location"] == cam["look_at"]:
            raise ValueError(f"{cam['name']} is located at its look-at target")
    return config


def camera_transform(carla, cam):
    x, y, z = cam["location"]
    dx, dy, dz = (b - a for a, b in zip(cam["location"], cam["look_at"]))
    return carla.Transform(
        carla.Location(x=x, y=y, z=z),
        carla.Rotation(pitch=math.degrees(math.atan2(dz, math.hypot(dx, dy))),
                       yaw=math.degrees(math.atan2(dy, dx))),
    )


@contextmanager
def _driver_lock(host, port):
    # The port identifies the server. A recorder and a live viewer must not both advance it.
    host = host.lower()
    if host in ("127.0.0.1", "::1", "localhost"):
        host = "localhost"
    endpoint = hashlib.sha256(f"{host}:{port}".encode()).hexdigest()[:24]
    lock = QLockFile(str(Path(tempfile.gettempdir()) / f"parking-carla-{endpoint}.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError("이 CARLA 서버를 다른 라이브 창 또는 녹화가 사용 중입니다.")
    try:
        yield
    finally:
        lock.unlock()


@contextmanager
def camera_rig(carla, client, config, fps, stop_event=None, *, allow_idle_sync=False):
    world = client.get_world()
    synchronous = world.get_settings().synchronous_mode
    busy = "CARLA 서버가 이미 동기 모드입니다. 다른 시뮬레이션의 연결을 먼저 해제하세요."
    if synchronous:
        if not allow_idle_sync:
            raise RuntimeError(busy)
        # An explicitly invoked recorder may take over an empty world waiting for its first driver.
        try:
            world.wait_for_tick(2.0)
        except RuntimeError:
            if world.get_snapshot().frame == 0:
                world.tick(RPC_TIMEOUT)
        else:
            raise RuntimeError(busy)
    # A freshly connected client can see frame 0 and an empty actor list until its first snapshot.
    elif world.get_snapshot().frame == 0:
        world.wait_for_tick(RPC_TIMEOUT)
    actors = world.get_actors()
    if any(a.attributes.get("role_name") in NAMES for a in actors.filter("sensor.camera.rgb")):
        raise RuntimeError("다른 CARLA CCTV 연결이 남아 있습니다. 기존 연결을 먼저 해제하세요.")
    other_actors = any(len(actors.filter(pattern)) for pattern in ("vehicle.*", "walker.*", "sensor.*"))
    if synchronous and other_actors:
        raise RuntimeError(busy)
    current = world.get_map().name
    target = config["map"]
    if current.rsplit("/", 1)[-1] != target.rsplit("/", 1)[-1]:
        if other_actors:
            raise RuntimeError("현재 맵에서 다른 차량이나 센서가 실행 중이어서 주차장 맵을 열 수 없습니다.")
        if not any(m.rsplit("/", 1)[-1] == target.rsplit("/", 1)[-1] for m in client.get_available_maps()):
            raise RuntimeError(f"Map unavailable on this CARLA server: {target}")
        _check_stop(stop_event)
        # The initial map load can be much slower than an RPC on the running world.
        client.set_timeout(30.0)
        try:
            world = client.load_world(target)
        finally:
            client.set_timeout(RPC_TIMEOUT)
    with ExitStack() as cleanup:
        _check_stop(stop_event)
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.no_rendering_mode = False
        settings.fixed_delta_seconds = 1 / fps
        cleanup.callback(world.apply_settings, original, RPC_TIMEOUT)
        world.apply_settings(settings, RPC_TIMEOUT)
        spectator = world.get_spectator()
        cleanup.callback(spectator.set_transform, spectator.get_transform())
        spectator.set_transform(camera_transform(carla, config["cameras"][0]))
        blueprint = world.get_blueprint_library().find("sensor.camera.rgb")
        blueprint.set_attribute("image_size_x", str(SIZE[0]))
        blueprint.set_attribute("image_size_y", str(SIZE[1]))
        blueprint.set_attribute("fov", str(config["horizontal_fov"]))
        queues = []
        sensor_ids = []

        def destroy_sensors():
            # At startup the client might not have seen the first snapshot of
            # a new sensor yet. The server can still destroy it by actor ID.
            if sensor_ids:
                client.apply_batch_sync([carla.command.DestroyActor(i) for i in sensor_ids], False)

        cleanup.callback(destroy_sensors)
        for cam in config["cameras"]:
            _check_stop(stop_event)
            blueprint.set_attribute("role_name", cam["name"])
            sensor = world.spawn_actor(blueprint, camera_transform(carla, cam))
            sensor_ids.append(sensor.id)
            queue = Queue()
            sensor.listen(queue.put)
            cleanup.callback(sensor.stop)
            queues.append(queue)
        yield world, queues


def next_frames(world, queues, stop_event=None, timeout=RPC_TIMEOUT):
    _check_stop(stop_event)
    frame = world.tick(timeout)
    deadline = time.monotonic() + timeout
    views = []
    for name, queue in zip(NAMES, queues, strict=True):
        while True:
            _check_stop(stop_event)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"{name}: CARLA 프레임 {frame} 수신 시간이 초과되었습니다.")
            try:
                image = queue.get(timeout=min(0.1, remaining))
            except Empty:
                continue
            if image.frame > frame:
                raise RuntimeError(f"{name} skipped CARLA frame {frame}, received {image.frame}")
            if image.frame == frame:
                break
        bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
        views.append(cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR))
    return frame, views


@dataclass
class CameraSession:
    world: object
    queues: list
    version: str
    traffic: object
    stop_event: object
    last_frame: int | None = None

    def read(self, seconds, *, repeat=False):
        _check_stop(self.stop_event)
        poses = self.traffic.move(seconds, repeat=repeat) if self.traffic else None
        frame, views = next_frames(self.world, self.queues, self.stop_event)
        if self.last_frame is not None and frame != self.last_frame + 1:
            raise RuntimeError("다른 클라이언트가 CARLA 시간을 진행시켜 프레임 동기화가 끊겼습니다.")
        self.last_frame = frame
        if self.traffic and not repeat:
            self.traffic.observe(frame, seconds, poses)
        return frame, views


@contextmanager
def open_cameras(host, port, config, fps, *, moving_cars=False, stop_event=None, allow_idle_sync=False):
    _check_stop(stop_event)
    if not 10 <= fps <= 100:
        raise ValueError("Use a frame rate between 10 and 100 fps")
    try:
        import carla
    except ImportError as exc:
        raise RuntimeError("CARLA Python 패키지를 설치하세요: python -m pip install carla==0.9.16") from exc
    with ExitStack() as cleanup:
        cleanup.enter_context(_driver_lock(host, port))
        client = carla.Client(host, port)
        client.set_timeout(RPC_TIMEOUT)
        version = client.get_server_version()
        if version != client.get_client_version():
            raise RuntimeError(f"CARLA client {client.get_client_version()} and server {version} must match")
        world, queues = cleanup.enter_context(camera_rig(carla, client, config, fps, stop_event,
                                                         allow_idle_sync=allow_idle_sync))
        traffic = None
        configured_bays = config.get("scenario") in ("neighborhood", "market")
        if config.get("scenario") == "market":
            from .carla_market_scene import open_market_extension
            cleanup.enter_context(open_market_extension(world))
        if configured_bays:
            from .carla_neighborhood_scene import neighborhood_scene
            cleanup.enter_context(neighborhood_scene(client, world, config))
        if moving_cars:
            _check_stop(stop_event)
            if configured_bays:
                from .carla_neighborhood_traffic import neighborhood_traffic
                traffic = cleanup.enter_context(neighborhood_traffic(client, world, config))
            else:
                from .carla_actors import parking_traffic
                traffic = cleanup.enter_context(parking_traffic(client, world))
        for _ in range(fps * (2 if traffic else 1)):
            next_frames(world, queues, stop_event)
        if traffic:
            traffic.calibrate()
        yield CameraSession(world, queues, version, traffic, stop_event)


@contextmanager
def live_frames(stop_event, host="127.0.0.1", port=2000, fps=15, *, config_path=DEFAULT_CONFIG):
    """Yield an iterator of (CARLA frame ID, four BGR arrays); stop_event ends acquisition."""
    def frames():
        try:
            with open_cameras(host, port, load_config(config_path), fps, moving_cars=True,
                              stop_event=stop_event) as session:
                for index in count():
                    started = time.monotonic()
                    yield session.read(index / fps, repeat=True)
                    if stop_event.wait(max(0, 1 / fps - (time.monotonic() - started))):
                        break
        except _Stopped:
            return

    with closing(frames()) as iterator:
        yield iterator
