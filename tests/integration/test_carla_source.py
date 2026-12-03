import json
from pathlib import Path
from queue import Queue
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from uuid import uuid4

import numpy as np

from parking.backend.video import carla as source
from scripts import record_carla_cctv as recorder


def sensor_data(frame, blue):
    return SimpleNamespace(frame=frame, height=1, width=1, raw_data=bytes([blue, 12, 18, 255]))


class CarlaSourceTests(unittest.TestCase):
    def test_all_four_sensor_images_must_match_the_tick(self):
        world = Mock()
        world.tick.return_value = 97
        queues = [Queue() for _ in source.NAMES]
        for i, queue in enumerate(queues):
            queue.put(sensor_data(96, 100))
            queue.put(sensor_data(97, i))
        frame, views = source.next_frames(world, queues)
        self.assertEqual(frame, 97)
        self.assertEqual([v[0, 0].tolist() for v in views], [[i, 12, 18] for i in range(4)])
        queues[0].put(sensor_data(98, 77))
        with self.assertRaisesRegex(RuntimeError, "CAM01"):
            source.next_frames(world, queues)
        with self.assertRaisesRegex(RuntimeError, "CAM01"):
            source.next_frames(world, queues, timeout=0.01)

    def test_exclusive_driver_and_reconnect(self):
        host = uuid4().hex
        with source._driver_lock(host, 2000):
            with self.assertRaises(RuntimeError):
                with source._driver_lock(host, 2000):
                    self.fail("Two tick drivers acquired the same endpoint")
        with source._driver_lock(host, 2000):
            pass

    def test_live_refuses_synchronous_world_before_ticking_or_spawning(self):
        client = Mock()
        world = client.get_world.return_value
        world.get_settings.return_value.synchronous_mode = True
        with self.assertRaisesRegex(RuntimeError, "동기"):
            with source.camera_rig(Mock(), client, {}, 15):
                self.fail("Joined a synchronous world without ownership")
        world.tick.assert_not_called()
        world.spawn_actor.assert_not_called()
        world.apply_settings.assert_not_called()

    def test_failed_start_releases_sensors_before_first_snapshot(self):
        api, client = MagicMock(), MagicMock()
        world = client.get_world.return_value
        config = source.load_config(source.DEFAULT_CONFIG)
        world.get_map.return_value.name = config["map"]
        world.get_settings.return_value.synchronous_mode = False
        sensor = Mock(id=123)
        world.spawn_actor.side_effect = [sensor, RuntimeError("spawn failed")]
        with self.assertRaisesRegex(RuntimeError, "spawn failed"):
            with source.camera_rig(api, client, config, 15):
                self.fail("unreachable")
        api.command.DestroyActor.assert_called_once_with(123)
        client.apply_batch_sync.assert_called_once_with([api.command.DestroyActor.return_value], False)
        sensor.stop.assert_called_once()

    def test_consumer_can_stop_without_leaving_the_session_open(self):
        stop = Event()
        context = MagicMock()
        session = context.__enter__.return_value
        session.read.return_value = (13, [object() for _ in source.NAMES])
        with patch.object(source, "open_cameras", return_value=context):
            with source.live_frames(stop) as frames:
                self.assertEqual(next(frames)[0], 13)
                stop.set()
                self.assertEqual(list(frames), [])
        context.__exit__.assert_called_once()
        session.read.assert_called_once_with(0.0, repeat=True)

    def test_recorder_uses_same_session_and_still_writes_four_mp4s(self):
        camera = Mock(version="0.9.16", traffic=None)
        width, height = source.SIZE
        views = [np.full((height, width, 3), i * 50, dtype=np.uint8) for i in range(4)]
        camera.read.side_effect = [(20, views), (21, views)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(recorder, "ROOT", Path(tmp)):
            path = recorder.record(camera, source.load_config(source.DEFAULT_CONFIG), 15, 2)
            self.assertEqual(sorted(p.stem for p in path.glob("*.mp4")), list(source.NAMES))
            manifest = json.loads((path / "session.json").read_text())
            self.assertEqual((manifest["first_frame"], manifest["last_frame"]), (20, 21))

    def test_market_recorder_writes_only_four_named_cameras_and_their_shared_frame_range(self):
        names = [f"대형시장주차장{i}.mp4" for i in range(1, 5)]
        camera = Mock(version="0.9.16", traffic=SimpleNamespace(telemetry=[{"vehicle": 1}]))
        width, height = source.SIZE
        views = [np.full((height, width, 3), i * 50, dtype=np.uint8) for i in range(4)]
        camera.read.side_effect = [(61, views), (62, views)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(recorder, "ROOT", Path(tmp)):
            path = recorder.record(camera, {"scenario": "market"}, 15, 2)
            self.assertEqual({p.name for p in path.iterdir()}, {*names, "session.json"})
            manifest = json.loads((path / "session.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["scenario"], "market")
            self.assertEqual(manifest["videos"], dict(zip(source.NAMES, names)))
            self.assertEqual((manifest["first_frame"], manifest["last_frame"]), (61, 62))
            self.assertEqual(manifest["vehicles"], camera.traffic.telemetry)
