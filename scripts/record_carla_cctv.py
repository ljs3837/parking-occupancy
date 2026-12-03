"""Record four synchronized fixed cameras in a CARLA parking lot, or watch live."""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from parking.backend.video.carla import DEFAULT_CONFIG, NAMES, SIZE, load_config, open_cameras

WINDOW = "CARLA 주차장 · CCTV 4대 실시간"


def mosaic(views):
    tiles = []
    for name, view in zip(NAMES, views):
        tile = cv2.resize(view, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (8, 8), (94, 38), (28, 28, 28), -1)
        cv2.putText(tile, name, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack((np.hstack(tiles[:2]), np.hstack(tiles[2:])))


def watch(camera, fps):
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtWidgets import QApplication, QLabel

    class LiveWindow(QLabel):
        def keyPressEvent(self, event):
            if event.key() in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
                self.close()
            else:
                super().keyPressEvent(event)

    app = QApplication([])
    window = LiveWindow()
    window.setAlignment(Qt.AlignmentFlag.AlignCenter)
    window.setStyleSheet("background: black;")
    window.resize(1280, 720)
    window.setWindowTitle(WINDOW)
    window.show()
    index = 0
    while window.isVisible():
        started = time.monotonic()
        frame, views = camera.read(index / fps, repeat=True)
        grid = mosaic(views)
        image = QImage(grid.data, grid.shape[1], grid.shape[0], grid.strides[0], QImage.Format.Format_BGR888)
        window.setPixmap(QPixmap.fromImage(image).scaled(window.size(), Qt.AspectRatioMode.KeepAspectRatio))
        app.processEvents()
        if index == 0:
            print(f"LIVE_READY frame={frame}", flush=True)
        index += 1
        time.sleep(max(0, 1 / fps - (time.monotonic() - started)))


def verify_recording(path, count, fps):
    cap = cv2.VideoCapture(str(path))
    try:
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != count or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise RuntimeError(f"Incorrect frame count or playback rate in {path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
        ok, last = cap.read()
        if not ok or (last.shape[1], last.shape[0]) != SIZE:
            raise RuntimeError(f"Cannot decode the final video frame in {path}")
    finally:
        cap.release()


def record(camera, config, fps, count):
    traffic = camera.traffic
    market = config.get("scenario") == "market"
    video_names = tuple(
        f"대형시장주차장{i}.mp4" if market else f"{cam}.mp4" for i, cam in enumerate(NAMES, start=1)
    )
    with_mosaic = traffic is not None and not market
    outputs = (*video_names, "CCTV_4view.mp4") if with_mosaic else video_names
    name = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = ROOT / "data" / "observe" / "carla" / name
    staging = ROOT / "outputs"
    staging.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging, prefix="carla-cctv-") as temp:
        session = Path(temp) / name
        session.mkdir()
        with ExitStack() as files:
            writers = []
            for filename in outputs:
                writer = cv2.VideoWriter(str(session / filename), cv2.VideoWriter_fourcc(*"mp4v"), fps, SIZE)
                files.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError(f"Cannot open MP4 writer for {filename}")
                writers.append(writer)
            first = None
            for index in range(count):
                seconds = index / fps
                frame, views = camera.read(seconds)
                if with_mosaic:
                    views = [*views, mosaic(views)]
                if index == 0:
                    first = frame
                    if not market:
                        ok, preview = cv2.imencode(".jpg", views[-1] if with_mosaic else mosaic(views))
                        if not ok:
                            raise RuntimeError("Cannot encode the four-camera preview")
                        (session / "preview.jpg").write_bytes(preview.tobytes())
                if frame != first + index:
                    raise RuntimeError(f"Unexpected simulation tick {frame}; check for another ticking client")
                for writer, view in zip(writers, views, strict=True):
                    writer.write(view)
        for filename in outputs:
            verify_recording(session / filename, count, fps)
        manifest = dict(config, carla_version=camera.version, width=SIZE[0], height=SIZE[1], fps=fps,
                        frames=count, first_frame=first, last_frame=frame)
        if market:
            manifest["videos"] = dict(zip(NAMES, video_names, strict=True))
        if traffic:
            manifest["vehicles"] = traffic.telemetry
        if with_mosaic:
            manifest.update(scenario="five_parking_vehicles", mosaic="CCTV_4view.mp4")
        (session / "session.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        dest.parent.mkdir(parents=True, exist_ok=True)
        session.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seconds", type=float, help="Recording duration (10 s, or 60 s with parking traffic)")
    parser.add_argument("--live", action="store_true", help="Watch a live four-camera window until Esc or Q")
    parser.add_argument("--parking-traffic", action="store_true", help="Enable the configured parking maneuvers for this scene")
    args = parser.parse_args()
    seconds = args.seconds if args.seconds is not None else (60 if args.parking_traffic else 10)
    if not 10 <= args.fps <= 100 or not math.isfinite(seconds) or seconds <= 0:
        parser.error("Use 10–100 fps and a positive finite duration")
    config = load_config(args.config)
    with open_cameras(args.host, args.port, config, args.fps, moving_cars=args.parking_traffic,
                      allow_idle_sync=True) as camera:
        print(f"{config['map']}: four RGB cameras ready", flush=True)
        if args.live:
            watch(camera, args.fps)
        else:
            print(record(camera, config, args.fps, max(1, round(seconds * args.fps))), flush=True)


if __name__ == "__main__":
    main()
