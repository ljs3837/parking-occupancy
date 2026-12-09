"""Live sources for the user app. Frame keys are one-based camera numbers."""

from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
import os
import random
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit


def _server_program():
    root = os.environ.get("CARLA_ROOT")
    if not root:
        root = Path(os.environ.get("LOCALAPPDATA", "")) / "CARLA" / "0.9.16"
    program = Path(root) / "CarlaUE4/Binaries/Win64/CarlaUE4-Win64-Shipping.exe"
    if not program.is_file():
        raise RuntimeError("CARLA 0.9.16 설치 폴더를 찾을 수 없습니다. CARLA_ROOT를 설치 경로로 지정해 주세요.")
    return program


def _private_port():
    # CARLA uses consecutive ports for RPC, streaming, and secondary servers.
    for _ in range(64):
        port = random.randrange(26000, 39000, 3)
        try:
            with ExitStack() as reservations:
                for candidate in range(port, port + 3):
                    sock = reservations.enter_context(socket.socket())
                    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                    sock.bind(("0.0.0.0", candidate))
            return port
        except OSError:
            continue
    raise RuntimeError("CARLA 시연 서버에 사용할 빈 포트를 찾을 수 없습니다.")


def _await_server(server, port, stop_event):
    import carla
    import psutil

    process = psutil.Process(server.pid)
    deadline = time.monotonic() + 100
    while not stop_event.is_set():
        if server.poll() is not None:
            raise RuntimeError("시연용 CARLA 서버가 시작 중에 종료되었습니다. GPU 메모리와 설치 상태를 확인해 주세요.")
        if time.monotonic() > deadline:
            raise RuntimeError("CARLA 시작 시간이 초과되었습니다. 다시 연결해 주세요.")
        # Check the actual listener owner before making *any* CARLA RPC.
        # This also covers other apps starting between the port probe and launch.
        listening = any(conn.status == psutil.CONN_LISTEN and conn.laddr.port == port
                        for conn in process.net_connections(kind="tcp4"))
        if listening:
            client = carla.Client("127.0.0.1", port)
            client.set_timeout(1.5)
            try:
                client.get_server_version()
                return True
            except RuntimeError:
                pass
        stop_event.wait(0.35)
    return False


def run_carla(on_frames, on_status, stop_event):
    """Start our own simulator and emit one four-camera BGR batch per world tick."""
    if stop_event.is_set():
        return
    from parking.backend.video.carla import DEFAULT_CONFIG, load_config, open_cameras

    program = _server_program()
    port = _private_port()
    config = load_config(DEFAULT_CONFIG)
    fps = 15
    on_status("시연용 CARLA 서버 시작 중")
    with tempfile.TemporaryDirectory(prefix="parking-user-carla-", ignore_cleanup_errors=True) as runtime:
        args = [str(program), "CarlaUE4", "/Game/Carla/Maps/Town04_Opt", "-RenderOffScreen",
                "-nosound", "-unattended", "-NoSplash", "-quality-level=Low",
                f"-carla-rpc-port={port}", "-SaveToUserDir", f"-UserDir={runtime}",
                f"-abslog={Path(runtime) / 'server.log'}"]
        # Directly own the engine process. The root-level launcher would spawn
        # a separate child that outlives termination of its launcher on Windows.
        with subprocess.Popen(args, cwd=program.parent, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as server:
            try:
                if not _await_server(server, port, stop_event):
                    return
                on_status("주차장 CCTV 4대와 차량 준비 중")
                with open_cameras("127.0.0.1", port, config, fps, moving_cars=True,
                                  stop_event=stop_event, allow_idle_sync=True) as session:
                    index = 0
                    while not stop_event.is_set():
                        started = time.monotonic()
                        frame_id, views = session.read(index / fps, repeat=True)
                        if index == 0:
                            on_status("CARLA CCTV 4대 연결됨")
                        on_frames(frame_id, dict(enumerate(views, start=1)))
                        index += 1
                        stop_event.wait(max(0.0, 1 / fps - (time.monotonic() - started)))
            except Exception:
                if not stop_event.is_set():
                    raise
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()


def camera_urls(urls):
    """Validate up to four network URLs without placing credentials in errors."""
    cameras = {}
    items = urls.items() if isinstance(urls, Mapping) else enumerate(urls, start=1)
    for index, address in items:
        if not isinstance(address, str) or type(index) is not int or not 1 <= index <= 4:
            raise ValueError("CCTV 1~4의 영상 주소를 입력해 주세요.")
        if not address.strip():
            continue
        try:
            parsed = urlsplit(address.strip())
            valid = (parsed.scheme in {"rtsp", "rtsps", "http", "https"}
                     and parsed.hostname and (parsed.port is None or parsed.port != 0))
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"CCTV {index}의 RTSP 또는 HTTP(S) 영상 주소를 확인해 주세요.")
        cameras[index] = address.strip()
    if not cameras:
        raise ValueError("연결할 CCTV 주소를 한 개 이상 입력해 주세요.")
    return cameras


def recordings(root):
    """Find complete four-camera CARLA recordings."""
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        if not folder.is_dir():
            continue
        starts = sorted(folder.glob("*1.mp4"), key=lambda path: (path.name == "CAM01.mp4", path.name))
        for first in starts:
            prefix = first.stem[:-1]
            paths = tuple(folder / f"{prefix}{camera}.mp4" for camera in range(1, 5))
            if all(path.is_file() and path.stat().st_size for path in paths):
                yield (prefix if prefix != "CAM0" else folder.name), paths
                break


def run_recording(paths, on_frames, on_status, stop_event):
    """Play synchronized views in lockstep and loop their shared duration."""
    import cv2

    with ExitStack() as cleanup:
        captures = []
        for camera, path in enumerate(paths, 1):
            capture = cv2.VideoCapture(str(path))
            cleanup.callback(capture.release)
            if not capture.isOpened():
                raise RuntimeError(f"CCTV {camera} 녹화 영상을 열 수 없습니다.")
            captures.append(capture)
        rates = [capture.get(cv2.CAP_PROP_FPS) for capture in captures]
        lengths = [int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) for capture in captures]
        fps = rates[0]
        if fps <= 0 or any(abs(rate - fps) > .01 for rate in rates) or min(lengths) <= 0:
            raise RuntimeError("CCTV 녹화본의 프레임률이 같아야 하며 각 파일에 영상이 있어야 합니다.")
        number = 0
        on_status(f"CCTV 녹화본 {len(captures)}대 동시 재생 · 반복")
        while not stop_event.is_set():
            for _ in range(min(lengths)):
                if stop_event.is_set():
                    return
                start = time.monotonic()
                images = {}
                for camera, capture in enumerate(captures, 1):
                    ok, frame = capture.read()
                    if not ok:
                        raise RuntimeError(f"CCTV {camera} 녹화 프레임을 읽을 수 없습니다.")
                    images[camera] = frame
                number += 1
                on_frames(number, images)
                if stop_event.wait(max(0, 1 / fps - (time.monotonic() - start))):
                    return
            if not all(capture.set(cv2.CAP_PROP_POS_FRAMES, 0) for capture in captures):
                raise RuntimeError("녹화본을 처음부터 다시 재생할 수 없습니다.")


def run_cctv(urls, on_frames, on_status, stop_event):
    """Read each network camera independently; dispatch callbacks on the caller's thread."""
    import av

    cameras = camera_urls(urls)
    stopping = threading.Event()
    lock = threading.Lock()
    latest = {}
    messages = []

    def read_camera(index, address):
        backoff = 1
        previous = ""

        def status(message):
            nonlocal previous
            if previous != message:
                with lock:
                    messages.append(f"CCTV {index} {message}")
                previous = message

        status("연결 중")
        options = {"protocol_whitelist": "rtsp,rtsps,tcp,tls,http,https,udp,rtp,crypto,httpproxy"}
        if urlsplit(address).scheme in {"rtsp", "rtsps"}:
            options["rtsp_transport"] = "tcp"
        while not stopping.is_set():
            try:
                with av.open(address, options=options, timeout=(3.0, 3.0)) as stream:
                    for frame in stream.decode(video=0):
                        if stopping.is_set():
                            return
                        image = frame.to_ndarray(format="bgr24")
                        status("연결됨")
                        with lock:
                            latest[index] = image
                        backoff = 1
            except (av.FFmpegError, OSError, ValueError, IndexError, EOFError):
                pass
            if not stopping.is_set():
                status("재연결 대기")
                stopping.wait(backoff)
                backoff = min(backoff * 2, 8)

    threads = []
    try:
        for index, address in cameras.items():
            thread = threading.Thread(target=read_camera, args=(index, address),
                                      name=f"cctv-{index}", daemon=True)
            thread.start()
            threads.append(thread)
        frame_id = 0
        while not stop_event.wait(0.04):
            with lock:
                batch = latest.copy()
                latest.clear()
                statuses = list(messages)
                messages.clear()
            for message in statuses:
                on_status(message)
            if batch:
                frame_id += 1
                on_frames(frame_id, batch)
    finally:
        stopping.set()
        for thread in threads:
            thread.join()
