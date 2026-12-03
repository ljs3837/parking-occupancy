"""One simulation driver and one bounded display buffer for the four live cameras."""

from threading import Event, Lock

from PyQt6.QtCore import QThread, pyqtSignal

from parking.perception.live import LiveDetector, draw_detections


def live_frames(stop_event, *, scene="town04", neighborhood=False):
    # Offline surveillance and training also run on PCs without the CARLA client.
    from parking.backend.video.carla import DEFAULT_CONFIG, LARGE_CONFIG, NEIGHBORHOOD_CONFIG, live_frames as open_frames

    configs = {"town04": DEFAULT_CONFIG, "neighborhood": NEIGHBORHOOD_CONFIG, "market": LARGE_CONFIG}
    return open_frames(stop_event, config_path=configs["neighborhood" if neighborhood else scene])


class CarlaLiveWorker(QThread):
    frame_ready = pyqtSignal()

    def __init__(self, frame_source):
        super().__init__()
        self.frame_source = frame_source
        self.stop_event = Event()
        self.error = ""
        self._settings = None
        self._lock = Lock()
        self._latest = None

    def configure(self, detect, detector, *, vehicles=True):
        self._settings = (detect, vehicles, detector.kind, detector.path, detector.label, detector.inference_options()["conf"])

    def take_frame(self):
        with self._lock:
            packet = self._latest
            self._latest = None
        if packet and packet[0] == self._settings:
            return packet[1:]
        return None

    def _render_views(self, detector, settings, views, errors):
        detect, vehicles, kind, _, label, _ = settings
        if not detect:
            return [(image, "인식 표시 꺼짐") for image in views]
        if kind != "occupancy" and not vehicles:
            return [(image, "차량 인식 꺼짐") for image in views]

        combined = [[] for _ in views]
        captions = [[label] for _ in views]
        models = ["occupancy"] if kind == "occupancy" else []
        if vehicles:
            models.append("coco")
        for mode in models:
            if self.stop_event.is_set() or self._settings != settings:
                return None
            name = "주차칸" if mode == "occupancy" else "차량"
            if mode not in errors:
                try:
                    detections = detector.predict_views(views, mode)
                except Exception as exc:
                    errors[mode] = f"{name} 인식 실패 · {exc}"
            if mode in errors:
                for caption in captions:
                    caption.append(errors[mode])
                continue
            for boxes, overlay, caption in zip(detections, combined, captions, strict=True):
                overlay.extend(boxes)
                caption.append(f"{name} {len(boxes)}")
        if not vehicles:
            for caption in captions:
                caption.append("차량 인식 꺼짐")
        return [
            (draw_detections(image, boxes), " · ".join(caption))
            for image, boxes, caption in zip(views, combined, captions, strict=True)
        ]

    def run(self):
        detector = LiveDetector()
        applied = None
        errors = {}
        try:
            with self.frame_source(self.stop_event) as frames:
                for number, views in frames:
                    if self.stop_event.is_set():
                        break
                    if len(views) != 4:
                        raise RuntimeError("CARLA의 같은 프레임에서 CCTV 4대가 모두 필요합니다.")
                    settings = self._settings
                    if settings != applied:
                        _, _, kind, path, label, conf = settings
                        if (kind, path) != (detector.kind, detector.path):
                            detector.use(kind, path, label)
                        detector.set_inference(conf=conf)
                        errors.clear()
                        applied = settings
                    rendered = self._render_views(detector, settings, views, errors)
                    if rendered is not None and self._settings == settings and not self.stop_event.is_set():
                        with self._lock:
                            notify = self._latest is None
                            self._latest = (settings, number, rendered)
                        if notify:
                            self.frame_ready.emit()
        except Exception as exc:
            if not self.stop_event.is_set():
                self.error = str(exc)
