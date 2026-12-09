"""Bounded latest-frame buffers, background acquisition and parking analysis."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, replace
import threading
import time
import hashlib

from profiles import load_layouts, model_profile_id, profile_id, save_layouts
from recognition import DEFAULT_MODEL, ParkingAnalyzer, _clean_layout
from sources import run_carla, run_cctv, run_recording
from ground_map import calibrated_recording


FRAME_TIMEOUT = 5.0


@dataclass(frozen=True)
class Sample:
    number: int
    received: float
    image: object


class Session:
    def __init__(self, urls=None, model_name=DEFAULT_MODEL, *, recording=None):
        self.urls = urls
        self.recording = recording
        self.ground_config = calibrated_recording(recording)
        self.cameras = tuple(sorted(urls)) if urls is not None else tuple(range(1, (len(recording) if recording else 4) + 1))
        self.source_profile = profile_id(urls)
        if recording:
            identity = "\n".join(str(path.resolve()) for path in recording)
            self.source_profile = "recording-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
        self.model_name = model_name
        self.profile = model_profile_id(self.source_profile, model_name)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.frames = {}
        self.calibration_frames = {}
        self.results = {}
        self.space_ids = {}
        self.commands = deque([("model", (model_name,))])
        self._pending_link_count = 0
        self._ground_preview = None
        self.vehicles = True
        self.source_status = "연결 준비 중"
        self.analysis_status = ""
        self.notice = ""
        self.threads = [threading.Thread(target=fn) for fn in (self._capture, self._analyze)]

    def start(self):
        for thread in self.threads:
            thread.start()

    def stop(self):
        self.stop_event.set()

    def alive(self):
        return any(thread.is_alive() for thread in self.threads)

    def _read_state(self):
        with self.lock:
            return (self.frames.copy(), self.results.copy(), self.source_status,
                    self.analysis_status, self.notice, self.space_ids.copy())

    def snapshot(self):
        return self._read_state()[:5]

    def shared_space_ids(self):
        with self.lock:
            counts = Counter(name for camera_ids in self.space_ids.values() for name in camera_ids)
        return {name for name, count in counts.items() if count > 1}

    def monitor_snapshot(self, now=None):
        """Resolve each spot once from fresh observations, preserving each camera's geometry."""
        frames, results, source, analysis, notice, inventory = self._read_state()
        if now is None:
            now = time.monotonic()
        fresh = {camera: pair for camera, pair in results.items()
                 if camera in frames and now - frames[camera].received < FRAME_TIMEOUT
                 and now - pair[0] < FRAME_TIMEOUT}
        # Known spots remain in the lot total when their last camera goes offline.
        states = {name: "unknown" for names in inventory.values() for name in names}
        for _, result in fresh.values():
            for space in result.spaces:
                key = space["space_id"]
                current = states.setdefault(key, "unknown")
                if current == "unknown" or space["state"] == "occupied":
                    states[key] = space["state"]

        for camera, (stamp, result) in fresh.items():
            if any(s["state"] != states[s["space_id"]] for s in result.spaces):
                spaces = [{**s, "state": states[s["space_id"]]} for s in result.spaces]
                fresh[camera] = (stamp, replace(result, spaces=spaces))
        return frames, fresh, source, analysis, notice, states

    @property
    def link_pending(self):
        with self.lock:
            return self._pending_link_count > 0

    def command(self, action, *args):
        with self.lock:
            if action in ("link_spots", "unlink_spot", "link_ground_map", "confirm_ground_map"):
                self._pending_link_count += 1
                self.notice = {
                    "link_spots": "주차면 연결 저장 중…",
                    "unlink_spot": "주차면 연결 해제 중…",
                    "link_ground_map": "공통 바닥 정렬을 확인하는 중…",
                    "confirm_ground_map": "공통 주차면 번호를 저장하는 중…",
                }[action]
            self.commands.append((action, args))

    def take_ground_preview(self):
        with self.lock:
            preview = self._ground_preview
            self._ground_preview = None
            return preview

    def enable_vehicles(self, enabled):
        with self.lock:
            self.vehicles = enabled
            if not enabled:
                for camera, (stamp, result) in list(self.results.items()):
                    spaces = [{**s, "state": "unknown"} for s in result.spaces]
                    self.results[camera] = (stamp, replace(result, spaces=spaces, vehicles=[]))

    def select_model(self, name):
        with self.lock:
            if name == self.model_name:
                return
            self.profile = model_profile_id(self.source_profile, name)
            self.model_name = name
            self.results.clear()
            self.space_ids.clear()
            self.notice = ""
            self.analysis_status = "주차면 모델 전환 중"
            self.commands.append(("model", (name,)))

    def _on_frames(self, number, images):
        now = time.monotonic()
        with self.lock:
            for camera, image in images.items():
                self.frames[camera] = Sample(number, now, image)
                history = self.calibration_frames.setdefault(camera, deque(maxlen=5))
                if not history or now - history[-1].received >= 2:
                    history.append(self.frames[camera])

    def _on_status(self, message):
        with self.lock:
            self.source_status = message

    def _capture(self):
        try:
            if self.recording:
                run_recording(self.recording, self._on_frames, self._on_status, self.stop_event)
            elif self.urls is None:
                run_carla(self._on_frames, self._on_status, self.stop_event)
            else:
                run_cctv(self.urls, self._on_frames, self._on_status, self.stop_event)
        except Exception as exc:
            if not self.stop_event.is_set():
                self._on_status(f"연결 실패 · {exc}" if self.urls is None else "CCTV 연결에 실패했습니다. 주소를 확인해 주세요.")
        finally:
            self.stop_event.set()

    def _apply_command(self, action, args, analyzer, saved, frames, profile):
        if action in ("link_spots", "unlink_spot"):
            return self._change_link(action, args, analyzer, saved, profile)
        if action == "add_space":
            camera, points = args
            layout = _clean_layout(camera, [*analyzer.layout(camera), {"points": points}])
            save_layouts(profile, saved | {camera: layout})
            analyzer.set_layout(camera, layout)
            saved[camera] = layout
            return f"CCTV {camera}에 주차면 {layout[-1]['space_id']}을 추가했습니다."
        if action == "edit":
            camera, spaces = args
            analyzer.set_layout(camera, spaces)
            saved[camera] = analyzer.layout(camera)
            message = f"CCTV {camera} 주차면을 저장했습니다."
        elif action == "link_ground_map":
            if args:
                requested, originals, images, selected = args
                if (requested != profile or len(selected) < 2
                        or any(analyzer.layout(c) != originals[c] for c in selected)):
                    raise ValueError("주차면 설정이 바뀌었습니다. 기준 주차면을 다시 선택하세요.")
                updated, links, aligned = analyzer.seeded_ground_proposals(selected, images, self.ground_config)
                if not links:
                    return "새로 연결할 주차면이 없습니다. 이미 연결된 번호를 확인해 주세요."
                with self.lock:
                    if self.profile == profile:
                        self._ground_preview = (profile, originals, updated, links, aligned, images)
                return ("기준 칸과 주변 주차면 후보를 찾았습니다." if aligned else
                        "주변 정렬이 불확실해 선택한 기준 칸만 제안합니다.")
            frames = {c: image for c, image in frames.items() if analyzer.layout(c)}
            if len(frames) < 2 or (self.ground_config and len(frames) != 4):
                return "주차면이 표시된 CCTV 영상이 더 필요합니다."
            with self.lock:
                history = {c: [sample.image for sample in samples]
                           for c, samples in self.calibration_frames.items()}
            if not self.ground_config and sum(len(history.get(c, ())) >= 3 for c in frames) < 2:
                return "영상이 충분히 쌓인 뒤 공통 지도 자동 연결을 다시 눌러 주세요."
            updated, links, aligned = analyzer.ground_proposals(frames, history, self.ground_config)
            if not aligned:
                return "공통 바닥 정렬을 검증하지 못했습니다. 영상이 더 쌓인 뒤 다시 시도하거나 클릭으로 연결하세요."
            if not links:
                return "공통 지도로 새로 연결할 주차면이 없습니다."
            originals = {c: analyzer.layout(c) for c in frames}
            with self.lock:
                if self.profile == profile:
                    self._ground_preview = (profile, originals, updated, links, aligned, frames)
            return "공통 주차면 후보를 찾았습니다. 미리보기에서 확인해 주세요."
        elif action == "confirm_ground_map":
            requested, originals, updated, links = args
            if requested != profile or any(analyzer.layout(c) != slots for c, slots in originals.items()):
                raise ValueError("주차면 설정이 바뀌었습니다. 공통 지도 비교를 다시 실행하세요.")
            save_layouts(profile, saved | updated)
            for c, layout in updated.items():
                analyzer.set_layout(c, layout)
            saved.update(updated)
            return f"공통 바닥 좌표로 주차면 연결 {links}건을 저장했습니다."
        elif action == "link":
            if set(frames) != set(self.cameras):
                raise ValueError("모든 CCTV의 영상이 들어오면 같은 주차면을 연결할 수 있습니다.")
            with self.lock:
                history = {c: [sample.image for sample in samples]
                           for c, samples in self.calibration_frames.items()}
            if sum(len(history.get(c, ())) >= 3 for c in frames) < 2:
                return "영상이 충분히 쌓인 뒤 자동 ID 연결을 다시 눌러 주세요."
            links, aligned = analyzer.link_ids(frames, history)
            if not aligned:
                return "자동 정렬을 검증하지 못했습니다. 영상이 더 쌓인 뒤 다시 시도하거나 클릭으로 연결하세요."
            if not links:
                return "새로 연결할 주차면을 찾지 못했습니다. 주차면 편집에서 같은 칸에 같은 번호를 지정할 수 있습니다."
            saved.update({c: analyzer.layout(c) for c in self.cameras if analyzer.has_layout(c)})
            message = f"카메라 간 주차면 {links}건을 연결했습니다. 각 화면에서 번호를 확인해 주세요."
        elif action == "reset":
            analyzer.reset()
            saved.clear()
            message = "현재 영상에서 주차면을 다시 찾습니다."
        else:
            raise ValueError("알 수 없는 요청입니다.")
        save_layouts(profile, saved)
        return message

    def _change_link(self, action, args, analyzer, saved, profile):
        if action == "link_spots":
            selected = args
            if not 2 <= len(selected) <= 4 or len({c for c, _ in selected}) != len(selected):
                raise ValueError("서로 다른 CCTV에서 주차면을 2~4개 선택하세요.")
            target = selected[0][1]
        else:
            camera, source = args
            selected = ((camera, source),)

        layouts = {c: analyzer.layout(c) for c in set(self.cameras).union(saved) if analyzer.has_layout(c)}
        names = {c: {s["space_id"] for s in layout} for c, layout in layouts.items()}
        with self.lock:
            if self.profile != profile:
                raise ValueError("주차면 모델이 변경되었습니다. 현재 화면에서 다시 선택하세요.")
            now = time.monotonic()
            for c, identifier in selected:
                sample = self.frames.get(c)
                pair = self.results.get(c)
                if sample is None or pair is None or now - min(sample.received, pair[0]) >= FRAME_TIMEOUT:
                    raise ValueError(f"CCTV {c}의 최신 영상과 주차면이 표시되면 다시 선택하세요.")
                if identifier not in names.get(c, ()) or not any(s["space_id"] == identifier for s in pair[1].spaces):
                    raise ValueError(f"CCTV {c}의 주차면 번호가 변경되었습니다. 다시 선택하세요.")

        if action == "link_spots":
            identifiers = {identifier for _, identifier in selected}
            if len(identifiers) == 1:
                return f"선택한 주차면은 이미 {target} 한 자리로 연결되어 있습니다."
            conflicts = sorted(c for c, ids in names.items() if len(ids & identifiers) > 1)
            if conflicts:
                cameras = ", ".join(str(c) for c in conflicts)
                raise ValueError(f"CCTV {cameras}에 서로 다른 칸이 있어 연결할 수 없습니다.")
            replaced = identifiers - {target}
            changed = {c for c, ids in names.items() if ids & replaced}
            affected = {c for c, ids in names.items() if ids & identifiers}
            message = f"CCTV {len(affected)}대의 주차면을 연결했습니다. 공통 번호는 {target}입니다."
        else:
            source_members = {c for c, ids in names.items() if source in ids}
            replaced = {source}
            if len(source_members) < 2:
                return f"다른 CCTV와 연결된 자리가 아닙니다. 현재 번호는 {source}입니다."
            allocated = set().union(*names.values())
            number = 1
            while f"C{camera}-{number:02d}" in allocated:
                number += 1
            target = f"C{camera}-{number:02d}"
            changed = {camera}
            affected = source_members
            message = f"CCTV {camera}의 연결을 해제했습니다. 이 화면의 새 번호는 {target}입니다."

        for c in changed:
            for space in layouts[c]:
                if space["space_id"] in replaced:
                    space["space_id"] = target

        # Pin both groups' camera geometry, including auto-detected and offline
        # members. Copies are committed to disk before changing the live analyzer.
        updates = {c: layouts[c] for c in affected}
        save_layouts(profile, saved | updates)
        saved.update(updates)
        for c in changed:
            analyzer.set_layout(c, layouts[c])
        return message

    def _load_model(self, name, profile):
        analyzer = ParkingAnalyzer(name)
        saved = load_layouts(profile)
        for camera, spaces in list(saved.items()):
            try:
                analyzer.set_layout(camera, spaces)
            except (TypeError, ValueError, KeyError):
                saved.pop(camera)
                with self.lock:
                    self.notice = f"CCTV {camera}의 저장된 주차면을 읽지 못해 다시 찾습니다."
        return analyzer, saved

    def _analyze(self):
        active_name = None
        analyzer = None
        active_profile = None
        saved = {}
        previous = {}
        retry_at = 0.0
        while True:
            now = time.monotonic()
            with self.lock:
                fresh = {c: s for c, s in self.frames.items() if now - s.received < FRAME_TIMEOUT}
                pending = list(self.commands)
                self.commands.clear()
                vehicles = self.vehicles

            for action, args in pending:
                try:
                    if action == "model":
                        active_name, = args
                        active_profile = model_profile_id(self.source_profile, active_name)
                        analyzer = None
                        analyzer, saved = self._load_model(active_name, active_profile)
                        with self.lock:
                            if self.model_name == active_name:
                                self.analysis_status = "영상에서 주차면 확인 대기"
                        message = ""
                    elif analyzer is not None:
                        message = self._apply_command(action, args, analyzer, saved,
                                                      {c: s.image for c, s in fresh.items()}, active_profile)
                    else:
                        message = "주차면 모델을 먼저 선택해 주세요."
                except Exception as exc:
                    if action == "model":
                        message = f"주차면 모델을 열 수 없습니다. {exc}"
                        with self.lock:
                            if self.model_name == active_name:
                                self.analysis_status = "다른 주차면 모델을 선택해 주세요."
                    else:
                        message = f"주차면 설정 확인 · {exc}"
                with self.lock:
                    if message:
                        self.notice = message
                    if self.model_name == active_name and analyzer is not None:
                        self.space_ids = {c: tuple(s["space_id"] for s in analyzer.layout(c))
                                          for c in self.cameras if analyzer.has_layout(c)}
                    if action in ("link_spots", "unlink_spot", "confirm_ground_map"):
                        # The click commands only rename polygons. Keep the same
                        # observations available even when no new frame has arrived.
                        for c, (stamp, result) in list(self.results.items()):
                            names = self.space_ids.get(c, ())
                            if len(names) != len(result.spaces):
                                self.results.pop(c)
                            elif any(name != s["space_id"] for name, s in zip(names, result.spaces)):
                                spaces = [{**s, "space_id": name} for name, s in zip(names, result.spaces)]
                                self.results[c] = (stamp, replace(result, spaces=spaces))
                        self._pending_link_count -= 1
                    elif action == "link_ground_map":
                        self._pending_link_count -= 1
                    else:
                        self.results.clear()
                previous.clear()
                retry_at = 0

            # Commit any edits accepted by the dialog before a disconnect/close.
            if self.stop_event.is_set():
                with self.lock:
                    if not self.commands:
                        return
                continue

            batch = {c: s for c, s in fresh.items() if previous.get(c) != (vehicles, s.number)}
            if analyzer is not None and batch and now >= retry_at:
                with self.lock:
                    if not self.results:
                        self.analysis_status = "주차면과 차량 확인 중" if vehicles else "주차면 확인 중"
                try:
                    outputs = analyzer.analyze({c: s.image for c, s in batch.items()}, vehicles=vehicles)
                    with self.lock:
                        if self.vehicles == vehicles and self.model_name == active_name:
                            self.results.update({c: (batch[c].received, result) for c, result in outputs.items()})
                            self.space_ids.update({c: tuple(s["space_id"] for s in result.spaces)
                                                   for c, result in outputs.items()})
                            self.analysis_status = "주차 현황 추정 중" if vehicles else "차량 인식 꺼짐"
                    previous.update({c: (vehicles, s.number) for c, s in batch.items()})
                except Exception as exc:
                    with self.lock:
                        self.results.clear()
                        self.analysis_status = f"인식 재시도 대기 · {exc}"
                    retry_at = time.monotonic() + 5
            self.stop_event.wait(0.24 if batch else 0.08)
