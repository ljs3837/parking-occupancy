"""Private Windows storage for CCTV addresses and fixed parking layouts."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import tempfile
from threading import Lock
from time import sleep
from urllib.parse import urlsplit


_FILE_LOCK = Lock()


def _directory() -> Path:
    override = os.environ.get("PARKING_USER_DATA_DIR")
    if override:
        return Path(override)
    local = os.environ.get("LOCALAPPDATA")
    return (Path(local) if local else Path.home() / "AppData" / "Local") / "ParkingUserApp"


def _encode(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _access(operation, *args, **kwargs):
    # Windows can briefly deny reads or renames while another window replaces the file.
    with _FILE_LOCK:
        for attempt in range(6):
            try:
                return operation(*args, **kwargs)
            except PermissionError:
                if attempt == 5:
                    raise
                sleep(0.01 * (attempt + 1))


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _access(os.replace, temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class _Blob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]


def _protect(data: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise OSError("CCTV 주소 저장에는 Windows 사용자 계정이 필요합니다.")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    blob_pointer = ctypes.POINTER(_Blob)
    description = ctypes.POINTER(wintypes.LPWSTR) if decrypt else wintypes.LPCWSTR
    function.argtypes = [blob_pointer, description, blob_pointer, ctypes.c_void_p,
                         ctypes.c_void_p, wintypes.DWORD, blob_pointer]
    function.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p

    buffer = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = _Blob(len(data), buffer)
    result = _Blob()
    # CRYPTPROTECT_UI_FORBIDDEN; leaving LOCAL_MACHINE unset binds this to the user.
    if not function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)):
        raise OSError("이 Windows 계정에서 저장된 CCTV 주소를 처리할 수 없습니다.")
    try:
        return ctypes.string_at(result.data, result.size)
    finally:
        kernel.LocalFree(result.data)


def _cameras(values) -> dict:
    if not isinstance(values, dict) or any(str(camera) not in {"1", "2", "3", "4"} for camera in values):
        raise ValueError("저장된 CCTV 번호를 확인해 주세요.")
    return {int(camera): value for camera, value in values.items()}


def load_urls() -> dict[int, str]:
    try:
        encrypted = _access((_directory() / "cameras.dpapi").read_bytes)
    except FileNotFoundError:
        return {}
    try:
        urls = _cameras(json.loads(_protect(encrypted, decrypt=True)))
        if any(not isinstance(value, str) for value in urls.values()):
            raise ValueError
        return urls
    except ValueError:
        raise ValueError("저장된 CCTV 주소를 다시 입력해 주세요.") from None


def save_urls(urls: dict[int, str]) -> None:
    path = _directory() / "cameras.dpapi"
    if not urls:
        _access(path.unlink, missing_ok=True)
        return
    cameras = _cameras(urls)
    if any(not isinstance(value, str) for value in cameras.values()):
        raise ValueError("CCTV 주소를 확인해 주세요.")
    _write(path, _protect(_encode(cameras), decrypt=False))


def profile_id(urls: dict[int, str] | None) -> str:
    if urls is None:
        return "carla-town04"
    endpoints = []
    for number, address in sorted(_cameras(urls).items()):
        parts = urlsplit(address.strip())
        endpoints.append((number, parts.scheme, parts.hostname, parts.port, parts.username,
                          parts.path, parts.query, parts.fragment))
    return "cctv-" + hashlib.sha256(_encode(endpoints)).hexdigest()


def _model_name(value: str) -> str:
    if (not isinstance(value, str) or len(value) > 255
            or not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]+\.pt', value, re.IGNORECASE)
            or PureWindowsPath(value).is_reserved()):
        raise ValueError("주차면 모델의 .pt 파일 이름을 확인해 주세요.")
    return value


def load_model_name() -> str | None:
    try:
        value = json.loads(_access((_directory() / "model.json").read_bytes))
        return _model_name(value)
    except (FileNotFoundError, ValueError):
        return None


def save_model_name(model_name: str) -> None:
    _write(_directory() / "model.json", _encode(_model_name(model_name)))


def _profile_name(profile: str) -> str:
    if not isinstance(profile, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", profile):
        raise ValueError("주차장 프로필 이름을 확인해 주세요.")
    return profile


def model_profile_id(source_profile: str, model_name: str) -> str:
    source = _profile_name(source_profile)
    name = _model_name(model_name).casefold()
    # The first release stored its single model's edits under the camera group alone.
    if name == "yolo11s_seg_01.pt":
        return source
    return "model-" + hashlib.sha256(_encode([source, name])).hexdigest()


def _layout_path(profile: str) -> Path:
    return _directory() / "layouts" / f"layout-{_profile_name(profile)}.json"


def _layouts(values) -> dict[int, list[dict]]:
    cameras = _cameras(values)
    for spaces in cameras.values():
        if not isinstance(spaces, list) or not all(isinstance(space, dict) for space in spaces):
            raise ValueError("저장된 주차면 형식을 확인해 주세요.")
    return cameras


def load_layouts(profile: str) -> dict[int, list[dict]]:
    path = _layout_path(profile)
    try:
        return _layouts(json.loads(_access(path.read_bytes)))
    except (FileNotFoundError, ValueError):
        return {}


def save_layouts(profile: str, layouts: dict[int, list[dict]]) -> None:
    _write(_layout_path(profile), _encode(_layouts(layouts)))
