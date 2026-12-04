"""로컬 색인과 공개 주차칸 데이터셋을 YOLO 학습 데이터로 변환."""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from parking.app.annotator.io import flat_points, iter_annotation_sources, polygons_from_annotation
from parking.app.paths import DATA_DIR, IMAGE_EXTS, ROOT
from parking.common.metapklot import CNR_IMAGE_DIRS, CNR_SOURCE, cnr_image_location, read_spot_index, spots_directory
from parking.training.degrade import degrade_cctv
from parking.training.occlusion import occlude_slots

RUNS_DIR = ROOT / "outputs" / "train"
MODELS_DIR = ROOT / "models"
# Mac(MPS)은 HF 전체가 너무 커서 학습이 느림. 구도도 몇 개뿐이라 10%면 충분.
MAC_HF_FRACTION = 0.10


def next_model_path(directory: Path, stem: str) -> Path:
    """이전 가중치는 남기고 stem_01.pt, stem_02.pt 순으로 새 경로를 만든다."""
    directory.mkdir(parents=True, exist_ok=True)
    used = []
    for path in directory.glob(f"{stem}_*.pt"):
        tail = path.stem[len(stem) + 1 :]
        if tail.isdigit():
            used.append(int(tail))
    number = max(used, default=0) + 1
    return directory / f"{stem}_{number:02d}.pt"  # 01, 02 … 이름순 정렬이 번호순과 같도록


SAMPLES_JSON = DATA_DIR / "huggingface" / "hub" / "Voxel51" / "PKLot" / "samples.json"
KAGGLE_ROOT = DATA_DIR / "kaggle"
KAGGLE_DIR = KAGGLE_ROOT / "parking-space-detection"
KAGGLE_XML = KAGGLE_DIR / "annotations.xml"
KAGGLE_IMAGES = KAGGLE_DIR / "images"
YOLO_DATA = RUNS_DIR / "yolo_parking"

OCC_POS = {"occupied"}
OCC_NEG = {"empty", "not occupied"}
# 검증(테스트)은 직접 색인한 두 폴더에서 각각 이 비율만 떼어 쓴다. 나머지는 학습에 쓴다.
VAL_FRACTION = 0.2
VAL_SOURCES = ("cctv/", "rois_gopro/")
# 한 번 정한 검증 목록은 이 파일로 고정한다. 모든 PC·폴더 선택에서 같은 검증셋을 쓴다.
# 다시 뽑으려면 파일을 지우고 학습을 시작한다.
VAL_SPLIT_PATH = ROOT / "configs" / "val_split.json"
# GoPro는 연속 번호 사진이 같은 주차장을 각도만 바꿔 찍은 것이라 번호 10장 단위로 함께 나눈다.
GOPRO_BLOCK = 10
# 검증 사진과 번호가 이만큼 가까운 GoPro 사진은 학습에서도 뺀다(묶음 경계의 같은 장소 방지).
GOPRO_BUFFER = 2
_GOPRO_NUMBER = re.compile(r"GOPR(\d+)", re.IGNORECASE)
# 칸 좌표 하나를 모든 사진이 같이 쓰는 카메라 폴더(cctv_image/<세트>/<카메라>/)는 사진이 수백 장씩
# 같은 장면이라, 학습에는 폴더당 이만큼만 무작위로 뽑아 쓴다. 사진 파일은 지우지 않는다.
CAMERA_SAMPLE_LIMIT = 40
# 실험끼리 점수를 비교할 수 있도록 뽑는 사진을 고정한다.
CAMERA_SAMPLE_SEED = 42


def _gopro_number(rel: str) -> int | None:
    if not rel.startswith("rois_gopro/"):
        return None
    match = _GOPRO_NUMBER.search(Path(rel).name)
    return int(match.group(1)) if match else None


def _val_group(rel: str) -> str:
    """같은 장소 사진은 같은 묶음. cctv는 사진마다 다른 장소, GoPro는 연속 번호 10장."""
    number = _gopro_number(rel)
    return f"rois_gopro/{number // GOPRO_BLOCK}" if number is not None else rel


def make_val_split(rels, fraction: float = VAL_FRACTION) -> list[str]:
    """폴더별로 묶음을 해시 순서로 골라 사진 수 기준 fraction만큼 검증에 둔다. PC와 무관하게 같은 결과."""
    chosen: list[str] = []
    for prefix in VAL_SOURCES:
        source = sorted({rel for rel in rels if rel.startswith(prefix)})
        groups: dict[str, list[str]] = defaultdict(list)
        for rel in source:
            groups[_val_group(rel)].append(rel)
        target = round(len(source) * fraction)
        picked = 0
        for key in sorted(groups, key=lambda name: hashlib.md5(name.encode("utf-8")).hexdigest()):
            if picked >= target:
                break
            chosen.extend(groups[key])
            picked += len(groups[key])
    return sorted(chosen)


def load_val_split(log) -> set[str]:
    """고정 검증 목록을 읽는다. 없으면 로컬 색인 전체(폴더 선택과 무관)로 만들어 저장한다."""
    if VAL_SPLIT_PATH.is_file():
        data = json.loads(VAL_SPLIT_PATH.read_text(encoding="utf-8"))
        return set(data["val"])
    rels = [item["rel"] for item in _load_local_annotations()]
    val = make_val_split(rels)
    VAL_SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_SPLIT_PATH.write_text(
        json.dumps(
            {
                "note": "학습 검증(테스트) 고정 목록. 지우면 다음 학습 때 다시 뽑는다.",
                "fraction": VAL_FRACTION,
                "gopro_block": GOPRO_BLOCK,
                "gopro_buffer": GOPRO_BUFFER,
                "val": val,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"[데이터] 검증 목록 새로 만듦 → {VAL_SPLIT_PATH.relative_to(ROOT)} ({len(val)}장)")
    return set(val)


def _camera_folder(rel: str) -> str | None:
    parts = rel.split("/")
    if parts[0] == "cctv_image" and len(parts) >= 4:
        return "/".join(parts[:-1])
    return None


def limit_camera_repeats(
    rows: list[tuple[str, dict]], limit: int = CAMERA_SAMPLE_LIMIT, seed: int = CAMERA_SAMPLE_SEED
) -> tuple[list[tuple[str, dict]], int]:
    """학습 행에서 같은 카메라 폴더 사진을 폴더당 limit장만 남긴다. 검증 행은 건드리지 않는다."""
    by_camera: dict[str, list[str]] = defaultdict(list)
    for split, sample in rows:
        folder = _camera_folder(str(sample.get("rel") or ""))
        if split == "train" and folder is not None:
            by_camera[folder].append(sample["rel"])
    keep: set[str] = set()
    for folder, rels in by_camera.items():
        rels = sorted(rels)
        if len(rels) > limit:
            rels = random.Random(f"{seed}:{folder}").sample(rels, limit)
        keep.update(rels)
    kept = []
    dropped = 0
    for split, sample in rows:
        if split == "train" and _camera_folder(str(sample.get("rel") or "")) is not None and sample["rel"] not in keep:
            dropped += 1
            continue
        kept.append((split, sample))
    return kept, dropped


def _split_rows(samples: list[dict], val_rels: set[str]) -> tuple[list[tuple[str, dict]], dict[str, int]]:
    """val_rels에 있는 사진만 검증. 검증 GoPro와 번호가 가까운 GoPro는 학습에서도 뺀다."""
    val_numbers = [number for number in map(_gopro_number, val_rels) if number is not None]
    rows: list[tuple[str, dict]] = []
    counts = {"cctv": 0, "rois_gopro": 0, "buffer": 0}
    for sample in samples:
        rel = str(sample.get("rel") or "")
        if rel in val_rels and not sample.get("negative"):
            rows.append(("val", sample))
            source = rel.split("/", 1)[0]
            counts[source] = counts.get(source, 0) + 1
            continue
        number = _gopro_number(rel)
        if number is not None and any(abs(number - other) <= GOPRO_BUFFER for other in val_numbers):
            counts["buffer"] += 1
            continue
        rows.append(("train", sample))
    return rows, counts


def _norm_points(points) -> list[list[float]]:
    return flat_points(points)


def _is_parking_space(polygon: dict) -> bool:
    """가림이 아닌 주차칸 폴리곤만 면 발견 학습에 쓴다. 점유 여부는 보지 않는다."""
    tags = [str(tag).lower() for tag in polygon.get("tags") or []]
    if polygon.get("label") == "occlusion" or "occlusion" in tags:
        return False
    return len(_norm_points(polygon.get("points") or [])) >= 3


def _resolve_image(rel: str) -> tuple[str, Path] | None:
    img = DATA_DIR / rel
    if img.is_file():
        return img.relative_to(DATA_DIR).as_posix(), img
    stem = DATA_DIR / Path(rel).with_suffix("")
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        cand = stem.with_suffix(ext)
        if cand.is_file():
            return cand.relative_to(DATA_DIR).as_posix(), cand
    return None


def _status_of(polygon: dict) -> str:
    if polygon.get("label") == "occlusion" or "occlusion" in polygon.get("tags", []):
        return "unknown"
    for tag in polygon.get("tags") or []:
        name = str(tag).lower()
        if name in OCC_POS:
            return "occupied"
        if name in OCC_NEG:
            return "not occupied"
    return "unknown"


def _item_from_polygons(rel: str, polygons: list[dict]) -> dict | None:
    resolved = _resolve_image(rel)
    if not resolved:
        return None
    rel, img = resolved
    polys = []
    for polygon in polygons:
        if not _is_parking_space(polygon):
            continue
        points = _norm_points(polygon.get("points") or [])
        polys.append(
            {
                "points": points,
                "status": _status_of(polygon),
                "label": polygon.get("label") or "parking_space",
            }
        )
    if not polys:
        return None
    return {"rel": rel, "path": img, "polygons": polys}


def _load_local_annotations() -> list[dict]:
    """우리 색인 JSON → [{path, polygons}]. 공유 폴더는 사진마다 같은 칸을 쓴다."""
    items = []
    for rel, polygons in iter_annotation_sources():
        item = _item_from_polygons(rel, polygons)
        if item:
            items.append(item)
    return items


def _load_huggingface(skip_paths: set[str], log) -> list[dict]:
    """PKLot samples.json에 있는 사진을 빠짐없이 읽는다."""
    if not SAMPLES_JSON.is_file():
        log(f"[데이터] 허깅페이스 samples.json 없음: {SAMPLES_JSON}")
        return []

    log(f"[데이터] 허깅페이스 목록 읽는 중…")
    raw = json.loads(SAMPLES_JSON.read_text(encoding="utf-8"))
    samples = raw["samples"] if isinstance(raw, dict) else raw
    base = SAMPLES_JSON.parent
    items = []
    total = len(samples)
    for index, sample in enumerate(samples, start=1):
        if index == 1 or index % 2000 == 0 or index == total:
            log(f"[데이터] 허깅페이스 확인 {index}/{total}")
        filepath = sample.get("filepath") or ""
        path = base / filepath
        if not path.is_file():
            path = DATA_DIR / filepath
        if not path.is_file() or str(path) in skip_paths:
            continue
        try:
            rel = path.relative_to(DATA_DIR).as_posix()
        except ValueError:
            rel = path.as_posix()
        item = _item_from_polygons(rel, polygons_from_annotation(sample))
        if item:
            items.append(item)
    log(f"[데이터] 허깅페이스 {len(items)}장")
    return items


def _hf_shard_key(sample: dict) -> str:
    rel = str(sample.get("rel") or sample.get("path") or "")
    parts = Path(rel).parts
    for part in parts:
        if part.startswith("data_"):
            return part
    return parts[-2] if len(parts) >= 2 else "all"


def _subsample_huggingface_for_mac(items: list[dict], log, fraction: float = MAC_HF_FRACTION) -> list[dict]:
    """darwin에서만 HF를 fraction만큼 남긴다. Windows/Linux는 그대로."""
    if sys.platform != "darwin" or fraction >= 1.0 or len(items) <= 1:
        return items
    target = max(1, int(round(len(items) * fraction)))
    if target >= len(items):
        return items
    by_shard: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_shard[_hf_shard_key(item)].append(item)
    rng = random.Random(42)
    kept: list[dict] = []
    # 샤드별 비율 유지 후, 모자란 장은 전체에서 보충
    for shard_items in by_shard.values():
        n = max(1, int(round(len(shard_items) * fraction))) if shard_items else 0
        n = min(n, len(shard_items))
        kept.extend(rng.sample(shard_items, n))
    if len(kept) > target:
        kept = rng.sample(kept, target)
    elif len(kept) < target:
        chosen = {id(x) for x in kept}
        rest = [x for x in items if id(x) not in chosen]
        kept.extend(rng.sample(rest, min(target - len(kept), len(rest))))
    log(f"[데이터] Mac: 허깅페이스 {len(items)}장 → {len(kept)}장 ({fraction:.0%} 샘플)")
    return kept


def _polygon_points(raw: str, width: float, height: float) -> list[list[float]]:
    points = []
    for pair in raw.split(";"):
        if "," not in pair:
            continue
        x_text, y_text = pair.split(",", 1)
        try:
            x = float(x_text) / width
            y = float(y_text) / height
        except ValueError:
            continue
        points.append([min(1.0, max(0.0, x)), min(1.0, max(0.0, y))])
    return points


def _parking_polygon(points: list[list[float]]) -> dict | None:
    if len(points) < 3:
        return None
    return {"points": points, "status": "unknown", "label": "parking_space"}


def _sample_item(path: Path, polygons: list[dict], skip_paths: set[str]) -> dict | None:
    polygons = [polygon for polygon in polygons if polygon]
    if not path.is_file() or str(path) in skip_paths or not polygons:
        return None
    try:
        rel = path.relative_to(DATA_DIR).as_posix()
    except ValueError:
        rel = path.as_posix()
    return {"rel": rel, "path": path, "polygons": polygons}


def _load_kaggle_detection(skip_paths: set[str]) -> list[dict]:
    """CVAT XML 폴리곤. 선이 그려진 boxes 이미지는 쓰지 않는다."""
    if not KAGGLE_XML.is_file() or not KAGGLE_IMAGES.is_dir():
        return []
    root = ET.parse(KAGGLE_XML).getroot()
    items = []
    for image in root.iter("image"):
        name = Path(image.get("name") or "").name
        path = KAGGLE_IMAGES / name
        width = float(image.get("width") or 0)
        height = float(image.get("height") or 0)
        if not name or width <= 0 or height <= 0:
            continue
        polygons = []
        for polygon in image.findall("polygon"):
            polygons.append(_parking_polygon(_polygon_points(polygon.get("points") or "", width, height)))
        item = _sample_item(path, polygons, skip_paths)
        if item:
            items.append(item)
    return items


def _load_kaggle_top_view(skip_paths: set[str]) -> list[dict]:
    """탑뷰 JSON의 칸 상자를 네 꼭짓점 폴리곤으로 넣는다."""
    root = KAGGLE_ROOT / "parking-space-top-view"
    if not root.is_dir():
        return []
    from PIL import Image

    items = []
    for path in sorted(root.glob("*.jpg")):
        label_path = path.with_suffix(".json")
        if not label_path.is_file():
            continue
        raw = json.loads(label_path.read_text(encoding="utf-8"))
        with Image.open(path) as image:
            width, height = image.size
        if width <= 0 or height <= 0:
            continue
        polygons = []
        for label in raw.get("labels") or []:
            try:
                x1 = float(label["x1"]) / width
                y1 = float(label["y1"]) / height
                x2 = float(label["x2"]) / width
                y2 = float(label["y2"]) / height
            except (KeyError, TypeError, ValueError):
                continue
            polygons.append(
                _parking_polygon(
                    [
                        [min(1.0, max(0.0, x1)), min(1.0, max(0.0, y1))],
                        [min(1.0, max(0.0, x2)), min(1.0, max(0.0, y1))],
                        [min(1.0, max(0.0, x2)), min(1.0, max(0.0, y2))],
                        [min(1.0, max(0.0, x1)), min(1.0, max(0.0, y2))],
                    ]
                )
            )
        item = _sample_item(path, polygons, skip_paths)
        if item:
            items.append(item)
    return items


def _yolo_seg_polygons(text: str) -> list[dict]:
    polygons = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 7:
            continue
        try:
            coords = [float(value) for value in parts[1:]]
        except ValueError:
            continue
        if len(coords) % 2:
            continue
        points = [
            [min(1.0, max(0.0, coords[index])), min(1.0, max(0.0, coords[index + 1]))]
            for index in range(0, len(coords), 2)
        ]
        polygons.append(_parking_polygon(points))
    return polygons


def _load_kaggle_mmu(skip_paths: set[str]) -> list[dict]:
    """MMU 전체 장면과 YOLO 분할 라벨. 칸만 잘라 둔 중복 사진은 넣지 않는다."""
    base = KAGGLE_ROOT / "mmu-parking-slots" / "main_data"
    items = []
    for split in ("train", "test"):
        images = base / split / "images"
        labels = base / split / "yolo_seg_labels"
        if not images.is_dir() or not labels.is_dir():
            continue
        for label_path in labels.glob("*.txt"):
            path = images / f"{label_path.stem}.jpg"
            polygons = _yolo_seg_polygons(label_path.read_text(encoding="utf-8"))
            item = _sample_item(path, polygons, skip_paths)
            if item:
                items.append(item)
    return items


def _load_kaggle_parking(skip_paths: set[str], log) -> list[dict]:
    """data/kaggle 아래 칸 좌표가 있는 세트를 모두 읽는다."""
    detection = _load_kaggle_detection(skip_paths)
    top_view = _load_kaggle_top_view(skip_paths | {str(item["path"]) for item in detection})
    mmu = _load_kaggle_mmu(skip_paths | {str(item["path"]) for item in detection + top_view})
    log(
        f"[데이터] Kaggle 원본 {len(detection)}장"
        f" · 탑뷰 {len(top_view)}장"
        f" · MMU {len(mmu)}장"
    )
    return detection + top_view + mmu


# annotations는 칸 좌표 파일이고, observe는 관제 영상이다. 학습 사진 폴더가 아니다.
SKIP_DATA_FOLDERS = {"annotations", "observe"}


def _load_metapklot(skip_paths: set[str], folders: set[str] | None = None) -> list[dict]:
    """MetaPKLot의 원본 spots JSON에서 사진별 주차칸 좌표와 점유 상태를 읽는다."""
    items = []
    seen = set()
    sources = [(location, CNR_SOURCE) for location in CNR_IMAGE_DIRS] + [("metapklot/plds", "PLds")]
    datasets = [
        (location, source) for location, source in sources
        if _in_selected_folder(location, folders) and (DATA_DIR / location).is_dir()
    ]
    cnr_locations = [location for location, source in datasets if source == CNR_SOURCE]
    for location, source in datasets:
        images = DATA_DIR / location
        for file in sorted(spots_directory(images).glob("*_spots.json")):
            for filename, image in read_spot_index(file).items():
                relative = Path(filename).relative_to(source)
                path = images / relative
                if filename in seen or not path.is_file():
                    continue
                # A saved edit, including an intentionally cleared image, takes
                # precedence over the COCO record in every selected CNR copy.
                edited = source == CNR_SOURCE and any(
                    (DATA_DIR / "annotations" / other / relative.with_suffix(".json")).is_file()
                    and (DATA_DIR / other / relative).is_file()
                    for other in cnr_locations
                )
                if edited or str(path) in skip_paths:
                    seen.add(filename)
                    continue
                polygons = image.polygons()
                if polygons:
                    seen.add(filename)
                    items.append({"rel": path.relative_to(DATA_DIR).as_posix(), "path": path, "polygons": polygons})
    return items


def _is_negative_folder(name: str) -> bool:
    """이름에 negative가 들어간 data 폴더(예: 'Negative Sample')는 주차칸 없는 배경 사진이다."""
    return "negative" in name.lower()


def _load_negatives(skip_paths: set[str], folders: set[str] | None) -> list[dict]:
    """배경 사진을 빈 라벨로 넣는다. 보도블록·차선처럼 주차칸으로 오인하는 장면의 오탐을 줄인다."""
    if not DATA_DIR.is_dir():
        return []
    items = []
    for folder in sorted(DATA_DIR.iterdir()):
        if not folder.is_dir() or not _is_negative_folder(folder.name):
            continue
        if folders is not None and _nfc(folder.name) not in {_nfc(f) for f in folders}:
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in IMAGE_EXTS or not path.is_file() or str(path) in skip_paths:
                continue
            rel = path.relative_to(DATA_DIR)
            if (DATA_DIR / "annotations" / rel.with_suffix(".json")).is_file():
                # 가림 등 주차칸 학습에서 제외한 수동 색인을 배경으로 바꾸지 않는다.
                continue
            items.append(
                {"rel": rel.as_posix(), "path": path, "polygons": [], "negative": True}
            )
    return items


def list_data_folders() -> list[str]:
    """학습에 넣을 수 있는 data 바로 아래 폴더. 기본 선택은 이 전체다."""
    if not DATA_DIR.is_dir():
        return []
    return sorted(
        _nfc(path.name)
        for path in DATA_DIR.iterdir()
        if path.is_dir() and not path.name.startswith(".") and _nfc(path.name) not in SKIP_DATA_FOLDERS
    )


def _nfc(text: str) -> str:
    """macOS 파일 이름은 한글 자모가 분리된 NFD라 JSON(NFC) 경로와 문자열이 다르다. 비교 전에 맞춘다."""
    return unicodedata.normalize("NFC", text)


def _in_selected_folder(rel: str, folders: set[str] | None) -> bool:
    if folders is None:
        return True
    top = rel.split("/", 1)[0] if rel else ""
    return _nfc(top) in {_nfc(folder) for folder in folders}


def collect_samples(log, folders: set[str] | None = None) -> list[dict]:
    """folders가 None이면 data 아래 폴더를 전부 쓴다."""
    allowed = None if folders is None else {_nfc(folder) for folder in folders}
    local = []
    edited_cnr_images = set()
    for item in _load_local_annotations():
        rel = item["rel"]
        if not _in_selected_folder(rel, allowed):
            continue
        cnr = cnr_image_location(rel)
        if cnr is not None:
            _, filename = cnr
            if filename in edited_cnr_images:
                continue
            edited_cnr_images.add(filename)
        local.append(item)
    skip = {str(item["path"]) for item in local}
    use_huggingface = allowed is None or "huggingface" in allowed
    use_kaggle = allowed is None or "kaggle" in allowed
    huggingface = _load_huggingface(skip, log) if use_huggingface else []
    if not use_huggingface:
        log("[데이터] 허깅페이스 폴더 제외")
    if allowed is not None:
        huggingface = [item for item in huggingface if _in_selected_folder(str(item.get("rel") or ""), allowed)]
    huggingface = _subsample_huggingface_for_mac(huggingface, log)
    kaggle = _load_kaggle_parking(skip | {str(item["path"]) for item in huggingface}, log) if use_kaggle else []
    if not use_kaggle:
        log("[데이터] Kaggle 폴더 제외")
    if allowed is not None:
        kaggle = [item for item in kaggle if _in_selected_folder(str(item.get("rel") or ""), allowed)]
    metapklot = _load_metapklot(skip, allowed)
    backgrounds = _load_negatives(skip, allowed)
    samples = local + huggingface + kaggle + metapklot + backgrounds
    by_folder = defaultdict(list)
    for sample in samples:
        by_folder[_nfc(sample["rel"].partition("/")[0])].append(sample)
    selected = list_data_folders() if allowed is None else sorted(allowed)
    for folder in selected:
        items = by_folder[folder]
        slots = sum(len(item["polygons"]) for item in items)
        log(f"[데이터] {folder} 반영 {len(items):,}장 · 주차면 {slots:,}개")
    if "cnrpark" in selected and "cnrpark_subset" in selected:
        log("[데이터] cnrpark와 cnrpark_subset의 *_spots.json에 겹치는 사진은 한 번만 집계합니다.")
    chosen = "전체" if allowed is None else ", ".join(sorted(allowed))
    log(
        f"[데이터] 선택 폴더 {chosen} · 합계 {len(samples):,}장 "
        f"(편집기 색인 {len(local):,}장, 허깅페이스 {len(huggingface):,}장, Kaggle {len(kaggle):,}장, "
        f"카메라별 원본 색인(*_spots.json) {len(metapklot):,}장, 배경 {len(backgrounds):,}장)"
    )
    return samples


def _pose_labels(polygons: list[dict]) -> list[str]:
    import cv2
    import numpy as np

    from parking.training.improved_data import label_rows, ordered_quad

    slots = []
    for polygon in polygons:
        points = np.asarray(polygon["points"], dtype=np.float32)
        if not np.isfinite(points).all():
            continue
        points = np.clip(points, 0, 1)
        quad = ordered_quad(points)
        if quad is None:
            hull = cv2.convexHull(points)
            if len(hull) > 4:
                corners = cv2.approxPolyN(hull, 4)
            elif len(hull) == 4:
                corners = hull
            elif len(hull) == 3:
                corners = cv2.boxPoints(cv2.minAreaRect(hull))
            else:
                continue
            quad = ordered_quad(np.clip(corners, 0, 1))
        if quad is not None:
            slots.append({"points": quad})
    return label_rows(slots, "pose").splitlines()


def _detect_label(points: list) -> str | None:
    """폴리곤을 YOLO detect bbox(cx, cy, w, h)로 바꾼다."""
    xs = [min(1.0, max(0.0, float(x))) for x, _ in points]
    ys = [min(1.0, max(0.0, float(y))) for _, y in points]
    if not xs or not ys:
        return None
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return None
    return f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {width:.6f} {height:.6f}"


# 작은 칸을 지울 때 칠하는 색. Ultralytics가 여백에 쓰는 회색과 같다.
SMALL_SLOT_FILL = (114, 114, 114)


def slot_short_side(points, width: int, height: int, imgsz: int) -> float:
    """정규화 꼭짓점 → 학습 해상도(긴 변 imgsz)에서 칸을 감싸는 회전 사각형의 짧은 변(px)."""
    import cv2
    import numpy as np

    scale = imgsz / max(width, height)
    pts = np.asarray(points, np.float32) * np.array([width * scale, height * scale], np.float32)
    return float(min(cv2.minAreaRect(pts)[1]))


def mask_small_slots(image, polygons: list[dict], min_px: float, imgsz: int):
    """짧은 변이 min_px 미만인 칸을 회색으로 칠하고 목록에서 뺀다.

    라벨만 지우면 그 칸이 '배경'으로 학습되므로 픽셀째 지운다. 남는 칸과 겹치는 부분은 칠하지 않는다.
    반환: (이미지, 남은 칸 목록, 지운 칸 수)
    """
    import cv2
    import numpy as np

    if min_px <= 0 or not polygons:
        return image, polygons, 0
    height, width = image.shape[:2]
    size = np.array([width, height], np.float32)
    kept, small = [], []
    for poly in polygons:
        points = poly.get("points") or []
        is_slot = len(points) >= 3 and poly.get("label") != "occlusion" and poly.get("status") != "occlusion"
        if is_slot and slot_short_side(points, width, height, imgsz) < min_px:
            small.append(poly)
        else:
            kept.append(poly)
    if not small:
        return image, polygons, 0
    mask = np.zeros((height, width), np.uint8)
    for poly in small:
        cv2.fillPoly(mask, [np.round(np.asarray(poly["points"], np.float32) * size).astype(np.int32)], 255)
    # 칸 테두리 선까지 덮도록 학습 해상도 기준 1px만큼 넓힌다.
    grow = max(1, round(max(width, height) / imgsz))
    mask = cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    for poly in kept:
        points = poly.get("points") or []
        if len(points) >= 3:
            cv2.fillPoly(mask, [np.round(np.asarray(points, np.float32) * size).astype(np.int32)], 0)
    out = image.copy()
    out[mask > 0] = SMALL_SLOT_FILL
    return out, kept, len(small)


def _write_image(path: Path, image) -> None:
    import cv2

    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in {".jpg", ".jpeg"} else []
    ok, encoded = cv2.imencode(ext, image, params)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    encoded.tofile(str(path))


def _write_train_copy(data_dir: Path, stem: str, suffix: str, image, label_text: str) -> None:
    import cv2

    path = data_dir / "images" / "train" / f"{stem}_{suffix}.jpg"
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    encoded.tofile(str(path))
    (data_dir / "labels" / "train" / f"{stem}_{suffix}.txt").write_text(label_text, encoding="utf-8")


def build_yolo_dataset(
    log,
    *,
    samples=None,
    output_dir=None,
    folders=None,
    task="segment",
    val_rels=None,
    min_slot_px: float = 0.0,
    imgsz: int = 640,
) -> Path:
    """min_slot_px > 0이면 학습 해상도(imgsz)에서 짧은 변이 그보다 작은 칸을 학습·검증 모두에서 회색 처리하고 뺀다."""
    if task not in {"segment", "pose", "detect", "obb"}:
        raise ValueError(f"Unsupported parking-space task: {task}")
    samples = list(collect_samples(log, folders) if samples is None else samples)
    if task == "pose":
        default_dir = YOLO_DATA.with_name("yolo_parking_pose")
    elif task == "detect":
        default_dir = YOLO_DATA.with_name("yolo_parking_detect")
    elif task == "obb":
        default_dir = YOLO_DATA.with_name("yolo_parking_obb")
    else:
        default_dir = YOLO_DATA
    data_dir = (Path(output_dir) if output_dir is not None else default_dir).resolve()
    run_root = RUNS_DIR.resolve()
    if data_dir == run_root or not data_dir.is_relative_to(run_root):
        raise ValueError("Dataset output must be a subdirectory of outputs/train")
    if not samples:
        raise RuntimeError("학습용 이미지가 없습니다. 색인 또는 허깅페이스 PKLot를 확인하세요.")

    if data_dir.exists():
        # macOS에서 Finder/.DS_Store 때문에 rmtree가 ENOTEMPTY로 실패하는 경우가 있다.
        for _ in range(3):
            try:
                shutil.rmtree(data_dir, ignore_errors=False)
                break
            except OSError as exc:
                if getattr(exc, "errno", None) not in {66, 39}:  # ENOTEMPTY
                    raise
                for leftover in data_dir.rglob("*"):
                    if leftover.is_file() or leftover.is_symlink():
                        leftover.unlink(missing_ok=True)
                shutil.rmtree(data_dir, ignore_errors=True)
                if not data_dir.exists():
                    break
        if data_dir.exists():
            raise RuntimeError(f"이전 학습 데이터셋 폴더를 비우지 못했습니다: {data_dir}")
    for split in ("train", "val"):
        (data_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (data_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    val_rels = load_val_split(log) if val_rels is None else set(val_rels)
    rows, val_counts = _split_rows(samples, val_rels)
    if not any(split == "val" for split, _ in rows):
        raise RuntimeError(
            "검증(테스트) 사진이 없습니다. cctv 또는 rois_gopro 폴더를 선택하거나 "
            f"{VAL_SPLIT_PATH.relative_to(ROOT)} 를 지우고 다시 시작하세요."
        )
    rows, n_camera_skipped = limit_camera_repeats(rows)
    if n_camera_skipped:
        log(
            f"[데이터] 같은 카메라 반복 사진은 폴더당 {CAMERA_SAMPLE_LIMIT}장만 학습"
            f" · 이번 학습에서 뺀 사진 {n_camera_skipped:,}장 (파일은 그대로)"
        )

    n_img = 0
    n_occluded = 0
    n_low_quality = 0
    n_negative = 0
    small_masked = {"train": 0, "val": 0}
    n_all_small = 0
    pose_counts = {"train": 0, "val": 0}
    for split, s in rows:
        src = Path(s["path"])
        stem = f"{src.stem}_{n_img}"
        dst_img = data_dir / "images" / split / f"{stem}{src.suffix.lower()}"

        sample_polygons = s["polygons"]
        masked_image = None
        if min_slot_px > 0 and sample_polygons:
            import cv2
            import numpy as np

            source_image = cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
            if source_image is not None:
                masked, sample_polygons, n_small = mask_small_slots(source_image, sample_polygons, min_slot_px, imgsz)
                if n_small:
                    masked_image = masked
                    small_masked[split] += n_small

        lines = []
        polygons = []
        for poly in sample_polygons:
            # 점유(empty/occupied)는 무시하고 주차칸 좌표만 단일 클래스로 학습한다.
            if poly.get("label") == "occlusion" or poly.get("status") == "occlusion":
                continue
            if len(poly["points"]) < 3:
                continue
            if task == "pose":
                polygons.append(poly)
                continue
            if task == "detect":
                line = _detect_label(poly["points"])
                if line:
                    lines.append(line)
                continue
            # segment는 폴리곤 그대로, obb는 같은 꼭짓점을 학습 중 기울어진 사각형으로 맞춘다.
            coords = []
            for x, y in poly["points"]:
                coords.append(f"{min(1.0, max(0.0, x)):.6f}")
                coords.append(f"{min(1.0, max(0.0, y)):.6f}")
            lines.append("0 " + " ".join(coords))
        if task == "pose" and polygons:
            lines = _pose_labels(polygons)
        is_background = s.get("negative") and not s["polygons"]
        if not lines and not is_background:
            if masked_image is not None:
                n_all_small += 1
            continue
        if masked_image is not None:
            _write_image(dst_img, masked_image)
        else:
            shutil.copy2(src, dst_img)
        if is_background:
            n_negative += 1
        elif task == "pose":
            pose_counts[split] += 1
        (data_dir / "labels" / split / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""),
            encoding="utf-8",
        )
        # 증강 사본은 분할 뒤 학습에만 만든다. 검증에 증강 사진이 섞이지 않는다.
        if split == "train":
            import cv2
            import numpy as np

            label_text = "\n".join(lines) + ("\n" if lines else "")
            image = (
                masked_image
                if masked_image is not None
                else cv2.imdecode(np.fromfile(str(src), dtype=np.uint8), cv2.IMREAD_COLOR)
            )
            if image is not None:
                if lines:
                    augmented, changed = occlude_slots(image, sample_polygons, seed=42 + n_img)
                    if changed:
                        _write_train_copy(data_dir, stem, "occluded", augmented, label_text)
                        n_occluded += 1
                # 원본과 같은 칸 좌표로, 관제 영상 같은 저화질 사본을 한 장 더 학습한다(배경 사진 포함).
                _write_train_copy(data_dir, stem, "lowq", degrade_cctv(image, seed=42 + n_img), label_text)
                n_low_quality += 1
        n_img += 1

    if min_slot_px > 0:
        log(
            f"[YOLO] 작은 칸 제외: 짧은 변 {min_slot_px:g}px 미만(긴 변 {imgsz} 기준)을 회색 처리"
            f" · 학습 {small_masked['train']:,}칸 · 검증 {small_masked['val']:,}칸"
            + (f" · 칸이 전부 작아 뺀 사진 {n_all_small}장" if n_all_small else "")
        )
    log(f"[YOLO] synthetic partial occlusion: {n_occluded} train images; full labels retained")
    log(f"[YOLO] 저화질(관제 영상 흉내) 사본 {n_low_quality}장 추가 · 원본과 같은 라벨")
    if n_negative:
        log(f"[YOLO] 배경(주차칸 없음) 사진 {n_negative}장을 빈 라벨로 학습에 포함")
    if task == "pose" and not all(pose_counts.values()):
        raise RuntimeError("Pose 학습과 검증에 각각 꼭짓점 라벨이 있는 이미지가 필요합니다.")
    keypoint_config = ["kpt_shape: [4, 3]"] if task == "pose" else []
    yaml_path = data_dir / "data.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                f"path: {data_dir.as_posix()}",
                "train: images/train",
                "val: images/val",
                "names:",
                "  0: parking_space",
                *keypoint_config,
                "",
            ]
        ),
        encoding="utf-8",
    )
    log(
        f"[YOLO 데이터] 주차칸 좌표 · 이미지 {n_img}장"
        f" · 검증 cctv {val_counts.get('cctv', 0)}장 + GoPro {val_counts.get('rois_gopro', 0)}장"
        f" · 검증과 붙은 GoPro {val_counts['buffer']}장 학습 제외"
        f" · 나머지는 모두 학습"
        f" → {data_dir}"
    )
    return yaml_path
