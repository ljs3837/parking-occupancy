"""주차칸 좌표(단일 클래스) YOLO 파인튜닝. 점유는 차량 YOLO가 따로 판정한다."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from parking.common.device import device_label, gpu_file_slug, use_amp, yolo_device
from parking.training.prepare import MODELS_DIR, ROOT, build_yolo_dataset, list_data_folders, next_model_path

OUT_DIR = MODELS_DIR / "yolo_spaces"
SEGMENT_WEIGHTS = OUT_DIR / "1.pt"
POSE_WEIGHTS = MODELS_DIR / "yolo_corners" / "2.pt"
PRETRAINED_POSE = "yolo11s-pose.pt"


def training_starters() -> tuple[str, str]:
    # main retains the same Seg checkpoint under its original filename.
    segment = SEGMENT_WEIGHTS if SEGMENT_WEIGHTS.is_file() else SEGMENT_WEIGHTS.with_name("yolo_m1-pro_12.pt")
    pose = str(POSE_WEIGHTS) if POSE_WEIGHTS.is_file() else PRETRAINED_POSE
    return str(segment), pose


# 학습 증강 기본값. 처음 보는 CCTV 각도·거리에 대응하도록 회전·원근·크기 변화를 키웠다.
TEST_ROUND_2_AUGMENTATION = {
    "degrees": 10.0,
    "perspective": 0.0005,
    "scale": 0.4,
    "translate": 0.03,
    "mosaic": 0.0,
}
TEST_ROUND_2_HELP = {
    "degrees": (
        "기본 10. 학습 때 이미지를 ±N도 범위로 랜덤 회전합니다. "
        "CCTV가 살짝 기운 경우·설치 각도 차이에 버티게 합니다. "
        "너무 크면(예: 30+) 주차면이 비현실적으로 기울어져 오히려 방해가 될 수 있습니다."
    ),
    "perspective": (
        "기본 0.0005. 원근 왜곡을 넣는 강도입니다. Ultralytics에선 보통 0~0.001 수준으로 씁니다. "
        "카메라 높이·각도가 달라진 것처럼 사다리꼴로 찌그러뜨려 처음 보는 CCTV 구도에 대응합니다. "
        "주차칸 폴리곤도 같은 변환으로 함께 옮겨지므로 라벨은 맞습니다. 0.001 넘게는 비현실적입니다."
    ),
    "scale": (
        "기본 0.4. 이미지를 최대 약 ±40% 확대·축소합니다. "
        "카메라와 주차면 거리 차이, 줌처럼 칸이 커지거나 작아진 경우를 학습합니다. "
        "너무 크면 칸이 잘리거나 너무 작아져 라벨과 어긋날 수 있습니다."
    ),
    "translate": (
        "기본 0.03. 이미지 가로·세로 길이의 최대 3%만큼 랜덤으로 밀어 줍니다. "
        "화면 안에서 주차면 위치가 조금 어긋난 상황(팬/설치 위치 차이)에 대응합니다. "
        "값이 크면 칸이 화면 밖으로 많이 나가 학습이 불안정해질 수 있습니다."
    ),
    "mosaic": (
        "기본 0(끔). 0~1 확률로 여러 장(보통 4장)을 한 장처럼 이어붙여 학습합니다. "
        "객체 탐지 일반화에는 도움이 되지만, 주차면처럼 구도·원근이 중요한 데이터에선 "
        "장면을 부자연스럽게 섞을 수 있어 2차 테스트 기본은 끕니다."
    ),
}
# CUDA에서 쓰는 DataLoader 워커 수. MPS/CPU는 Ultralytics가 안정성을 위해 0으로 낮춘다(그대로 둔다).
DATALOADER_WORKERS = 4
# 검증 점수가 이 에포크 수 동안 나아지지 않으면 멈춘다. 최고 점수 가중치(best.pt)를 저장한다.
EARLY_STOP_PATIENCE = 10


def _attach_stop(model, should_stop, state: dict) -> None:
    """학습 탭의 중지 버튼을 배치 단위로 반영한다. Ultralytics가 검증·best.pt 저장 후 끝낸다."""
    if should_stop is None:
        return

    def on_train_batch_end(trainer):
        if not trainer.stop and should_stop():
            trainer.stop = True
            state["stopped_epoch"] = trainer.epoch + 1

    model.add_callback("on_train_batch_end", on_train_batch_end)


def _validation_summary(yaml_path: Path) -> str:
    """검증에 들어간 이미지 수. 검증셋이 다른 실행끼리 점수를 비교하지 않도록 남긴다."""
    images = Path(yaml_path).parent / "images" / "val"
    if not images.is_dir():
        return "unknown"
    return str(sum(1 for path in images.iterdir() if path.is_file()))


def _score_lines(results) -> list[str]:
    """최종 검증(best.pt) 점수를 .txt에 남길 줄로 만든다."""
    metrics = getattr(results, "results_dict", None) or {}
    lines = []
    for key, label in (
        ("metrics/mAP50(M)", "val_mask_mAP50"),
        ("metrics/mAP50-95(M)", "val_mask_mAP50-95"),
        ("metrics/mAP50(B)", "val_box_mAP50"),
        ("metrics/mAP50-95(B)", "val_box_mAP50-95"),
        ("metrics/mAP50(P)", "val_pose_mAP50"),
    ):
        value = _metric(metrics, key)
        if value is not None:
            lines.append(f"{label}: {value:.4f}")
    return lines


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remain = divmod(seconds, 3600)
    minutes, secs = divmod(remain, 60)
    if hours:
        return f"{hours}시간 {minutes:02d}분"
    if minutes:
        return f"{minutes}분 {secs:02d}초"
    return f"{secs}초"


def _metric(metrics: dict, *keys: str) -> float | None:
    for key in keys:
        value = metrics.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _attach_progress(model, log) -> None:
    """에포크·배치·남은 시간을 학습 탭 로그로 보낸다."""
    state = {"train_start": None, "epoch_start": None, "batch": 0, "bucket": -1}

    def on_train_start(trainer):
        state["train_start"] = time.time()
        batches = len(trainer.train_loader)
        log(
            f"[YOLO] 학습 루프 시작 · 에포크 {trainer.start_epoch + 1}→{trainer.epochs}"
            f" · 에포크당 배치 {batches}"
        )

    def on_train_epoch_start(trainer):
        state["epoch_start"] = time.time()
        state["batch"] = 0
        state["bucket"] = -1
        log(f"[YOLO] 에포크 {trainer.epoch + 1}/{trainer.epochs} 학습 시작")

    def on_train_batch_end(trainer):
        state["batch"] += 1
        total = max(len(trainer.train_loader), 1)
        done = state["batch"]
        bucket = int(done * 20 / total)
        if done not in (1, total) and bucket == state["bucket"]:
            return
        state["bucket"] = bucket
        now = time.time()
        epoch_elapsed = now - (state["epoch_start"] or now)
        epoch_left = epoch_elapsed / done * (total - done)
        span = max(trainer.epochs - trainer.start_epoch, 1)
        finished = (trainer.epoch - trainer.start_epoch) + done / total
        overall_left = (now - state["train_start"]) / finished * (span - finished) if finished else 0
        log(
            f"[YOLO] 에포크 {trainer.epoch + 1}/{trainer.epochs}"
            f" · 배치 {done}/{total} ({done * 100 // total}%)"
            f" · 이번 에포크 남은 시간 {_format_duration(epoch_left)}"
            f" · 전체 남은 시간 {_format_duration(overall_left)}"
        )

    def on_train_epoch_end(trainer):
        elapsed = time.time() - (state["epoch_start"] or time.time())
        log(
            f"[YOLO] 에포크 {trainer.epoch + 1}/{trainer.epochs} 학습 끝"
            f" · 소요 {_format_duration(elapsed)} · 검증 시작"
        )

    def on_fit_epoch_end(trainer):
        metrics = trainer.metrics or {}
        score = _metric(metrics, "metrics/mAP50(M)", "metrics/mAP50(B)")
        score_text = f" · mAP50 {score:.3f}" if score is not None else ""
        elapsed = trainer.epoch_time or 0
        remain = max(trainer.epochs - (trainer.epoch + 1), 0) * elapsed
        log(
            f"[YOLO] 에포크 {trainer.epoch + 1}/{trainer.epochs} 완료"
            f" · 학습+검증 {_format_duration(elapsed)}{score_text}"
            f" · 남은 에포크 예상 {_format_duration(remain)}"
        )

    for name, callback in (
        ("on_train_start", on_train_start),
        ("on_train_epoch_start", on_train_epoch_start),
        ("on_train_batch_end", on_train_batch_end),
        ("on_train_epoch_end", on_train_epoch_end),
        ("on_fit_epoch_end", on_fit_epoch_end),
    ):
        model.add_callback(name, callback)


def train_yolo(
    *,
    epochs: int = 5,
    batch: int = 4,
    imgsz: int = 640,
    model_name: str | None = None,
    data_yaml: Path | None = None,
    folders: set[str] | None = None,
    augmentation_overrides: dict[str, float] | None = None,
    min_slot_px: float = 0.0,
    log=print,
    should_stop=None,
) -> Path:
    device = yolo_device()
    amp = use_amp(device)
    log(f"[YOLO] device={device_label()}  amp={amp}")
    from ultralytics import YOLO

    if model_name is None:
        model_name, _ = training_starters()
    local_weights = ROOT / model_name
    if (Path(model_name).is_absolute() or local_weights in (SEGMENT_WEIGHTS, POSE_WEIGHTS)) and not local_weights.is_file():
        raise FileNotFoundError(f"시작 모델 파일이 없습니다: {local_weights}")
    model = YOLO(str(local_weights) if local_weights.is_file() else model_name)
    task = model.task
    augmentation = dict(TEST_ROUND_2_AUGMENTATION)
    if augmentation_overrides:
        augmentation.update(augmentation_overrides)
    if task == "pose":
        # Corner identities depend on image orientation.
        augmentation["fliplr"] = 0.0
    yaml_path = (
        Path(data_yaml)
        if data_yaml is not None
        else build_yolo_dataset(log, folders=folders, task=task, min_slot_px=min_slot_px, imgsz=imgsz)
    )
    log(f"[YOLO] data={yaml_path}")
    log(f"[YOLO] base={model_name}  epochs={epochs}  batch={batch}")
    augmentation_text = ", ".join(f"{key}={value:g}" for key, value in augmentation.items())
    log(f"[YOLO] 증강: {augmentation_text}")

    if should_stop and should_stop():
        raise RuntimeError("학습 시작 전 중지됨")

    if task == "pose":
        stem = Path(model_name).stem.replace("-", "_")
        base, _, version = stem.rpartition("_")
        dest = next_model_path(MODELS_DIR / "yolo_corners", base if version.isdigit() else stem)
    else:
        dest = next_model_path(OUT_DIR, f"yolo_{gpu_file_slug()}")
    run_name = dest.stem
    log(f"[YOLO] 저장 파일: {dest.name}")
    _attach_progress(model, log)
    stop_state: dict = {}
    _attach_stop(model, should_stop, stop_state)
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        resume=False,
        project=str(MODELS_DIR / "_runs"),
        name=run_name,
        exist_ok=False,
        verbose=True,
        workers=DATALOADER_WORKERS,
        device=device,
        amp=amp,
        patience=EARLY_STOP_PATIENCE,
        **augmentation,
    )
    stopped = stop_state.get("stopped_epoch")
    if stopped:
        log(f"[YOLO] 중지 요청으로 에포크 {stopped}/{epochs}에서 멈춤 · 그때까지의 best.pt를 저장합니다")

    best = Path(results.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        cand = MODELS_DIR / "_runs" / run_name / "weights" / "best.pt"
        best = cand if cand.is_file() else best
    if best.is_file():
        shutil.copy2(best, dest)
        log(f"[YOLO] best 저장 → {dest}")
    else:
        raise RuntimeError(f"YOLO best.pt를 찾지 못했습니다: {best}")

    used_folders = sorted(folders) if folders is not None else list_data_folders()
    epoch_text = f"{stopped}/{epochs} (stopped, best only)" if stopped else str(epochs)
    score_text = "".join(f"{line}\n" for line in _score_lines(results))
    dest.with_suffix(".txt").write_text(
        f"YOLO {task} ({Path(model_name).name})\n"
        f"labels: "
        f"{'four keypoints' if task == 'pose' else 'bbox' if task == 'detect' else 'oriented rectangle' if task == 'obb' else 'polygon'}"
        f" parking_space (occupancy ignored)\n"
        f"device: {device_label()}\n"
        f"epochs: {epoch_text}\nbatch: {batch}\nimgsz: {imgsz}\npatience: {EARLY_STOP_PATIENCE}\n"
        f"data: {', '.join(used_folders)}\n"
        f"val_images: {_validation_summary(yaml_path)}\n"
        f"{score_text}"
        f"augmentation: {augmentation_text}\n"
        f"min_slot_px: {min_slot_px:g}{' (off)' if min_slot_px <= 0 else ' (train+val masked)'}\n"
        f"file: {dest.name}\nsource_run: {best}\n",
        encoding="utf-8",
    )
    log("[YOLO] 완료")
    return dest
