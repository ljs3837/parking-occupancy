"""관제 CCTV 영상처럼 화질을 떨어뜨린 학습용 사본. 칸 좌표(정규화)는 그대로 쓴다."""

from __future__ import annotations

import cv2
import numpy as np

# 학습 때 YOLO가 긴 변을 이 크기로 줄인다. 압축 깨짐이 학습 해상도에서 보이도록 먼저 맞춘다.
LOW_QUALITY_SIZE = 640
# JPEG 품질 범위. 관제 영상(640x360 저비트레이트)의 블록 깨짐·경계 번짐을 흉내 낸다.
JPEG_QUALITY = (25, 60)


def _motion_kernel(size: int, angle: float) -> np.ndarray:
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, :] = 1.0
    rotation = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rotation, (size, size))
    return kernel / max(kernel.sum(), 1e-6)


def _jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG 인코딩 실패")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def degrade_cctv(image: np.ndarray, seed: int = 0) -> np.ndarray:
    """흐림·노이즈·밝기 변화·안개 중 일부와 강한 JPEG 압축을 건다. 같은 seed면 같은 결과."""
    rng = np.random.default_rng(seed)
    height, width = image.shape[:2]
    scale = LOW_QUALITY_SIZE / max(height, width)
    out = image
    if scale < 1:
        out = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)

    # 초점 흐림 또는 움직임 흐림
    if rng.random() < 0.5:
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (0, 0), float(rng.uniform(0.6, 1.4)))
        else:
            out = cv2.filter2D(out, -1, _motion_kernel(int(rng.choice([3, 5])), float(rng.uniform(0, 180))))

    work = out.astype(np.float32)
    # 밝기·대비 (역광, 흐린 날, 저녁)
    if rng.random() < 0.6:
        work = work * float(rng.uniform(0.6, 1.15)) + float(rng.uniform(-35, 20))
    # 어두운 장면 (감마로 암부를 눌러 야간처럼)
    if rng.random() < 0.2:
        work = 255.0 * (np.clip(work, 0, 255) / 255.0) ** float(rng.uniform(1.3, 2.0))
    # 옅은 안개·렌즈 뿌옇게
    if rng.random() < 0.2:
        alpha = float(rng.uniform(0.1, 0.3))
        work = work * (1 - alpha) + float(rng.uniform(150, 210)) * alpha
    # 센서 노이즈
    if rng.random() < 0.5:
        work = work + rng.normal(0, float(rng.uniform(3, 9)), work.shape)
    out = np.clip(work, 0, 255).astype(np.uint8)

    # 저장·전송 압축. 가끔 두 번 압축된 영상도 있다.
    out = _jpeg(out, int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1)))
    if rng.random() < 0.3:
        out = _jpeg(out, int(rng.integers(JPEG_QUALITY[0], JPEG_QUALITY[1] + 1)))
    return out
