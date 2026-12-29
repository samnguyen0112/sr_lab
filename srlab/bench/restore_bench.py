"""Synthetic, native-resolution restoration benchmark, not a no-reference score.

Treat the supplied RGB image as ground truth. Build one same-size degraded copy,
then give every method a fresh, independent copy. A blur-aware method receives
the *known* simulated PSF, so its score is not a blind real-world estimate.
"""
from __future__ import annotations

import time
from collections.abc import Callable

import cv2 as cv
import numpy as np

from srlab.bench.benchmark import _scores


DEGRADATIONS = ("noise", "jpeg", "blur", "motion", "mixed")
_SEED = 42


def _is_rgb8(image: np.ndarray) -> bool:
    return (isinstance(image, np.ndarray) and image.dtype == np.uint8
            and image.ndim == 3 and image.shape[2] == 3)


def _noise(img: np.ndarray, sigma: int) -> np.ndarray:
    """Independent additive RGB Gaussian noise, rounded and clipped to uint8."""
    rng = np.random.Generator(np.random.PCG64(_SEED))
    out = np.empty_like(img)
    # Keep the random float buffer bounded even for large photographs.
    for y in range(0, len(img), 128):
        block = img[y:y + 128]
        noise = rng.standard_normal(block.shape, dtype=np.float32)
        noise *= sigma
        noise += block
        np.rint(noise, out=noise)
        out[y:y + 128] = np.clip(noise, 0, 255)
    return out


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    # Explicit 4:4:4: use JPEG quantization without chroma subsampling.
    flags = [cv.IMWRITE_JPEG_QUALITY, quality,
             cv.IMWRITE_JPEG_SAMPLING_FACTOR, cv.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    ok, data = cv.imencode(".jpg", cv.cvtColor(img, cv.COLOR_RGB2BGR), flags)
    if not ok:
        raise ValueError("Không thể tạo mẫu JPEG.")
    decoded = cv.imdecode(data, cv.IMREAD_COLOR)
    if decoded is None or decoded.shape != img.shape:
        raise ValueError("Không đọc được mẫu JPEG đúng kích thước ảnh chuẩn.")
    return cv.cvtColor(decoded, cv.COLOR_BGR2RGB)


def _degrade(rgb: np.ndarray, degradation: str, params: dict) -> tuple:
    img = rgb
    steps = []
    if degradation in ("blur", "motion", "mixed"):
        from srlab.image.deblur import make_psf

        sigma = float(params.get("blur", 1.2))
        angle = float(params.get("angle", 0))
        motion = (float(params.get("motion", 0)) or 9.0) if degradation == "motion" else 0.0
        # The callback must see the very same blur type and kernel settings.
        params.update(blur=sigma, motion=motion, angle=angle)
        kernel = make_psf(blur=sigma, motion=motion, angle=angle)
        img = cv.filter2D(img, -1, kernel, borderType=cv.BORDER_REFLECT_101)
        if degradation == "motion":
            steps.append({"type": "motion", "length_px": motion, "angle_deg": angle})
        else:
            steps.append({"type": "gaussian_blur", "sigma_px": sigma})
    if degradation in ("noise", "mixed"):
        std = 15 if degradation == "noise" else 8
        img = _noise(img, std)
        steps.append({"type": "rgb_noise", "sigma": std, "seed": _SEED})
    if degradation in ("jpeg", "mixed"):
        quality = 35 if degradation == "jpeg" else 60
        img = _jpeg(img, quality)
        steps.append({"type": "jpeg", "quality": quality, "sampling": "4:4:4"})
    return img, steps


def degrade(rgb: np.ndarray, degradation: str, params: dict | None = None) -> np.ndarray:
    """Make a native-size synthetic test input, without changing rgb or params."""
    if not _is_rgb8(rgb) or min(rgb.shape[:2]) < 1:
        raise ValueError("Ảnh chuẩn phải là RGB 8-bit.")
    if degradation not in DEGRADATIONS:
        raise ValueError("Kiểu suy giảm ảnh không hợp lệ.")
    return _degrade(rgb, degradation, dict(params or {}))[0]


def benchmark_restore(rgb: np.ndarray, methods: list[str], strength: float,
                      degradation: str, params: dict,
                      run: Callable[[np.ndarray, str, float, dict], np.ndarray]) -> dict:
    """Score the degraded baseline and methods against the original RGB image.

    Only run() is timed, once per method; the baseline represents no treatment.
    The shared metric code computes PSNR and 11×11 Gaussian SSIM on full-range
    BT.601 luma. Exclude up to 8 pixels at every edge for scoring only. If the
    scored area is too small for one valid SSIM window the value is null.
    """
    if not _is_rgb8(rgb) or min(rgb.shape[:2]) < 3:
        raise ValueError("Ảnh chuẩn phải là RGB 8-bit, tối thiểu 3 × 3 px.")
    if degradation not in DEGRADATIONS:
        raise ValueError("Kiểu suy giảm ảnh không hợp lệ.")
    if not methods or isinstance(methods, str) or any(
            not isinstance(m, str) or not m.strip() or m == "input" for m in methods):
        raise ValueError("Hãy chọn phương pháp phục hồi hợp lệ.")
    if not 0 <= strength <= 1:
        raise ValueError("Mức xử lý phải trong khoảng 0–1.")
    h, w = rgb.shape[:2]
    border = min(8, max(1, (min(h, w) - 11) // 2))
    effective = dict(params or {})
    degraded, steps = _degrade(rgb, degradation, effective)
    items = [{"method": "input", "ms": 0.0, **_scores(rgb, degraded, border)}]

    for method in methods:
        source = degraded.copy()
        settings = effective.copy()
        t0 = time.perf_counter()
        result = run(source, method, strength, settings)
        ms = 1000 * (time.perf_counter() - t0)
        if not _is_rgb8(result) or result.shape != rgb.shape:
            raise ValueError(f"{method}: kết quả phải là RGB 8-bit, cùng kích thước ảnh chuẩn.")
        items.append({"method": method, "ms": round(ms, 3), **_scores(rgb, result, border)})
        del result, source

    return {
        "items": items, "degradation": degradation,
        "reference": {"width": w, "height": h},
        "degraded": {"width": w, "height": h},
        "protocol": {
            "synthetic": True, "steps": steps, "border_px": border,
            "known_kernel": degradation in ("blur", "motion", "mixed"),
            "channel": "BT.601 full-range Y'",
            "note": ("Điểm đo trên ảnh suy giảm mô phỏng. Khi có làm mờ, bộ phục hồi "
                     "được biết nhân mờ. Không phải điểm chất lượng ảnh thực không có ảnh chuẩn."),
        },
    }
