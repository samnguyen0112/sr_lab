"""Evaluate same-grid photo restoration on held-out synthetic degradations.

No source photo is resized. Blur/noise/compression create a degraded copy of
an existing native pixel grid. Results depend on the synthetic profile and
do not certify restored identity, lettering, or detail on actual photos.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Callable

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # when run by path, only scripts/ is searched

from srlab.bench.benchmark import _scores
from srlab.image.deblur import make_psf


PROFILE_NAMES = ("clean", "phone_mild", "phone_jpeg", "shake_known",
                 "mixed_dark", "severe_mismatch")
BASELINE_METHODS = "denoise,ml_denoise,deblock,deblur,restore"
SEEDS = (91, 307)
DEFAULTS = {"blur": 1.2, "motion": 0.0, "angle": 0.0}
REGRESSION_PSNR = 0.10  # dB; guard band against numerical differences
REGRESSION_SSIM = 0.003


@dataclass(frozen=True)
class Profile:
    blur: float = 0.0
    motion: float = 0.0
    angle: float = 0.0
    read_noise: float = 0.0
    shot_variance: float = 0.0
    jpeg: int = 0
    prior: tuple[float, float, float] = (1.2, 0.0, 0.0)
    matched_psf: bool = False


PROFILES = {
    "clean": Profile(),  # enhancement shouldn't add false texture unnecessarily
    "phone_mild": Profile(.7, read_noise=1.3, shot_variance=17, jpeg=84,
                           prior=(.85, 0, 0)),
    "phone_jpeg": Profile(.45, read_noise=.7, shot_variance=5, jpeg=46,
                           prior=(.75, 0, 0)),
    "shake_known": Profile(motion=8, angle=23, read_noise=1.2,
                            shot_variance=8, jpeg=86, prior=(1.2, 8, 23),
                            matched_psf=True),
    "mixed_dark": Profile(.9, read_noise=4.4, shot_variance=83, jpeg=55,
                           prior=(1.05, 0, 0)),
    "severe_mismatch": Profile(motion=14, angle=48, read_noise=6,
                               shot_variance=125, jpeg=31,
                               prior=(1.2, 8, 0)),
}


def _rgb8(x: np.ndarray) -> bool:
    return (isinstance(x, np.ndarray) and x.ndim == 3 and x.shape[2] == 3
            and x.dtype == np.uint8)


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _chart() -> np.ndarray:
    """Original native vector/text fixture; no third-party art."""
    w, h = 192, 160
    yy, xx = np.mgrid[:h, :w]
    b = 24 + .24 * xx + .15 * yy
    out = _u8(np.stack((b, b + 6, b + 13), -1))
    cv.rectangle(out, (7, 9), (185, 153), (124, 137, 145), 1, cv.LINE_AA)
    cv.putText(out, "SIGN 47", (13, 34), cv.FONT_HERSHEY_DUPLEX,
               .81, (226, 223, 205), 1, cv.LINE_AA)
    cv.putText(out, "09  2026", (14, 55), cv.FONT_HERSHEY_SIMPLEX,
               .55, (192, 177, 97), 1, cv.LINE_AA)
    for k in range(7):
        cv.line(out, (14 + k * 11, 66), (14 + k * 11, 145), (175, 180, 182),
                1 if k < 3 else 2, cv.LINE_8)
    for k in range(5):
        cv.line(out, (106, 70 + k * 9), (173, 94 + k * 9), (138, 191, 130), 1)
    for k in range(4):
        cv.circle(out, (125 + k * 14, 16 + k * 12), 6 - k, (132, 182, 218), 1, cv.LINE_AA)
    return out


def fixtures(photo: Path, quick: bool = False) -> list[tuple[str, np.ndarray]]:
    with Image.open(photo) as im:
        img = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    h, w = img.shape[:2]
    if (h, w) == (512, 512) and photo.resolve() == (ROOT / "examples" / "nasa-astronaut.png").resolve():
        # (x0, y0, w, h): face and suit detail, then texture/edge detail.
        crops = [("portrait", img[15:159, 163:307]), ("detail", img[285:461, 113:289])]
    else:
        s = min(h, w, 176)
        if s < 32:
            raise ValueError("Ảnh tham chiếu tự chọn cần kích thước ít nhất 32×32 px.")
        cx, cy = (w - s) // 2, (h - s) // 2
        # User-supplied crop labels are descriptive, not face detection.
        crops = [("center", img[cy:cy+s, cx:cx+s]), ("corner", img[:s, -s:])]
    if quick or np.array_equal(crops[0][1], crops[1][1]):
        crops = crops[:1]
    return [(name, np.ascontiguousarray(x)) for name, x in crops] + [("chart", _chart())]


def degrade_phone(rgb: np.ndarray, kind: str, seed: int) -> tuple[np.ndarray, dict]:
    """Approximate smartphone-style corruptions, not a calibrated sensor/ISP."""
    if not _rgb8(rgb) or min(rgb.shape[:2]) < 1:
        raise ValueError("Cần ảnh RGB 8-bit hợp lệ.")
    p = PROFILES[kind]
    out = rgb.copy()
    if p.blur or p.motion:
        kernel = make_psf(blur=p.blur, motion=p.motion, angle=p.angle)
        out = cv.filter2D(out, -1, kernel, borderType=cv.BORDER_REFLECT_101)
    if p.read_noise or p.shot_variance:
        rng = np.random.default_rng(seed)
        f = out.astype(np.float32)
        # Intensity-dependent variance is a proxy; do not claim RAW calibration.
        sig = np.sqrt(p.read_noise**2 + p.shot_variance * f / 255.0)
        out = _u8(f + sig * rng.standard_normal(f.shape, dtype=np.float32))
    if p.jpeg:
        flags = [cv.IMWRITE_JPEG_QUALITY, p.jpeg,
                 cv.IMWRITE_JPEG_SAMPLING_FACTOR, cv.IMWRITE_JPEG_SAMPLING_FACTOR_420]
        ok, encoded = cv.imencode(".jpg", cv.cvtColor(out, cv.COLOR_RGB2BGR), flags)
        decoded = cv.imdecode(encoded, cv.IMREAD_COLOR) if ok else None
        if decoded is None or decoded.shape != rgb.shape:
            raise RuntimeError("JPEG mô phỏng không giữ nguyên kích thước.")
        out = cv.cvtColor(decoded, cv.COLOR_BGR2RGB)
    settings = dict(zip(DEFAULTS, p.prior))
    return out, settings


def _edge_scores(ref: np.ndarray, pred: np.ndarray, border: int = 8) -> dict:
    """Measure 1st-derivative error/amplification, not whether detail is true."""
    def gradients(img):
        y = cv.cvtColor(img.astype(np.float32), cv.COLOR_RGB2GRAY)
        opts = {"ksize": 3, "scale": .125, "borderType": cv.BORDER_REFLECT_101}
        interior = (slice(border, -border), slice(border, -border))
        return (cv.Sobel(y, cv.CV_32F, 1, 0, **opts)[interior],
                cv.Sobel(y, cv.CV_32F, 0, 1, **opts)[interior])

    ax, ay = gradients(ref)
    bx, by = gradients(pred)
    rm = float(np.hypot(ax, ay).mean())
    pm = float(np.hypot(bx, by).mean())
    return {
        "edge_mae": float(np.hypot(ax - bx, ay - by).mean()),
        "edge_ratio": pm / rm if rm > 1e-6 else None,
    }


def _chroma_error(ref: np.ndarray, pred: np.ndarray, border: int) -> float:
    """Mean BT.601 chroma residual length in code values, no perceptual claims."""
    d = pred[border:-border, border:-border].astype(np.float32) - ref[border:-border, border:-border]
    y = cv.cvtColor(d, cv.COLOR_RGB2GRAY)
    cb = (d[..., 2] - y) / 1.772
    cr = (d[..., 0] - y) / 1.402
    return float(np.hypot(cb, cr).mean())


def _one_image(ref: np.ndarray, pred: np.ndarray) -> dict:
    border = min(8, max(1, (min(ref.shape[:2]) - 11) // 2))
    return {**_scores(ref, pred, border), **_edge_scores(ref, pred, border),
            "chroma_error": _chroma_error(ref, pred, border)}


def _compare(base: dict, row: dict) -> dict:
    both_finite = not (base["psnr_infinite"] or row["psnr_infinite"])
    dp = row["psnr"] - base["psnr"] if both_finite else None
    ds = row["ssim"] - base["ssim"]
    de = row["edge_mae"] - base["edge_mae"]
    return {
        "delta_psnr": dp,
        "delta_ssim": ds,
        "delta_edge_mae": de,
        "delta_chroma_error": row["chroma_error"] - base["chroma_error"],
        "psnr_below_input": (base["psnr_infinite"] and not row["psnr_infinite"])
                            or (both_finite and dp < -REGRESSION_PSNR),
        "ssim_below_input": ds < -REGRESSION_SSIM,
    }


def evaluate(samples: list[tuple[str, np.ndarray]], methods: list[str], strength: float,
             run: Callable, *, seeds: tuple = SEEDS, kinds: tuple = PROFILE_NAMES) -> list[dict]:
    cases = []
    if not seeds or not methods:
        raise ValueError("Cần ít nhất một seed và phương pháp.")
    for name, ref in samples:
        if not _rgb8(ref) or min(ref.shape[:2]) < 13:
            raise ValueError("Kích thước mẫu đánh giá cần ít nhất 13 × 13 px.")
        h, w = ref.shape[:2]
        for kind in kinds:
            uses_noise = PROFILES[kind].read_noise or PROFILES[kind].shot_variance
            for seed in seeds if uses_noise else seeds[:1]:
                degraded, settings = degrade_phone(ref, kind, seed)
                base = {"method": "input", "ms": 0.0, **_one_image(ref, degraded)}
                rows = [base]
                for method in methods:
                    # Measure algorithm time only. Score all methods on identical copies.
                    source, params = degraded.copy(), settings.copy()
                    t0 = perf_counter()
                    result = run(source, method, strength, params)
                    ms = (perf_counter() - t0) * 1000
                    if not _rgb8(result) or result.shape != ref.shape:
                        raise ValueError(f"{method}: không giữ nguyên lưới pixel.")
                    row = {"method": method, "ms": round(ms, 3), **_one_image(ref, result)}
                    rows.append({**row, **_compare(base, row)})
                cases.append({
                    "fixture": name, "width": w, "height": h, "profile": kind, "seed": seed,
                    "known_psf": PROFILES[kind].matched_psf, "params": settings, "items": rows,
                })
    return cases


def summarize(cases: list[dict]) -> list[dict]:
    def med(rows, k):
        values = [r[k] for r in rows if r[k] is not None]
        return median(values) if values else None

    groups: dict[tuple[str, str], list] = {}
    for case in cases:
        for row in case["items"][1:]:
            groups.setdefault((case["profile"], row["method"]), []).append(row)
    output = []
    for (profile, method), rows in groups.items():
        output.append({
            "profile": profile, "method": method, "n": len(rows),
            "median_delta_psnr": med(rows, "delta_psnr"),
            "median_delta_ssim": med(rows, "delta_ssim"),
            "median_delta_edge_mae": med(rows, "delta_edge_mae"),
            "median_delta_chroma_error": med(rows, "delta_chroma_error"),
            "psnr_below_input": sum(r["psnr_below_input"] for r in rows),
            "ssim_below_input": sum(r["ssim_below_input"] for r in rows),
            "median_ms": med(rows, "ms"),
        })
    return output


def _run_real(paths, output: Path, strength, methods, run):
    """Optional user-provided real photos: output native comparisons, no scores."""
    output.mkdir(parents=True, exist_ok=True)
    for i, path in enumerate(paths):
        with Image.open(path) as src:
            im = ImageOps.exif_transpose(src)
            rgb = np.array(im.convert("RGB"))
            icc = im.info.get("icc_profile") if im.mode in ("RGB", "RGBA") else None
            alpha = im.convert("RGBA").getchannel("A") if ("A" in im.getbands() or "transparency" in im.info) else None
        for method in ("input", *methods):
            out = rgb if method == "input" else run(rgb.copy(), method, strength, DEFAULTS.copy())
            if not _rgb8(out) or out.shape != rgb.shape:
                raise ValueError(f"{method}: không giữ nguyên lưới pixel.")
            im = Image.fromarray(out)
            if alpha is not None:
                im.putalpha(alpha)
            im.save(output / f"{i + 1}-{method}.png", icc_profile=icc)


def main():
    from srlab.image.restore import METHODS, restore_image

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, default=ROOT / "examples" / "nasa-astronaut.png",
                        help="Ground truth image for two native crops; defaults to NASA example")
    parser.add_argument("--strength", type=float, default=.55)
    default_methods = BASELINE_METHODS + "".join(f",{m}" for m in ("detail", "jpeg_ai", "learned") if m in METHODS)
    parser.add_argument("--methods", default=default_methods)
    parser.add_argument("--profiles", default=",".join(PROFILE_NAMES))
    parser.add_argument("--quick", action="store_true", help="Use one seed and just the first photo crop + chart")
    parser.add_argument("--json", type=Path, help="Save complete, strictly valid JSON")
    parser.add_argument("--real", action="append", type=Path, default=[],
                        help="Optional actual image (can repeat); compare without numeric scores")
    parser.add_argument("--real-out", type=Path, default=Path("real-comparisons"))
    args = parser.parse_args()
    methods = list(dict.fromkeys(m.strip() for m in args.methods.split(",")))
    kinds = tuple(dict.fromkeys(k.strip() for k in args.profiles.split(",")))
    if not methods or any(m not in METHODS for m in methods):
        parser.error("Phương pháp chưa khả dụng: " + ", ".join(m for m in methods if m not in METHODS))
    if not kinds or any(k not in PROFILE_NAMES for k in kinds):
        parser.error("Kiểu suy giảm không hợp lệ: " + ", ".join(k for k in kinds if k not in PROFILE_NAMES))
    if not 0 <= args.strength <= 1:
        parser.error("Mức xử lý phải trong khoảng 0–1.")
    seeds = SEEDS[:1] if args.quick else SEEDS
    cases = evaluate(fixtures(args.photo, args.quick), methods, args.strength,
                     restore_image, seeds=seeds, kinds=kinds)
    summary = summarize(cases)
    report = {
        "protocol": {
            "native_only": True, "synthetic_scores_only": True,
            "note": "PSNR/SSIM đo trên Y′ của ảnh suy giảm mô phỏng, không xác nhận chi tiết thật.",
            "simulations": {k: vars(PROFILES[k]) for k in kinds},
            "jpeg_sampling": "4:2:0", "strength": args.strength, "seed": list(seeds),
            "source_sha256": hashlib.sha256(args.photo.read_bytes()).hexdigest(),
            "numpy": np.__version__, "opencv": cv.__version__,
            "psnr_regression_margin": REGRESSION_PSNR, "ssim_regression_margin": REGRESSION_SSIM,
        },
        "cases": cases, "summary": summary,
    }
    json_data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.json:
        args.json.write_text(json_data + "\n", encoding="utf-8")
    print("Mô phỏng cố định kích thước. Δ = kết quả − đầu vào. Δ luma PSNR dương/Δ SSIM dương tốt hơn.")
    print(f"{'profile':18} {'method':13} {'n':>3} {'ΔdB':>9} {'ΔSSIM':>9} {'Δgrad':>9} {'Δmàu':>9} {'↓PSNR':>6} {'↓SSIM':>6} {'ms':>8}")
    for r in summary:
        dp = "—" if r["median_delta_psnr"] is None else f"{r['median_delta_psnr']:+.3f}"
        print(f"{r['profile']:18} {r['method']:13} {r['n']:3d} {dp:>9}"
              f" {r['median_delta_ssim']:+9.4f} {r['median_delta_edge_mae']:+9.4f} {r['median_delta_chroma_error']:+9.4f}"
              f" {r['psnr_below_input']:6d} {r['ssim_below_input']:6d} {r['median_ms']:8.1f}")
    print("Δgrad và Δmàu âm = ít sai lệch biên và sắc độ hơn. '—' = không trừ PSNR vô hạn. ↓ = số mẫu kém hơn đầu vào.")
    if args.real:
        _run_real(args.real, args.real_out, args.strength, methods, restore_image)


if __name__ == "__main__":
    main()

