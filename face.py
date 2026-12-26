"""1× AI face restoration with YuNet detection and CodeFormer (w = 0.85) on OpenVINO.

Details inside each detected face are synthesized by the model and may alter eye
colour, freckles or moles; never use for identity verification. Pixels outside
the soft elliptical face mask remain bit-for-bit identical to the input.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import gc
from hashlib import sha256
import math
from pathlib import Path
import threading

import cv2 as cv
import numpy as np
from PIL import Image

import engine
from runtime import aside, step

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models_local' / 'codeformer.onnx'
MODEL_SHA = 'a5338ee812cbc4e4c2a031fd623041153d3c34eaa451b3f1a8ef89a8aaff23b3'
YUNET = ROOT / 'models_v4' / 'face_detection_yunet_2023mar.onnx'
YUNET_SHA = '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'
CHECK_IMAGE = ROOT / 'models_v4' / 'codeformer_check.png'
CHECK_SHA = '3389b159f81ff8c3ae92984b54cac9fa0ea1049a4dc48a33b144d1e55c5354f1'

FIDELITY = 0.85
DEFAULT_STRENGTH = 0.55
MIN_SCORE = 0.80
MIN_FACE_SIDE = 40.0
MIN_SCALE_TO_512 = 0.8
MAX_DETECT_SIDE = 2400
IOU_MERGE = 0.38
MAX_GPU_DIFF = 3
IDLE_SECONDS = 60.0

# Standard FFHQ 5-point landmark template in the 512×512 CodeFormer frame.
_FACE_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)
_CORNERS_512 = np.array([[0, 0, 1], [512, 0, 1], [512, 512, 1], [0, 512, 1]], dtype=np.float64)


class FaceError(RuntimeError):
    """Actionable Vietnamese error for missing model, corrupted weights or low memory."""


@dataclass
class FaceBox:
    box: tuple[float, float, float, float]  # x, y, w, h in original pixels
    landmarks: np.ndarray  # (5, 2) float32 in original pixels
    score: float
    raw_size: float  # min(w, h) at detection copy scale
    matrix: np.ndarray  # 2×3 affine transform from original photo to 512×512
    scale_to_512: float


def _sha256_chunks(path: Path, check_cancel: bool = False) -> str:
    """Hash a file in 1 MiB chunks so large models are never read wholly into RAM."""
    h = sha256()
    with path.open('rb') as f:
        while chunk := f.read(1 << 20):
            if check_cancel:
                step()
            h.update(chunk)
    return h.hexdigest()


def _make_soft_mask_512() -> np.ndarray:
    """Soft-edge elliptical mask strictly zero near all borders of the 512×512 crop."""
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    r = np.hypot((xx - 256.0) / 172.0, (yy - 270.0) / 208.0)
    t = np.clip((1.0 - r) / (1.0 - 0.72), 0.0, 1.0)
    mask = t * t * (3.0 - 2.0 * t)
    # Keep a strict zero frame so warpAffine never touches crop borders.
    mask[:24, :] = 0.0
    mask[-24:, :] = 0.0
    mask[:, :24] = 0.0
    mask[:, -24:] = 0.0
    mask = cv.GaussianBlur(mask, (0, 0), 10.0)
    mask[mask < 1e-3] = 0.0
    return mask.astype(np.float32)


_SOFT_MASK_512 = _make_soft_mask_512()
_det_lock = threading.Lock()
_detector = None
_yunet_verified = False
_check_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}


def _get_detector():
    global _detector, _yunet_verified
    if _detector is not None:
        return _detector
    if not YUNET.is_file():
        raise FaceError('Thiếu tệp dò khuôn mặt YuNet trong models_v4/. Hãy kiểm tra lại thư mục cài đặt SR Lab.')
    if not _yunet_verified:
        if _sha256_chunks(YUNET) != YUNET_SHA:
            raise FaceError('Tệp dò khuôn mặt YuNet không đúng mã SHA-256. Hãy tải lại theo models_v4/README.md.')
        _yunet_verified = True
    _detector = cv.FaceDetectorYN.create(
        str(YUNET), '', (320, 320), score_threshold=MIN_SCORE, nms_threshold=0.3, top_k=500
    )
    return _detector


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    return inter / max(aw * ah + bw * bh - inter, 1e-6)


def detect_faces(rgb: np.ndarray) -> list[FaceBox]:
    """Find eligible faces across the whole image using cv.pyrDown copies (never cv.resize)."""
    with aside():
        step()
        h, w = rgb.shape[:2]
        if min(h, w) < MIN_FACE_SIDE:
            return []
        bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        # Halve with cv.pyrDown until long side <= 2400, then run one more half-size copy.
        img = bgr
        while max(img.shape[:2]) > MAX_DETECT_SIDE:
            img = cv.pyrDown(img)
        copies = [img]
        if min(img.shape[:2]) >= 64:
            copies.append(cv.pyrDown(img))

        candidates: list[FaceBox] = []
        with _det_lock:
            det = _get_detector()
            for small in copies:
                step()
                sh, sw = small.shape[:2]
                sx, sy = sw / w, sh / h
                det.setInputSize((sw, sh))
                _, found = det.detect(small)
                if found is None or not len(found):
                    continue
                for row in found:
                    score = float(row[14])
                    if score < MIN_SCORE:
                        continue
                    x, y = float(row[0] / sx), float(row[1] / sy)
                    bw, bh = float(row[2] / sx), float(row[3] / sy)
                    pts = row[4:14].reshape(5, 2).astype(np.float32)
                    pts[:, 0] /= sx
                    pts[:, 1] /= sy
                    if float(np.linalg.norm(pts[0] - pts[1])) < 4.5:
                        continue
                    matrix, _ = cv.estimateAffinePartial2D(pts, _FACE_TEMPLATE_512, method=cv.LMEDS)
                    if matrix is None:
                        continue
                    scale_to_512 = float(math.hypot(matrix[0, 0], matrix[1, 0]))
                    raw_size = float(min(row[2], row[3]))
                    candidates.append(FaceBox((x, y, bw, bh), pts, score, raw_size, matrix, scale_to_512))

        if not candidates:
            return []
        # Prefer high score and YuNet's sweet spot (24–240 px on the detection copy) before deduplicating.
        candidates.sort(key=lambda d: d.score * (1.0 if 24.0 <= d.raw_size <= 240.0 else 0.96), reverse=True)
        merged: list[FaceBox] = []
        for cand in candidates:
            if all(_iou(cand.box, kept.box) < IOU_MERGE for kept in merged):
                merged.append(cand)
        # Skip faces too small for reliable alignment or too large (shrinking into 512×512 loses sharpness).
        eligible = [
            d for d in merged
            if min(d.box[2], d.box[3]) >= MIN_FACE_SIDE and d.scale_to_512 >= MIN_SCALE_TO_512
        ]
        eligible.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return eligible


def _preprocess(face_rgb: np.ndarray) -> np.ndarray:
    """uint8 (512, 512, 3) → contiguous float32 (1, 3, 512, 512) in [-1, 1]."""
    x = ((face_rgb.astype(np.float32) * np.float32(1.0 / 255.0)) - np.float32(0.5)) * np.float32(2.0)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def _postprocess(raw: np.ndarray) -> np.ndarray:
    """float32 (1, 3, 512, 512) in [-1, 1] → uint8 (512, 512, 3)."""
    img = (np.clip(raw[0].transpose(1, 2, 0), -1.0, 1.0) + 1.0) * 127.5
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def _load_check_pair(path: Path) -> tuple[np.ndarray, np.ndarray]:
    cached = _check_cache.get(path)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FaceError('Thiếu ảnh kiểm tra GPU của Khuôn mặt AI (models_v4/codeformer_check.png).')
    if path.resolve() == CHECK_IMAGE.resolve() and _sha256_chunks(path) != CHECK_SHA:
        raise FaceError('Tệp models_v4/codeformer_check.png không đúng mã SHA-256.')
    with Image.open(path) as im:
        pair = np.array(im.convert('RGB'))
    if pair.shape != (512, 1024, 3):
        raise FaceError('Tệp kiểm tra GPU codeformer_check.png không đúng kích thước 1024×512.')
    result = pair[:, :512].copy(), pair[:, 512:].copy()
    _check_cache[path] = result
    return result


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    msg = str(exc).lower()
    return any(
        key in msg for key in (
            'out of memory', 'bad_alloc', 'bad alloc', 'memory',
            'cl_mem_object_allocation_failure', 'cl_out_of_resources', 'cl_out_of_host_memory',
        )
    )


def _wrap_error(exc: BaseException) -> FaceError:
    if isinstance(exc, FaceError):
        return exc
    if _is_oom(exc):
        return FaceError('Không đủ bộ nhớ để chạy Khuôn mặt AI. Hãy đóng bớt ứng dụng khác rồi thử lại.')
    return FaceError('Không chạy được mô hình Khuôn mặt AI. Hãy thử lại hoặc kiểm tra bộ nhớ trống.')


class CodeFormerModel:
    """Dedicated OpenVINO runner for CodeFormer: chunked SHA-256, GPU f32 check, idle unload."""

    def __init__(self, model_path: Path = MODEL, check_path: Path = CHECK_IMAGE,
                 idle_seconds: float = IDLE_SECONDS):
        self.model_path = Path(model_path)
        self.check_path = Path(check_path)
        self.idle_seconds = float(idle_seconds)
        self._verified: tuple[Path, int, int] | None = None
        self._compiled = None
        self._request = None
        self.device = ''
        self._lock = threading.Lock()
        self._busy = 0
        self._timer: threading.Timer | None = None
        self._pending: tuple[threading.Event, list, int] | None = None
        self._gen = 0

    def _verify(self) -> None:
        if not self.model_path.is_file():
            raise FaceError(
                'Thiếu tệp mô hình models_local/codeformer.onnx. '
                'Xem hướng dẫn cài đặt trong models_v4/README.md rồi thử lại.'
            )
        st = self.model_path.stat()
        sig = (self.model_path.resolve(), st.st_size, st.st_mtime_ns)
        if self._verified == sig:
            return
        if _sha256_chunks(self.model_path, check_cancel=True) != MODEL_SHA:
            raise FaceError(
                'Tệp models_local/codeformer.onnx không đúng mã SHA-256. '
                'Hãy xuất lại theo hướng dẫn trong models_v4/README.md.'
            )
        self._verified = sig

    def _gpu_agrees(self, req) -> bool:
        """Verify GPU f32 output against the saved CPU reference without running CPU in parallel."""
        inp, expected = _load_check_pair(self.check_path)
        req.infer({'input': _preprocess(inp), 'w': np.array([FIDELITY], dtype=np.float32)})
        raw = req.get_output_tensor(0).data
        if raw.shape != (1, 3, 512, 512) or not np.isfinite(raw).all():
            return False
        got = _postprocess(raw)
        return int(np.abs(got.astype(np.int16) - expected.astype(np.int16)).max()) <= MAX_GPU_DIFF

    def _compile_sync(self):
        core = engine._core()
        model = core.read_model(str(self.model_path))
        gpu = engine.gpu_name()
        if gpu:
            compiled = req = None
            try:
                compiled = core.compile_model(
                    model, 'GPU', {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
                )
                req = compiled.create_infer_request()
                if self._gpu_agrees(req):
                    del model
                    return compiled, req, gpu
            except RuntimeError:
                pass
            # Free the GPU graph before compiling on CPU to avoid holding both in RAM.
            del req, compiled
            gc.collect()
        compiled = core.compile_model(
            model, 'CPU', {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
        )
        req = compiled.create_infer_request()
        del model
        return compiled, req, ''

    def _arm_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self.idle_seconds > 0:
            timer = threading.Timer(self.idle_seconds, self._idle_release)
            timer.daemon = True
            timer.start()
            self._timer = timer

    def _idle_release(self) -> None:
        dropped = False
        with self._lock:
            if self._busy > 0 or self._pending is not None:
                return
            self._timer = None
            if self._request is not None or self._compiled is not None:
                self._request = None
                self._compiled = None
                self.device = ''
                dropped = True
        if dropped:
            gc.collect()

    def release(self) -> None:
        """Immediately unload the compiled model and cancel any pending idle timer."""
        with self._lock:
            self._gen += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._request = None
            self._compiled = None
            self.device = ''
        gc.collect()

    def _ensure_ready(self) -> None:
        step()
        with self._lock:
            if self._request is not None:
                return
        self._verify()
        with self._lock:
            if self._request is not None:
                return
            if self._pending is None:
                done = threading.Event()
                box: list = [None, False]
                gen = self._gen
                self._pending = (done, box, gen)

                def worker():
                    try:
                        res = self._compile_sync()
                    except BaseException as exc:
                        box[0], box[1] = exc, True
                        with self._lock:
                            if self._pending and self._pending[0] is done:
                                self._pending = None
                        done.set()
                        return
                    with self._lock:
                        if self._pending and self._pending[0] is done:
                            self._pending = None
                        if gen == self._gen:
                            self._compiled, self._request, self.device = res
                            if self._busy == 0:
                                self._arm_timer_locked()
                        else:
                            del res
                            gc.collect()
                    done.set()

                threading.Thread(target=worker, name='codeformer-compile', daemon=True).start()
            else:
                done, box, _ = self._pending

        # Poll frequently so clicking Stop cancels immediately during the ~19 s cold GPU compile.
        while not done.wait(0.05):
            step()
        step()
        if box[1]:
            raise _wrap_error(box[0]) from box[0]

    @contextmanager
    def use(self):
        """Ensure the model is ready and prevent idle unloading while a job runs."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._busy += 1
        try:
            self._ensure_ready()
            yield self
        finally:
            with self._lock:
                self._busy -= 1
                if self._busy == 0 and self._request is not None:
                    self._arm_timer_locked()

    def _fallback_cpu_infer(self, x: np.ndarray, w_arr: np.ndarray) -> np.ndarray:
        with self._lock:
            self._request = None
            self._compiled = None
            self.device = ''
        gc.collect()
        try:
            core = engine._core()
            model = core.read_model(str(self.model_path))
            compiled = core.compile_model(
                model, 'CPU', {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
            )
            req = compiled.create_infer_request()
            del model
            with self._lock:
                self._compiled, self._request, self.device = compiled, req, ''
            req.infer({'input': x, 'w': w_arr})
            return req.get_output_tensor(0).data.copy()
        except Exception as exc:
            raise _wrap_error(exc) from exc

    def infer(self, face_rgb: np.ndarray, w: float = FIDELITY) -> np.ndarray:
        """Restore one aligned 512×512 RGB uint8 face crop."""
        x = _preprocess(face_rgb)
        w_arr = np.array([float(w)], dtype=np.float32)
        with self.use():
            req = self._request
            try:
                req.infer({'input': x, 'w': w_arr})
                raw = req.get_output_tensor(0).data.copy()
            except Exception as exc:
                if self.device and isinstance(exc, RuntimeError):
                    raw = self._fallback_cpu_infer(x, w_arr)
                else:
                    raise _wrap_error(exc) from exc
        return _postprocess(raw)


_runner = CodeFormerModel()


def _is_gray(rgb: np.ndarray) -> bool:
    """True when all three channels are nearly equal (black-and-white or lightly compressed gray)."""
    sample = rgb[::max(1, rgb.shape[0] // 256), ::max(1, rgb.shape[1] // 256)]
    r, g, b = sample[..., 0].astype(np.int16), sample[..., 1].astype(np.int16), sample[..., 2].astype(np.int16)
    diff = np.maximum(np.abs(r - g), np.abs(g - b))
    return float(diff.mean()) <= 1.5 and float(np.quantile(diff, 0.99)) <= 5.0


def face_restore(rgb: np.ndarray, strength: float = DEFAULT_STRENGTH, *,
                 return_mask: bool = False):
    """Restore eligible faces at 1× and return (rgb, count) or (rgb, count, mask)."""
    h, w = rgb.shape[:2]
    empty_mask = np.zeros((h, w), dtype=bool)
    if strength == 0:
        out = rgb.copy()
        return (out, 0, empty_mask) if return_mask else (out, 0)

    faces = detect_faces(rgb)
    if not faces:
        out = rgb.copy()
        return (out, 0, empty_mask) if return_mask else (out, 0)

    mix = min(1.0, float(strength) / DEFAULT_STRENGTH)
    gray_photo = _is_gray(rgb)
    out = rgb.copy()
    union_mask = empty_mask
    restored_count = 0

    ctx = _runner.use() if hasattr(_runner, 'use') else nullcontext()
    with ctx:
        for idx, det in enumerate(faces):
            step(idx, len(faces))
            # Always crop from the original image so overlapping crops never compound artifacts.
            cropped = cv.warpAffine(
                rgb, det.matrix, (512, 512), flags=cv.INTER_CUBIC, borderMode=cv.BORDER_REFLECT_101
            )
            restored_512 = _runner.infer(cropped, FIDELITY)
            if gray_photo:
                lum = cv.cvtColor(restored_512, cv.COLOR_RGB2GRAY)
                restored_512 = np.stack([lum, lum, lum], axis=-1)

            inv_m = cv.invertAffineTransform(det.matrix)
            warped_corners = (inv_m @ _CORNERS_512.T).T
            x0 = max(0, int(math.floor(warped_corners[:, 0].min())) - 2)
            y0 = max(0, int(math.floor(warped_corners[:, 1].min())) - 2)
            x1 = min(w, int(math.ceil(warped_corners[:, 0].max())) + 2)
            y1 = min(h, int(math.ceil(warped_corners[:, 1].max())) + 2)
            if x1 <= x0 or y1 <= y0:
                continue

            roi_w, roi_h = x1 - x0, y1 - y0
            inv_roi = inv_m.copy()
            inv_roi[0, 2] -= x0
            inv_roi[1, 2] -= y0

            # Light anti-aliasing when shrinking 512×512 back onto a much smaller face.
            inv_scale = float(math.hypot(inv_m[0, 0], inv_m[1, 0]))
            face_for_warp = restored_512
            if inv_scale < 0.85:
                sigma = min(3.5, 0.42 * math.sqrt(max(0.0, (1.0 / max(inv_scale, 0.05)) ** 2 - 1.0)))
                if sigma >= 0.35:
                    face_for_warp = cv.GaussianBlur(restored_512, (0, 0), sigma)

            warped_face = cv.warpAffine(
                face_for_warp, inv_roi, (roi_w, roi_h), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            warped_mask = cv.warpAffine(
                _SOFT_MASK_512, inv_roi, (roi_w, roi_h),
                flags=cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=0.0
            )
            warped_mask[warped_mask < 1e-3] = 0.0
            alpha = warped_mask * np.float32(mix)
            active = alpha > 0.0
            if not active.any():
                continue

            roi_out = out[y0:y1, x0:x1]
            blended = np.clip(
                np.rint(
                    roi_out.astype(np.float32) * (1.0 - alpha[..., None])
                    + warped_face.astype(np.float32) * alpha[..., None]
                ),
                0,
                255,
            ).astype(np.uint8)
            roi_out[active] = blended[active]
            union_mask[y0:y1, x0:x1] |= active
            restored_count += 1
        step(len(faces), len(faces))

    return (out, restored_count, union_mask) if return_mask else (out, restored_count)


def face_rgb(rgb: np.ndarray, strength: float = DEFAULT_STRENGTH) -> np.ndarray:
    """Restore eligible faces at 1× while leaving all non-face pixels unchanged."""
    return face_restore(rgb, strength)[0]
