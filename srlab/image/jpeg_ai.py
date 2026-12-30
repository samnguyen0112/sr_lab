"""Native luminance JPEG restoration from the official KAIR DnCNN-3 model."""
from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import cv2 as cv
import numpy as np

from srlab.core.engine import GPU_PIXELS, ModelError, Network, blocks
from srlab.core.paths import MODELS
from srlab.core.runtime import step

_MODEL=MODELS/"dncnn3_y.onnx"
_SHA="eafb95c3ecb344e1742a8015a0d6e41f16c7991a6f1af90447e66e7a2ec6d0d3"
_TILE=320
_HALO=20
_RADIUS=4       # 9×9 window covers 8×8 JPEG chroma blocks without exceeding runtime.REACH
_EPS=.0005      # keeps real luma edges sharp so colour does not bleed across them
_MOST=10        # caps per-pixel chroma shift in 8-bit levels
_UNEXPLAINED=9  # chroma residual (8-bit levels) where the gate stops filtering isoluminant edges
_ROWS=64        # strip height that keeps 12 MP peak RAM flat
_THREADS=4      # worker threads for strips while OpenCV releases the GIL


def _calm_colour(ycc: np.ndarray, clean: np.ndarray, strength: float) -> None:
    """Smooth Cr and Cb in place guided by cleaned Y, gated where Y cannot explain the colour."""
    h, w = ycc.shape[:2]
    chroma = ycc[:, :, 1:3].copy()  # workers must always read untouched Cr, Cb
    pad = 2 * _RADIUS
    size = (2 * _RADIUS + 1, 2 * _RADIUS + 1)
    inv255 = np.float32(1.0 / 255.0)
    eps = np.float32(_EPS)
    gate_scale = np.float32((255.0 / _UNEXPLAINED) ** 2)
    most = np.float32(_MOST)
    gain = np.float32(strength)

    def box(m: np.ndarray) -> np.ndarray:
        return cv.blur(m, size, borderType=cv.BORDER_REFLECT_101)

    def process_strip(y: int, end: int) -> np.ndarray:
        lo, hi = max(0, y - pad), min(h, end + pad)
        core = slice(y - lo, end - lo)
        g = np.multiply(clean[lo:hi], inv255, dtype=np.float32)
        mg = box(g)
        tmp = cv.multiply(g, g)
        vg = box(tmp)
        cv.multiply(mg, mg, dst=tmp)
        cv.subtract(vg, tmp, dst=vg)
        denom = np.add(vg, eps)

        out = np.empty((end - y, w, 2), dtype=np.uint8)
        for c in (0, 1):
            raw = chroma[lo:hi, :, c]
            p = np.multiply(raw, inv255, dtype=np.float32)
            mp = box(p)
            cv.multiply(g, p, dst=tmp)
            cov = box(tmp)
            cv.multiply(mg, mp, dst=tmp)
            cv.subtract(cov, tmp, dst=cov)
            k = cv.divide(cov, denom)

            # Variance of colour left unexplained by a linear fit to luma.
            cv.multiply(p, p, dst=tmp)
            left = box(tmp)
            cv.multiply(mp, mp, dst=tmp)
            cv.subtract(left, tmp, dst=left)
            cv.multiply(k, vg, dst=tmp)
            two_cov = np.multiply(cov, np.float32(2.0))
            cv.subtract(two_cov, tmp, dst=two_cov)
            cv.multiply(k, two_cov, dst=tmp)
            cv.subtract(left, tmp, dst=left)
            np.maximum(left, np.float32(0.0), out=left)

            gate = box(left)
            np.multiply(gate, gate_scale, out=gate)
            cv.multiply(gate, gate, dst=gate)
            np.add(gate, np.float32(1.0), out=gate)
            np.reciprocal(gate, out=gate)

            cv.multiply(k, mg, dst=tmp)
            cv.subtract(mp, tmp, dst=tmp)
            b = box(tmp)
            a = box(k)

            ac = a[core]
            cv.multiply(ac, g[core], dst=ac)
            cv.add(ac, b[core], dst=ac)
            cv.subtract(ac, p[core], dst=ac)
            cv.multiply(ac, gate[core], dst=ac)
            np.multiply(ac, np.float32(255.0), out=ac)
            np.clip(ac, -most, most, out=ac)
            np.multiply(ac, gain, out=ac)
            np.add(ac, raw[core], out=ac)
            np.clip(ac, np.float32(0.0), np.float32(255.0), out=ac)
            np.rint(ac, out=ac)
            out[:, :, c] = ac
        return out

    spans = [(y, min(h, y + _ROWS)) for y in range(0, h, _ROWS)]
    if len(spans) == 1 or _THREADS <= 1:
        for y, end in spans:
            step()
            ycc[y:end, :, 1:3] = process_strip(y, end)
        return

    with ThreadPoolExecutor(_THREADS) as pool:
        it = iter(spans)
        pending = deque()
        for _ in range(min(_THREADS, len(spans))):
            y, end = next(it)
            pending.append((y, end, pool.submit(process_strip, y, end)))
        while pending:
            # Check cancellation on the main thread, where runtime tracks the job.
            step()
            y, end, fut = pending.popleft()
            ycc[y:end, :, 1:3] = fut.result()
            nxt = next(it, None)
            if nxt is not None:
                ny, nend = nxt
                pending.append((ny, nend, pool.submit(process_strip, ny, nend)))


def deblock_ai_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength==0 or min(rgb.shape[:2])<3:
        return rgb.copy()
    try:
        blob=_MODEL.read_bytes()
        if sha256(blob).hexdigest()!=_SHA:
            raise ModelError("Sai SHA-256 của mô hình DnCNN-3. Hãy giải nén lại gói SR Lab.")
    except OSError as exc:
        raise ModelError("Thiếu mô hình DnCNN-3. Hãy giải nén lại toàn bộ gói SR Lab.") from exc
    h,w=rgb.shape[:2]
    net=Network(blob,h*w>GPU_PIXELS)
    ycc=cv.cvtColor(rgb,cv.COLOR_RGB2YCrCb)
    source=ycc[:,:,0].astype(np.float32)
    native=(16.+(219./255.)*source)/255.
    restored=native.copy()
    for tile,block,inside in blocks(h,w,_TILE,_HALO):
        restored[tile]=net(native[block][None,None])[0,0][inside]
    clean=np.clip(((restored*255.-16.)/219.)*255.,0,255).astype(np.float32,copy=False)
    del native,restored
    new_y=np.rint(source+strength*(clean-source)).astype(np.uint8)
    same_y=new_y==ycc[:,:,0]
    ycc[:,:,0]=new_y
    del source,new_y
    orig_c=ycc[:,:,1:3].copy()
    _calm_colour(ycc,clean,strength)
    equal=same_y&(ycc[:,:,1]==orig_c[:,:,0])&(ycc[:,:,2]==orig_c[:,:,1])
    del same_y,orig_c,clean
    output=cv.cvtColor(ycc,cv.COLOR_YCrCb2RGB)
    output[equal]=rgb[equal]
    return output
