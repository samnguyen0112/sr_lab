"""Native luminance JPEG restoration from the official KAIR DnCNN-3 model."""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path

import cv2 as cv
import numpy as np

from engine import GPU_PIXELS, Network, blocks

_MODEL=Path(__file__).resolve().parent/"models_v4"/"dncnn3_y.onnx"
_SHA="eafb95c3ecb344e1742a8015a0d6e41f16c7991a6f1af90447e66e7a2ec6d0d3"
_TILE=320
_HALO=20


def deblock_ai_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength==0 or min(rgb.shape[:2])<3:
        return rgb.copy()
    try:
        blob=_MODEL.read_bytes()
        if sha256(blob).hexdigest()!=_SHA:
            raise RuntimeError("Sai SHA-256 của mô hình DnCNN-3. Hãy giải nén lại gói SR Lab.")
    except OSError as exc:
        raise RuntimeError("Thiếu mô hình DnCNN-3. Hãy giải nén lại toàn bộ gói SR Lab.") from exc
    h,w=rgb.shape[:2]
    net=Network(blob,h*w>GPU_PIXELS)
    ycc=cv.cvtColor(rgb,cv.COLOR_RGB2YCrCb)
    source=ycc[:,:,0].astype(np.float32)
    native=(16.+(219./255.)*source)/255.
    restored=np.empty_like(source)
    for tile,block,inside in blocks(h,w,_TILE,_HALO):
        restored[tile]=net(native[block][None,None])[0,0][inside]
    clean=np.clip(((restored*255.-16.)/219.)*255.,0,255)
    ycc[:,:,0]=np.rint(source+strength*(clean-source)).astype(np.uint8)
    equal=ycc[:,:,0]==source
    output=cv.cvtColor(ycc,cv.COLOR_YCrCb2RGB)
    output[equal]=rgb[equal]
    return output
