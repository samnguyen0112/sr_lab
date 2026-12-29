"""Keep a 1× result only where the user marked the photo."""
from __future__ import annotations

import cv2 as cv
import numpy as np
from PIL import Image

MAX_SIDE = 2048  # the page sends at most 1024
_ROWS = 256


def read_area(file, h: int, w: int) -> np.ndarray:
    """Weight 0–255 per photo pixel, from a smaller grey PNG of the same shape."""
    with Image.open(file.stream, formats=('PNG',)) as im:
        mw, mh = im.size
        # Rounding each side to whole pixels may shift the ratio a little.
        if max(mw, mh) > MAX_SIDE or abs(mw*h-mh*w) > w+h:
            raise ValueError('Vùng chọn không khớp với ảnh. Hãy chọn lại vùng.')
        mask = np.array(im.convert('L'))
    if not mask.any():
        raise ValueError('Chưa chọn vùng nào. Hãy chạm hoặc tô lên ảnh trước.')
    return cv.resize(mask, (w, h), interpolation=cv.INTER_LINEAR)


def blend_area(rgb: np.ndarray, result: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """result where mask is 255, exactly rgb where it is 0, a mix in between."""
    out = rgb.copy()
    for y in range(0, len(rgb), _ROWS):
        rows = np.s_[y:y+_ROWS]
        if mask[rows].any():
            base = rgb[rows].astype(np.float32)
            share = mask[rows][..., None].astype(np.float32)/255
            out[rows] = np.rint(base+share*(result[rows]-base)).astype(np.uint8)
    return out
