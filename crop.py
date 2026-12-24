"""Cut one rectangle out of a photo before anything else looks at it."""
from __future__ import annotations

import re

MIN_SIDE = 16  # also cropMin in web/crop.js


def read_crop(text: str, h: int, w: int) -> tuple[int, int, int, int]:
    """Corners "x,y,x2,y2" in pixels of the upright photo; x2 and y2 are the first ones left out."""
    if not re.fullmatch(r'\d{1,6}(,\d{1,6}){3}', text, re.ASCII):
        raise ValueError('Tọa độ vùng cắt không hợp lệ.')
    x, y, x2, y2 = map(int, text.split(','))
    if not (0 <= x < x2 <= w and 0 <= y < y2 <= h):
        raise ValueError(f'Vùng cắt không nằm gọn trong ảnh {w} × {h} px. Hãy đặt lại khung.')
    if x2-x < min(MIN_SIDE, w) or y2-y < min(MIN_SIDE, h):
        raise ValueError(f'Vùng cắt quá nhỏ. Mỗi cạnh cần ít nhất {MIN_SIDE} px.')
    return x, y, x2, y2
