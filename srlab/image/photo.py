"""Non-generative finishing at the input pixel grid; no invented detail."""
import cv2 as cv
import numpy as np
from PIL import Image

from srlab.core.runtime import step

_TONE_V = (0, 21, 47, 76, 117, 148, 185, 225, 244, 255)
_TONE_O = (0, 22, 51, 85, 129, 160, 194, 229, 245, 255)
_TONE = np.interp(np.arange(256), _TONE_V, _TONE_O).astype(np.float32)


def from_16bit_gray(image: Image.Image) -> Image.Image:
    """Scale 16-bit greyscale images down to 8-bit; Pillow clamps above 255 on convert('RGB')."""
    if not image.mode.startswith('I;16'):
        return image
    raw = np.asarray(image, dtype=np.uint16)
    grey = ((raw.astype(np.uint32) + 128) // 257).astype(np.uint8)
    transparent = image.info.get('transparency')
    out = Image.fromarray(grey, 'L')
    if isinstance(transparent, int):
        out = out.convert('LA')
        out.putalpha(Image.fromarray(np.where(raw == transparent, 0, 255).astype(np.uint8), 'L'))
    return out


def finish_photo(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Edge-masked detail, a gentle midtone lift, and selective color boost.

    Processing only encoded display luminance is intentional. Fine and mid-band
    corrections are clamped to reduce ringing at shores and rooflines. Smooth
    regions are mostly governed by the tone curve, not sharpened.
    """
    if strength == 0:
        return rgb.copy()
    step()
    ycc = cv.cvtColor(rgb, cv.COLOR_RGB2YCrCb)
    y = ycc[:,:,0].astype(np.float32)
    low = cv.GaussianBlur(y,(0,0),.85)
    broad = cv.GaussianBlur(y,(0,0),3.0)
    step()
    fine = y-low
    mid = low-broad
    # A soft threshold suppresses gains on low-amplitude texture/noise.
    fine = np.clip(np.sign(fine)*np.maximum(np.abs(fine)-2.0,0),-11.0,11.0)
    mid = np.clip(np.sign(mid)*np.maximum(np.abs(mid)-3.0,0),-13.0,13.0)
    step()
    mask = np.clip((y-12)/32,0,1) * np.clip((247-y)/35,0,1)
    tonal = (_TONE[ycc[:,:,0]]-y)
    out_y = y + strength*(tonal + mask*(.56*fine + .22*mid))
    ycc[:,:,0] = np.rint(np.clip(out_y,0,255)).astype(np.uint8)
    step()

    cr = ycc[:,:,1].astype(np.float32)-128
    cb = ycc[:,:,2].astype(np.float32)-128
    color = np.maximum(np.abs(cr),np.abs(cb))
    # Boost existing, moderately saturated colors, not neutral cloud whites.
    sat = 1+ .13*strength*mask*np.clip((color-4)/16,0,1)*np.clip((80-color)/45,0,1)
    step()
    ycc[:,:,1] = np.rint(np.clip(128 + cr*sat,0,255)).astype(np.uint8)
    ycc[:,:,2] = np.rint(np.clip(128 + cb*sat,0,255)).astype(np.uint8)
    step()
    return cv.cvtColor(ycc,cv.COLOR_YCrCb2RGB)
