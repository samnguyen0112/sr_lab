"""Same-grid photo restoration. This module never resizes image data."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import aside, inference_threads, step as check_stop, tiles
from srlab.image.photo import finish_photo

RESTORATION_METHODS = ("denoise", "ml_denoise", "deblock", "jpeg_ai", "deblur", "restore", "learned")
METHODS = (*RESTORATION_METHODS, "photo", "portrait", "landscape", "phone", "shadows", "tone", "letters", "auto", "detail", "face")
MAX_PIXELS = 16_000_000
MAX_SIDE = 16_000
DEFAULTS = {"blur": 1.2, "motion": 0.0, "angle": 0.0}
_DENOISE_TILE = 768
_DENOISE_HALO = 16  # fastNlMeansDenoisingColored(5, 15) reads up to 2 + 7 = 9 px away
cv.setNumThreads(2)


def _u8(a):
    return np.clip(np.rint(a),0,255).astype(np.uint8)


def denoise_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Color Non-local Means; estimate regularity from similar patches."""
    if strength == 0 or min(rgb.shape[:2]) < 3:
        return rgb.copy()
    h, w = rgb.shape[:2]
    h_luma, h_color = 2+19*strength, 3+23*strength
    blend = min(1.0, 1.45*strength)
    out = rgb.copy()
    # Overlap-save with >= 9 px halo matches whole-image NLM bit-for-bit.
    # 768 px tiles under inference_threads() avoid per-call overhead while stopping under 0.4 s.
    with inference_threads():
        for y, x in tiles(h, w, _DENOISE_TILE):
            y0, x0 = max(0, y-_DENOISE_HALO), max(0, x-_DENOISE_HALO)
            ye, xe = min(h, y+_DENOISE_TILE), min(w, x+_DENOISE_TILE)
            patch = rgb[y0:min(h, ye+_DENOISE_HALO), x0:min(w, xe+_DENOISE_HALO)]
            bgr = cv.cvtColor(patch, cv.COLOR_RGB2BGR)
            smooth = cv.fastNlMeansDenoisingColored(bgr, None, h_luma, h_color, 5, 15)
            smooth = cv.cvtColor(smooth, cv.COLOR_BGR2RGB)[y-y0:ye-y0, x-x0:xe-x0]
            out[y:ye, x:xe] = cv.addWeighted(rgb[y:ye, x:xe], 1-blend, smooth, blend, 0)
    return out


def _grid_phase(a: np.ndarray) -> int | None:
    """Check whether low-contrast area discontinuities recur every 8 pixels."""
    h,w = a.shape[:2]
    if min(h,w)< 24:
        return None
    rows = a[::max(1,h//600),:,0]
    scores = []
    for phase in range(8):
        x = np.arange(8+phase,w-4,8)
        if x.size < 2:
            return None
        d = np.abs(rows[:,x]-rows[:,x-1])
        left = np.abs(rows[:,x-1]-rows[:,x-2])
        right = np.abs(rows[:,x+1]-rows[:,x])
        possible = (np.maximum(left,right)<15) & (d<34)
        scores.append(float(np.mean(np.where(possible,np.maximum(d-.5*(left+right),0),0))))
    pos = int(np.argmax(scores))
    others = float(np.median(scores))
    if scores[pos] < 1.19*others+.16:
        return None
    return pos


def _deblock_axis(a: np.ndarray, strength: float) -> bool:
    check_stop()
    phase = _grid_phase(a)
    if phase is None:
        return False
    x = np.arange(phase if phase >= 2 else phase+8,a.shape[1]-2,8)
    if not x.size:
        return False
    for start in range(0,a.shape[0],320):
        check_stop()
        stripe = a[start:start+320]
        p1,p0,q0,q1 = (stripe[:,x+k,:] for k in (-2,-1,0,1))
        step = q0-p0
        structure = (np.abs(p0-p1)+np.abs(q1-q0))*.5
        # Only reduce moderate jumps above the slopes inside each block.
        eligible = (np.max(structure,axis=2)<12) & (np.abs(step[:,:,0]) < 12+38*strength)
        residual = np.sign(step)*np.clip(np.abs(step)-.7*structure,0,26)
        correction = .43*strength*residual*eligible[:,:,None]
        stripe[:,x-2,:] = p1 + .30*correction
        stripe[:,x-1,:] = p0 + correction
        stripe[:,x,:] = q0 - correction
        stripe[:,x+1,:] = q1 - .30*correction
    return True


def deblock_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    """Reduce grid discontinuities without blindly softening the whole image."""
    if strength == 0 or min(rgb.shape[:2]) < 24:
        return rgb.copy()
    a = cv.cvtColor(rgb,cv.COLOR_RGB2YCrCb).astype(np.float32)
    x = _deblock_axis(a,strength)
    y = _deblock_axis(a.transpose(1,0,2),strength)
    if not (x or y):
        return rgb.copy()
    return cv.cvtColor(_u8(a),cv.COLOR_YCrCb2RGB)


def restore_image(rgb: np.ndarray, method: str, strength: float = .55,
                  params: dict | None = None, denoise: float = 1.) -> np.ndarray:
    """params and denoise only matter to the methods that use them: blur and "learned"."""
    if method not in METHODS:
        raise ValueError("Phương pháp phục hồi không hợp lệ.")
    if not 0 <= strength <= 1:
        raise ValueError("Độ mạnh phải trong khoảng 0–100%.")
    if not isinstance(rgb,np.ndarray) or rgb.ndim!=3 or rgb.shape[2]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("Cần ảnh RGB 8-bit.")
    h,w = rgb.shape[:2]
    if min(w,h)<1 or w*h>MAX_PIXELS or max(w,h)>MAX_SIDE:
        raise ValueError("Ảnh vượt giới hạn 16 megapixel hoặc 16.000 px mỗi chiều.")
    if strength==0:
        return rgb.copy()
    if method=="auto":
        from srlab.image.recommendations import resolve_auto
        # Auto picks "learned" for blurred photos, where full denoising scored best.
        return restore_image(rgb,*resolve_auto(rgb,strength,params))
    if method=="learned":
        from srlab.image.learned import learned_rgb
        return learned_rgb(rgb,strength,denoise)
    if method=="detail":
        from srlab.image.native_detail import detail_rgb
        return detail_rgb(rgb,strength)
    if method=="face":
        from srlab.image.face import face_rgb
        return face_rgb(rgb,strength)
    if method in ("portrait","landscape","phone"):
        from srlab.image.profiles import profile_rgb
        return profile_rgb(rgb,method,strength)
    if method=="shadows":
        from srlab.image.shadows import shadows_rgb
        return shadows_rgb(rgb,strength)
    if method=="tone":
        from srlab.image.tone import tone_rgb
        return tone_rgb(rgb,strength)
    if method=="letters":
        from srlab.image.letters import letters_rgb
        return letters_rgb(rgb,strength)
    if method=="photo":
        return finish_photo(rgb,strength)
    if method=="denoise":
        return denoise_rgb(rgb,strength)
    if method=="ml_denoise":
        from srlab.image.ffdnet import ffdnet_rgb
        return ffdnet_rgb(rgb,strength)
    if method=="jpeg_ai":
        from srlab.image.jpeg_ai import deblock_ai_rgb
        return deblock_ai_rgb(rgb,strength)
    if method=="deblock":
        return deblock_rgb(rgb,strength)
    if min(h,w)<3:
        return rgb.copy()
    # Lazy so users of the other methods do not need FFT initialization.
    from srlab.image.deblur import deblur_rgb
    p = DEFAULTS | (params or {})
    if method=="deblur":
        return deblur_rgb(rgb,strength,**p)
    staged = deblock_rgb(rgb,.82*strength)
    # deblur_rgb reads outside a marked area, so denoise every tile without moving progress.
    with aside():
        staged = denoise_rgb(staged,.78*strength)
    return deblur_rgb(staged,.76*strength,**p)
