"""Native local contrast for already-present edges, with noise/halo guards."""
from __future__ import annotations

import cv2 as cv
import numpy as np

from srlab.core.runtime import step

_STRIPE=288
_HALO=16
_ELEM=cv.getStructuringElement(cv.MORPH_RECT,(3,3))


def _band(y: np.ndarray, strength: float) -> np.ndarray:
    base=cv.GaussianBlur(y,(0,0),.82)
    broad=cv.GaussianBlur(y,(0,0),2.05)
    high=y-base
    mid=base-broad
    # Gradients on the smoothed signal: structure rather than isolated grain.
    gx=cv.Sobel(base,cv.CV_32F,1,0,ksize=3,scale=.125)
    gy=cv.Sobel(base,cv.CV_32F,0,1,ksize=3,scale=.125)
    xx=cv.GaussianBlur(gx*gx,(0,0),1.25)
    yy=cv.GaussianBlur(gy*gy,(0,0),1.25)
    xy=cv.GaussianBlur(gx*gy,(0,0),1.25)
    energy=xx+yy
    coher=np.sqrt((xx-yy)**2+4*xy**2)/(energy+2.)
    mag=np.sqrt(energy)
    edge=np.clip((mag-1.5)/8.,0,1) * np.clip((coher-.14)/.57,0,1)
    exposure=np.clip((y-11)/31,0,1)*np.clip((248-y)/37,0,1)
    band=np.sign(high)*np.maximum(np.abs(high)-1.35,0)
    correction=(.95*band+.54*mid)*edge*exposure
    v=y+strength*np.clip(correction,-13,13)
    # Keep the amplified edge inside the observed local range (save ±1 level),
    # rather than creating a lighter/darker outline absent from the input.
    v=np.clip(v,cv.erode(y,_ELEM)-1,cv.dilate(y,_ELEM)+1)
    return np.rint(np.clip(v,0,255)).astype(np.uint8)


def detail_rgb(rgb: np.ndarray, strength: float) -> np.ndarray:
    if strength==0 or min(rgb.shape[:2])<3:
        return rgb.copy()
    h=rgb.shape[0]
    out=np.empty_like(rgb)
    for y in range(0,h,_STRIPE):
        step(y,h)
        y1=min(h,y+_STRIPE)
        lo=max(0,y-_HALO)
        hi=min(h,y1+_HALO)
        block=rgb[lo:hi]
        ycc=cv.cvtColor(block,cv.COLOR_RGB2YCrCb)
        plane=ycc[:,:,0].copy()
        new=_band(plane.astype(np.float32),strength)
        ycc[:,:,0]=new
        result=cv.cvtColor(ycc,cv.COLOR_YCrCb2RGB)
        result[new==plane]=block[new==plane]
        out[y:y1]=result[y-lo:y1-lo]
    step(h,h)
    return out
