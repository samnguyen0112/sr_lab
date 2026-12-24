"""Lightweight on-device routing. These are cues, not a diagnosis."""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from motion import MAX_LENGTH, estimate_motion

LABELS = {
    "deblur": "Khử mờ",
    "learned": "Phục hồi AI",
    "denoise": "Khử nhiễu",
    "ml_denoise": "Khử nhiễu AI",
    "deblock": "Giảm lỗi JPEG",
    "portrait": "Chân dung",
    "landscape": "Phong cảnh",
    "phone": "Ảnh điện thoại",
    "detail": "Tăng chi tiết 1×",
}

# Estimated edge sigma (px). Sharp test photos score .35-.70, a real blur of
# sigma 1.5 or more scores above .85. See NGHIEN-CUU.md.
BLUR_SIGMA = .80
BLUR_SIGMA_LARGE = 1.10
# Spectrum match (0-1) with a straight camera shake. Auto deblurs only when sure:
# curved shake and regular textures often reach .75, and deblurring them does harm.
MOTION_SURE = .80
MOTION_GUESS = .60
# A straight shake softens the edges across its path and leaves the others alone.
# A near-perfect spectrum match needs a small difference, a weaker one a clear one.
SHAKE_ASPECT = 1.35
MOTION_CLEAR, CLEAR_ASPECT = .90, 1.10
# Before enlarging: below this grain level the network does better on its own.
NOISE_HEAVY = 9.
NOISE_LIGHT = 3.8
# Grain leaves almost no two neighbours alike (.00-.03). Clean pages of small text
# can fool the grain estimate, but .13 or more of their neighbours are identical.
ALIKE_CLEAN = .10
SHAKE_STRENGTH = .75


def _crops(gray: np.ndarray, size: int = 288):
    h,w=gray.shape
    ph,pw=min(size,h),min(size,w)
    for y,x in dict.fromkeys([(0,0),((h-ph)//2,(w-pw)//2),(h-ph,w-pw)]):
        yield np.ascontiguousarray(gray[y:y+ph,x:x+pw])


def _noise(patch: np.ndarray) -> float:
    if min(patch.shape)<8:
        return 0.
    a=patch.astype(np.float32)
    lo=cv.GaussianBlur(a,(0,0),1.35)
    # Unit-norm, 2x2 diagonal high-pass; valid flat neighborhoods only.
    diag=(a[:-1,:-1]-a[1:,:-1]-a[:-1,1:]+a[1:,1:])*.5
    gx=cv.Sobel(lo,cv.CV_32F,1,0,ksize=3,scale=.125)[:-1,:-1]
    gy=cv.Sobel(lo,cv.CV_32F,0,1,ksize=3,scale=.125)[:-1,:-1]
    mag=cv.magnitude(gx,gy)
    good=(mag<=max(2.,float(np.quantile(mag,.30)))) & (lo[:-1,:-1]>14) & (lo[:-1,:-1]<239)
    vals=diag[good]
    if vals.size<36:
        return 0.
    return float(np.median(np.abs(vals-np.median(vals)))/.67449)


def _edge_sigma(patch: np.ndarray, angle: float | None = None) -> float | None:
    """Edge spread as a Gaussian sigma in pixels (gradient ratio, Zhuo & Sim 2011).

    Re-blurring weakens a sharp edge more than one that is already soft. The
    lower quartile follows the sharpest edges, so a blurred background alone
    does not count. With an angle, only edges crossed in that direction are
    used. None means too few edges to judge.
    """
    if min(patch.shape)<32:
        return None
    def slope(x):
        return cv.Sobel(x,cv.CV_32F,1,0,scale=.125),cv.Sobel(x,cv.CV_32F,0,1,scale=.125)
    a=cv.GaussianBlur(patch.astype(np.float32),(0,0),.6)
    gx,gy=slope(a)
    g,soft=cv.magnitude(gx,gy),cv.magnitude(*slope(cv.GaussianBlur(a,(0,0),1.)))
    use=np.ones(g.shape,bool)
    if angle is not None:
        t=np.radians(angle)
        use=np.abs(gx*np.cos(t)+gy*np.sin(t))>.9*g
        if use.sum()<25:
            return None
    peak=use&(g>=cv.dilate(g,np.ones((3,3),np.uint8))-1e-3)&(g>max(3.,float(np.quantile(g[use],.90))))
    peak[:4]=peak[-4:]=False
    peak[:,:4]=peak[:,-4:]=False
    if peak.sum()<25:
        return None
    ratio=np.maximum(g[peak]/np.maximum(soft[peak],1e-3),1.01)
    return float(np.quantile(1/np.sqrt(ratio*ratio-1),.25))


def _blur(gray: np.ndarray, size: int = 288, angle: float | None = None) -> float | None:
    """Sharpest of up to 9 regions: a photo is blurred only if all of it is."""
    h,w=gray.shape
    ph,pw=min(size,h),min(size,w)
    found=[_edge_sigma(gray[y:y+ph,x:x+pw],angle) for y in sorted({0,(h-ph)//2,h-ph})
           for x in sorted({0,(w-pw)//2,w-pw})]
    return min((s for s in found if s is not None),default=None)


def _shake(gray: np.ndarray, limit: float) -> dict | None:
    """Best straight-shake guess; sure if edges are also soft along its path."""
    found=estimate_motion(gray)
    if found is None or found[2]<MOTION_GUESS:
        return None
    length,angle,match=found
    along=_blur(gray,angle=angle)
    if along is not None and along<.75*limit:
        return None  # crisp edges along the path: a sharp photo with regular texture
    across=_blur(gray,angle=angle+90)
    aspect=CLEAR_ASPECT if match>=MOTION_CLEAR else SHAKE_ASPECT
    # A guess at the end of the search range may belong to something longer.
    sure=(match>=MOTION_SURE and length<MAX_LENGTH-1 and along is not None and along>=limit
          and across is not None and along>=aspect*across)
    return {"length":length,"angle":angle,"match":round(match,2),"sure":sure}


def _grain_strength(noise: float) -> float:
    return min(.70,max(.35,noise/30))


def _grid(patch: np.ndarray) -> float:
    h,w=patch.shape
    if min(h,w)<64:
        return 0.
    energies=[]
    for p in (patch,patch.T):
        a=p.astype(np.float32)
        d=np.abs(a[:,1:]-a[:,:-1])
        # Look at repeated moderate jumps in otherwise locally flat rows.
        e=np.maximum(d[:,1:-1]-.50*(d[:,:-2]+d[:,2:]),0)
        e=np.where((d[:,1:-1]<32) & (np.maximum(d[:,:-2],d[:,2:])<11),e,0.)
        candidates=np.array([e[:,k::8].mean() for k in range(8)])
        mid=float(np.median(candidates))
        top=float(candidates.max())
        energies.append((top-mid)/(mid+.5))
    return max(energies)


def is_document(gray: np.ndarray, cell: int = 32, side: int = 1600) -> bool:
    """Does the image look like printed text? A hint, not a certainty.

    A cell counts as text when most of it is one flat paper level, the rest is
    ink on one side of that level only, and rows cross the ink several times.
    Regular line patterns such as brick walls can pass; handwriting often fails.
    """
    shrink=side/max(gray.shape)
    if shrink<1:
        gray=cv.resize(gray,None,fx=shrink,fy=shrink,interpolation=cv.INTER_AREA)
    rows,cols=(n//cell for n in gray.shape)
    if not rows or not cols:
        return False
    a=gray[:rows*cell,:cols*cell].reshape(rows,cell,cols,cell).swapaxes(1,2).reshape(-1,cell,cell).astype(np.float32)
    flat=a.reshape(len(a),-1)
    low,paper,high=np.quantile(flat,(.02,.5,.98),axis=1)
    spread=high-low
    d=a-paper[:,None,None]
    far=np.maximum(20,.35*spread)[:,None,None]
    dark,light=(d<-far).mean((1,2)),(d>far).mean((1,2))
    ink=np.where((dark>light)[:,None,None],d<-far,d>far)
    share,other=np.maximum(dark,light),np.minimum(dark,light)
    crossings=(ink[:,:,1:]!=ink[:,:,:-1]).sum((1,2))/cell
    busy=spread>=45
    text=busy&(share>.05)&(share<.45)&(other<.02)&((np.abs(d)<10).mean((1,2))>.35)&(crossings>1.5)
    return bool(busy.mean()>=.2 and text.sum()>=.4*busy.sum())


@lru_cache(maxsize=1)
def _detector():
    model=Path(cv.data.haarcascades)/"haarcascade_frontalface_default.xml"
    cascade=cv.CascadeClassifier(str(model)) if model.is_file() else None
    return None if cascade is None or cascade.empty() else cascade


def _face_count(gray: np.ndarray) -> int | None:
    # Search a bounded central region at native input pitch. May miss small,
    # off-center, side-facing or masked faces. Not recognition.
    detector=_detector()
    if detector is None:
        return None
    h,w=gray.shape
    ph,pw=min(h,720),min(w,720)
    y,x=(h-ph)//2,(w-pw)//2
    if min(ph,pw)<48:
        return 0
    central=np.ascontiguousarray(gray[y:y+ph,x:x+pw])
    return len(detector.detectMultiScale(central,scaleFactor=1.18,minNeighbors=5,minSize=(36,36)))


def _grainless(rgb: np.ndarray) -> bool:
    left,right=rgb[:,:-1],rgb[:,1:]
    lit=left.max(axis=2)>4  # crushed blacks are alike in noisy night photos too
    return bool(lit.any()) and float(np.mean(np.all(left==right,axis=2)[lit]))>=ALIKE_CLEAN


def _blur_limit(gray: np.ndarray) -> float:
    # Full-size phone photos are always a little soft at pixel level.
    return BLUR_SIGMA if gray.size<=4_000_000 else BLUR_SIGMA_LARGE


def before_upscaling(rgb: np.ndarray, ai: float = .55) -> tuple[str, float, dict]:
    """Step worth running before enlarging: method ("" for none), strength, blur settings.

    Only heavy grain and straight shake qualify. The enlarging network already
    handles soft blur, JPEG marks and light grain, and treating those twice
    scored worse than enlarging right away. See NGHIEN-CUU.md.

    ai is the network's share in the enlarged photo (0 for bicubic, Lanczos). The
    network removes grain too, so the larger its share, the lighter this step.
    """
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    noise=float(np.median([_noise(p) for p in _crops(gray)]))
    if noise>=NOISE_HEAVY:
        if _grainless(rgb):
            return "",0.,{}
        return "ml_denoise",min(1.,noise/30*(1.4-.8*ai)),{}
    motion=_shake(gray,_blur_limit(gray)) if noise<NOISE_LIGHT else None
    if motion and motion["sure"]:
        return "deblur",SHAKE_STRENGTH,{"motion":float(motion["length"]),"angle":float(motion["angle"])}
    return "",0.,{}


def analyze(rgb: np.ndarray) -> dict:
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    h,w=gray.shape
    patches=list(_crops(gray))
    noise=float(np.median([_noise(p) for p in patches]))
    block=float(np.median([_grid(p) for p in patches]))
    face=_face_count(gray)
    blur=_blur(gray)
    limit=_blur_limit(gray)
    blurred=blur is not None and blur>=limit
    motion=_shake(gray,limit)
    contrast=float(np.median([np.std(p) for p in patches]))
    if noise>=7.2:
        method,strength,reason="ml_denoise",_grain_strength(noise),(
            "Một số vùng ít cạnh có hạt rõ. Thử khử nhiễu trước; kiểm tra tóc và chữ nhỏ ở 100%.")
    elif noise>=NOISE_LIGHT:
        method,strength,reason="denoise",.40,(
            "Có dấu hiệu nhiễu nhẹ ở vùng phẳng. Bắt đầu nhẹ để tránh làm bệt kết cấu.")
    elif motion and motion["sure"]:
        method,strength,reason="deblur",SHAKE_STRENGTH,(
            f"Ảnh có vẻ bị rung khoảng {motion['length']} px theo góc {motion['angle']}°. Nếu thấy bóng đôi hoặc gợn sóng, hãy giảm độ mạnh.")
    elif blurred:
        method,strength,reason="learned",.80,(
            "Các cạnh đều mềm, ảnh có vẻ bị mờ. Nếu vệt mờ kéo dài theo một hướng, hãy thử Khử mờ với Rung có hướng.")
    elif block>=.40:
        method,strength,reason="deblock",.50,(
            "Có dấu hiệu bước nhảy lặp lại theo lưới 8 px. Giảm lỗi JPEG trước khi tăng nét.")
    elif face:
        method,strength,reason="portrait",.45,(
            "Phát hiện vùng giống khuôn mặt ở gần trung tâm. Chân dung chỉnh nhẹ tông và cạnh; không dựng lại mặt.")
    elif min(h,w)<500:
        method,strength,reason="detail",.42,(
            "Ảnh nhỏ nhưng không thấy dấu hiệu nhiễu hay khối mạnh. Thử tăng rõ các cạnh sẵn có ở nguyên kích thước.")
    else:
        method,strength,reason="phone",.40,(
            "Không thấy một lỗi nổi trội qua các vùng lấy mẫu. Thử chỉnh ảnh điện thoại nhẹ, hoặc giữ gốc nếu ảnh đã ổn.")
    return {"method":method,"label":LABELS[method],"strength":round(strength,2),"reason":reason,
            "motion":motion,"document":is_document(gray),"width":w,"height":h,"signals":{"noise":round(noise,2),"blockiness":round(block,2),
            "face_count":face,"softness":None if blur is None else round(blur,2),"contrast":round(contrast,2)}}


def resolve_auto(rgb: np.ndarray, strength: float, params: dict | None) -> tuple[str, float, dict]:
    """Turn "auto" into a concrete method, strength and blur settings."""
    choice=analyze(rgb)
    params=dict(params or {})
    if choice["method"]=="deblur":
        params.update(motion=float(choice["motion"]["length"]),angle=float(choice["motion"]["angle"]))
    return choice["method"],min(1.,strength*choice["strength"]/.55),params
