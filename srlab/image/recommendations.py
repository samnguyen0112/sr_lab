"""Lightweight on-device routing. These are cues, not a diagnosis."""
from __future__ import annotations
from functools import cache, lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from srlab.core.runtime import step
from srlab.image.deblur import deblur_rgb
from srlab.image.letters import needs_letters
from srlab.image.motion import MAX_LENGTH, echo, estimate_motion

LABELS = {
    "deblur": "Khử mờ",
    "learned": "Phục hồi AI",
    "denoise": "Khử nhiễu",
    "ml_denoise": "Khử nhiễu AI",
    "deblock": "Giảm lỗi JPEG",
    "jpeg_ai": "Giảm nén AI",
    "portrait": "Chân dung",
    "landscape": "Phong cảnh",
    "phone": "Ảnh điện thoại",
    "shadows": "Nâng vùng tối",
    "tone": "Sáng & màu",
    "letters": "Làm rõ chữ mờ",
    "detail": "Làm nét cạnh",
    "face": "Khuôn mặt AI",
}

# Estimated edge sigma (px). Sharp test photos score .35-.70, a real blur of
# sigma 1.5 or more scores above .85. See docs/NGHIEN-CUU.md.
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
# For photos without a clear fault. Picked by eye from four levels; see docs/NGHIEN-CUU.md.
TONE_STRENGTH = .70
# Before enlarging: below this grain level the network does better on its own.
NOISE_HEAVY = 9.
NOISE_LIGHT = 3.8
# Phones smooth their photos, which leaves coarse, weak grain that _noise reads as
# almost nothing. _grain_level sees it, but it also sees leaves and city lights, so from
# this level on superres.grain_strength decides.
GRAIN_SEEN = 1.2
# Percent of 8 px grid positions with a jump that stands out by eye. Phone and chat
# photos reach 9 without visible blocks; most JPEGs of quality 20 or less pass 14.
BLOCKS_SEEN = 12.
# There DnCNN-3 beat the classic filter on every test photo, by about 1.5 dB at this strength.
BLOCKS_STRENGTH = .80
GRAIN_BANDS = 14, 45, 75, 105, 140, 180, 239  # brightness, crushed blacks and whites left out
# A dark face: median and brightest tenth. Backlit and night faces scored 60-89 and
# 90-124, well lit ones 103-146 and 125-224. DIM_HIGHLIGHT: photos taken two
# stops too dark have no place brighter than this; properly lit ones started at 163.
DARK_FACE = 95, 125
DIM_HIGHLIGHT = 130
# Where the network's own denoising goes from light to full: edge sigma, grain.
SOFT_RANGE = .65, .85
GRAIN_RANGE = 2., 10.
LIGHTEST = .25  # 0 kept more texture but also more JPEG marks (lower SSIM)
BUSY_SHARE = .15  # of the photo with texture that stands out from the grain
# Grain leaves almost no two neighbours alike (.00-.03). Clean pages of small text
# can fool the grain estimate, but .13 or more of their neighbours are identical.
ALIKE_CLEAN = .10
PAGE_SOILED = 2.5  # grain or JPEG marks on the paper; clean pages have 0, JPEG quality 95 about 1.9
ALIKE_COLUMNS = .56  # turned pages have up to .53 (typewriter fonts), lit windows .57-.98
SHAKE_STRENGTH = .75
LETTERS_STRENGTH = .55
# A right repair still shows a trace of the shake it reduced (see motion.echo); a wrong
# one leaves ripples instead. Real shakes gave -.29 to -.04, harmful repairs up to .17.
ECHO_LEFT = -.10
TRIAL_SIDE = 1024  # px of the middle of the photo that the trial repair looks at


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


def _ink(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    paper=cv.medianBlur(gray,31)
    return cv.absdiff(gray,paper)>40,paper


def is_print(gray: np.ndarray, wide: int = 96, tall: int = 64, side: int = 1600,
             document: bool | None = None) -> bool:
    """is_document, and empty rows between lines of words. Scattered lights and brick walls have none.

    A page that fails is looked at once more as if it were turned by up to 7 degrees, or seen from aside.
    """
    if not (is_document(gray) if document is None else document):
        return False
    shrink=side/max(gray.shape)
    if shrink<1:
        gray=cv.resize(gray,None,fx=shrink,fy=shrink,interpolation=cv.INTER_AREA)
    down,across=gray.shape[0]//tall,gray.shape[1]//wide
    if not down or not across:
        return False
    ink=_ink(np.ascontiguousarray(gray))[0][:down*tall,:across*wide]
    rows=ink.reshape(down,tall,across,wide).mean(axis=3).swapaxes(1,2).reshape(-1,tall)
    rows=rows[rows.mean(axis=1)>.04]
    if not len(rows):
        return False
    return .1<=float(np.median((rows<.02).mean(axis=1)))<=.7 or _turned_print(ink,wide,tall)


def _leaning(parts: np.ndarray, tilt: float) -> np.ndarray:
    """Share of ink on lines down each part, leaning by tilt degrees. See _parts."""
    count,strip=parts.shape[1],8
    lean=np.tan(np.radians(tilt))*strip
    return sum(np.roll(parts[:,i],round(lean*(i-(count-1)/2)),axis=1) for i in range(count))/count


def _parts(ink: np.ndarray, reach: int) -> np.ndarray:
    """Ink cut into parts of reach rows, each summed up in strips of 8 rows."""
    return ink[:len(ink)//reach*reach].reshape(-1,reach//8,8,ink.shape[1]).mean(axis=2,dtype=np.float32)


def _turned_print(ink: np.ndarray, wide: int, tall: int) -> bool:
    """Do empty rows show up once the ink is straightened, without columns that repeat further down?

    Rows of lit windows and of bars return in the same columns, letters do not. Tables do as well, so
    this must not judge pages that pass without straightening. A tilt picked from many finds
    some gaps by chance, up to .11 between scattered lights. Most turned pages have .16 or more.
    """
    if len(ink)<2*tall:
        return False
    across=_parts(np.ascontiguousarray(ink.T),wide)
    rows=np.stack([_leaning(across,tilt).reshape(-1,tall) for tilt in range(-7,8)])
    rows=rows[:,rows[7].mean(axis=1)>.04]
    if not rows.shape[1] or not .14<=float(np.median((rows<.02).mean(axis=2),axis=1).max())<=.7:
        return False
    down=_parts(ink,tall)
    # Seen from aside, columns lean more than rows and each by its own angle.
    alike=[]
    for tilt in range(-16,17):
        columns=_leaning(down,tilt)
        below=np.roll(columns[1:],round(np.tan(np.radians(tilt))*tall),axis=1)
        a,b=(c.reshape(-1,wide)-c.reshape(-1,wide).mean(axis=1,keepdims=True) for c in (columns[:-1],below))
        alike.append((a*b).sum(axis=1)/np.sqrt((a*a).sum(axis=1)*(b*b).sum(axis=1)+1e-3))
    used=ink[:-tall].reshape(-1,tall,ink.shape[1]//wide,wide).mean(axis=(1,3)).ravel()>.04
    return bool(used.any()) and float(np.median(np.max(alike,axis=0)[used]))<ALIKE_COLUMNS


def page_noise(gray: np.ndarray, side: int = 2048) -> float:
    """Deviation in grey levels of the plain paper between the strokes of a page, from grain or JPEG marks.

    Dense small print leaves _noise nothing but strokes to look at, so it takes clean pages for very
    grainy ones. The diagonal difference passes over shading and the soft edges of slightly blurred print.
    """
    h,w=gray.shape
    if min(h,w)<32:
        return 0.
    y,x=max(0,h-side)//2,max(0,w-side)//2
    gray=np.ascontiguousarray(gray[y:y+side,x:x+side])
    ink,paper=_ink(gray)
    ink=cv.dilate(ink.astype(np.uint8),np.ones((3,3),np.uint8))
    a=gray.astype(np.float32)
    diag=(a[:-1,:-1]-a[1:,:-1]-a[:-1,1:]+a[1:,1:])*.5
    plain=(ink[:-1,:-1]|ink[1:,:-1]|ink[:-1,1:]|ink[1:,1:])==0
    if plain.sum()<100:
        return 0.
    # White or black paper cuts off half of the noise, which leaves 34% of its variance.
    ends=(paper>=250)|(paper<=5)
    return float(np.sqrt(np.mean(diag[plain]**2*np.where(ends[:-1,:-1][plain],2.93,1.))))


def _grain_level(gray: np.ndarray, cell: int = 24) -> float:
    """Fine-detail deviation left in the plainest places at nearly every brightness.

    Texture is strong in some tones and absent in others; grain is in all of them.
    One brightness band may be clean, because phones often smooth the sky fully.
    """
    rows,cols=(n//cell for n in gray.shape)
    if not rows or not cols:
        return 0.
    a=gray.astype(np.float32)
    def cells(x):
        return x[:rows*cell,:cols*cell].reshape(rows,cell,cols,cell).swapaxes(1,2).reshape(-1,cell*cell)
    level=cells(a).mean(axis=1)
    spread=cells(a-cv.GaussianBlur(a,(0,0),1.)).std(axis=1)
    lit=int(((level>14)&(level<239)).sum())
    found=[]
    for lo,hi in zip(GRAIN_BANDS,GRAIN_BANDS[1:]):
        band=spread[(level>lo)&(level<=hi)]
        if band.size>=max(12,.03*lit):
            found.append(float(np.quantile(band,.10)))
    return sorted(found)[min(1,len(found)-1)] if found else 0.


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


def _repair_fits(gray: np.ndarray, length: int, angle: int) -> bool:
    """Try the repair on the middle of the photo: does the result look like a shake undone?"""
    h,w=gray.shape
    y,x=max(0,(h-TRIAL_SIDE)//2),max(0,(w-TRIAL_SIDE)//2)
    part=cv.cvtColor(gray[y:y+TRIAL_SIDE,x:x+TRIAL_SIDE],cv.COLOR_GRAY2RGB)
    done=deblur_rgb(part,SHAKE_STRENGTH,motion=float(length),angle=float(angle))
    return echo(done[...,0],length,angle)<=ECHO_LEFT


def _shake(gray: np.ndarray, limit: float) -> dict | None:
    """Best straight-shake guess; sure if edges are also soft along its path and a trial repair fits."""
    step()
    found=estimate_motion(gray)
    step()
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
          and across is not None and along>=aspect*across and _repair_fits(gray,length,angle))
    return {"length":length,"angle":angle,"match":round(match,2),"sure":sure}


def _page_strength(noise: float) -> float:
    """FFDNet strength for a page, from page_noise: too much of it blurs small print."""
    return min(.70,max(.20,noise*noise/100))


def _grain_strength(noise: float) -> float:
    return min(.70,max(.35,noise/30))


def _blocks(patch: np.ndarray) -> float:
    """Percent of 8 px grid positions with a clear jump between two flat sides.

    The share at the strongest phase, less the usual share at the others. It looks
    at the size of the jump: nearly every JPEG has a grid, few have a visible one.
    """
    if min(patch.shape)<64:
        return 0.
    found=[]
    for p in (patch,patch.T):
        a=p.astype(np.float32)
        d=np.abs(a[:,1:]-a[:,:-1])
        jump=(d[:,1:-1]>=5) & (np.maximum(d[:,:-2],d[:,2:])<=5/3)
        share=np.array([jump[:,k::8].mean() for k in range(8)])
        found.append(share.max()-np.median(share))
    return 100*float(max(found))


def blockiness(gray: np.ndarray) -> float:
    """How visible the 8 px JPEG grid is, see _blocks."""
    return float(np.median([_blocks(p) for p in _crops(gray)]))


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


def _faces(gray: np.ndarray, side: int = 1200) -> list | None:
    """Brightness of each face-like place, as (median, brightest tenth).

    Searches a small copy of the whole photo. May miss side-facing or masked
    faces and take a statue for one. Not recognition. None: no detector.
    """
    detector=_detector()
    if detector is None:
        return None
    k=min(1.,side/max(gray.shape))
    if min(gray.shape)*k<48:
        return []
    small=cv.resize(gray,None,fx=k,fy=k,interpolation=cv.INTER_AREA) if k<1 else np.ascontiguousarray(gray)
    found=[]
    for x,y,w,h in detector.detectMultiScale(small,scaleFactor=1.12,minNeighbors=6,minSize=(30,30)):
        middle=small[y+h//5:y+4*h//5,x+w//4:x+3*w//4]  # skin, without hair and background
        found.append((float(np.median(middle)),float(np.quantile(middle,.90))))
    return found


def _dark_strength(gray: np.ndarray, faces: list | None) -> float:
    """Strength for raising the shadows, 0 if the photo is not too dark.

    A face counts as dark only if its highlights are dark too: dark skin in good
    light still has bright spots. Without one, the whole photo must lack bright
    places. City lights on a black sky are meant to look dark.
    """
    lack=0.
    bright,middle=np.quantile(gray,(.97,.50))
    if bright<=DIM_HIGHLIGHT and middle<=110 and float(np.mean(gray<=20))<.50:
        lack=min(.90,.65+(DIM_HIGHLIGHT-float(bright))/100)
    if any(mid<=DARK_FACE[0] and top<=DARK_FACE[1] for mid,top in faces or ()):
        lack=max(lack,.55)
    return lack


def grain_dose(rgb: np.ndarray, gray: np.ndarray) -> tuple[float, float]:
    """FFDNet strength for clear grain and its level, zeros if there is none. The quick test comes first."""
    if _grain_level(gray)<GRAIN_SEEN:
        return 0.,0.
    from srlab.image.superres import grain_strength
    return grain_strength(rgb)


def _grainless(rgb: np.ndarray) -> bool:
    left,right=rgb[:,:-1],rgb[:,1:]
    lit=left.max(axis=2)>4  # crushed blacks are alike in noisy night photos too
    return bool(lit.any()) and float(np.mean(np.all(left==right,axis=2)[lit]))>=ALIKE_CLEAN


def _blur_limit(gray: np.ndarray, full: int = 0) -> float:
    # Full-size phone photos are always a little soft at pixel level.
    return BLUR_SIGMA if max(gray.size,full)<=4_000_000 else BLUR_SIGMA_LARGE


def before_upscaling(rgb: np.ndarray, ai: float = .55) -> tuple[str, float, dict]:
    """Step worth running before enlarging: method ("" for none), strength, blur settings.

    Only grain that shows, straight shake and blurred text qualify. The enlarging
    network already handles other soft blur, JPEG marks and faint grain, and treating
    those twice scored worse than enlarging right away. See docs/NGHIEN-CUU.md.

    ai is the network's share in the enlarged photo (0 for bicubic, Lanczos). The
    network removes some fine grain too, so heavy grain needs more here when that
    share is small. Clear grain gets the strength that takes it away in any case.
    Pages of print are the exception: there JPEG marks and faint grain are worth removing.
    """
    step()
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    printed=is_print(gray)
    step()
    noise=page_noise(gray) if printed else float(np.median([_noise(p) for p in _crops(gray)]))
    step()
    if printed and noise>=PAGE_SOILED:
        return "ml_denoise",_page_strength(noise),{}
    if noise>=NOISE_HEAVY:
        if _grainless(rgb):
            return "",0.,{}
        return "ml_denoise",max(min(1.,noise/30*(1.4-.8*ai)),grain_dose(rgb,gray)[0]),{}
    motion=_shake(gray,_blur_limit(gray)) if noise<NOISE_LIGHT else None
    if motion and motion["sure"]:
        return "deblur",SHAKE_STRENGTH,{"motion":float(motion["length"]),"angle":float(motion["angle"])}
    step()
    if needs_letters(gray):
        return "letters",LETTERS_STRENGTH,{}
    if printed:
        return "",0.,{}
    step()
    dose,_=grain_dose(rgb,gray)
    return ("ml_denoise",dose,{}) if dose else ("",0.,{})


def _busy_share(gray: np.ndarray, noise: float, size: int = 1200) -> float:
    """Share of the photo whose fine texture is stronger than its grain."""
    h,w=gray.shape
    y,x=max(0,(h-size)//2),max(0,(w-size)//2)
    a=gray[y:y+size,x:x+size].astype(np.float32)
    detail=a-cv.GaussianBlur(a,(0,0),1.)
    return float(np.mean(cv.blur(detail*detail,(9,9))>(2+noise)**2))


def denoise_level(rgb: np.ndarray, scale: float = 1) -> float:
    """How strongly Real-ESRGAN should denoise this photo: .25, .5, .75 or 1.

    Sharp, clean photos keep their fur, cloth and grass with the light training.
    Soft or grainy ones need the strong one, and so do photos too smooth to have
    any texture worth keeping. Few levels, because each has to be prepared once.
    Beyond x2 most texture is guessed, and the strong training guesses better.
    """
    if scale > 2:
        return 1.
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    blur=_blur(gray)
    if blur is None:
        return 1.
    noise=float(np.median([_noise(p) for p in _crops(gray)]))
    if _busy_share(gray,noise)<BUSY_SHARE:
        return 1.
    need=max((x-low)/(high-low) for x,(low,high) in ((blur,SOFT_RANGE),(noise,GRAIN_RANGE)))
    return float(np.clip(round(4*(LIGHTEST+(1-LIGHTEST)*need))/4,LIGHTEST,1.))


def analyze(rgb: np.ndarray, explain: bool = True, full: int = 0) -> dict:
    """The method to use and why. Without explain, the reason leaves out what takes extra time to find out.

    full is the pixel count of the photo that rgb was cut from, if it was.
    """
    step()
    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
    h,w=gray.shape
    patches=list(_crops(gray))
    document=is_document(gray)
    step()
    printed=is_print(gray,document=document)
    step()
    noise=page_noise(gray) if printed else float(np.median([_noise(p) for p in patches]))
    step()
    grain=_grain_level(gray)
    step()
    block=blockiness(gray)
    faces=_faces(gray)
    step()
    dark=_dark_strength(gray,faces)
    face=None if faces is None else len(faces)
    @cache
    def dose():  # takes a second or more, so only the branches that need it ask
        return 0. if dark or printed else grain_dose(rgb,gray)[0]
    step()
    blur=_blur(gray)
    limit=_blur_limit(gray)
    blurred=blur is not None and blur>=limit
    # A dark part of a large photo is brightened like the whole one. Other soft
    # cuts keep the stricter limit: the network cleans them better.
    too_soft=blurred and blur>=_blur_limit(gray,full)
    motion=_shake(gray,limit)
    step()
    contrast=float(np.median([np.std(p) for p in patches]))
    if noise<7.2 and not (motion and motion["sure"]) and needs_letters(gray):
        method,strength,reason="letters",LETTERS_STRENGTH,(
            "Ảnh chụp chữ bị mờ. Tách các nét chữ dính nhau và bỏ quầng sáng; nét đã dính hẳn thì không lấy lại được, nên đừng dựa vào kết quả để đọc số hay tên.")
    elif dark and not too_soft and not (motion and motion["sure"]):
        from srlab.image.shadows import grain_step
        grainy=explain and grain_step(rgb,dark)>=.15
        method,strength,reason="shadows",dark,(
            "Mặt hoặc phần lớn ảnh bị tối. Nâng sáng vùng tối, giữ vùng đang sáng."
            +(" Ảnh có hạt nên được khử hạt trước, vì làm sáng sẽ khiến hạt lộ rõ." if grainy else ""))
    elif printed and noise>=PAGE_SOILED:
        method,strength,reason="ml_denoise",_page_strength(noise),(
            "Trang chữ có hạt hoặc vết nén quanh nét chữ. Mức khử theo đúng độ bẩn của nền giấy để nét nhỏ không bị mờ.")
    elif noise>=7.2:
        method,strength,reason="ml_denoise",max(_grain_strength(noise),dose()),(
            "Một số vùng ít cạnh có hạt rõ. Thử khử nhiễu trước; kiểm tra tóc và chữ nhỏ ở 100%.")
    elif noise>=NOISE_LIGHT and not dose():
        method,strength,reason="denoise",.40,(
            "Có dấu hiệu nhiễu nhẹ ở vùng phẳng. Bắt đầu nhẹ để tránh làm bệt kết cấu.")
    elif motion and motion["sure"]:
        method,strength,reason="deblur",SHAKE_STRENGTH,(
            f"Ảnh có vẻ bị rung khoảng {motion['length']} px theo góc {motion['angle']}°. Nếu thấy bóng đôi hoặc gợn sóng, hãy giảm độ mạnh.")
    elif blurred:
        method,strength,reason="learned",.80,(
            "Các cạnh đều mềm, ảnh có vẻ bị mờ. Nếu vệt mờ kéo dài theo một hướng, hãy thử Khử mờ với Rung có hướng.")
    elif block>=BLOCKS_SEEN:
        method,strength,reason="jpeg_ai",BLOCKS_STRENGTH,(
            "Ảnh bị vỡ ô vuông do nén JPEG mạnh. Giảm nén AI làm mờ các ô và viền nhiễu; chi tiết đã mất khi nén thì không lấy lại được.")
    elif dose():
        method,strength,reason="ml_denoise",dose(),(
            "Có hạt rõ ở hầu hết các vùng sáng tối, thường gặp ở ảnh chụp thiếu sáng. Mức khử được chọn vừa đủ để hạt mất đi; nếu da hoặc vải mịn quá, hãy giảm độ mạnh.")
    elif document:  # pages and screenshots keep their own colours
        method,strength,reason="phone",.40,(
            "Ảnh giống trang chữ hoặc ảnh chụp màn hình và không thấy lỗi nổi trội. Chỉ chỉnh nhẹ, không tăng màu.")
    elif not face and min(h,w)<500:
        method,strength,reason="detail",.42,(
            "Ảnh nhỏ nhưng không thấy dấu hiệu nhiễu hay khối mạnh. Thử tăng rõ các cạnh sẵn có ở nguyên kích thước.")
    else:
        method,strength,reason="tone",TONE_STRENGTH,(
            "Không thấy một lỗi nổi trội qua các vùng lấy mẫu. Chỉnh sáng, tương phản và màu theo ảnh; cảnh đêm gần như giữ nguyên.")
    return {"method":method,"label":LABELS[method],"strength":round(strength,2),"reason":reason,
            "motion":motion,"document":document,"width":w,"height":h,"signals":{"noise":round(noise,2),"grain":round(grain,2),"blockiness":round(block,2),
            "face_count":face,"softness":None if blur is None else round(blur,2),"contrast":round(contrast,2)}}


def resolve_auto(rgb: np.ndarray, strength: float, params: dict | None, full: int = 0) -> tuple[str, float, dict]:
    """Turn "auto" into a concrete method, strength and blur settings."""
    choice=analyze(rgb,explain=False,full=full)
    params=dict(params or {})
    if choice["method"]=="deblur":
        params.update(motion=float(choice["motion"]["length"]),angle=float(choice["motion"]["angle"]))
    return choice["method"],min(1.,strength*choice["strength"]/.55),params
