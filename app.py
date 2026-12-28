"""SR Lab v4: photo restoration at 1×, photo and video super resolution at ×2/×4.

Listens on this computer only. A phone gets in through `tailscale serve`, see README.
"""
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from time import perf_counter
import argparse
import math
import re

import cv2 as cv
import numpy as np
from flask import Flask, g, jsonify, redirect, render_template, request, send_file
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError
from PIL.PngImagePlugin import PngInfo
from pillow_heif import register_heif_opener
from waitress import serve
from werkzeug.exceptions import RequestEntityTooLarge

import replies
from area import blend_area, read_area
from batch import SaveError, photos, save, set_output_root
from crop import read_crop
from engine import InferenceError, ModelError
from face import FaceError, face_restore
from film import film_grain
from restore import METHODS, RESTORATION_METHODS, MAX_PIXELS, MAX_SIDE, restore_image
from restore_bench import benchmark_restore
from runtime import WORK, Cancelled, awake, cancel, current_stage, job, only, progress, stage, step
from superres import PHOTO_SCALES, SR_METHODS, check_size, interpolate, screen_scale, upscale_rgb
from superres_bench import SR_DEGRADATIONS, benchmark_sr
from video_api import MAX_UPLOAD as MAX_VIDEO_UPLOAD, video

ROOT = Path(__file__).resolve().parent
app = Flask(__name__, template_folder=str(ROOT / 'web'))
MAX_UPLOAD = 64*1024*1024
app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD, MAX_FORM_PARTS=20,
                  TRUSTED_HOSTS=['localhost','127.0.0.1','.ts.net'])  # .ts.net: Tailscale
register_heif_opener()
FORMATS = {'PNG','JPEG','WEBP','BMP','HEIF','MPO'}
# Phones store extra frames (depth, gain map, burst) behind the main photo.
MAIN_FRAME_ONLY = {'HEIF','MPO'}
FIRST_STEPS = ('','auto','deblur','letters','ml_denoise','jpeg_ai')  # before enlarging
DEGRADATIONS = ('noise','jpeg','blur','motion','mixed')
BENCH_MAX = 4_000_000
MAX_OPEN_PIXELS = 110_000_000  # /api/open shrinks these to MAX_PIXELS
Image.MAX_IMAGE_PIXELS = MAX_OPEN_PIXELS
app.register_blueprint(video)
app.register_blueprint(photos)


@app.after_request
def headers(response):
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['X-Frame-Options'] = 'DENY'
    if g.get('ticket'):
        response.direct_passthrough = False
        kept = [(k,v) for k,v in response.headers if k.startswith('X-') or k == 'Content-Type']
        replies.finish(g.ticket,response.status_code,kept,response.get_data())
    return response


@app.before_request
def local_post():
    if 'Tailscale-Funnel-Request' in request.headers:  # `tailscale funnel` opens it to everyone
        return jsonify(error='SR Lab chỉ dành cho thiết bị của bạn. Hãy dùng tailscale serve, không dùng tailscale funnel.'), 403
    if request.path == '/api/video/open':
        request.max_content_length = MAX_VIDEO_UPLOAD
    origin = request.headers.get('Origin')
    if request.method == 'POST' and origin and origin != request.host_url.rstrip('/') and request.path != '/share':
        return jsonify(error='Yêu cầu phải đến từ trang SR Lab.'), 403
    if request.method == 'POST':
        g.ticket,reply = replies.begin(request.headers.get('X-Ticket',''))
        if reply:
            return replay(reply)


@app.teardown_request
def ended(_error):
    if g.get('ticket'):
        replies.drop(g.ticket)


def replay(reply):
    status,kept,body = reply
    return app.response_class(body,status,kept)


@app.get('/')
def index():
    return render_template('index.html')


@app.get('/style.css')
def style():
    return send_file(ROOT/'web'/'style.css',mimetype='text/css')


@app.get('/<any(main,phone,video,batch,area,crop,map,resume,sw):name>.js')
def script(name):
    return send_file(ROOT/'web'/f'{name}.js',mimetype='text/javascript')


@app.get('/manifest.webmanifest')
def manifest():
    return send_file(ROOT/'web'/'manifest.webmanifest',mimetype='application/manifest+json')


@app.get('/<any("icon-192","icon-512","icon-maskable","apple-touch-icon"):name>.png')
def icon(name):
    return send_file(ROOT/'web'/f'{name}.png',mimetype='image/png')


@app.post('/share')
def share():
    # sw.js normally takes photos shared on Android. This runs only when it is missing; opening the page
    # installs it again, so sharing once more works. The photos sent here are not read.
    return redirect('/?share',303)


@app.get('/api/sample')
def sample():
    return send_file(ROOT/'examples'/'nasa-astronaut.png',mimetype='image/png')


@contextmanager
def work():
    # Registered before waiting for the lock, so a queued job can be stopped too.
    with job(request.form.get('job','')[:64]), WORK, awake():
        step()
        yield


def capture_date(src):
    """EXIF with only the time the photo was taken: no location, camera or owner."""
    try:
        exif = src.getexif()
        details = exif.get_ifd(ExifTags.IFD.Exif)
    except Exception:  # damaged metadata must not stop the photo from opening
        return {}
    def pick(source,tags,pattern):
        found = {tag:str(source.get(tag,'')).strip(' \0') for tag in tags}
        return {tag:value for tag,value in found.items() if re.fullmatch(pattern,value)}
    moment, zone = r'[12]\d{3}:\d\d:\d\d \d\d:\d\d:\d\d', r'[+-]\d\d:\d\d'
    base = ExifTags.Base
    main = pick(exif,[base.DateTime],moment)
    taken = pick(details,[base.DateTimeOriginal,base.DateTimeDigitized],moment)
    if taken:
        taken |= pick(details,[base.OffsetTimeOriginal,base.OffsetTimeDigitized],zone)
    if not main and not taken:
        return {}
    kept = Image.Exif()
    kept.update(main)
    if taken:
        kept[ExifTags.IFD.Exif] = taken
    moments = {**main,**taken}
    return {'exif':kept.tobytes(),
            'taken':next(moments[tag] for tag in (base.DateTimeOriginal,base.DateTimeDigitized,base.DateTime) if tag in moments)}


def read_image(shrink=False):
    """Pixels, transparency, and what the result keeps from the file: colour profile and capture date.

    With the form field "shrink", a photo above the size limit is made smaller
    instead of refused. With "crop", only that part of the (smaller) photo;
    g.full is then the pixel count of the whole photo, otherwise 0.
    """
    file = request.files.get('image')
    crop = request.form.get('crop')
    if crop is not None and shrink:
        raise ValueError('Cắt vùng chỉ dùng cho từng ảnh, không dùng cho danh sách.')
    if file is None:
        raise ValueError('Hãy chọn một ảnh PNG, JPG, HEIC, WebP hoặc BMP.')
    shrink = shrink or request.form.get('shrink') == '1'
    with Image.open(file.stream) as src:
        if (src.format not in FORMATS or
                getattr(src,'is_animated',False) and src.format not in MAIN_FRAME_ONLY):
            raise ValueError('Chỉ hỗ trợ PNG, JPG, HEIC, WebP hoặc BMP tĩnh.')
        w,h = src.size
        fit = min(1.,math.sqrt(MAX_PIXELS/(w*h)),MAX_SIDE/max(w,h))
        if w*h > MAX_OPEN_PIXELS:
            raise ValueError('Ảnh vượt giới hạn 110 megapixel.')
        if fit < 1 and not shrink:
            raise ValueError('Ảnh vượt giới hạn 16 megapixel hoặc 16.000 px mỗi chiều.')
        g.shrunk = fit < 1
        meta = capture_date(src)
        src = ImageOps.exif_transpose(src)
        w,h = [max(1,int(n*fit)) for n in src.size] if fit < 1 else src.size  # sizeFor in web/main.js
        g.full = 0 if crop is None else w*h
        part = None if crop is None else read_crop(crop,h,w)
        if part and fit == 1:  # before the conversions below, which then have less to do
            src,part = src.crop(part),None  # keeps src.info
        if src.mode in ('RGB','RGBA') and src.info.get('icc_profile'):
            meta['icc_profile'] = src.info['icc_profile']
        if src.mode.startswith('I;16'):
            # Pillow clamps values above 255 on convert('RGB'); scale 0..65535 -> 0..255 first.
            raw = np.asarray(src,dtype=np.uint16)
            grey = ((raw.astype(np.uint32)+128)//257).astype(np.uint8)
            transparent = src.info.get('transparency')
            src = Image.fromarray(grey,'L')
            if isinstance(transparent,int):
                src = src.convert('LA')
                src.putalpha(Image.fromarray(np.where(raw == transparent,0,255).astype(np.uint8),'L'))
        alpha = None
        if 'A' in src.getbands() or 'transparency' in src.info:
            src = src.convert('RGBA')
        else:
            src = src.convert('RGB')
        if fit < 1:
            src = src.resize((w,h),Image.Resampling.LANCZOS)
        if part:
            src = src.crop(part)
        if src.mode == 'RGBA':
            alpha = np.array(src.getchannel('A'))
        return np.array(src.convert('RGB')), alpha, meta


def encode(rgb,alpha,meta,jpeg=False):
    """File contents and extension. A transparent photo stays PNG, which JPEG cannot hold."""
    image = Image.fromarray(rgb)
    handle = BytesIO()
    kept = {key:meta[key] for key in ('exif','icc_profile') if key in meta}
    if jpeg and (alpha is None or alpha.min() == 255):
        image.save(handle,'JPEG',quality=95,subsampling=0,**kept)
        return handle,'jpg'
    if alpha is not None:
        image.putalpha(Image.fromarray(alpha))
    info = PngInfo()
    if 'taken' in meta:
        info.add_text('Creation Time',meta['taken'])  # Windows ignores EXIF in PNG files
    image.save(handle,'PNG',compress_level=3,pnginfo=info,**kept)
    return handle,'png'


def image_response(rgb,alpha,meta,name,elapsed,jpeg=False):
    handle,extension = encode(rgb,alpha,meta,jpeg)
    handle.seek(0)
    response = send_file(handle,mimetype='image/jpeg' if extension == 'jpg' else 'image/png',
                         download_name=f'{name}.{extension}')
    response.headers['X-Elapsed-Ms'] = f'{elapsed:.2f}'
    return response


def batch_id():
    return request.form.get('batch','')[:64]


def result_response(rgb,alpha,meta,name,elapsed):
    """The photo itself or, for a photo list, where it was saved."""
    jpeg = request.form.get('format') == 'jpg'
    if not batch_id():
        return image_response(rgb,alpha,meta,f'sr-lab-{name}',elapsed,jpeg)
    handle,extension = encode(rgb,alpha,meta,jpeg)
    step()  # Stop may have been pressed during the encoding.
    saved = save(batch_id(),request.form.get('item','')[:64],request.files['image'].filename or '',
                 f'-{name}.{extension}',handle.getvalue())
    response = jsonify(**saved,width=rgb.shape[1],height=rgb.shape[0],shrunk=g.shrunk)
    response.headers['X-Elapsed-Ms'] = f'{elapsed:.2f}'
    return response


def visible_change(before,after):
    """Share of the photo (0-1) that changed enough to be noticed when the two are compared.

    6 of 255 grey levels is about 2.3 L* in the midtones, a common just noticeable difference.
    """
    a,b = before[::2,::2],after[::2,::2]
    return float(np.mean(cv.absdiff(np.ascontiguousarray(a),np.ascontiguousarray(b)).max(axis=2) >= 6))


def sr_scale():
    """A number, or '4k': a different number for each photo, see scale_for."""
    choice = request.form.get('scale','')
    sizes = {'4k':'4k',**{str(s):s for s in PHOTO_SCALES}}
    if choice not in sizes:
        raise ValueError('Chọn phóng ×1,5, ×2, ×3, ×4 hoặc Vừa 4K.')
    return sizes[choice]


def scale_for(choice,rgb):
    return screen_scale(*rgb.shape[:2]) if choice == '4k' else choice


def share_field(name,label):
    try:
        share = float(request.form.get(name,'1'))
    except ValueError:
        share = math.nan
    if not 0 <= share <= 1:
        raise ValueError(f'{label} phải trong khoảng 0–100%.')
    return share


def ai_denoise():
    """Share from 0 to 1, or None to pick one for each photo."""
    return None if request.form.get('denoise') == 'auto' else share_field('denoise','Mức khử nhiễu')


def sr_settings():
    return sr_scale(), share_field('strength','Độ mạnh'), ai_denoise()


def film_amount():
    return share_field('film','Hạt phim') if 'film' in request.form else 0.


def first_step():
    method = request.form.get('first','')
    if method not in FIRST_STEPS:
        raise ValueError('Bước trước khi phóng không hợp lệ.')
    return method, share_field('first_strength','Độ mạnh của bước trước khi phóng'), blur_settings()[1]


def parameters():
    if request.form.get('scale','1') != '1':
        raise ValueError('Chế độ phục hồi giữ nguyên kích thước (1×). Để tăng số điểm ảnh, hãy chọn một mức phóng.')
    return blur_settings()


def blur_settings():
    try:
        strength = float(request.form.get('strength','.55'))
        blur = float(request.form.get('blur','1.2'))
        motion = float(request.form.get('motion','0'))
        angle = float(request.form.get('angle','0'))
        if (not all(map(math.isfinite,(strength,blur,motion,angle))) or
            not 0 <= strength <= 1 or not .4 <= blur <= 2.8 or
            not (motion==0 or 1<=motion<=30) or not -180<=angle<=180):
            raise ValueError
        return strength,{'blur':blur,'motion':motion,'angle':angle}
    except ValueError:
        raise ValueError('Kiểm tra độ mạnh, kích thước vệt mờ và góc rung.') from None


@app.post('/api/open')
def open_endpoint():
    """A copy the page can show, of a photo that the browser cannot open or that is very large.

    Only for the screen: later requests send the photo itself again.
    """
    # No WORK lock: opening a photo should not wait for a video to finish.
    t = perf_counter()
    rgb,alpha,meta = read_image(shrink=True)
    return image_response(rgb,alpha,meta,'photo',(perf_counter()-t)*1000,request.form.get('format') == 'jpg')


@app.get('/api/progress/<job_id>')
def progress_endpoint(job_id):
    done,total = progress(job_id)
    number,of = current_stage(job_id)
    return jsonify(done=done,total=total,stage=number,stages=of)


@app.get('/api/reply/<ticket>')
def reply_endpoint(ticket):
    """The reply to an earlier request whose connection was lost, see replies.py."""
    reply = replies.find(ticket)
    if reply is None:
        return jsonify(error='Không còn giữ kết quả này.'),404
    if reply is replies.WORKING:
        return '',202
    return replay(reply)


@app.post('/api/cancel')
def cancel_endpoint():
    job_id = request.form.get('job','')[:64]
    if job_id:
        cancel(job_id)
    return '',204


@app.post('/api/analyze')
def analyze_endpoint():
    # CPU only, no persistence/identity recognition, same input limits as restore.
    from recommendations import analyze
    parameters()
    rgb,_,_=read_image()
    with WORK:
        return jsonify(analyze(rgb,full=g.full))


@app.post('/api/upscale')
def upscale_endpoint():
    choice, strength, denoise = sr_settings()
    first, first_strength, params = first_step()
    film = film_amount()
    method = request.form.get('method','sr_ai')
    if method not in SR_METHODS:
        raise ValueError('Phương pháp phóng ảnh không hợp lệ.')
    rgb,alpha,meta = read_image(shrink=bool(batch_id()))
    scale = scale_for(choice,rgb)
    check_size(*rgb.shape[:2],scale)  # before the first step spends time on it
    with work():
        t = perf_counter()
        if first == 'auto':
            from recommendations import before_upscaling
            first,first_strength,params = before_upscaling(rgb,strength if method in ('sr_ai','sr_text') else 0.)
        picked = None
        if denoise is None:
            denoise = 1.  # also right after a first step, which leaves clean or uneven grain
            if method == 'sr_ai' and strength and not (first and first_strength):
                from recommendations import denoise_level
                denoise = picked = denoise_level(rgb,scale)
        if first and first_strength:
            stage(1,2)
            rgb = restore_image(rgb,first,first_strength,params)
            stage(2,2)
        result = upscale_rgb(rgb,scale,method,strength,denoise)
        if film:
            result = film_grain(result,film)
        elapsed = (perf_counter()-t)*1000
        if alpha is not None:
            alpha = interpolate(alpha,scale)
        size = choice if choice == '4k' else f'{choice}x'
        response = result_response(result,alpha,meta,f'{method}-{size}',elapsed)
    response.headers['X-Applied-Method'] = method
    if first and first_strength:
        response.headers['X-Applied-First'] = first
        if first == 'deblur' and params['motion']:
            response.headers['X-Applied-Motion'] = f"{params['motion']:g},{params['angle']:g}"
    if picked is not None:
        response.headers['X-Auto-Denoise'] = f'{picked:g}'
    response.headers['X-Applied-Strength'] = f'{strength:.3f}'
    return response


@app.post('/api/restore')
def restore_endpoint():
    strength, params = parameters()
    denoise = ai_denoise()
    film = film_amount()
    method = request.form.get('method','denoise')
    if method not in METHODS:
        raise ValueError('Phương pháp phục hồi không hợp lệ.')
    rgb,alpha,meta = read_image(shrink=bool(batch_id()))
    marked = request.files.get('area')
    if marked and batch_id():
        raise ValueError('Vùng chọn chỉ dùng cho từng ảnh, không dùng cho danh sách.')
    if marked and 'crop' in request.form:
        raise ValueError('Chỉ dùng một trong hai: Vùng chọn hoặc Cắt vùng.')
    area = read_area(marked,*rgb.shape[:2]) if marked else None
    with work(), only(area):
        t = perf_counter()
        actual, applied_strength = method, strength
        if method=='auto' and strength:
            from recommendations import resolve_auto
            actual,applied_strength,params=resolve_auto(rgb,strength,params,g.full)
            denoise = 1.
        picked = None
        if denoise is None:
            denoise = 1.
            if method == 'learned' and strength:
                from recommendations import denoise_level
                denoise = picked = denoise_level(rgb)
        faces_done = None
        if actual == 'face' and applied_strength:
            result, faces_done, face_mask = face_restore(rgb,applied_strength,return_mask=True)
            if area is not None and faces_done and not np.any((area > 0) & face_mask):
                faces_done = 0
        else:
            result = restore_image(rgb,actual,applied_strength,params,denoise)
        if result.shape != rgb.shape:
            raise RuntimeError('Native-only invariant failed.')
        changed = visible_change(rgb,result) if area is None else None  # by the repair, not by the grain
        if film:
            result = film_grain(result,film)
        if area is not None:
            result = blend_area(rgb,result,area)
        elapsed = (perf_counter()-t)*1000
        response = result_response(result,alpha,meta,f'{method}-1x',elapsed)
    response.headers['X-Applied-Method'] = actual
    if faces_done is not None:
        response.headers['X-Faces-Restored'] = str(faces_done)
    if changed is not None:
        response.headers['X-Changed'] = f'{changed:.4f}'
    if actual in ('deblur','restore') and params['motion']:
        response.headers['X-Applied-Motion'] = f"{params['motion']:g},{params['angle']:g}"
    if picked is not None:
        response.headers['X-Auto-Denoise'] = f'{picked:g}'
    response.headers['X-Applied-Strength'] = f'{applied_strength:.3f}'
    return response


@app.post('/api/benchmark')
def benchmark_endpoint():
    upscaling = request.form.get('scale','1') != '1'
    if upscaling:
        choice, strength, denoise = sr_settings()
        default, allowed, kinds = 'sr_ai,sr_lanczos', SR_METHODS, SR_DEGRADATIONS
    else:
        strength, params = parameters()
        denoise = ai_denoise()
        default, allowed, kinds = 'denoise,deblur,restore', RESTORATION_METHODS, DEGRADATIONS
    methods = list(dict.fromkeys(request.form.get('methods',default).split(',')))
    if any(method not in allowed for method in methods):
        raise ValueError('Chọn ít nhất một phương pháp phóng ảnh để đo.' if upscaling else
                         'Chọn ít nhất một phương pháp phục hồi để đo. Không đo chế độ chỉnh màu, tăng tương phản cạnh hoặc tự động.')
    degradation = request.form.get('degradation',kinds[0])
    if degradation not in kinds:
        raise ValueError('Loại lỗi mô phỏng không hợp lệ.')
    rgb,alpha,_ = read_image()
    if rgb.shape[0]*rgb.shape[1] > BENCH_MAX:
        raise ValueError('Benchmark giới hạn 4 megapixel. Hãy dùng ảnh mẫu hoặc crop ảnh tham chiếu.')
    if alpha is not None and np.any(alpha != 255):
        raise ValueError('Benchmark cần ảnh tham chiếu đục, không có vùng trong suốt.')
    used = denoise
    def level(source,method,scale=1):
        """The same choice as for a real photo, made from the damaged copy."""
        nonlocal used
        if denoise is None and method in ('sr_ai','learned'):
            from recommendations import denoise_level
            used = denoise_level(source,scale)
        return 1. if used is None else used
    with work():
        if upscaling:
            report = benchmark_sr(rgb,methods,scale_for(choice,rgb),strength,degradation,
                                  lambda low,k,method,share: upscale_rgb(low,k,method,share,level(low,method,k)))
        else:
            report = benchmark_restore(rgb,methods,strength,degradation,params,
                                       lambda low,method,share,p: restore_image(low,method,share,p,level(low,method)))
    return jsonify(**report,denoise=used)


@app.errorhandler(Cancelled)
def cancelled(error):
    return jsonify(error='Đã dừng xử lý.'),409


@app.errorhandler(SaveError)
def save_error(error):
    app.logger.warning('%s',error,exc_info=error)
    return jsonify(error=str(error)),507


@app.errorhandler(ValueError)
def value_error(error):
    return jsonify(error=str(error)),400


@app.errorhandler(UnidentifiedImageError)
@app.errorhandler(OSError)
@app.errorhandler(Image.DecompressionBombError)
def image_error(error):
    return jsonify(error='Không đọc được ảnh hoặc ảnh vượt quá giới hạn.'),400


@app.errorhandler(RequestEntityTooLarge)
def size_error(error):
    limit = 'Video quá lớn (tối đa 512 MiB).' if request.path.startswith('/api/video/') else 'Tệp quá lớn (tối đa 64 MiB mỗi yêu cầu).'
    return jsonify(error=limit),413


@app.errorhandler(FaceError)
def face_error(error):
    app.logger.warning('Face restoration failed: %s',error,exc_info=error)
    return jsonify(error=str(error)),422


@app.errorhandler(ModelError)
def model_error(error):
    app.logger.warning('Model unavailable: %s',error,exc_info=error)
    return jsonify(error=str(error)),422


@app.errorhandler(MemoryError)
def memory_error(error):
    app.logger.warning('Out of memory: %s',error,exc_info=error)
    return jsonify(error='Không đủ bộ nhớ để xử lý ảnh này. Hãy đóng bớt ứng dụng khác hoặc dùng ảnh nhỏ hơn.'),422


@app.errorhandler(cv.error)
@app.errorhandler(InferenceError)
def cv_error(error):
    app.logger.warning('Processing failed: %s',error,exc_info=error)
    return jsonify(error='Không xử lý được ảnh bằng cấu hình này. Hãy thử tham số nhẹ hơn.'),422


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=7860)
    parser.add_argument('--output',metavar='FOLDER',
                        help='where photo lists are saved (default: "SR Lab" in Downloads)')
    args = parser.parse_args()
    if args.output:
        set_output_root(args.output)
    print(f'SR Lab v4: http://127.0.0.1:{args.port}',flush=True)
    # Tailscale passes requests on from this computer; it tells the page's https:// address apart.
    serve(app,host='127.0.0.1',port=args.port,threads=8,max_request_body_size=MAX_VIDEO_UPLOAD,
          trusted_proxy='127.0.0.1',trusted_proxy_headers='x-forwarded-proto')
