from io import BytesIO
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.image.restore import MAX_PIXELS, MAX_SIDE, METHODS, deblock_rgb, denoise_rgb, restore_image
from srlab.server.app import app

ROOT=Path(__file__).resolve().parents[1]


def _image():
    rng=np.random.default_rng(805)
    return rng.integers(0,256,size=(77,113,3),dtype=np.uint8)


def _fixture():
    with Image.open(ROOT/'examples'/'nasa-astronaut.png') as im:
        return np.array(im.convert('RGB'))


class RestoreApiTest(TestCase):
    def setUp(self):
        self.client=app.test_client()

    def post(self, endpoint, rgb=None, **fields):
        with BytesIO() as f:
            Image.fromarray(_image() if rgb is None else rgb).save(f,'PNG')
            csv=f.getvalue()
        return self.client.post(endpoint,data={'image':(BytesIO(csv),'test.png'),**fields})

    def test_all_modes_use_native_grid_without_resize(self):
        rgb=_image()
        def forbidden(*args,**kwargs):
            raise AssertionError("Resampling is forbidden.")
        # Judging the grain, or how blurred letters are, shrinks a copy inside; the photo itself must keep its pixels.
        judged=patch('srlab.image.superres.grain_strength',return_value=(.4,3.))
        judged_text=patch.multiple('srlab.image.letters',measure=lambda gray:(3.,30.),_ground=lambda gray,reach:np.full(gray.shape,.5,np.float32))
        with judged,judged_text,patch.object(cv,'resize',forbidden),patch.object(Image.Image,'resize',forbidden):
            for method in METHODS:
                with self.subTest(method=method):
                    resp=self.post('/api/restore',rgb,method=method,strength='.55',scale='1')
                    self.assertEqual(resp.status_code,200,resp.data[:500])
                    with Image.open(BytesIO(resp.data)) as im:
                        self.assertEqual(im.size,(113,77))
            resp=self.post('/api/benchmark',rgb,methods='denoise,deblur',degradation='mixed',scale='1')
            self.assertEqual(resp.status_code,200,resp.data[:500])
            report=resp.get_json()
            self.assertEqual(report['reference'],report['degraded'])
            self.assertEqual(report['items'][0]['method'],'input')

    def test_zero_identity_and_alpha(self):
        rgb=_image()
        alpha=np.arange(113,dtype=np.uint8)[None,:].repeat(77,axis=0)
        rgba=np.dstack((rgb,alpha))
        for strength in ('0','.55'):
            resp=self.post('/api/restore',rgba,method='denoise',strength=strength)
            self.assertEqual(resp.status_code,200)
            with Image.open(BytesIO(resp.data)) as im:
                self.assertEqual(im.mode,'RGBA')
                decoded=np.array(im)
                self.assertTrue(np.array_equal(decoded[...,3],alpha))
                if strength=='0': self.assertTrue(np.array_equal(decoded,rgba))

    def test_rejects_scaling_and_bad_parameters(self):
        for args in ({'scale':'2'},{'scale':'4'},{'method':'lanczos'},{'blur':'nan'},
                     {'angle':'181'},{'strength':'inf'},{'motion':'0.3'},{'denoise':'-1'},{'denoise':'x'}):
            with self.subTest(args=args):
                self.assertEqual(self.post('/api/restore',**args).status_code,400)
        self.assertEqual(self.post('/api/benchmark',scale='2',methods='denoise').status_code,400)
        self.assertEqual(self.post('/api/benchmark',methods='photo').status_code,400)

    def test_denoise_level_only_affects_ai_restoration_chosen_by_hand(self):
        clean=_fixture()[16:176,160:320]
        soft=cv.GaussianBlur(_fixture()[:400,:400],(0,0),1.8)
        def run(rgb,**fields):
            resp=self.post('/api/restore',rgb,strength='.55',**fields)
            self.assertEqual(resp.status_code,200,resp.data[:500])
            return resp
        self.assertNotEqual(run(clean,method='learned').data,run(clean,method='learned',denoise='0').data)
        self.assertEqual(run(clean,method='learned').data,run(clean,method='learned',denoise='1').data)
        auto=run(soft,method='auto',denoise='0')
        self.assertEqual(auto.headers['X-Applied-Method'],'learned')
        self.assertEqual(auto.data,run(soft,method='auto').data)
        scores=[self.post('/api/benchmark',clean,methods='learned,deblock',degradation='jpeg',denoise=d).get_json()['items']
                for d in '10']
        self.assertNotEqual(scores[0][1]['psnr'],scores[1][1]['psnr'])
        self.assertEqual(scores[0][2]['psnr'],scores[1][2]['psnr'])

    def test_sample_served_and_external_origin_rejected(self):
        with self.client.get('/api/sample') as response:
            self.assertEqual(response.status_code,200)
            self.assertEqual(response.mimetype,'image/png')
        response=self.client.post('/api/restore',headers={'Origin':'https://example.com'})
        self.assertEqual(response.status_code,403)

    def test_denoise_improves_known_reference(self):
        rgb=_fixture()
        rng=np.random.default_rng(42)
        degraded=np.clip(np.rint(rgb.astype(np.float32)+rng.normal(0,15,rgb.shape)),0,255).astype(np.uint8)
        result=denoise_rgb(degraded,.55)
        self.assertGreater(_scores(rgb,result,8)['psnr'],_scores(rgb,degraded,8)['psnr']+2.0)

    def test_deblocking_improves_known_reference(self):
        ref=_fixture()
        enc=cv.imencode('.jpg',cv.cvtColor(ref,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,25])[1]
        dirty=cv.cvtColor(cv.imdecode(enc,cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
        out=deblock_rgb(dirty,.55)
        self.assertGreater(_scores(ref,out,8)['ssim'],_scores(ref,dirty,8)['ssim'])
        self.assertTrue(np.array_equal(deblock_rgb(ref,0),ref))

    def test_restore_image_rejects_oversized_pixels_and_side_without_allocating(self):
        pixel = np.zeros((1, 1, 3), dtype=np.uint8)
        over_pixels = np.broadcast_to(pixel, (4001, 4001, 3))
        self.assertGreater(over_pixels.shape[0] * over_pixels.shape[1], MAX_PIXELS)
        self.assertLessEqual(max(over_pixels.shape[:2]), MAX_SIDE)
        over_width = np.broadcast_to(pixel, (1, MAX_SIDE + 1, 3))
        over_height = np.broadcast_to(pixel, (MAX_SIDE + 1, 1, 3))
        for label, arr in (('pixels', over_pixels), ('width', over_width), ('height', over_height)):
            with self.subTest(label), self.assertRaises(ValueError):
                restore_image(arr, 'photo', 0.0)
