from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from srlab.bench.benchmark import _scores
from srlab.image.jpeg_ai import deblock_ai_rgb
from srlab.image.native_detail import detail_rgb
from srlab.server.app import app

ROOT=Path(__file__).resolve().parents[1]


def sample():
    with Image.open(ROOT/'examples/nasa-astronaut.png') as img:
        return np.asarray(img.convert('RGB'))


class V4Tests(unittest.TestCase):
    def setUp(self):
        self.client=app.test_client()

    def post(self,route,img,**fields):
        f=BytesIO()
        Image.fromarray(np.asarray(img)).save(f,'PNG')
        f.seek(0)
        return self.client.post(route,data={'image':(f,'photo.png'),**fields})

    def test_analyze_and_auto_are_local_native(self):
        image=sample()[15:145,100:265]
        got=self.post('/api/analyze',image,scale='1')
        self.assertEqual(got.status_code,200)
        meta=got.get_json()
        self.assertEqual((meta['width'],meta['height']),(165,130))
        self.assertTrue(meta['reason'])
        out=self.post('/api/restore',image,scale='1',method='auto')
        self.assertEqual(out.status_code,200,out.data[:300])
        self.assertEqual(out.headers['X-Applied-Method'],meta['method'])
        with Image.open(BytesIO(out.data)) as img:
            self.assertEqual(img.size,(165,130))
        self.assertEqual(self.post('/api/analyze',image,scale='2').status_code,400)

    def test_detail_changes_real_edges_but_zero_preserves_all_bytes(self):
        image=sample()
        self.assertTrue(np.array_equal(detail_rgb(image,0),image))
        self.assertGreater(np.any(detail_rgb(image,.55)!=image,axis=2).mean(),.12)
        flat=np.zeros((19,15,3),np.uint8)+124
        self.assertTrue(np.array_equal(detail_rgb(flat,1),flat))

    def test_jpeg_ai_improves_known_luma_without_resizing(self):
        rgb=np.ascontiguousarray(sample()[36:266,90:320])
        enc=cv.imencode('.jpg',cv.cvtColor(rgb,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,25])[1]
        src=cv.cvtColor(cv.imdecode(enc,cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
        with patch.object(cv,'resize',side_effect=AssertionError('no resize')):
            out=deblock_ai_rgb(src,.65)
        self.assertEqual(out.shape,src.shape)
        self.assertGreater(_scores(rgb,out,8)['psnr']-_scores(rgb,src,8)['psnr'],.5)

    def test_aesthetic_modes_do_not_enter_restoration_ranking(self):
        image=sample()[20:75,100:180]
        for method in ('portrait','landscape','phone','shadows','tone','auto','detail','photo'):
            with self.subTest(method=method):
                result=self.post('/api/benchmark',image,methods=method,scale='1')
                self.assertEqual(result.status_code,400)
