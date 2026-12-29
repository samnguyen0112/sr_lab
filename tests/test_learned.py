"""Native-grid and regression tests for the shipped learned model (offline)."""
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2 as cv
import numpy as np

from srlab.image import learned
from srlab.image import superres


class NativeLearnedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        p = Path(__file__).resolve().parents[1] / 'examples' / 'nasa-astronaut.png'
        cls.src = cv.cvtColor(cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)

    def test_zero_flat_invalid(self):
        flat = np.full((81,99,3),(222,99,24),dtype=np.uint8)
        with patch.object(learned,'_load',side_effect=AssertionError):
            np.testing.assert_array_equal(flat,learned.learned_rgb(flat,.55))
            np.testing.assert_array_equal(self.src,learned.learned_rgb(self.src,0.0))
        for share in (-.1,1.1,float('nan')):
            with self.assertRaises(ValueError): learned.learned_rgb(flat,share)
            with self.assertRaises(ValueError): learned.learned_rgb(flat,.5,share)

    def test_native_no_resize_and_mixed_gain(self):
        rgb = self.src[25:150,91:224].copy()  # odd dimensions
        blur = cv.GaussianBlur(rgb,(0,0),0.85)
        noisy = np.uint8(np.clip(np.rint(blur + np.random.default_rng(42).normal(0,8,blur.shape)),0,255))
        j = cv.imencode('.jpg',cv.cvtColor(noisy,cv.COLOR_RGB2BGR),[cv.IMWRITE_JPEG_QUALITY,40])[1]
        lr = cv.cvtColor(cv.imdecode(j,cv.IMREAD_COLOR),cv.COLOR_BGR2RGB)
        before = lr.copy()
        with patch.object(cv,'resize',side_effect=AssertionError):
            out = learned.learned_rgb(lr,.55)
        self.assertEqual(out.shape,lr.shape)
        self.assertEqual(out.dtype,np.uint8)
        np.testing.assert_array_equal(lr,before)
        self.assertGreater(cv.PSNR(rgb,out),cv.PSNR(rgb,lr)+.30)

    def test_exact_halo_tiled_to_one_rounding_level(self):
        rgb = self.src[117:186,37:110].copy()
        for denoise in (1.,.5):
            a = learned._fused_tiles(rgb,.55,denoise,tile=128)
            b = learned._fused_tiles(rgb,.55,denoise,tile=47)
            self.assertLessEqual(cv.norm(a,b,cv.NORM_INF),1)

    def test_mixed_weights_match_pytorch(self):
        # From the official checkpoints, mixed as in the authors' code and the
        # 16 phases averaged with PyTorch.
        x = np.random.default_rng(3).random((1,3,64,96),dtype=np.float32)
        want = [[0.64122, 0.65256, 0.47038], [0.59567, 0.54212, 0.43532], [0.47372, 0.47842, 0.49533]]
        for denoise,row in zip((0.,.3,1.),want):
            np.testing.assert_allclose(learned._load(denoise)(x)[0,(0,1,2),(5,32,60),(7,48,90)],row,atol=1e-4)

    def test_less_denoising_changes_a_clean_photo_less(self):
        rgb = self.src[16:208,160:352].copy()
        score = [cv.PSNR(rgb,learned.learned_rgb(rgb,1.,d)) for d in (0.,.5,1.)]
        self.assertGreater(score[0],score[1])
        self.assertGreater(score[1],score[2])

    def test_default_needs_only_the_native_model(self):
        rgb = self.src[:40,:50]
        with patch.object(superres,'MODEL',Path('missing.onnx')), patch.object(superres,'MILD_MODEL',Path('missing.onnx')):
            learned.learned_rgb(rgb,.5)
            with self.assertRaisesRegex(RuntimeError,'Thiếu mô hình'):
                learned.learned_rgb(rgb,.5,.5)

    def test_checksum_verified_before_loading(self):
        with (patch.object(Path,'read_bytes',return_value=b'invalid'),
              patch.object(learned,'Network',side_effect=AssertionError),
              self.assertRaisesRegex(RuntimeError,'SHA-256')):
            learned._load()

    def test_phase_fusion_identity(self):
        rng = np.random.default_rng(7)
        features = rng.standard_normal((4,7,9))
        # Conv2D computes cross-correlation with zero-pad boundary.
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(features,((0,0),(1,1),(1,1))),(3,3),axis=(1,2))
        w = rng.standard_normal((3,16,4,3,3))
        b = rng.standard_normal((3,16))
        phases = np.einsum('cpikl,ihwkl->cphw',w,windows)+b[...,None,None]
        fused = np.einsum('cikl,ihwkl->chw',w.mean(1),windows)+b.mean(1)[:,None,None]
        np.testing.assert_allclose(phases.mean(1),fused,rtol=0,atol=1e-12)


if __name__ == '__main__':
    unittest.main()

