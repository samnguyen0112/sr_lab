# KAIR DnCNN-3: native luminance JPEG variant
- Upstream: [KAIR JPEG implementation](https://github.com/cszn/KAIR/blob/master/main_test_dncnn3_deblocking.py), source weight [dncnn3.pth v1.0](https://github.com/cszn/KAIR/releases/download/v1.0/dncnn3.pth); [MIT notice](../models_ml/KAIR-MIT.txt).
- Source SHA-256: `cef4b4672a121b196a0525453b7091dc457a24b673105b38d623299f06fcc728`.
- ONNX SHA-256: `eafb95c3ecb344e1742a8015a0d6e41f16c7991a6f1af90447e66e7a2ec6d0d3`.
- 20 convolution layers and residual subtraction; no scaling, no PyTorch during runtime. The build helper extracts only exact-pinned tensors, never executes pickle. Rebuild with `python convert_dncnn.py dncnn3.pth` using ONNX 1.18.0, NumPy and protobuf 5.29.5.
- The wrapper processes studio-range BT.601 luminance and retains original chroma, so color block artifacts may remain. This is not trained to reconstruct missing facial features.
