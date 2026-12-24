"""Export the full ×4 head of the official Real-ESRGAN general-x4v3 checkpoint.

convert_realesr.py averages the 16 subpixel phases of the last convolution and
so stays on the input grid. This script keeps all of them: the graph returns
48 = 3 colours × 16 phases per input pixel. superres.py arranges those phases
into new pixels (PixelShuffle) and adds the enlarged input.

With --wdn it converts realesr-general-wdn-x4v3 instead: the same network,
trained to keep more grain. The app mixes the weights of both.
"""
from __future__ import annotations
from pathlib import Path
import argparse, hashlib
from onnx import TensorProto, helper as H, checker, numpy_helper as N

from convert_realesr import SOURCE_SHA, WDN_SHA, load


def build(p):
    tensors, ops = [], []

    def const(name, value):
        tensors.append(N.from_array(value, name))
        return name

    x = 'rgb'
    for k in range(34):
        w, b = (p[f'body.{2*k}.{z}'] for z in ('weight', 'bias'))
        y = 'phases' if k == 33 else f'conv_{k}'
        ops.append(H.make_node('Conv', [x, const(f'conv_{k}_w', w), const(f'conv_{k}_b', b)], [y],
                               name=f'conv_{k}', kernel_shape=[3, 3], pads=[1]*4))
        if k < 33:
            x = f'act_{k}'
            slope = p[f'body.{2*k+1}.weight'].reshape(64, 1, 1)
            ops.append(H.make_node('PRelu', [y, const(x + '_w', slope)], [x], name=x))
    g = H.make_graph(ops, 'RealESRGAN_x4v3_phases',
                     [H.make_tensor_value_info('rgb', TensorProto.FLOAT, [1, 3, 'h', 'w'])],
                     [H.make_tensor_value_info('phases', TensorProto.FLOAT, [1, 48, 'h', 'w'])], tensors)
    m = H.make_model(g, producer_name='SR Lab', opset_imports=[H.make_opsetid('', 13)], ir_version=7)
    checker.check_model(m)
    return m.SerializeToString(deterministic=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('source', type=Path)
    a.add_argument('--wdn', action='store_true')
    a.add_argument('--output', type=Path, default=Path('realesrgan-x4v3-phases.onnx'))
    args = a.parse_args()
    raw = build(load(args.source, WDN_SHA if args.wdn else SOURCE_SHA))
    args.output.write_bytes(raw)
    print(args.output, len(raw), hashlib.sha256(raw).hexdigest())
