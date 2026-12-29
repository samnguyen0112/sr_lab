"""Build only: extract one pinned KAIR legacy checkpoint into a portable ONNX core.

No unpickling, no Python from the checkpoint, no PyTorch. The official input is
the *only* accepted file. Requires NumPy, onnx==1.18.0 and protobuf==5.29.5.
Run from this directory with a path to the upstream .pth file; see README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import pickletools
import struct

import numpy as np
from onnx import TensorProto, checker, helper, numpy_helper

SOURCE_SHA = 'cef4b4672a121b196a0525453b7091dc457a24b673105b38d623299f06fcc728'
TARGET = Path(__file__).with_name('dncnn3_y.onnx')


def extract(raw):
    """Read storage metadata as opcodes only. Never use pickle.load/torch.load."""
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected file; require official KAIR v1.0 dncnn3.pth.')
    stream = io.BytesIO(raw)
    # Pinned v1.0 file: magic, protocol, system info, state names, storage order.
    part = [[v for op, v, _ in pickletools.genops(stream)
             if op.name == 'BINUNICODE'] for _ in range(5)]
    names = [v for v in part[3] if v.startswith('model.')]
    refs = [v for v in part[3] if v.isdigit()]
    if (len(names) != 40 or len(refs) != 40 or len(part[4]) != 40
            or len(set(refs)) != 40 or sorted(refs) != part[4]):
        raise ValueError('Unexpected tensor metadata')
    arrays = {}
    for key in part[4]:
        count, = struct.unpack('<Q', stream.read(8))
        arrays[key] = np.frombuffer(stream.read(count * 4), dtype='<f4', count=count)
    if stream.read(1):
        raise ValueError('Unexpected trailing data')
    return {name: arrays[key] for name, key in zip(names, refs)}


def build(weights):
    # Limited-range BT.601 conversion and optional blending live in srlab/image/jpeg_ai.py.
    layers, tensors = [], []
    inp = 'packed'
    for index in range(20):
        in_ch = 1 if index == 0 else 64
        out_ch = 1 if index == 19 else 64
        name = f'model.{index*2}'
        w, b = name + '.weight', name + '.bias'
        tensors.append(numpy_helper.from_array(weights[w].reshape(out_ch, in_ch, 3, 3), w))
        tensors.append(numpy_helper.from_array(weights[b].reshape(out_ch), b))
        out = 'residual' if index == 19 else 'conv_' + str(index)
        layers.append(helper.make_node('Conv', [inp, w, b], [out], name=name,
                                       kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        if index < 19:
            inp = 'relu_' + str(index)
            layers.append(helper.make_node('Relu', [out], [inp], name=inp))
    layers.append(helper.make_node('Sub',['packed','residual'],['clean']))
    x = helper.make_tensor_value_info('packed', TensorProto.FLOAT, [1, 1, 'h', 'w'])
    y = helper.make_tensor_value_info('clean', TensorProto.FLOAT, [1, 1, 'h', 'w'])
    graph = helper.make_graph(layers, 'KAIR_DnCNN3_Y', [x], [y], tensors)
    model = helper.make_model(graph, producer_name='SR Lab', ir_version=7,
                              opset_imports=[helper.make_opsetid('', 13)])
    checker.check_model(model, full_check=True)
    return model.SerializeToString(deterministic=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=TARGET)
    args = parser.parse_args()
    data = build(extract(args.checkpoint.read_bytes()))
    args.output.write_bytes(data)
    print(hashlib.sha256(data).hexdigest(), args.output.name)

