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

SOURCE_SHA = '286f04f7e3a20254c067ba95efb5d3339f4fc8a09a365a93cd469184d4cdb279'
TARGET = Path(__file__).with_name('ffdnet_rgb_core.onnx')


def extract(raw):
    """Read storage metadata as opcodes only. Never use pickle.load/torch.load."""
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError('Unexpected file; require official KAIR v1.0 ffdnet_color.pth.')
    stream = io.BytesIO(raw)
    # Pinned v1.0 file: magic, protocol, system info, state names, storage order.
    part = [[v for op, v, _ in pickletools.genops(stream)
             if op.name == 'BINUNICODE'] for _ in range(5)]
    names = [v for v in part[3] if v.startswith('model.')]
    refs = [v for v in part[3] if v.isdigit()]
    if (len(names) != 24 or len(refs) != 24 or len(part[4]) != 24
            or len(set(refs)) != 24 or sorted(refs) != part[4]):
        raise ValueError('Unexpected tensor metadata')
    arrays = {}
    for key in part[4]:
        count, = struct.unpack('<Q', stream.read(8))
        arrays[key] = np.frombuffer(stream.read(count * 4), dtype='<f4', count=count)
    if stream.read(1):
        raise ValueError('Unexpected trailing data')
    return {name: arrays[key] for name, key in zip(names, refs)}


def build(weights):
    # The RGB packing/unpacking and noise map live in srlab/image/ffdnet.py.
    layers, tensors = [], []
    inp = 'packed'
    for index in range(12):
        in_ch = 13 if index == 0 else 96
        out_ch = 12 if index == 11 else 96
        name = f'model.{index*2}'
        w, b = name + '.weight', name + '.bias'
        tensors.append(numpy_helper.from_array(weights[w].reshape(out_ch, in_ch, 3, 3), w))
        tensors.append(numpy_helper.from_array(weights[b].reshape(out_ch), b))
        out = 'clean' if index == 11 else 'conv_' + str(index)
        layers.append(helper.make_node('Conv', [inp, w, b], [out], name=name,
                                       kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        if index < 11:
            inp = 'relu_' + str(index)
            layers.append(helper.make_node('Relu', [out], [inp], name=inp))
    x = helper.make_tensor_value_info('packed', TensorProto.FLOAT, [1, 13, 'h', 'w'])
    y = helper.make_tensor_value_info('clean', TensorProto.FLOAT, [1, 12, 'h', 'w'])
    graph = helper.make_graph(layers, 'KAIR_FFDNet_RGB_core', [x], [y], tensors)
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

