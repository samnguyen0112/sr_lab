"""Build native residuals from the exact official Real-ESRGAN general-x4v3.
Averaging the last convolution's phase weights commutes with convolution.
Does not create a high-resolution image, interpolate, or add any pixels.
"""
from __future__ import annotations
from pathlib import Path
import argparse, hashlib, io, zipfile
import numpy as np
from onnx import TensorProto, helper as H, checker, numpy_helper as N
class Tensor:
    def __init__(self, storage, offset, size, stride, *_):
        self.storage, self.offset = storage, offset
        self.shape, self.stride = tuple(size), tuple(stride)


import pickle
from collections import OrderedDict

class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        if module == 'torch._utils' and name in ('_rebuild_tensor', '_rebuild_tensor_v2'):
            return Tensor
        if module == 'torch' and name in ('FloatStorage', 'LongStorage'):
            return '<f4' if name == 'FloatStorage' else '<i8'
        raise pickle.UnpicklingError(f'Unexpected object: {module}.{name}')

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or len(pid) not in (5,6) or pid[0] != 'storage':
            raise pickle.UnpicklingError('Unexpected checkpoint asset')
        _, dt, key, _dev, count, *rest = pid
        if dt not in ('<f4','<i8') or rest and rest[0] is not None:
            raise pickle.UnpicklingError('Unexpected storage dtype/view')
        sig = (dt, count)
        prev = self.storages.setdefault(key,sig)
        if prev != sig:
            raise pickle.UnpicklingError('Inconsistent tensor store')
        return key


SOURCE_SHA='8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292'
WDN_SHA='1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca'

def load(path,sha):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha:
        raise ValueError('wrong checkpoint hash')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name,=(n for n in z.namelist() if n.endswith('/data.pkl'))
        r=Reader(io.BytesIO(z.read(name)));r.storages={}
        model=r.load()['params']
        d={}
        for key,t in model.items():
            if not isinstance(t,Tensor): raise ValueError('Unexpected tensor')
            dt,count=r.storages[t.storage]
            b=z.read(name.split('/')[0]+'/data/'+t.storage)
            a=np.frombuffer(b,dtype=dt,count=count)[t.offset:]
            d[key]=np.ndarray(t.shape,dtype=a.dtype,buffer=a,
                              strides=tuple(v*a.itemsize for v in t.stride))
        return d

def build(p,wdn=None,blend=.7):
    if wdn is not None:
        p={k: (blend * v + (1-blend) * wdn[k]).astype('f') for k,v in p.items()}
    tensors,ops=[],[]
    def const(n,v):
        tensors.append(N.from_array(v,n)); return n
    x='rgb'
    for k in range(34):
        w,b=(p[f'body.{2*k}.{z}'] for z in ('weight','bias'))
        if k==33:
            w=w.reshape(3,16,64,3,3).mean(1)
            b=b.reshape(3,16).mean(1)
        y=f'conv_{k}'
        ops.append(H.make_node('Conv',[x,const(y+'_w',w),const(y+'_b',b)],[y],name=y,kernel_shape=[3,3],pads=[1]*4))
        if k<33:
            x=f'act_{k}'
            ops.append(H.make_node('PRelu',[y,const(x+'_w',p[f'body.{2*k+1}.weight'].reshape(64,1,1))],[x],name=x))
        else: x=y
    ops.append(H.make_node('Add',['rgb',x],['restored'],name='restored'))
    rgb=[1,3,'h','w']
    g=H.make_graph(ops,'RealESRGAN_x4v3_native_phase_average',
                   [H.make_tensor_value_info('rgb',TensorProto.FLOAT,rgb)],
                   [H.make_tensor_value_info('restored',TensorProto.FLOAT,rgb)],tensors)
    m=H.make_model(g,producer_name='SR Lab',opset_imports=[H.make_opsetid('',13)],ir_version=7)
    checker.check_model(m)
    return m.SerializeToString(deterministic=True)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('source',type=Path)
    a.add_argument('--wdn',type=Path)
    a.add_argument('--blend',type=float,default=.7)
    a.add_argument('--output',type=Path,default=Path('phaseavg.onnx'))
    p=a.parse_args()
    raw=build(load(p.source,SOURCE_SHA),load(p.wdn,WDN_SHA) if p.wdn else None,p.blend)
    p.output.write_bytes(raw)
    print(p.output,len(raw),hashlib.sha256(raw).hexdigest())

