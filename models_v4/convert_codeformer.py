"""Build only: export the official CodeFormer v0.1.0 checkpoint to ONNX.

Requires PyTorch (CPU is enough), onnx and onnxscript in a separate virtual
environment outside SR Lab, plus the official vqgan_arch.py and codeformer_arch.py
from https://github.com/sczhou/CodeFormer (basicsr/archs/).
Loads weights with torch.load(..., weights_only=True) after checking SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import sys
import types
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE_SHA256 = '1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7'
DEFAULT_OUT = Path(__file__).resolve().parents[1] / 'models_local' / 'codeformer.onnx'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_archs(src_dir: Path):
    """Import official vqgan_arch.py and codeformer_arch.py with minimal basicsr stubs."""
    if not hasattr(torch.jit, 'script'):
        torch.jit.script = lambda fn: fn

    class _Registry:
        def register(self):
            return lambda cls: cls

    basicsr = types.ModuleType('basicsr')
    basicsr_utils = types.ModuleType('basicsr.utils')
    basicsr_utils.get_root_logger = lambda: logging.getLogger('codeformer')
    basicsr_reg = types.ModuleType('basicsr.utils.registry')
    basicsr_reg.ARCH_REGISTRY = _Registry()
    basicsr_archs = types.ModuleType('basicsr.archs')

    sys.modules['basicsr'] = basicsr
    sys.modules['basicsr.utils'] = basicsr_utils
    sys.modules['basicsr.utils.registry'] = basicsr_reg
    sys.modules['basicsr.archs'] = basicsr_archs

    def load_mod(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    vqgan = load_mod('basicsr.archs.vqgan_arch', src_dir / 'vqgan_arch.py')
    cf = load_mod('basicsr.archs.codeformer_arch', src_dir / 'codeformer_arch.py')
    return vqgan, cf


class ExportableCodeFormer(nn.Module):
    """Exact inference wrapper matching inference_codeformer.py (adain=True) with tensor input w."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        net = self.net
        enc_feat_dict = {}
        out_list = [net.fuse_encoder_block[f_size] for f_size in net.connect_list]
        h = x
        for i, block in enumerate(net.encoder.blocks):
            h = block(h)
            if i in out_list:
                enc_feat_dict[str(h.shape[-1])] = h

        lq_feat = h
        pos_emb = net.position_emb.unsqueeze(1)
        feat_emb = net.feat_emb(lq_feat.flatten(2).permute(2, 0, 1))
        query_emb = feat_emb
        for layer in net.ft_layers:
            query_emb = layer(query_emb, query_pos=pos_emb)

        logits = net.idx_pred_layer(query_emb).permute(1, 0, 2)
        top_idx = torch.argmax(logits, dim=2)
        quant_feat = F.embedding(top_idx.reshape(-1), net.quantize.embedding.weight)
        quant_feat = quant_feat.view(1, 16, 16, 256).permute(0, 3, 1, 2).contiguous()

        b, c = quant_feat.shape[:2]
        style_std = (lq_feat.view(b, c, -1).var(dim=2, unbiased=True) + 1e-5).sqrt().view(b, c, 1, 1)
        style_mean = lq_feat.view(b, c, -1).mean(dim=2).view(b, c, 1, 1)
        content_std = (quant_feat.view(b, c, -1).var(dim=2, unbiased=True) + 1e-5).sqrt().view(b, c, 1, 1)
        content_mean = quant_feat.view(b, c, -1).mean(dim=2).view(b, c, 1, 1)
        quant_feat = (quant_feat - content_mean) / content_std * style_std + style_mean

        w_broadcast = w.view(1, 1, 1, 1)
        out = quant_feat
        fuse_list = [net.fuse_generator_block[f_size] for f_size in net.connect_list]
        for i, block in enumerate(net.generator.blocks):
            out = block(out)
            if i in fuse_list:
                f_size = str(out.shape[-1])
                out = net.fuse_convs_dict[f_size](enc_feat_dict[f_size], out, w_broadcast)
        return out


def export(checkpoint: Path, src_dir: Path, output: Path) -> str:
    if sha256_file(checkpoint) != SOURCE_SHA256:
        raise ValueError('Wrong checkpoint SHA-256; require official CodeFormer v0.1.0 codeformer.pth.')
    vqgan, cf = load_archs(src_dir)
    net = cf.CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                        connect_list=['32', '64', '128', '256'])
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    net.load_state_dict(state['params_ema'])
    net.eval()

    vqgan.swish = lambda t: t * torch.sigmoid(t)
    wrapper = ExportableCodeFormer(net).eval()

    x = torch.zeros(1, 3, 512, 512, dtype=torch.float32)
    w = torch.tensor([0.85], dtype=torch.float32)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (x, w),
            str(output),
            input_names=['input', 'w'],
            output_names=['output'],
            opset_version=18,
            external_data=False,
        )
    onnx.checker.check_model(str(output))
    return sha256_file(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='Path to official codeformer.pth')
    parser.add_argument('--src', type=Path, required=True,
                        help='Folder containing official vqgan_arch.py and codeformer_arch.py')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    digest = export(args.checkpoint, args.src, args.output)
    print(args.output.name, args.output.stat().st_size, digest)
