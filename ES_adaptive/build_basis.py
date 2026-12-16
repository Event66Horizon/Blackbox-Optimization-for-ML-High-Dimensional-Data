"""Offline geometry of this project's synthetic SFT checkpoint, no model inference."""
from pathlib import Path
import sys, hashlib, json
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from bbo_baseline.provenance import checkpoint_digest

KEY = 'gpt_neox.layers.5.attention.dense.weight'


def read(path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        return f.get_tensor(KEY)


def build(base, sft):
    w0, w1 = read(base), read(sft/'model.safetensors')
    if w0.shape != (512,512) or w1.shape != w0.shape:
        raise ValueError('Expected the 70M layer')
    u, s, vh = torch.linalg.svd(w1.double()-w0.double(), full_matrices=False)
    if s[31] <= 0:
        raise ValueError('Rank < 32')
    u, v = u[:, :32], vh[:32].T
    sign = u.gather(0, u.abs().argmax(0, keepdim=True)).sign()
    out = Path(__file__).parent/'basis'
    out.mkdir(exist_ok=True)
    path = out/'delta.safetensors'
    save_file(dict(left=(u*sign).float().contiguous(), right=(v*sign).float().contiguous()), str(path))
    meta = dict(layer=KEY, reference_snapshot=base.parent.name,
                reference_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
                initial_checkpoint=checkpoint_digest(sft), dtypes=[str(w0.dtype),str(w1.dtype)],
                note='Cached reference, exact base revision of SFT was not recorded.',
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                delta_energy_share=float(s[:32].square().sum()/s.square().sum()))
    print(meta)
    (out/'delta.json').write_text(json.dumps(meta, indent=2), encoding='utf8')


if __name__ == '__main__':
    build(*map(Path,sys.argv[1:]))
