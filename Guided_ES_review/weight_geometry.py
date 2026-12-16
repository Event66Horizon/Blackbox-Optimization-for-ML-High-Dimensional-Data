"""Read-only diagnostic of two existing local checkpoints. No model inference."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open

KEY = 'gpt_neox.layers.5.attention.dense.weight'

def load(path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        return f.get_tensor(KEY)

def run(base, tuned):
    torch.set_num_threads(2)
    w0, w1 = load(base), load(tuned)
    assert w0.shape == w1.shape == (512,512)
    # Match WeightObjective construction in the existing branch, not a full
    # 32x32 subspace. Its free coefficients are only on the diagonal.
    rng = torch.Generator().manual_seed(0)
    u, v = [torch.linalg.qr(torch.randn(512,32,generator=rng),mode='reduced').Q.double()
            for _ in range(2)]
    result = dict(weight=KEY, reference_folder=base.parent.name,
                  tuned_folder=tuned.parent.name, dtypes=[str(w0.dtype),str(w1.dtype)],
                  torch=torch.__version__, random_seed=0,
                  warning='Base revision of the original SFT run is not pinned. In-sample reconstruction, not performance.')
    for name, ref in [('native', w0),('matched_bf16',w0.bfloat16())]:
        delta=w1.double()-ref.double()
        e=delta.square().sum()
        s=torch.linalg.svdvals(delta)
        assert torch.allclose(s.square().sum(),e)
        result[name]=dict(relative_gap=float(delta.norm()/w1.double().norm()),
             random32=float((u.T@delta@v).diag().square().sum()/e),
             best_k={str(k):float(s[:k].square().sum()/e) for k in (1,4,8,16,32)})
    out=json.dumps(result,indent=2)
    print(out)
    Path(__file__).with_suffix('.json').write_text(out, encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('reference',type=Path)
    parser.add_argument('sft',type=Path)
    args=parser.parse_args()
    run(args.reference,args.sft)
