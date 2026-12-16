"""Bounded full-rank ES on the fixed artificial 32-state Ehrlich benchmark."""
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import torch
from safetensors.torch import load_file

ORACLE = '9e62d879a1e6f385053d61ea6f97d8d6d3933c416fc1bad557d49382233376ca'
ROOT = Path(__file__).resolve().parents[1]/'basis'
WINDOW, WARMUP, ENERGY, CONDITION = 4, 4, .9, 4.
DT = torch.float64


@dataclass(frozen=True)
class Variant:
    svd: bool = True
    orthogonal: bool = True
    adaptive: bool = True


VARIANTS = {
    'weight_adaptive': Variant(),
    'weight_adaptive_random': Variant(svd=False),
    'weight_adaptive_iid': Variant(orthogonal=False),
    'weight_svd_orthogonal': Variant(adaptive=False),
    'weight_svd_pair': Variant(orthogonal=False, adaptive=False),
}


def check_settings(method, dimension, calls):
    if method in VARIANTS and (dimension != 32 or calls % 2 or
                               (VARIANTS[method].orthogonal and calls//2 > dimension)):
        raise ValueError('Use --dimension 32, even population, and at most 32 orthogonal pairs')


def basis():
    meta = json.loads((ROOT/'delta.json').read_text())
    path = ROOT/'delta.safetensors'
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('SVD basis checksum mismatch')
    matrices = load_file(str(path))
    for key in ('left','right'):
        x = matrices[key]
        if x.shape != (512,32) or not torch.allclose(x.T@x,torch.eye(32),atol=2e-6):
            raise ValueError('Invalid SVD basis')
    return matrices, meta


def history_basis(history, d):
    """Uncentered second moment, never uses current-step evaluations."""
    empty = torch.empty((d,0), dtype=DT)
    if not history:
        return empty, 0.
    u, s, _ = torch.linalg.svd(torch.stack(history[-WINDOW:], 1).double(),full_matrices=False)
    valid = int((s > max(1e-10, float(s[0])*1e-6)).sum())
    if not valid:
        return empty, 0.
    ratios = s.square().cumsum(0)/s.square().sum()
    rank = min(valid, int((ratios < ENERGY).sum())+1)
    return u[:, :rank], float(ratios[rank-1])


def geometry(q, trust, step):
    d, r = q.shape
    cap = (CONDITION-1)*r/(d+(CONDITION-1)*r)
    beta = cap*trust if step >= WARMUP and 0 < r < d else 0.
    c = (1.-beta)*torch.eye(d, dtype=DT)
    if beta:
        c += (beta*d/r)*(q@q.T)
    return c, beta


def sample(n, d, rng, orthogonal):
    raw = torch.randn(n, d, dtype=DT, generator=rng)
    if not orthogonal:
        return raw
    if n > d:
        raise ValueError('Too many orthogonal directions')
    q, r = torch.linalg.qr(raw.T, mode='reduced')
    signs = torch.where(r.diag()<0, -1., 1.)
    radii = torch.randn(n, d, dtype=DT, generator=rng).norm(dim=1)
    return (q*(signs*radii)).T


def optimize_history(objective, cfg, variant, on_step=None):
    if cfg.directions % 2:
        raise ValueError('Need mirrored pairs')
    d, n = cfg.dimension, cfg.directions//2
    rng = torch.Generator().manual_seed(cfg.seed)
    z = torch.zeros(d, dtype=DT)
    history, trace, trust = [], [], 0.
    for step in range(cfg.steps):
        q, energy = history_basis(history, d)
        r = q.shape[1]
        cov, beta = geometry(q, trust, step)
        eps = sample(n, d, rng, variant.orthogonal)
        unit = eps/eps.norm(dim=1,keepdim=True)
        directions = eps@torch.linalg.cholesky(cov).T
        score = torch.linalg.solve(cov, directions.T).T
        pairs = []
        for i, v in enumerate(directions):
            seed = cfg.seed + 100000 + step*cfg.directions + 2*i
            delta = cfg.sigma*v
            pairs.append((float(objective(z+delta, seed)), float(objective(z-delta, seed))))
        values = torch.tensor(pairs, dtype=DT)
        diff = values[:,0]-values[:,1]
        g = (diff@score)/(2*n*cfg.sigma)
        z = z + cfg.learning_rate*g
        if not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite history ES update')
        # Compare g with the BEFORE-step span. Update only for the NEXT step.
        alignment = 0.
        if 0 < r < d and g.norm() > 1e-10:
            alignment = float((q.T@g).square().sum()/g.square().sum())
        evidence = min(1., max(0., (alignment-r/d)/(1.-r/d))) if r < d else 0.
        trust_next = .5*(trust+evidence) if variant.adaptive else 0.
        if variant.adaptive:
            history = (history+[g])[-WINDOW:]
        std = cfg.sigma*cov.diag().sqrt()
        row = dict(step=step+1, pairs=n, objective_calls=(step+1)*cfg.directions,
                   objective_mean=float(values.mean()), gradient_norm=float(g.norm()),
                   z_norm=float(z.norm()), gradient=g.tolist(), guide_rank=r,
                   retained_energy=energy, beta=beta, alpha=1.-beta,
                   subspace_trace_fraction=beta+(1.-beta)*r/d,
                   condition=float(torch.linalg.cond(cov)), alignment=alignment,
                   trust_before=trust, trust_after=trust_next,
                   equal_pair_fraction=float((diff==0).double().mean()),
                   white_gram_error=float((unit@unit.T-torch.eye(n)).abs().max()),
                   sigma_min=float(std.min()), sigma_max=float(std.max()))
        trust = trust_next
        trace.append(row)
        if on_step:
            on_step(row, z)
    details = dict(implementation='history-score-v1', space='weight', variant=asdict(variant),
                   max_history=WINDOW, warmup=WARMUP, energy_threshold=ENERGY,
                   condition_limit=CONDITION, feedback='past-subspace alignment EMA 0.5',
                   paired_randomness=True, last_covariance=(cfg.sigma**2*cov).tolist(),
                   score_correction='inverse covariance shape times direction')
    return z, std, trace, details
