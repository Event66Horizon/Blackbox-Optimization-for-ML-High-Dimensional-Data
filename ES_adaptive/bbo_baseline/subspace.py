"""Synthetic Ehrlich study. History-guided, score-corrected Gaussian ES.

The search distribution is fixed conditional on past calls in the current
refinement stage. This is not a MargE surrogate or a full-model update.
"""
from contextlib import contextmanager
import math
import torch
from .lm import SoftPromptObjective
from .history_es import VARIANTS

METHODS = ('prompt_pair', 'prompt_guided', 'weight_pair', 'weight_guided', *VARIANTS)
MEMORY = 4
ALPHA = 0.5


def geometry(history, d, guided):
    """Unit average marginal variance. Empty/zero history gives exactly I."""
    eye = torch.eye(d, dtype=torch.float64)
    if not guided or not history:
        return eye, 0
    a = torch.stack(history[-MEMORY:], dim=1).double()
    u, s, _ = torch.linalg.svd(a, full_matrices=False)
    rank = int((s > max(1e-10, float(s[0])*1e-6)).sum())
    if not rank:
        return eye, 0
    q = u[:, :rank]
    return ALPHA*eye + (1-ALPHA)*(d/rank)*(q @ q.T), rank


def optimize_pairs(objective, cfg, guided, on_step=None):
    if cfg.directions % 2:
        raise ValueError('Mirrored search requires an even objective budget per step')
    gen = torch.Generator().manual_seed(cfg.seed)
    d, n = cfg.dimension, cfg.directions//2
    z = torch.zeros(d, dtype=torch.float64)
    history, trace = [], []
    for step in range(cfg.steps):
        cov, rank = geometry(history, d, guided)
        eps = torch.randn(n, d, generator=gen, dtype=torch.float64)
        v = eps @ torch.linalg.cholesky(cov).T
        score = torch.linalg.solve(cov, v.T).T
        pairs = []
        for i, direction in enumerate(v):
            seed = cfg.seed + 100000 + step*cfg.directions + 2*i
            delta = cfg.sigma*direction
            pairs.append((float(objective(z+delta, seed)), float(objective(z-delta, seed))))
        values = torch.tensor(pairs, dtype=torch.float64)
        diff = values[:, 0] - values[:, 1]
        grad = (diff @ score)/(2*n*cfg.sigma)
        z = z + cfg.learning_rate*grad
        if not torch.isfinite(z).all():
            raise FloatingPointError('Nonfinite ES update')
        history.append(grad)
        row = dict(step=step+1, pairs=n, objective_calls=cfg.directions*(step+1),
                   objective_mean=float(values.mean()), gradient_norm=float(grad.norm()),
                   z_norm=float(z.norm()), guide_rank=rank, gradient=grad.tolist(),
                   equal_pair_fraction=float((diff==0).double().mean()),
                   sigma_min=float(cfg.sigma*cov.diag().min().sqrt()),
                   sigma_max=float(cfg.sigma*cov.diag().max().sqrt()))
        trace.append(row)
        if on_step:
            on_step(row,z)
    # Last sampling law, not an independent diagonal approximation.
    std = cfg.sigma*cov.diag().sqrt()
    info = dict(implementation='paired-gaussian-score-v1', guided=guided,
                guide_source='past ES estimates only' if guided else 'none',
                max_history=MEMORY if guided else 0, isotropic_fraction=ALPHA if guided else 1.,
                last_covariance=(cfg.sigma**2*cov).tolist(), paired_randomness=True,
                score_correction='inverse covariance shape times perturbation')
    return z, std, trace, info


class WeightObjective(SoftPromptObjective):
    """Sequential, single model. Only generate() sees the temporary weight."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        del self.projection, self.p0
        self.layer = self.model.gpt_neox.layers[-1].attention.dense
        self.original = self.layer.weight.detach().clone()
        if self.dimension > min(self.original.shape):
            raise ValueError('Search dimension exceeds projection layer dimensions')
        rng = torch.Generator().manual_seed(kwargs.get('projection_seed', 0))
        def frame(m):
            return torch.linalg.qr(torch.randn(m, self.dimension, generator=rng),
                                   mode='reduced').Q.to(self.original.device)
        self.left, self.right = map(frame, self.original.shape)
        self.scale = float(self.original.float().norm())/math.sqrt(self.dimension)

    @contextmanager
    def perturb(self, z):
        x = torch.as_tensor(z, device=self.original.device, dtype=torch.float32)
        if x.shape != (self.dimension,) or not torch.isfinite(x).all():
            raise ValueError('Invalid weight coordinates')
        with torch.no_grad():
            delta = self.scale * ((self.left * x) @ self.right.T)
            changed = (self.original.float()+delta).to(self.original.dtype)
            if not torch.isfinite(changed).all():
                raise FloatingPointError('Nonfinite temporary weights')
            try:
                self.layer.weight.copy_(changed)
                yield
            finally:
                self.layer.weight.copy_(self.original)

    @torch.inference_mode()
    def generate(self, particle, z, sample_seed, use_prompt=True):
        # Parent evaluate() calls the scorer only after generate() returns.
        if not use_prompt:
            return super().generate(particle, z, sample_seed, False)
        with self.perturb(z):
            return super().generate(particle, z, sample_seed, False)

    def state(self):
        return dict(layer='gpt_neox.layers[-1].attention.dense.weight',
                    left=self.left.cpu(), right=self.right.cpu(), scale=self.scale)
