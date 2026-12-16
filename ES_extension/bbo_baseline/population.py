"""Population comparators: smoothed diagonal CEM and official pycma CMA-ES.

Both maximize the SAME objective as Equation 10. No oracle access. CEM is
elite maximum-likelihood fitting, not a score-function gradient estimator.
CMA-ES delegates covariance/step-size/path updates to pycma, not a reimplementation.
"""
from dataclasses import dataclass
import math
import numpy as np
import torch
from .core import ESConfig


@dataclass(frozen=True)
class CEMConfig(ESConfig):
    elite_fraction: float = 0.25
    smoothing: float = 0.7
    min_std: float = 0.02
    max_std: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.elite_fraction <= 1 or not 0 < self.smoothing <= 1:
            raise ValueError('CEM elite_fraction and smoothing must be in (0, 1]')
        if math.ceil(self.directions * self.elite_fraction) < 2:
            raise ValueError('CEM needs at least two elites; increase population or elite fraction')
        if not (math.isfinite(self.max_std) and 0 < self.min_std <= self.sigma <= self.max_std):
            raise ValueError('Require 0 < min_std <= initial sigma <= max_std')


def fit_elites(samples, values, mean, std, cfg):
    values = torch.as_tensor(values, dtype=samples.dtype)
    if not torch.isfinite(values).all() or not torch.isfinite(samples).all():
        raise FloatingPointError('Non-finite CEM objective or sample')
    count = math.ceil(cfg.directions * cfg.elite_fraction)
    elites = samples[torch.argsort(values, descending=True, stable=True)[:count]]
    elite_mean = elites.mean(0)
    # MLE variance uses denominator k, not the unbiased sample correction k-1.
    elite_var = (elites - elite_mean).square().mean(0)
    a = cfg.smoothing
    updated_mean = (1 - a) * mean + a * elite_mean
    updated_std = ((1 - a) * std.square() + a * elite_var).sqrt().clamp(cfg.min_std, cfg.max_std)
    return updated_mean, updated_std


def optimize_cem(objective, cfg: CEMConfig, on_step=None):
    rng = torch.Generator(device='cpu').manual_seed(cfg.seed)
    mean = torch.zeros(cfg.dimension)
    std = torch.full_like(mean, cfg.sigma)
    trace = []
    for step in range(cfg.steps):
        samples = mean + std * torch.randn(cfg.directions, cfg.dimension, generator=rng)
        values = [float(objective(x, cfg.seed + 100000 + step * cfg.directions + i))
                  for i, x in enumerate(samples)]
        before = std.clone()
        mean, std = fit_elites(samples, values, mean, std, cfg)
        row = dict(step=step + 1, objective_calls=(step + 1) * cfg.directions,
                   objective_mean=sum(values) / len(values), z_norm=mean.norm().item(),
                   elite_count=math.ceil(cfg.directions * cfg.elite_fraction), smoothing=cfg.smoothing,
                   sigma_before=before.tolist(), sigma_after=std.tolist(),
                   sigma_min=std.min().item(), sigma_max=std.max().item())
        trace.append(row)
        if on_step:
            on_step(row, mean)
    return mean, std, trace


def optimize_cma(objective, cfg: ESConfig, on_step=None):
    import cma
    if cfg.dimension < 2 or cfg.directions < 4:
        raise ValueError('CMA-ES requires dimension >= 2 and population >= 4')
    # pycma treats seed=0 as nondeterministic. Supply a local RNG explicitly;
    # use NaN to prevent pycma from reseeding NumPy's global RNG.
    rng = np.random.RandomState(cfg.seed)
    es = cma.CMAEvolutionStrategy(np.zeros(cfg.dimension), cfg.sigma,
        dict(popsize=cfg.directions, seed=np.nan, randn=rng.randn,
             CMA_diagonal=False, CMA_active=True, CMA_stds=np.ones(cfg.dimension),
             verbose=-9, verb_log=0, verb_disp=0))
    trace = []
    for step in range(cfg.steps):
        samples = es.ask()
        values = [float(objective(torch.tensor(x, dtype=torch.float32),
                                 cfg.seed + 100000 + step * cfg.directions + i))
                  for i, x in enumerate(samples)]
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError('Non-finite CMA-ES objective')
        es.tell(samples, [-v for v in values])  # pycma minimizes; our objective maximizes.
        std = np.asarray(es.stds)
        mean = torch.tensor(es.mean, dtype=torch.float32)
        if not np.isfinite(std).all() or not torch.isfinite(mean).all() or np.any(std <= 0):
            raise FloatingPointError('Non-finite/degenerate CMA-ES distribution')
        row = dict(step=step + 1, objective_calls=(step + 1) * cfg.directions,
                   objective_mean=sum(values) / len(values), z_norm=mean.norm().item(),
                   sigma_min=float(std.min()), sigma_max=float(std.max()), sigma_after=std.tolist(),
                   global_sigma=float(es.sigma))
        trace.append(row)
        if on_step:
            on_step(row, mean)
    # Coordinate rescaling can be applied by pycma; include it in the covariance.
    scaling = np.broadcast_to(np.asarray(es.sigma_vec.scaling), (cfg.dimension,))
    covariance = es.sigma ** 2 * np.asarray(es.sm.C) * np.outer(scaling, scaling)
    np.testing.assert_allclose(np.diag(covariance), np.asarray(es.stds) ** 2, rtol=1e-6, atol=1e-12)
    info = dict(implementation='pycma', version=cma.__version__, active_covariance=True,
                stop_policy='Fixed evaluation budget; advisory convergence stops ignored; numerical failures abort',
                final_covariance=covariance.tolist(), global_sigma=float(es.sigma),
                final_generation='Final distribution mean, not best sampled point')
    return mean, torch.tensor(es.stds, dtype=torch.float32), trace, info
