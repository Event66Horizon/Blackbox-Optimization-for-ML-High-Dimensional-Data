"""Variance-reduced ordinary diagonal Gaussian score gradients.

Mirrored perturbations and within-pair common generation randomness; a leave-one-
PAIR-out baseline makes the scale estimator invariant to constant reward offsets
without correlating its baseline with its own Gaussian direction. The raw mean
and log-scale estimates are unbiased under independent pairs. Backtracking caps
KL(new || old) but is a nonlinear safeguard, not an unbiased update or a promise
of improvement. This is not sNES/natural-gradient optimization.
"""
from dataclasses import dataclass
import math
import torch
from .adaptive import DiagonalConfig


@dataclass(frozen=True)
class VarianceReducedConfig(DiagonalConfig):
    kl_limit: float = .5
    paired_randomness: bool = True
    scale_baseline: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.directions < 4 or self.directions % 2:
            raise ValueError('diagonal_vr needs an even evaluation population >= 4')
        if not math.isfinite(self.kl_limit) or self.kl_limit < 0:
            raise ValueError('kl_limit must be finite and nonnegative (0 disables the cap)')


def paired_gradients(plus, minus, eps, std, scale_baseline=True):
    if eps.ndim != 2 or len(eps) < 2:
        raise ValueError('At least two independent pairs are required')
    plus = torch.as_tensor(plus, dtype=eps.dtype, device=eps.device)
    minus = torch.as_tensor(minus, dtype=eps.dtype, device=eps.device)
    std = torch.as_tensor(std, dtype=eps.dtype, device=eps.device)
    if plus.shape != (len(eps),) or minus.shape != plus.shape or std.shape != (eps.shape[1],):
        raise ValueError('Inconsistent paired gradient shapes')
    if not all(torch.isfinite(v).all() for v in (plus, minus, eps, std)) or (std <= 0).any():
        raise ValueError('Finite inputs and positive std required')
    mean_gradient = (((plus - minus) / 2)[:, None] * eps).mean(0) / std
    pair_mean = (plus + minus) / 2
    if scale_baseline:
        # Algebraically a_i - average(a_j, j != i). Subtract first to make a
        # constant objective produce exactly zero, even in finite precision.
        centered = pair_mean - pair_mean[0]
        advantage = (centered - centered.mean()) * (len(eps) / (len(eps) - 1))
    else:
        advantage = pair_mean
    scale_gradient = (advantage[:, None] * (eps.square() - 1)).mean(0)
    return mean_gradient, scale_gradient


def gaussian_kl(new_mean, new_log_std, mean, log_std):
    change = (new_log_std - log_std).double()
    shift = (new_mean.double() - mean.double()) * (-log_std.double()).exp()
    # expm1 avoids cancellation for very small scale changes.
    return .5 * (torch.expm1(2 * change) - 2 * change + shift.square()).sum()


def bounded_update(mean, log_std, mean_gradient, scale_gradient, cfg):
    dm = cfg.learning_rate * mean_gradient
    ds = cfg.scale_learning_rate * scale_gradient
    if not torch.isfinite(dm).all() or not torch.isfinite(ds).all():
        raise FloatingPointError('Non-finite proposed update')
    fraction = 1.
    for _ in range(64):
        proposed_mean = mean + fraction * dm
        proposed_log = (log_std + fraction * ds).clamp(math.log(cfg.min_std), math.log(cfg.max_std))
        kl = gaussian_kl(proposed_mean, proposed_log, mean, log_std)
        if torch.isfinite(kl) and (cfg.kl_limit == 0 or float(kl) <= cfg.kl_limit):
            return proposed_mean, proposed_log, float(kl), fraction
        fraction *= .5
    # No acceptable finite move: keep the old state and expose this in the log.
    return mean.clone(), log_std.clone(), 0., 0.


def optimize_diagonal_vr(objective, cfg, on_step=None):
    generator = torch.Generator(device='cpu').manual_seed(cfg.seed)
    mean = torch.zeros(cfg.dimension)
    log_std = torch.full_like(mean, math.log(cfg.sigma))
    trace = []
    pairs = cfg.directions // 2
    for step in range(cfg.steps):
        std = log_std.exp()
        eps = torch.randn(pairs, cfg.dimension, generator=generator)
        plus, minus = [], []
        for i, direction in enumerate(eps):
            # Different pairs have distinct random streams, so the LOO baseline
            # is independent of this pair's perturbation and evaluation noise.
            seed = cfg.seed + 100000 + step * cfg.directions + 2 * i
            plus.append(float(objective(mean + std * direction, seed)))
            minus.append(float(objective(mean - std * direction, seed if cfg.paired_randomness else seed + 1)))
        gm, gs = paired_gradients(plus, minus, eps, std, cfg.scale_baseline)
        mean, log_std, kl, fraction = bounded_update(mean, log_std, gm, gs, cfg)
        updated_std = log_std.exp()
        row = dict(step=step + 1, objective_calls=(step + 1) * cfg.directions,
            objective_mean=(sum(plus) + sum(minus)) / cfg.directions,
            gradient_norm=float(gm.norm()), log_std_gradient_norm=float(gs.norm()),
            z_norm=float(mean.norm()), pairs=pairs, paired_randomness=cfg.paired_randomness,
            scale_baseline=cfg.scale_baseline, kl_limit=cfg.kl_limit, realized_kl=kl,
            accepted_step_fraction=fraction, sigma_before=std.tolist(), sigma_after=updated_std.tolist(),
            sigma_min=float(updated_std.min()), sigma_max=float(updated_std.max()),
            sigma_mean=float(updated_std.mean()),
            pair_difference_mean=sum(p - n for p, n in zip(plus, minus)) / pairs,
            pair_difference_abs_mean=sum(abs(p - n) for p, n in zip(plus, minus)) / pairs,
            identical_pair_fraction=sum(p == n for p, n in zip(plus, minus)) / pairs)
        trace.append(row)
        if on_step:
            on_step(row, mean)
    return mean, log_std.exp(), trace
