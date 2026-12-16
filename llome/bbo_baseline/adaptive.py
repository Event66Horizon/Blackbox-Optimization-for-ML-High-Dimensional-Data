"""Learn a diagonal Gaussian via ordinary score-function gradients.

This extends the course's mean gradient to train log standard deviations. It
uses no natural-gradient preconditioning, rank transform, or reward baseline;
therefore it is NOT an implementation of sNES/xNES or CMA-ES.
"""
from dataclasses import dataclass
import math
import torch
from .core import ESConfig


@dataclass(frozen=True)
class DiagonalConfig(ESConfig):
    scale_learning_rate: float = 0.02
    min_std: float = 0.02
    max_std: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.scale_learning_rate) or self.scale_learning_rate < 0:
            raise ValueError('scale_learning_rate must be finite and nonnegative')
        if not (math.isfinite(self.min_std) and math.isfinite(self.max_std)
                and 0 < self.min_std <= self.sigma <= self.max_std):
            raise ValueError('Require 0 < min_std <= initial sigma <= max_std')


def diagonal_gradients(values, directions, std):
    """For z=mu+std*eps, gradients of E[F(z)] wrt mu and log(std).

    dJ/dmu_j = E[F(z)*eps_j/std_j]
    dJ/dlog_std_j = E[F(z)*(eps_j**2-1)]
    The mean gradient becomes Equation 10 when all std_j equal sigma.
    """
    if directions.ndim != 2 or directions.shape[0] < 1:
        raise ValueError('Expected non-empty directions [M,d]')
    values = torch.as_tensor(values, dtype=directions.dtype, device=directions.device)
    std = torch.as_tensor(std, dtype=directions.dtype, device=directions.device)
    if values.shape != (directions.shape[0],) or std.shape != (directions.shape[1],):
        raise ValueError('Expected values [M] and std [d]')
    if not all(torch.isfinite(v).all() for v in (values, directions, std)) or (std <= 0).any():
        raise ValueError('Finite values/directions and positive finite std required')
    weighted = values[:, None]
    mean_gradient = (weighted * directions).mean(0) / std
    log_std_gradient = (weighted * (directions.square() - 1)).mean(0)
    return mean_gradient, log_std_gradient


def optimize_diagonal(objective, cfg: DiagonalConfig, on_step=None):
    rng = torch.Generator(device='cpu').manual_seed(cfg.seed)
    mean = torch.zeros(cfg.dimension, dtype=torch.float32)
    std = torch.full_like(mean, cfg.sigma)
    log_std = std.log()
    lower, upper = math.log(cfg.min_std), math.log(cfg.max_std)
    trace = []
    for step in range(cfg.steps):
        directions = torch.randn(cfg.directions, cfg.dimension, generator=rng)
        values = []
        for i, direction in enumerate(directions):
            sample_seed = cfg.seed + 100000 + step * cfg.directions + i
            values.append(float(objective(mean + std * direction, sample_seed)))
        grad_mean, grad_log_std = diagonal_gradients(values, directions, std)
        before = std.clone()
        # Both gradients use the SAME old distribution and objective queries.
        mean = mean + cfg.learning_rate * grad_mean
        if cfg.scale_learning_rate > 0:
            proposed = log_std + cfg.scale_learning_rate * grad_log_std
            if not torch.isfinite(proposed).all():
                raise FloatingPointError('Non-finite log-std update; reduce scale learning rate')
            log_std = proposed.clamp(lower, upper)
            std = log_std.exp().clamp(cfg.min_std, cfg.max_std)
        if not torch.isfinite(mean).all():
            raise FloatingPointError('Non-finite mean; reduce mean learning rate')
        row = dict(step=step + 1, objective_mean=sum(values) / len(values),
                   gradient_norm=grad_mean.norm().item(), log_std_gradient_norm=grad_log_std.norm().item(),
                   z_norm=mean.norm().item(), objective_calls=(step + 1) * cfg.directions,
                   learning_rate=cfg.learning_rate, scale_learning_rate=cfg.scale_learning_rate,
                   sigma_before=before.tolist(), sigma_after=std.tolist(),
                   sigma_mean=std.mean().item(), sigma_min=std.min().item(), sigma_max=std.max().item(),
                   sigma_axis_ratio=(std.max() / std.min()).item(),
                   axes_at_min=int((std <= cfg.min_std).sum()), axes_at_max=int((std >= cfg.max_std).sum()))
        trace.append(row)
        if on_step:
            on_step(row, mean)
    return mean, std, trace
