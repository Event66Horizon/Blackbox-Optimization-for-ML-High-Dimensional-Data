"""Equation (10) from project 2. No oracle or model dependency here."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class ESConfig:
    dimension: int = 64
    sigma: float = 0.1
    learning_rate: float = 0.01
    directions: int = 16
    steps: int = 20
    seed: int = 0

    def __post_init__(self):
        for name in ("dimension", "directions", "steps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("sigma", "learning_rate"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


def equation10(values, directions, sigma):
    """Uncentered, one-sided estimator: mean(F(z + sigma*g) * g) / sigma.

    Deliberately no rank shaping, reward normalization, clipping, antithetic
    pairs or learned covariance. Those would be additional algorithm variants.
    """
    values = torch.as_tensor(values, dtype=directions.dtype, device=directions.device)
    if directions.ndim != 2 or values.shape != (directions.shape[0],):
        raise ValueError("Expected directions [M,d] and scalar values [M]")
    if sigma <= 0 or not math.isfinite(sigma):
        raise ValueError("sigma must be finite and positive")
    if not torch.isfinite(values).all() or not torch.isfinite(directions).all():
        raise ValueError("Non-finite objective/direction; do not silently replace it")
    return (values[:, None] * directions).mean(0) / sigma


def optimize(objective, cfg: ESConfig, on_step=None):
    """objective(z, evaluation_seed) -> scalar. Returns FINAL iterate + trace.

    Each objective evaluation has an independent, reproducible generation seed.
    Choosing the best noisy probe is deliberately not the update rule.
    """
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed)
    z = torch.zeros(cfg.dimension, dtype=torch.float32)
    trace = []
    for step in range(cfg.steps):
        directions = torch.randn(cfg.directions, cfg.dimension, generator=rng)
        values = []
        for i, g in enumerate(directions):
            sample_seed = cfg.seed + 100000 + step * cfg.directions + i
            values.append(float(objective(z + cfg.sigma * g, sample_seed)))
        gradient = equation10(values, directions, cfg.sigma)
        z = z + cfg.learning_rate * gradient
        if not torch.isfinite(z).all():
            raise FloatingPointError("Non-finite iterate: reduce the learning rate")
        row = dict(step=step + 1, objective_mean=sum(values) / len(values),
                   gradient_norm=gradient.norm().item(), z_norm=z.norm().item(),
                   objective_calls=(step + 1) * cfg.directions,
                   sigma=cfg.sigma, learning_rate=cfg.learning_rate)
        trace.append(row)
        if on_step:
            on_step(row, z)
    return z, trace
