"""Empirical risk minimisation as four swappable ingredients. FCV 9.4-9.5.

    learner = data + hypothesis space + objective + optimizer
FCV 9.4 lists these as the key ingredients of learning. This file makes each one a separate
argument so you can swap one at a time and see what it changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn


@dataclass
class Learner:
    hypothesis: Callable[[], nn.Module]          # builds a fresh model (the hypothesis space)
    objective: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]  # (model, x, y) -> scalar
    optimizer: Callable[[list], torch.optim.Optimizer]
    steps: int = 2000
    batch_size: int | None = None                # None = full batch
    seed: int = 0
    history: list = field(default_factory=list)

    def fit(self, x: torch.Tensor, y: torch.Tensor) -> nn.Module:
        torch.manual_seed(self.seed)
        model = self.hypothesis()
        opt = self.optimizer(list(model.parameters()))
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.steps):
            if self.batch_size:
                idx = torch.randint(0, len(x), (self.batch_size,), generator=g)
                xb, yb = x[idx], y[idx]
            else:
                xb, yb = x, y
            loss = self.objective(model, xb, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.history.append(loss.item())
        return model


@torch.no_grad()
def empirical_risk(model: nn.Module, loss_fn, x: torch.Tensor, y: torch.Tensor) -> float:
    """(1/n) sum_i L(f(x_i), y_i): the quantity ERM minimises (FCV 9.5)."""
    return float(loss_fn(model(x), y))


def monte_carlo_true_risk(model: nn.Module, loss_fn, sampler: Callable[[int, np.random.Generator], tuple], n: int = 200_000, seed: int = 123) -> tuple[float, float]:
    """Estimate R(f) = E_{(x,y)~p}[L(f(x), y)] with a FRESH large sample from the known data distribution.

    Only possible with synthetic data, which is exactly why we use it here. Returns (estimate, std error).
    loss_fn must return per-example losses (reduction='none').
    """
    # draw n samples, evaluate per-example loss, return mean and std/sqrt(n)
    rng = np.random.default_rng(seed)
    x, y = sampler(n, rng)
    with torch.no_grad():
        losses = loss_fn(model(x), y).detach().cpu().numpy().ravel()
    return float(losses.mean()), float(losses.std(ddof=1) / np.sqrt(len(losses)))
