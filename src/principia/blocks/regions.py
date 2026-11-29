"""Linear regions of ReLU networks. FCV 12.5, UDL 3.1-3.3 and 4.5.

A ReLU network is piecewise linear. Inside one region the on/off pattern of every ReLU is constant,
so the network is a single affine map there. Counting distinct activation patterns counts regions
(Montufar et al. 2014; Hanin & Rolnick 2019).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


@torch.no_grad()
def activation_pattern(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Boolean (N, total_relu_units) tensor: True where the PRE-activation feeding each nn.ReLU is > 0.

    Use forward hooks on every nn.ReLU module (the hook's input[0] is the pre-activation), run one
    forward pass and concatenate the masks in module order.
    """
    # register hooks on nn.ReLU, collect input[0] > 0, remove hooks, cat along dim 1
    masks: list[torch.Tensor] = []
    hooks = [m.register_forward_hook(lambda _m, inp, _out: masks.append(inp[0].reshape(inp[0].shape[0], -1) > 0))
             for m in model.modules() if isinstance(m, nn.ReLU)]
    model(x)
    for h in hooks:
        h.remove()
    return torch.cat(masks, dim=1) if masks else torch.zeros(x.shape[0], 0, dtype=torch.bool)


def count_regions_1d(model: nn.Module, a: float, b: float, n: int = 100_000) -> int:
    """Number of linear regions met along the segment [a, b] for a 1-D input model (dense sampling).

    Counts changes of activation pattern between consecutive samples, plus 1. Exact if n is large
    enough that no region is narrower than (b - a) / n.
    """
    x = torch.linspace(a, b, n, dtype=torch.float64)[:, None]
    pats = activation_pattern(model.double(), x)
    model.float()
    changes = (pats[1:] != pats[:-1]).any(dim=1).sum().item()
    return int(changes) + 1


def count_regions_2d(model: nn.Module, lim: float = 1.0, res: int = 400) -> int:
    """Distinct activation patterns on a res x res grid over [-lim, lim]^2 (a lower bound on regions)."""
    g = torch.linspace(-lim, lim, res)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    pats = activation_pattern(model, torch.stack([xx.flatten(), yy.flatten()], 1)).numpy()
    return int(len(np.unique(np.packbits(pats, axis=1), axis=0)))


def count_pieces_1d(f, a: float, b: float, n: int = 200_001, tol: float = 1e-7) -> int:
    """Count linear pieces of a scalar piecewise-linear function f on [a, b] from second differences.

    Works on any callable (not only nets). A kink shows up as a non-zero second difference; adjacent
    flagged samples belong to the same kink.
    """
    x = np.linspace(a, b, n)
    y = np.asarray(f(x), dtype=np.float64)
    d2 = np.abs(np.diff(y, 2))
    kink = d2 > tol * max(1.0, np.abs(y).max())
    # merge runs of consecutive flagged indices
    starts = np.flatnonzero(kink & ~np.r_[False, kink[:-1]])
    return int(len(starts)) + 1
