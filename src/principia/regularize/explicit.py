"""Explicit regularizers, from scratch. UDL ch. 9, FCV 11.3.

dropout (UDL 9.3.3), L2 vs decoupled weight decay (UDL 9.1.2; Loshchilov & Hutter, arXiv:1711.05101),
early stopping (UDL 9.3.1), label smoothing, data augmentation (UDL 9.3.8), ensembling (UDL 9.3.2).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..blocks.layers import log_softmax

# ---------------------------------------------------------------- dropout


def dropout(x: torch.Tensor, p: float, training: bool, generator: torch.Generator | None = None) -> torch.Tensor:
    """INVERTED dropout: in training, zero each unit with prob p and scale survivors by 1/(1-p), so that
    E[output] = x and evaluation needs no rescaling. In eval mode (or p == 0) return x unchanged.
    p == 1 must return zeros (no division by zero).
    """
    # bernoulli keep-mask with prob 1-p, multiply, divide by 1-p
    if not training or p == 0.0:
        return x
    if p >= 1.0:
        return torch.zeros_like(x)
    keep = (torch.rand(x.shape, generator=generator, device=x.device) >= p).to(x.dtype)
    return x * keep / (1.0 - p)


class Dropout(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        return dropout(x, self.p, self.training)


# ---------------------------------------------------------------- optimizer steps: L2 vs weight decay


@torch.no_grad()
def sgd_step(params: list[torch.Tensor], lr: float, l2: float = 0.0, wd: float = 0.0) -> None:
    """In-place SGD step using p.grad. l2 adds l2*p to the gradient; wd decays p <- p(1 - lr*wd) separately."""
    for p in params:
        g = p.grad + l2 * p
        p.mul_(1 - lr * wd)
        p.sub_(lr * g)


class Adam:
    """Adam from scratch with BOTH kinds of regularisation:
      l2 : add l2 * p to the gradient BEFORE the moment estimates (what torch.optim.Adam(weight_decay=)
           does). The penalty then gets divided by sqrt(v) like everything else, so weights with large
           gradient history are regularised LESS.
      wd : decoupled decay p <- p * (1 - lr * wd) before the Adam update (what torch.optim.AdamW does).
    Must match torch.optim.Adam / AdamW to float precision (tests check 20 steps).
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, l2: float = 0.0, wd: float = 0.0):
        self.params = list(params)
        self.lr, self.b1, self.b2, self.eps, self.l2, self.wd = lr, betas[0], betas[1], eps, l2, wd
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self) -> None:
        # t += 1; per param: decoupled decay, g (+ l2 p), moments, bias correction, update
        self.t += 1
        for p, m, v in zip(self.params, self.m, self.v):
            g = p.grad + self.l2 * p
            p.mul_(1 - self.lr * self.wd)
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            m_hat = m / (1 - self.b1**self.t)
            v_hat = v / (1 - self.b2**self.t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None


# ---------------------------------------------------------------- early stopping


class EarlyStopping:
    """Stop when the monitored value hasn't improved by more than min_delta for `patience` checks.

    step(value) -> True if training should stop now. Tracks best_value and best_step (0-based index of
    the check at which the best value occurred). mode='min' for losses, 'max' for accuracies.
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "min"):
        assert mode in ("min", "max")
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best_value: float | None = None
        self.best_step = -1
        self.n = 0
        self.bad = 0

    def step(self, value: float) -> bool:
        # compare with best using min_delta and mode; reset or increment the bad counter
        improved = self.best_value is None or (
            value < self.best_value - self.min_delta if self.mode == "min" else value > self.best_value + self.min_delta
        )
        if improved:
            self.best_value, self.best_step, self.bad = value, self.n, 0
        else:
            self.bad += 1
        self.n += 1
        return self.bad >= self.patience


# ---------------------------------------------------------------- label smoothing, augmentation, ensembles


def smooth_cross_entropy(logits: torch.Tensor, y: torch.Tensor, eps: float) -> torch.Tensor:
    """Cross-entropy against the target (1 - eps) * onehot(y) + eps / C (Szegedy et al. 2016).
    Equal to F.cross_entropy(logits, y, label_smoothing=eps). Use log_softmax from blocks.layers.
    """
    # (1-eps) * nll + eps * mean_c(-log p_c)
    lsm = log_softmax(logits, -1)
    nll = -lsm.gather(1, y[:, None]).squeeze(1)
    uniform = -lsm.mean(-1)
    return ((1 - eps) * nll + eps * uniform).mean()


def random_shift(x: torch.Tensor, max_shift: int, generator: torch.Generator | None = None) -> torch.Tensor:
    """Translate each image (N, 1, H, W) by an integer offset in [-max_shift, max_shift]^2, zero padding."""
    N, C, H, W = x.shape
    padded = F.pad(x, (max_shift,) * 4)
    dx = torch.randint(0, 2 * max_shift + 1, (N,), generator=generator)
    dy = torch.randint(0, 2 * max_shift + 1, (N,), generator=generator)
    out = torch.empty_like(x)
    for i in range(N):
        out[i] = padded[i, :, dy[i] : dy[i] + H, dx[i] : dx[i] + W]
    return out


def ensemble_probs(logit_list: list[torch.Tensor]) -> torch.Tensor:
    """Average the PROBABILITIES of several models (not the logits)."""
    return torch.stack([torch.softmax(z, -1) for z in logit_list]).mean(0)
