"""Building blocks of neural networks, written from scratch on torch tensors.

Read: FCV ch. 12 (12.2-12.7: perceptron, MLPs, the catalog of layers), UDL ch. 3-4.
Rule for this file: use only elementary tensor ops (exp, log, max, sum, matmul, where...).
Do NOT call torch.nn.functional versions of the function you are implementing. The tests compare
against them.

Numerical stability is part of the specification. Production bugs in loss functions are almost
always overflow / underflow bugs, and every test here includes extreme inputs.
"""
from __future__ import annotations

import math

import torch

# ---------------------------------------------------------------- activations (FCV 12.7.2)


def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, torch.zeros_like(x))


def leaky_relu(x: torch.Tensor, slope: float = 0.01) -> torch.Tensor:
    return torch.where(x > 0, x, slope * x)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Stable logistic function: never evaluates exp of a large positive number.

    For x >= 0 use 1 / (1 + exp(-x)); for x < 0 use exp(x) / (1 + exp(x)).
    """
    # branch on the sign with torch.where; compute exp(-|x|) once
    z = torch.exp(-x.abs())
    return torch.where(x >= 0, 1.0 / (1.0 + z), z / (1.0 + z))


def softplus(x: torch.Tensor) -> torch.Tensor:
    """Stable log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))."""
    # the identity in the docstring
    return torch.clamp(x, min=0) + torch.log1p(torch.exp(-x.abs()))


def gelu(x: torch.Tensor, approximate: bool = False) -> torch.Tensor:
    """GELU (Hendrycks & Gimpel 2016): x * Phi(x). Exact uses erf; 'tanh' approximation as in GPT-2."""
    if approximate:
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
    return 0.5 * x * (1 + torch.erf(x / math.sqrt(2)))


# ---------------------------------------------------------------- output layers (FCV 12.7.4)


def logsumexp(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """log(sum(exp(x))) along dim, stable for |x| ~ 1e4. Subtract the max first."""
    # m = max (detached is fine); m + log(sum(exp(x - m)))
    m = x.amax(dim=dim, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    return (m + torch.log(torch.exp(x - m).sum(dim=dim, keepdim=True))).squeeze(dim)


def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # x - logsumexp(x)
    return x - logsumexp(x, dim).unsqueeze(dim)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return torch.exp(log_softmax(x, dim))


# ---------------------------------------------------------------- normalization (FCV 12.7.3)


def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Normalise over the LAST dimension: (x - mean) / sqrt(var + eps) * gamma + beta.

    Use the BIASED variance (divide by N), as torch.nn.LayerNorm does.
    """
    # mean and biased var over dim=-1 with keepdim
    mu = x.mean(-1, keepdim=True)
    var = ((x - mu) ** 2).mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(var + eps) * gamma + beta


# ---------------------------------------------------------------- hand-written backward passes


class LinearFn(torch.autograd.Function):
    """y = x @ W^T + b with a HAND-WRITTEN backward. x: (B, in), W: (out, in), b: (out,)."""

    @staticmethod
    def forward(ctx, x, W, b):
        ctx.save_for_backward(x, W)
        return x @ W.t() + b

    @staticmethod
    def backward(ctx, gy):
        x, W = ctx.saved_tensors
        # gx = gy @ W ; gW = gy^T @ x ; gb = sum of gy over the batch
        return gy @ W, gy.t() @ x, gy.sum(0)


class SoftmaxCrossEntropyFn(torch.autograd.Function):
    """Mean softmax cross-entropy with the famous closed-form gradient: dL/dz = (softmax(z) - onehot(y)) / B.

    This fused op is how every framework implements CE: never backprop through exp/log separately.
    """

    @staticmethod
    def forward(ctx, logits, y):
        lsm = log_softmax(logits, -1)
        ctx.save_for_backward(lsm, y)
        return -lsm.gather(1, y[:, None]).mean()

    @staticmethod
    def backward(ctx, g):
        lsm, y = ctx.saved_tensors
        # (exp(lsm) - onehot) / B, scaled by upstream g; no gradient for y
        B = lsm.shape[0]
        grad = torch.exp(lsm)
        grad[torch.arange(B), y] -= 1.0
        return g * grad / B, None
