"""Spectral bias and Fourier features (Phase 3).

Universal approximation says a network CAN represent a function. It says nothing about whether
gradient descent FINDS it quickly. MLPs fit low frequencies first (Rahaman et al. 2019, arXiv:1806.08734).
A random Fourier feature map gamma(x) = [cos(2 pi x B), sin(2 pi x B)] removes most of that bias
(Tancik et al. 2020, arXiv:2006.10739). The same trick sits under NeRF and under sinusoidal
positional encodings in Transformers.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def fourier_features(x: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """x: (N, d), B: (d, m) -> (N, 2m) = [cos(2 pi x B), sin(2 pi x B)] (cos block first)."""
    # TODO(learner): proj = 2 pi x @ B; concatenate cos and sin along dim 1
    raise NotImplementedError("fourier.py:fourier_features - proj = 2 pi x @ B; concatenate cos and sin along dim 1")


class FourierMLP(nn.Module):
    def __init__(self, B: torch.Tensor | None, hidden: int = 256, depth: int = 3):
        super().__init__()
        self.register_buffer("B", B if B is not None else torch.empty(0))
        d_in = 2 * B.shape[1] if B is not None else 1
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(fourier_features(x, self.B) if self.B.numel() else x)


def frequency_residuals(pred: np.ndarray, target: np.ndarray, freqs: list[int]) -> dict[int, float]:
    """Relative error |FFT(target - pred)[k]| / |FFT(target)[k]| at integer frequencies k.

    pred/target sampled on a uniform grid over one period [0, 1) (N points, no endpoint).
    """
    R = np.fft.rfft(target - pred)
    T = np.fft.rfft(target)
    return {k: float(np.abs(R[k]) / (np.abs(T[k]) + 1e-12)) for k in freqs}
