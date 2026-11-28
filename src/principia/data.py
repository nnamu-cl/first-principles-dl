"""Data for every phase. Everything here runs on a laptop CPU.

Synthetic datasets have KNOWN generating distributions, so true risk, Bayes error and bias/variance
can be computed exactly or by Monte Carlo. MNIST subsets are the only real data, and they are
small on purpose.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(os.environ.get("PRINCIPIA_DATA", "data"))


# ---------------------------------------------------------------- 2-D classification toys
def two_spirals(n: int, noise: float = 0.1, seed: int = 0, turns: float = 1.5) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    t = np.sqrt(rng.uniform(0, 1, n)) * turns * 2 * np.pi
    cls = rng.integers(0, 2, n)
    r = t / (turns * 2 * np.pi)
    ang = t + np.pi * cls
    X = np.c_[r * np.cos(ang), r * np.sin(ang)] + rng.normal(0, noise * 0.1, (n, 2))
    return torch.tensor(X, dtype=torch.float32), torch.tensor(cls)


def concentric_circles(n: int, noise: float = 0.05, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 2, n)
    r = np.where(cls == 0, 0.35, 0.85) + rng.normal(0, noise, n)
    a = rng.uniform(0, 2 * np.pi, n)
    return torch.tensor(np.c_[r * np.cos(a), r * np.sin(a)], dtype=torch.float32), torch.tensor(cls)


# ---------------------------------------------------------------- 1-D regression with known truth
def sinusoid_sampler(noise_std: float = 0.3, freq: float = 1.0):
    """y = sin(2 pi freq x) + N(0, noise_std^2), x ~ U(0, 1). Returns sampler(n, rng) -> (x, y) tensors."""

    def sample(n: int, rng: np.random.Generator):
        x = rng.uniform(0, 1, (n, 1))
        y = np.sin(2 * np.pi * freq * x) + rng.normal(0, noise_std, (n, 1))
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    return sample


def heteroscedastic_sampler():
    """y = x sin(3x) + N(0, s(x)^2) with s(x) = 0.05 + 0.3 x^2 on x ~ U(-1.5, 1.5): the noise level depends on x."""

    def sample(n: int, rng: np.random.Generator):
        x = rng.uniform(-1.5, 1.5, (n, 1))
        s = 0.05 + 0.3 * x**2
        y = x * np.sin(3 * x) + rng.normal(0, 1, (n, 1)) * s
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    return sample


# ---------------------------------------------------------------- MNIST subsets
def mnist_tensors(train: bool, n: int | None = None, seed: int = 0, flatten: bool = True, root: Path = DATA_DIR) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST as float tensors in [0, 1] (11 MB download, once). Optional stratified-ish random subset of size n."""
    import torchvision

    ds = torchvision.datasets.MNIST(str(root), train=train, download=True)
    x = ds.data.float().div(255.0)
    y = ds.targets.clone()
    if n is not None and n < len(y):
        idx = torch.from_numpy(np.random.default_rng(seed).choice(len(y), n, replace=False))
        x, y = x[idx], y[idx]
    return (x.reshape(len(x), -1) if flatten else x[:, None]), y


def fake_mnist(n: int, seed: int = 0, flatten: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Random 'MNIST-shaped' data for --smoke runs (no download)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 28 * 28, generator=g)
    y = torch.randint(0, 10, (n,), generator=g)
    return (x if flatten else x.reshape(n, 1, 28, 28)), y
