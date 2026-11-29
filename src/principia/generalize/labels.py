"""Randomisation tests. Zhang et al. 2017 'Understanding deep learning requires rethinking
generalization' (arXiv:1611.03530), FCV 11.4, UDL 20.1-20.2 (notebook 20_1_Random_Data).

If the same architecture can fit completely random labels, its capacity alone cannot explain
why it generalises on real labels. These helpers corrupt data in controlled amounts.
"""
from __future__ import annotations

import torch


def corrupt_labels(y: torch.Tensor, frac: float, num_classes: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Change EXACTLY round(frac * n) labels to a uniformly random DIFFERENT class.

    Returns (new_labels, corrupted_indices sorted). Do not modify y in place.
    (Zhang et al. resample uniformly, so ~1/C of 'corrupted' labels stay correct. We force a change
    so that 'frac' means exactly what it says. Write down which convention you used.)
    """
    # torch.Generator; randperm for indices; add randint(1, C) mod C
    g = torch.Generator().manual_seed(seed)
    n = len(y)
    k = int(round(frac * n))
    idx = torch.randperm(n, generator=g)[:k].sort().values
    y_new = y.clone()
    y_new[idx] = (y[idx] + torch.randint(1, num_classes, (k,), generator=g)) % num_classes
    return y_new, idx


def shuffle_pixels(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Apply ONE fixed random permutation to the pixel order of every image (x: (N, D))."""
    perm = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(seed))
    return x[:, perm]


def random_pixels(x: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Replace each image with Gaussian noise matching the dataset's per-pixel mean and std."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(x.shape, generator=g) * x.std(0, keepdim=True) + x.mean(0, keepdim=True)
