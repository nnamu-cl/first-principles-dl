"""Grokking on a laptop.

Power et al. 2022 (arXiv:2201.02177): on small algorithmic datasets, networks can memorise the
training set early and only generalise MUCH later. Nanda et al. 2023 (arXiv:2301.05217) reverse-
engineered the generalising solution for modular addition: the embeddings become sparse in the
Fourier basis (a few key frequencies), and that structure grows gradually DURING the plateau.
Gromov 2023 (arXiv:2301.02679) shows the same for 2-layer MLPs.

Setup used here (verified on CPU while building this repo: train acc 100% by step ~100, test acc
>95% at step ~4k; with weight_decay=0, test acc stays at 0% for all 8k steps):
  (a + b) mod 97, 40% of pairs for training, embedding 128 -> MLP 512 -> 97, AdamW(lr=1e-3,
  betas=(0.9, 0.98), weight_decay=1.0), full batch.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def modular_addition_data(p: int = 97, train_frac: float = 0.4, seed: int = 0):
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    y = (a + b) % p
    perm = torch.randperm(p * p, generator=torch.Generator().manual_seed(seed))
    n = int(train_frac * p * p)
    tr, te = perm[:n], perm[n:]
    return (a[tr], b[tr], y[tr]), (a[te], b[te], y[te])


class GrokMLP(nn.Module):
    def __init__(self, p: int = 97, d_embed: int = 128, hidden: int = 512):
        super().__init__()
        self.E = nn.Embedding(p, d_embed)
        self.l1 = nn.Linear(2 * d_embed, hidden)
        self.l2 = nn.Linear(hidden, p)

    def forward(self, a, b):
        return self.l2(torch.relu(self.l1(torch.cat([self.E(a), self.E(b)], dim=1))))


def fourier_energy_fraction(E: torch.Tensor, k: int) -> float:
    """Fraction of the (non-constant) energy of the embedding matrix E (p, d) held by its top-k frequencies.

    DFT along the TOKEN axis (dim 0). Frequencies f and p - f describe the same real sinusoid, so
    sum the power |F_f|^2 + |F_{p-f}|^2 for f = 1..(p-1)//2 and over the d columns. Drop f = 0 (the mean).
    Return (sum of the k largest frequency powers) / (total over f = 1..(p-1)//2).
    A memorising embedding has ~k / ((p-1)/2); a grokked one approaches 1 for small k (~5).
    """
    # torch.fft.fft over dim 0, power per frequency summed over columns, pair f with p-f, top-k share
    p = E.shape[0]
    Fq = torch.fft.fft(E.double(), dim=0)
    power = (Fq.abs() ** 2).sum(dim=1)
    half = (p - 1) // 2
    paired = torch.stack([power[f] + power[p - f] for f in range(1, half + 1)])
    return float(paired.topk(k).values.sum() / paired.sum())


def weight_norm(model: nn.Module) -> float:
    return float(torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters())))


def run_grokking(p=97, train_frac=0.4, weight_decay=1.0, steps=6000, eval_every=100, seed=0, lr=1e-3, k_freq=5, callback=None) -> dict:
    torch.manual_seed(seed)
    (atr, btr, ytr), (ate, bte, yte) = modular_addition_data(p, train_frac, seed)
    model = GrokMLP(p)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    hist = {"step": [], "train_acc": [], "test_acc": [], "train_loss": [], "test_loss": [], "weight_norm": [], "fourier_frac": []}
    for step in range(steps + 1):
        loss = nn.functional.cross_entropy(model(atr, btr), ytr)
        if step % eval_every == 0:
            with torch.no_grad():
                lte = model(ate, bte)
                hist["step"].append(step)
                hist["train_loss"].append(loss.item())
                hist["test_loss"].append(nn.functional.cross_entropy(lte, yte).item())
                hist["train_acc"].append((model(atr, btr).argmax(1) == ytr).float().mean().item())
                hist["test_acc"].append((lte.argmax(1) == yte).float().mean().item())
                hist["weight_norm"].append(weight_norm(model))
                hist["fourier_frac"].append(fourier_energy_fraction(model.E.weight.detach(), k_freq))
            if callback:
                callback(step, hist)
        opt.zero_grad()
        loss.backward()
        opt.step()
    hist["model"] = model
    return hist


def first_step_reaching(hist: dict, key: str, threshold: float) -> int | None:
    for s, v in zip(hist["step"], hist[key]):
        if v >= threshold:
            return s
    return None


def chance(p: int) -> float:
    return 1.0 / p


__all__ = ["modular_addition_data", "GrokMLP", "fourier_energy_fraction", "run_grokking", "first_step_reaching", "weight_norm", "chance", "np"]
