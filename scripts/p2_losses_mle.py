"""Experiment: MSE vs Gaussian NLL with learned variance on heteroscedastic data (UDL 5.3).

Same network body, two objectives:
  (a) MSE                    -> predicts the mean only; any error bar has to be a single global sigma
  (b) heteroscedastic NLL    -> predicts mean and log-variance per input
Then checks CALIBRATION: what fraction of held-out points fall inside the nominal 50/80/90/95%
prediction intervals? Industry relevance: forecasting, pricing, risk. A model that is right on
average but wrong about its own uncertainty is a liability.
Usage: python scripts/p2_losses_mle.py
"""
import matplotlib

matplotlib.use("Agg")
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from principia.data import heteroscedastic_sampler
from principia.learning.losses import heteroscedastic_gaussian_nll
from principia.utils import base_parser, save_json, savefig

LEVELS = [0.5, 0.8, 0.9, 0.95]


def body():
    return nn.Sequential(nn.Linear(1, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))


def coverage(mu, sigma, y):
    out = {}
    for lv in LEVELS:
        z = NormalDist().inv_cdf(0.5 + lv / 2)
        out[lv] = float(((y - mu).abs() <= z * sigma).float().mean())
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    steps = 50 if args.smoke else args.steps
    sampler = heteroscedastic_sampler()
    rng = np.random.default_rng(0)
    xtr, ytr = sampler(2000, rng)
    xte, yte = sampler(5000, rng)
    torch.manual_seed(0)
    res = {}
    preds = {}
    for name in ["mse", "nll"]:
        net = body()
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        for _ in range(steps):
            out = net(xtr)
            loss = ((out[:, :1] - ytr) ** 2).mean() if name == "mse" else heteroscedastic_gaussian_nll(out[:, :1], out[:, 1:], ytr)
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            o = net(xte)
            mu = o[:, :1]
            if name == "mse":  # best you can do: one global sigma from the training residuals
                sigma = torch.full_like(mu, float((net(xtr)[:, :1] - ytr).std()))
            else:
                sigma = torch.exp(0.5 * o[:, 1:])
        res[name] = {"test_mse": float(((mu - yte) ** 2).mean()), "coverage": coverage(mu, sigma, yte)}
        preds[name] = (mu, sigma)
        # coverage conditional on x: check the LOW-noise and HIGH-noise halves separately
        lo, hi = xte.abs() < 0.75, xte.abs() >= 0.75
        res[name]["coverage90_low_noise_region"] = coverage(mu[lo], sigma[lo], yte[lo])[0.9]
        res[name]["coverage90_high_noise_region"] = coverage(mu[hi], sigma[hi], yte[hi])[0.9]
        print(name, res[name])

    order = xte[:, 0].argsort()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, name in zip(axes, ["mse", "nll"]):
        mu, s = preds[name]
        xs, m, ss = xte[order, 0], mu[order, 0], s[order, 0]
        ax.scatter(xte[:, 0], yte[:, 0], s=1, alpha=0.2, c="gray")
        ax.plot(xs, m, "k"); ax.fill_between(xs, m - 1.645 * ss, m + 1.645 * ss, alpha=0.3)
        ax.set_title(f"{name}: 90% interval, coverage {res[name]['coverage'][0.9]:.3f} overall, "
                     f"{res[name]['coverage90_low_noise_region']:.2f}/{res[name]['coverage90_high_noise_region']:.2f} low/high-noise", fontsize=8)
    for ax in axes:
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    savefig(fig, "p2_heteroscedastic.png")
    save_json(res, "figures/p2_heteroscedastic.json")


if __name__ == "__main__":
    main()
