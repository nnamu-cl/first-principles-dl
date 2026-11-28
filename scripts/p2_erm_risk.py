"""Phase 2 experiment: empirical risk vs true risk as the training set grows (FCV 9.5, UDL 8.1-8.2).

Known data distribution (noisy sinusoid, noise var 0.09 = Bayes risk). For n in a sweep, fit the same
MLP by ERM and measure training risk and Monte Carlo TRUE risk over several seeds.
Questions: how big is the gap at n = 10? Does it close as O(1/n)? Does true risk approach 0.09?
Usage: python scripts/p2_erm_risk.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from principia.data import sinusoid_sampler
from principia.learning.erm import Learner, empirical_risk, monte_carlo_true_risk
from principia.utils import base_parser, save_json, savefig, seed_summary


def main():
    p = base_parser(__doc__)
    p.add_argument("--steps", type=int, default=3000)
    args = p.parse_args()
    ns = [10, 40] if args.smoke else [10, 20, 40, 80, 160, 320, 640, 1280]
    steps = 30 if args.smoke else args.steps
    sampler = sinusoid_sampler(noise_std=0.3)
    rows = []
    for n in ns:
        emp, true = [], []
        for s in args.seeds:
            x, y = sampler(n, np.random.default_rng(100 + s))
            learner = Learner(
                hypothesis=lambda: nn.Sequential(nn.Linear(1, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)),
                objective=lambda m, a, b: ((m(a) - b) ** 2).mean(),
                optimizer=lambda ps: torch.optim.Adam(ps, lr=3e-3),
                steps=steps, seed=s,
            )
            m = learner.fit(x, y)
            emp.append(empirical_risk(m, lambda a, b: ((a - b) ** 2).mean(), x, y))
            true.append(monte_carlo_true_risk(m, lambda a, b: (a - b) ** 2, sampler, n=50_000)[0])
        rows.append({"n": n, "empirical": seed_summary(emp), "true": seed_summary(true)})
        print(n, f"emp={np.mean(emp):.4f} true={np.mean(true):.4f}")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, lab in [("empirical", "training (empirical) risk"), ("true", "true risk (Monte Carlo)")]:
        m = [r[key]["mean"] for r in rows]
        ax.errorbar(ns, m, yerr=[[r[key]["mean"] - r[key]["ci_lo"] for r in rows], [r[key]["ci_hi"] - r[key]["mean"] for r in rows]], marker="o", capsize=3, label=lab)
    ax.axhline(0.09, color="k", ls=":", label="Bayes risk (noise variance)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("training set size n"); ax.set_ylabel("MSE"); ax.legend()
    ax.set_title(f"ERM: the generalization gap closes as n grows ({len(args.seeds)} seeds, 95% CI)")
    savefig(fig, "p2_erm_risk.png")
    save_json(rows, "figures/p2_erm_risk.json")


if __name__ == "__main__":
    main()
