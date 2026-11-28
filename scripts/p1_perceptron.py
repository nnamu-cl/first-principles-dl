"""Phase 1 experiment: how tight is Novikoff's bound? (FCV 12.2)

For margins gamma in a sweep, run the perceptron on many random orderings and compare the mistake
count to (R/gamma)^2. The theorem guarantees mistakes <= bound. How far below does it actually sit?
Usage: python scripts/p1_perceptron.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from principia.blocks.perceptron import make_separable, novikoff_bound, perceptron_train
from principia.utils import base_parser, save_json, savefig


def main():
    p = base_parser(__doc__)
    args = p.parse_args()
    margins = [0.2, 0.1] if args.smoke else [0.4, 0.2, 0.1, 0.05, 0.02, 0.01]
    orders = 5 if args.smoke else 50
    rows = []
    for m in margins:
        X, y, u = make_separable(500, 10, m, seed=0)
        bound = novikoff_bound(X, y, u)
        mistakes = [perceptron_train(X, y, seed=s)[2] for s in range(orders)]
        rows.append({"margin": m, "bound": bound, "mean": float(np.mean(mistakes)), "max": int(np.max(mistakes))})
        print(rows[-1])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ms = [r["margin"] for r in rows]
    ax.loglog(ms, [r["bound"] for r in rows], "k--", label="Novikoff bound (R/gamma)^2")
    ax.loglog(ms, [r["max"] for r in rows], "o-", label=f"worst of {orders} orderings")
    ax.loglog(ms, [r["mean"] for r in rows], "s-", label="mean")
    ax.set_xlabel("margin gamma"); ax.set_ylabel("mistakes before convergence"); ax.legend()
    ax.set_title("Perceptron mistakes vs the theorem")
    savefig(fig, "p1_perceptron.png")
    save_json(rows, "figures/p1_perceptron.json")


if __name__ == "__main__":
    main()
