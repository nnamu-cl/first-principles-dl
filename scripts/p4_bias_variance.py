"""Experiment: the classical U-curve, decomposed (FCV 11.2, UDL 8.2-8.3).

Polynomial regression of sin(pi x) + noise with n = 30 points, degree 0..15. For each degree:
bias^2, variance, noise and the directly measured test MSE (they must add up). Then the same sweep
with ridge regularisation (FCV 11.3) to see how a prior moves the curve.
Usage: python scripts/p4_bias_variance.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from principia.generalize.bias_variance import bias_variance_decomposition, poly_features
from principia.utils import base_parser, save_json, savefig


def poly_fit(degree, lam=0.0):
    def fp(x, y, xt):
        Phi = poly_features(x, degree)
        w = np.linalg.solve(Phi.T @ Phi + lam * np.eye(degree + 1), Phi.T @ y) if lam > 0 else np.linalg.lstsq(Phi, y, rcond=None)[0]
        return poly_features(xt, degree) @ w

    return fp


def main():
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--noise", type=float, default=0.3)
    args = p.parse_args()
    degrees = [1, 3, 9] if args.smoke else list(range(0, 16))
    trials = 50 if args.smoke else 1000
    f = lambda x: np.sin(np.pi * x)  # noqa: E731
    sx = lambda n, rng: rng.uniform(-1, 1, n)  # noqa: E731
    xt = np.linspace(-1, 1, 201)
    out = {}
    for lam in (0.0, 1e-3):
        rows = []
        for d in degrees:
            r = bias_variance_decomposition(poly_fit(d, lam), f, sx, args.n, args.noise, xt, n_trials=trials)
            r.pop("preds")
            rows.append({"degree": d, **r})
        out[f"lam={lam}"] = rows
        best = min(rows, key=lambda r: r["test_mse"])
        print(f"lam={lam}: best degree {best['degree']} test MSE {best['test_mse']:.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, (k, rows) in zip(axes, out.items()):
        ds = [r["degree"] for r in rows]
        for key in ("bias2", "variance", "test_mse"):
            ax.semilogy(ds, [r[key] for r in rows], marker="o", label=key)
        ax.semilogy(ds, [r["bias2"] + r["variance"] + r["noise"] for r in rows], "k:", label="bias2+var+noise")
        ax.axhline(args.noise**2, color="gray", ls="--", label="noise")
        ax.set_xlabel("polynomial degree"); ax.set_title(f"n={args.n}, {k}"); ax.legend(fontsize=7)
    axes[0].set_ylabel("MSE")
    savefig(fig, "p4_bias_variance.png")
    save_json(out, "figures/p4_bias_variance.json")


if __name__ == "__main__":
    main()
