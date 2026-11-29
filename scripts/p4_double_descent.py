"""Experiment: double descent (Belkin et al. 2019; UDL 8.4; Nakkiran et al. 2019).

Random-ReLU-feature regression with the minimum-norm solution, test MSE vs number of features p,
for (a) synthetic regression and (b) MNIST (one-hot regression targets, as in Belkin et al.).
Also: ridge-regularised curves and the norm of the solution, which explains the spike.
CPU: synthetic in seconds; MNIST n=1000 in about a minute.
Usage: python scripts/p4_double_descent.py [--mnist-n 1000] [--label-noise 0.2]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from principia.data import fake_mnist, mnist_tensors
from principia.generalize.labels import corrupt_labels
from principia.generalize.random_features import double_descent_curve
from principia.utils import base_parser, save_json, savefig


def main():
    p = base_parser(__doc__)
    p.add_argument("--mnist-n", type=int, default=1000)
    p.add_argument("--label-noise", type=float, default=0.0)
    args = p.parse_args()
    out = {}
    rng = np.random.default_rng(0)

    # ---- synthetic
    d, n = 10, 100
    w = rng.normal(size=d)

    def data(m):
        X = rng.normal(size=(m, d)) / np.sqrt(d)
        return X, np.sin(3 * X @ w) + 0.3 * rng.normal(size=m)

    Xtr, ytr = data(n); Xte, yte = data(2000)
    widths = [10, 100, 1000] if args.smoke else [5, 10, 25, 50, 75, 90, 100, 110, 125, 150, 200, 300, 500, 1000, 3000]
    seeds = 2 if args.smoke else 10
    out["synthetic"] = {f"ridge={r}": double_descent_curve(Xtr, ytr, Xte, yte, widths, seeds, ridge=r) for r in (0.0, 1e-3, 1e-1)}

    # ---- MNIST
    nm = 200 if args.smoke else args.mnist_n
    xtr, ytr_c = fake_mnist(nm) if args.smoke else mnist_tensors(True, nm, seed=0)
    xte, yte_c = fake_mnist(1000, seed=1) if args.smoke else mnist_tensors(False, 2000, seed=1)
    if args.label_noise > 0:
        ytr_c, _ = corrupt_labels(ytr_c, args.label_noise, 10, seed=0)
    Ytr = torch.nn.functional.one_hot(ytr_c, 10).double().numpy()
    Yte = torch.nn.functional.one_hot(yte_c, 10).double().numpy()
    mwidths = [nm // 10, nm, nm * 4] if args.smoke else sorted({int(nm * f) for f in [0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2, 4, 8]})
    curves = {}
    for r in (0.0, 1e-2):
        c = double_descent_curve(xtr.double().numpy(), Ytr, xte.double().numpy(), Yte, mwidths, 2 if args.smoke else 3, ridge=r)
        curves[f"ridge={r}"] = c
    out["mnist"] = {"n": nm, "label_noise": args.label_noise, **curves}

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for k, c in out["synthetic"].items():
        axes[0].loglog(c["p"], c["test_mse"], marker="o", ms=3, label=k)
        axes[1].loglog(c["p"], c["norm"], marker="o", ms=3, label=k)
    axes[0].axvline(n, color="k", ls=":"); axes[0].set_title(f"synthetic: test MSE vs features (n={n})"); axes[0].set_xlabel("p")
    axes[1].axvline(n, color="k", ls=":"); axes[1].set_title("norm of the fitted coefficients"); axes[1].set_xlabel("p")
    for k in ("ridge=0.0", "ridge=0.01"):
        c = out["mnist"][k]
        axes[2].loglog(c["p"], c["test_mse"], marker="o", ms=3, label=k)
    axes[2].axvline(nm, color="k", ls=":"); axes[2].set_title(f"MNIST n={nm}, label noise {args.label_noise}"); axes[2].set_xlabel("p")
    for a in axes:
        a.legend(fontsize=7)
    axes[0].set_ylabel("test MSE"); axes[1].set_ylabel("||w||"); axes[2].set_ylabel("test MSE")
    for ax in axes:
        ax.set_xlabel("number of random features p")
    savefig(fig, "p4_double_descent.png")
    save_json(out, "figures/p4_double_descent.json")
    s = out["synthetic"]["ridge=0.0"]
    print("synthetic min-norm:", dict(zip(s["p"], [round(v, 3) for v in s["test_mse"]])))


if __name__ == "__main__":
    main()
