"""Experiment: representation vs learnability.

  A. Constructive UAT: max error of the K-unit interpolant of sin(2 pi x) vs K, against the h^2/8 bound.
  B. Depth separation: target = tent^L (2^L pieces). Train (i) a deep width-4 net and (ii) a shallow
     net with the SAME parameter count, by gradient descent. Can GD find what depth can represent?
     Compare with the hand-built tent_net, which represents it exactly with 6L+1 parameters.
  C. Spectral bias: fit sin(2 pi 1 x) + sin(2 pi 5 x) + sin(2 pi 20 x) with a plain MLP and with
     Fourier features; track the residual at each frequency over training.
Usage: python scripts/p3_approximation.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from principia.approx.construct import interpolation_error_bound, shallow_relu_interpolant, tent, tent_net
from principia.approx.fourier import FourierMLP, frequency_residuals
from principia.blocks.mlp import count_parameters
from principia.blocks.regions import count_pieces_1d
from principia.utils import base_parser, save_json, savefig


def fn(net):
    return lambda x: net(torch.tensor(np.asarray(x), dtype=next(net.parameters()).dtype)[:, None]).detach().numpy().ravel()


def fit(net, x, y, steps, lr=1e-3):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    for _ in range(steps):
        loss = ((net(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return loss.item()


def main():
    p = base_parser(__doc__)
    p.add_argument("--L", type=int, default=5)
    p.add_argument("--steps", type=int, default=8000)
    args = p.parse_args()
    steps = 50 if args.smoke else args.steps
    out = {}

    # ---- A
    f = lambda x: np.sin(2 * np.pi * x)  # noqa: E731
    xs = np.linspace(0, 1, 20001)
    Ks = [2, 4, 8, 16, 32, 64, 128, 256]
    errs = [float(np.abs(fn(shallow_relu_interpolant(np.linspace(0, 1, K + 1), f(np.linspace(0, 1, K + 1))))(xs) - f(xs)).max()) for K in Ks]
    out["A"] = {"K": Ks, "max_err": errs, "bound": [interpolation_error_bound(4 * np.pi**2, 1 / K) for K in Ks]}

    # ---- B
    L = args.L
    xt = torch.linspace(0, 1, 2048)[:, None]
    yt = torch.tensor(np.vectorize(lambda v: _tentL(v, L))(xt.numpy()), dtype=torch.float32)
    deep = nn.Sequential(*sum([[nn.Linear(1 if i == 0 else 4, 4), nn.ReLU()] for i in range(2 * L)], []), nn.Linear(4, 1))
    P = count_parameters(deep)
    shallow = nn.Sequential(nn.Linear(1, (P - 1) // 3), nn.ReLU(), nn.Linear((P - 1) // 3, 1))
    torch.manual_seed(0)
    res_B = {}
    for name, net in [("deep_trained", deep), ("shallow_trained", shallow)]:
        mse = fit(net, xt, yt, steps)
        res_B[name] = {"params": count_parameters(net), "train_mse": mse, "pieces": count_pieces_1d(fn(net.double()), 0, 1, tol=1e-6)}
        net.float()
    ex = tent_net(L)
    res_B["hand_built_deep"] = {"params": count_parameters(ex), "train_mse": 0.0, "pieces": count_pieces_1d(fn(ex), 0, 1)}
    res_B["target_pieces"] = 2**L
    out["B"] = res_B
    print("B:", res_B)

    # ---- C
    N = 512
    xg = torch.linspace(0, 1, N + 1)[:-1, None]
    freqs = [1, 5, 20]
    target = sum(torch.sin(2 * np.pi * k * xg) for k in freqs)
    torch.manual_seed(0)
    nets = {"plain": FourierMLP(None), "fourier(scale=10)": FourierMLP(torch.randn(1, 128) * 10)}
    hist = {k: {f_: [] for f_ in freqs} for k in nets}
    checkpoints = list(range(0, steps + 1, max(1, steps // 40)))
    for name, net in nets.items():
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        for s in range(steps + 1):
            if s in checkpoints:
                with torch.no_grad():
                    r = frequency_residuals(net(xg).numpy().ravel(), target.numpy().ravel(), freqs)
                for f_ in freqs:
                    hist[name][f_].append(r[f_])
            loss = ((net(xg) - target) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    out["C"] = {"steps": checkpoints, "residuals": hist}

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].loglog(Ks, errs, "o-", label="measured max error"); axes[0].loglog(Ks, out["A"]["bound"], "k--", label="h^2/8 max|f''| bound")
    axes[0].set_xlabel("hidden units K"); axes[0].set_title("A. 1 hidden layer approximates sin(2 pi x)"); axes[0].legend()
    with torch.no_grad():
        axes[1].plot(xt, yt, "k", lw=2, label=f"target tent^{L} ({2**L} pieces)")
        axes[1].plot(xt, deep(xt), label=f"deep trained ({res_B['deep_trained']['params']} params)")
        axes[1].plot(xt, shallow(xt), label=f"shallow trained ({res_B['shallow_trained']['params']} params)")
    axes[1].set_title("B. representable is not the same as learnable"); axes[1].legend(fontsize=7)
    for name, ls in zip(nets, ["-", "--"]):
        for f_ in freqs:
            axes[2].semilogy(checkpoints, hist[name][f_], ls, label=f"{name} f={f_}")
    axes[2].set_xlabel("step"); axes[2].set_ylabel("relative residual at frequency"); axes[2].set_title("C. spectral bias and Fourier features"); axes[2].legend(fontsize=7)
    axes[0].set_ylabel("max abs error"); axes[1].set_xlabel("x"); axes[1].set_ylabel("f(x)")
    savefig(fig, "p3_approximation.png")
    save_json(out, "figures/p3_approximation.json")


def _tentL(v, L):
    for _ in range(L):
        v = tent(v)
    return v


if __name__ == "__main__":
    main()
