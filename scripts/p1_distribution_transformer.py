"""Experiment: watch a deep net remap a data distribution, layer by layer (FCV ch. 13; Olah 2014).

Trains a narrow MLP (2 units per hidden layer, tanh, so you can PLOT every layer) on concentric
circles or two spirals, then draws the data after each layer. Also plots the decision regions and
the ReLU linear regions of a wider net before and after training.
Usage: python scripts/p1_distribution_transformer.py [--data circles|spirals] [--width 2] [--depth 6]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from principia.blocks.mlp import MLP
from principia.blocks.regions import activation_pattern, count_regions_2d
from principia.data import concentric_circles, two_spirals
from principia.utils import base_parser, save_json, savefig


def train(model, x, y, steps, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return (model(x).argmax(1) == y).float().mean().item()


def main():
    p = base_parser(__doc__)
    p.add_argument("--data", default="circles", choices=["circles", "spirals"])
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--steps", type=int, default=4000)
    args = p.parse_args()
    steps = 50 if args.smoke else args.steps
    torch.manual_seed(0)
    x, y = (concentric_circles if args.data == "circles" else two_spirals)(1000)

    # ---- 1. narrow tanh net: every hidden layer is 2-D, so we can draw it
    narrow = MLP([2] + [args.width] * args.depth + [2], act="tanh")
    acc = train(narrow, x, y, steps)
    trace = [t for t in narrow.forward_trace(x) if t[0] == "input" or "Tanh" in t[0]]
    fig, axes = plt.subplots(1, len(trace), figsize=(3 * len(trace), 3))
    for ax, (name, h) in zip(axes, trace):
        ax.scatter(h[:, 0], h[:, 1], c=y, s=3, cmap="coolwarm")
        ax.set_title(name, fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("unit 1", fontsize=7); ax.set_ylabel("unit 2", fontsize=7)
    fig.suptitle(f"{args.data}: each panel is the data after one layer (train acc {acc:.3f}). Can width 2 untangle it?")
    savefig(fig, f"p1_layers_{args.data}_w{args.width}.png")

    # ---- 2. linear regions of a ReLU net: before vs after training
    wide = MLP([2, 32, 32, 32, 2], act="relu")
    g = torch.linspace(-1.2, 1.2, 300)
    xx, yy = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([xx.flatten(), yy.flatten()], 1)
    n_before = count_regions_2d(wide, lim=1.2, res=300)
    pat_before = activation_pattern(wide, grid)
    acc_w = train(wide, x, y, steps)
    n_after = count_regions_2d(wide, lim=1.2, res=300)
    pat_after = activation_pattern(wide, grid)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, pat, title in [(axes[0], pat_before, f"regions at init: {n_before}"), (axes[1], pat_after, f"regions after training: {n_after}")]:
        ids = torch.unique(pat, dim=0, return_inverse=True)[1].reshape(300, 300)
        ax.imshow((ids * 7919 % 997).T, origin="lower", extent=[-1.2, 1.2, -1.2, 1.2], cmap="tab20")
        ax.set_title(title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    with torch.no_grad():
        axes[2].contourf(xx, yy, wide(grid).argmax(1).reshape(300, 300), alpha=0.3, cmap="coolwarm")
    axes[2].scatter(x[:, 0], x[:, 1], c=y, s=3, cmap="coolwarm"); axes[2].set_title(f"decision regions (acc {acc_w:.3f})"); axes[2].set_xlabel("x1"); axes[2].set_ylabel("x2")
    savefig(fig, f"p1_regions_{args.data}.png")
    save_json({"narrow_acc": acc, "wide_acc": acc_w, "regions_init": n_before, "regions_trained": n_after}, f"figures/p1_{args.data}_w{args.width}.json")
    print({"narrow_acc": acc, "wide_acc": acc_w, "regions_init": n_before, "regions_trained": n_after})


if __name__ == "__main__":
    main()
