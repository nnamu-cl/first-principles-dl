"""Experiment: which regularizer actually helps, with error bars and a fair protocol? (UDL ch. 9)

MNIST, small training set (default 1,000) where regularization matters. Each method gets the SAME epoch
budget and its main hyperparameter is chosen on a held-out VALIDATION split (never on test). We then
report test accuracy over seeds with bootstrap CIs.
Methods: none | L2 (coupled, Adam) | weight decay (decoupled, AdamW) | dropout | early stopping |
         augmentation (random shifts) | label smoothing | ensemble of 5 unregularized nets
CPU: ~10-20 min at the defaults. Start with --seeds 0 to check timing.
Usage: python scripts/p5_regularizers.py [--n 1000] [--epochs 60] [--seeds 0 1 2]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from principia.data import fake_mnist, mnist_tensors
from principia.regularize.explicit import ensemble_probs
from principia.train import TrainCfg, accuracy, fit_classifier, mlp
from principia.utils import base_parser, save_json, savefig, seed_summary

GRID = {
    "none": [{}],
    "L2 (Adam)": [{"l2": v} for v in (1e-4, 1e-3, 1e-2)],
    "weight decay (AdamW)": [{"wd": v} for v in (1e-2, 1e-1, 1.0)],
    "dropout": [{"p_drop": v} for v in (0.2, 0.5)],
    "early stopping": [{"early_stop_patience": v} for v in (5,)],
    "augmentation": [{"augment_shift": v} for v in (1, 2)],
    "label smoothing": [{"label_smoothing": v} for v in (0.05, 0.1)],
}


def run(hp, x, y, xv, yv, epochs, seed):
    hp = dict(hp)
    model = mlp(hidden=(512, 512), p_drop=hp.pop("p_drop", 0.0))
    fit_classifier(model, x, y, xv, yv, TrainCfg(epochs=epochs, seed=seed, **hp))
    return model


def main():
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=60)
    args = p.parse_args()
    n, epochs, seeds = (200, 2, [0]) if args.smoke else (args.n, args.epochs, args.seeds)
    xa, ya = fake_mnist(n + 1000) if args.smoke else mnist_tensors(True, n + 5000, seed=0)
    x, y, xv, yv = xa[:n], ya[:n], xa[n:], ya[n:]          # validation comes from the TRAIN split
    xt, yt = fake_mnist(1000, seed=2) if args.smoke else mnist_tensors(False, None)
    results = {}
    for method, grid in GRID.items():
        # 1) select the hyperparameter on validation (seed 0 only, to keep cost down; state this in the article)
        best_hp = max(grid, key=lambda hp: accuracy(run(hp, x, y, xv, yv, epochs, 0), xv, yv)) if len(grid) > 1 else grid[0]
        # 2) evaluate the chosen setting over seeds on the test set
        accs = [accuracy(run(best_hp, x, y, xv, yv, epochs, s), xt, yt) for s in seeds]
        results[method] = {"hp": best_hp, "test_acc": seed_summary(accs), "raw": accs}
        print(f"{method:22s} hp={best_hp} test={results[method]['test_acc']['mean']:.4f}")
    ens = []
    for s in seeds:
        members = [run({}, x, y, xv, yv, epochs, 100 * s + k) for k in range(5)]
        with torch.no_grad():
            probs = ensemble_probs([m.eval()(xt) for m in members])
        ens.append((probs.argmax(1) == yt).float().mean().item())
    results["ensemble x5"] = {"hp": {"members": 5}, "test_acc": seed_summary(ens), "raw": ens}
    print(f"{'ensemble x5':22s} test={results['ensemble x5']['test_acc']['mean']:.4f}")

    names = list(results)
    m = [results[k]["test_acc"]["mean"] for k in names]
    lo = [results[k]["test_acc"]["mean"] - results[k]["test_acc"]["ci_lo"] for k in names]
    hi = [results[k]["test_acc"]["ci_hi"] - results[k]["test_acc"]["mean"] for k in names]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(range(len(names)), m, yerr=[lo, hi], fmt="o", capsize=4)
    ax.axhline(results["none"]["test_acc"]["mean"], color="gray", ls=":")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("MNIST test accuracy"); ax.set_title(f"n={n} training images, {len(seeds)} seeds, 95% bootstrap CI")
    ax.set_xlabel("regularizer")
    savefig(fig, "p5_regularizers.png")
    save_json(results, "figures/p5_regularizers.json")


if __name__ == "__main__":
    main()
