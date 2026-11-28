"""Phase 4 experiment: 'rethinking generalization' on a laptop (Zhang et al. 2017; FCV 11.4; UDL 20.1).

Same MLP, same optimizer, MNIST subset (default 2,000 images). Conditions:
  true labels | 20% / 50% / 80% corrupted | 100% random labels | shuffled pixels | random pixels
Measures: epochs until 100% training accuracy (if ever), and test accuracy against the TRUE test labels.
Questions: does the net memorise random labels? How much slower? What happens to test accuracy as
the corruption grows, and is the relationship linear?
CPU: ~3-6 min total at the default size.
Usage: python scripts/p4_random_labels.py [--n 2000] [--epochs 100]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from principia.data import fake_mnist, mnist_tensors
from principia.generalize.labels import corrupt_labels, random_pixels, shuffle_pixels
from principia.train import TrainCfg, accuracy, fit_classifier, mlp
from principia.utils import base_parser, save_json, savefig


def main():
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()
    n, epochs = (300, 3) if args.smoke else (args.n, args.epochs)
    x, y = fake_mnist(n) if args.smoke else mnist_tensors(True, n, seed=0)
    xt, yt = fake_mnist(500, seed=1) if args.smoke else mnist_tensors(False, 5000, seed=1)
    conditions = {
        "true labels": (x, y),
        "20% corrupt": (x, corrupt_labels(y, 0.2, 10, 0)[0]),
        "50% corrupt": (x, corrupt_labels(y, 0.5, 10, 0)[0]),
        "80% corrupt": (x, corrupt_labels(y, 0.8, 10, 0)[0]),
        "random labels": (x, corrupt_labels(y, 1.0, 10, 0)[0]),
        "shuffled pixels": (shuffle_pixels(x), y),
        "random pixels": (random_pixels(x), y),
    }
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, (xc, yc) in conditions.items():
        model = mlp(hidden=(512, 512))
        cfg = TrainCfg(epochs=epochs, lr=1e-3)
        r = fit_classifier(model, xc, yc, xt if "pixels" not in name else xc[:1], yt if "pixels" not in name else yc[:1], cfg)
        tr = [e["train_acc"] for e in r["log"]]
        fit_epoch = next((i + 1 for i, a in enumerate(tr) if a >= 0.999), None)
        test = accuracy(model, xt, yt) if "pixels" not in name else None
        out[name] = {"epochs_to_fit": fit_epoch, "final_train_acc": tr[-1], "test_acc_true_labels": test, "train_curve": tr}
        print(f"{name:16s} fit@{fit_epoch} train={tr[-1]:.3f} test={test}")
        axes[0].plot(range(1, len(tr) + 1), tr, label=name)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training accuracy"); axes[0].set_title("Can the net memorise anything?"); axes[0].legend(fontsize=7)
    fr = [0, 0.2, 0.5, 0.8, 1.0]
    names = ["true labels", "20% corrupt", "50% corrupt", "80% corrupt", "random labels"]
    axes[1].plot(fr, [out[k]["test_acc_true_labels"] for k in names], "o-")
    axes[1].plot([0, 1], [out["true labels"]["test_acc_true_labels"], 0.1], "k:", label="linear interpolation to chance")
    axes[1].set_xlabel("fraction of corrupted training labels"); axes[1].set_ylabel("test accuracy (true labels)"); axes[1].legend()
    savefig(fig, "p4_random_labels.png")
    save_json(out, "figures/p4_random_labels.json")


if __name__ == "__main__":
    main()
