"""Experiment: grokking on a laptop, with a mechanistic progress measure.

(a + b) mod 97 with a small MLP. Runs weight_decay in --wds (default 1.0 and 0.0) and logs train/test
accuracy, the weight norm and the Fourier concentration of the embeddings (Nanda et al. 2023).
Questions to answer in the article:
  1. How many steps separate memorisation (train 100%) from generalisation (test > 95%)?
  2. Does the Fourier measure rise BEFORE test accuracy jumps (a progress measure), or with it?
  3. What does weight decay do to the weight norm during the plateau? What happens without it?
  4. How does the delay change with the training fraction (--fracs 0.3 0.4 0.5)?
CPU: ~75 s to grok at the defaults (measured while building this repo). The full sweep takes 10-20 min.
Usage: python scripts/p5_grokking.py [--steps 8000] [--wds 1.0 0.0] [--fracs 0.4]
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from principia.regularize.grokking import first_step_reaching, run_grokking
from principia.utils import base_parser, save_json, savefig


def main():
    p = base_parser(__doc__)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--wds", type=float, nargs="+", default=[1.0, 0.0])
    p.add_argument("--fracs", type=float, nargs="+", default=[0.4])
    p.add_argument("--p", type=int, default=97)
    args = p.parse_args()
    steps, P = (60, 23) if args.smoke else (args.steps, args.p)
    runs = {}
    for frac in args.fracs:
        for wd in args.wds:
            key = f"frac={frac},wd={wd}"
            h = run_grokking(p=P, train_frac=frac, weight_decay=wd, steps=steps, eval_every=max(1, steps // 160), seed=args.seeds[0])
            h.pop("model")
            h["memorized_at"] = first_step_reaching(h, "train_acc", 0.999)
            h["generalized_at"] = first_step_reaching(h, "test_acc", 0.95)
            h["fourier_rise_at"] = first_step_reaching(h, "fourier_frac", h["fourier_frac"][0] + 0.02)  # absolute rise, not relative
            h["test_loss_turn_at"] = h["step"][int(np.argmax(h["test_loss"]))]  # when test loss stops getting worse
            runs[key] = h
            print(f"{key}: memorised@{h['memorized_at']} generalised@{h['generalized_at']} fourier-rise@{h['fourier_rise_at']} test-loss-peak@{h['test_loss_turn_at']} final test={h['test_acc'][-1]:.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for key, h in runs.items():
        s = np.maximum(h["step"], 1)
        axes[0].semilogx(s, h["train_acc"], "--", label=f"train {key}")
        axes[0].semilogx(s, h["test_acc"], label=f"test {key}")
        axes[1].semilogx(s, h["weight_norm"], label=key)
        axes[2].semilogx(s, h["fourier_frac"], label=key)
    axes[0].set_title("memorise first, generalise later"); axes[0].set_xlabel("step"); axes[0].legend(fontsize=6)
    axes[1].set_title("weight norm"); axes[1].set_xlabel("step"); axes[1].legend(fontsize=6)
    axes[2].set_title("embedding energy in top-5 Fourier frequencies"); axes[2].set_xlabel("step"); axes[2].legend(fontsize=6)
    axes[0].set_ylabel("accuracy"); axes[1].set_ylabel("L2 norm of all weights"); axes[2].set_ylabel("fraction of embedding energy")
    savefig(fig, "p5_grokking.png")
    save_json({k: {kk: vv for kk, vv in v.items()} for k, v in runs.items()}, "figures/p5_grokking.json")


if __name__ == "__main__":
    main()
