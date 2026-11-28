"""Shared helpers: seeding, JSON, figure saving, smoke-mode CLI, seed statistics."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

FIG_DIR = Path("figures")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def savefig(fig, name: str) -> Path:
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"saved {path}")
    return path


def base_parser(desc: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=desc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smoke", action="store_true", help="tiny sizes / random data; checks the script runs end to end")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return p


def seed_summary(values, n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean, std (ddof=1) and a percentile-bootstrap 95% CI of the mean across seeds."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1) if len(v) > 1 else np.repeat(v.mean(), 2)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"n": len(v), "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "ci_lo": float(lo), "ci_hi": float(hi)}
