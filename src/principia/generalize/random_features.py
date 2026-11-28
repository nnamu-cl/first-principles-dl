"""Double descent with random features (Phase 4). UDL 8.4; Belkin et al. 2019 (PNAS, arXiv:1812.11118).

Model: f(x) = phi(x)^T a with phi(x) = relu(W x) / sqrt(p), W random and fixed, only `a` learned.
This is a 2-layer net whose first layer is frozen. Fitting `a` is linear least squares in p unknowns:
  p < n : unique least-squares solution (classical regime)
  p = n : the system is square and badly conditioned -> test error spikes (interpolation threshold)
  p > n : infinitely many interpolators; choose the MINIMUM-NORM one -> test error descends again
Gradient descent from a = 0 converges to that minimum-norm interpolator. That's implicit regularization.
"""
from __future__ import annotations

import numpy as np


def relu_random_features(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """X: (n, d), W: (d, p) -> (n, p) = relu(X W) / sqrt(p)."""
    return np.maximum(X @ W, 0.0) / np.sqrt(W.shape[1])


def min_norm_least_squares(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin ||a|| subject to a minimising ||Phi a - y||. Equals pinv(Phi) @ y; use np.linalg.lstsq
    (which returns the minimum-norm solution for under-determined systems)."""
    # TODO(learner): lstsq returns the min-norm least-squares solution
    raise NotImplementedError("random_features.py:min_norm_least_squares - lstsq returns the min-norm least-squares solution")


def double_descent_curve(X_tr, y_tr, X_te, y_te, widths, n_seeds: int = 5, ridge: float = 0.0, seed: int = 0) -> dict:
    """Test MSE vs number of random features p (mean and std over feature draws)."""
    d = X_tr.shape[1]
    out = {"p": [], "test_mse": [], "test_mse_std": [], "train_mse": [], "norm": []}
    for p in widths:
        te, tr, nm = [], [], []
        for s in range(n_seeds):
            W = np.random.default_rng(seed + 1000 * s + p).normal(size=(d, p))
            Ptr, Pte = relu_random_features(X_tr, W), relu_random_features(X_te, W)
            if ridge > 0:
                a = np.linalg.solve(Ptr.T @ Ptr + ridge * np.eye(p), Ptr.T @ y_tr) if p <= len(y_tr) else Ptr.T @ np.linalg.solve(Ptr @ Ptr.T + ridge * np.eye(len(y_tr)), y_tr)
            else:
                a = min_norm_least_squares(Ptr, y_tr)
            te.append(np.mean((Pte @ a - y_te) ** 2)); tr.append(np.mean((Ptr @ a - y_tr) ** 2)); nm.append(np.linalg.norm(a))
        out["p"].append(p); out["test_mse"].append(float(np.mean(te))); out["test_mse_std"].append(float(np.std(te)))
        out["train_mse"].append(float(np.mean(tr))); out["norm"].append(float(np.mean(nm)))
    return out
