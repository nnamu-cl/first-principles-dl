"""Bias-variance decomposition, measured. FCV 11.2, UDL 8.2-8.3.

For squared loss and y = f(x) + eps with Var[eps] = sigma^2, the expected test error of a learning
ALGORITHM (averaged over training sets D) at x decomposes exactly:
    E_D,eps[(f_D(x) - y)^2] = (E_D[f_D(x)] - f(x))^2 + Var_D[f_D(x)] + sigma^2
                                    bias^2                variance       noise
You can only measure it when you can redraw training sets, i.e. with a known data generator.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def poly_features(x: np.ndarray, degree: int) -> np.ndarray:
    """[1, x, x^2, ..., x^degree] for x in [-1, 1]-ish (use Legendre for high degree if you want stability)."""
    return np.vander(np.asarray(x).ravel(), degree + 1, increasing=True)


def bias_variance_decomposition(
    fit_predict: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    f_true: Callable[[np.ndarray], np.ndarray],
    sample_x: Callable[[int, np.random.Generator], np.ndarray],
    n_train: int,
    noise_std: float,
    x_test: np.ndarray,
    n_trials: int = 200,
    seed: int = 0,
) -> dict:
    """Monte Carlo estimate of bias^2, variance, noise and the directly measured expected test MSE.

    For each trial: draw x ~ sample_x(n_train), y = f_true(x) + N(0, noise_std^2), predict at x_test
    with fit_predict(x, y, x_test). Then, averaging over x_test points:
      bias2    = mean_x (mean_trials pred - f_true(x))^2
      variance = mean_x var_trials(pred)          (population variance, ddof=0)
      noise    = noise_std^2
      test_mse = mean over trials and x of (pred - y_test)^2, with FRESH noisy y_test per trial
    Return dict(bias2=..., variance=..., noise=..., test_mse=..., preds=array (n_trials, len(x_test))).
    The identity test_mse ~= bias2 + variance + noise is the correctness check.
    """
    # loop trials, stack predictions, compute the four quantities
    rng = np.random.default_rng(seed)
    ft = f_true(x_test)
    preds, sq_errs = [], []
    for _ in range(n_trials):
        x = sample_x(n_train, rng)
        y = f_true(x) + rng.normal(0, noise_std, size=np.shape(x))
        p = np.asarray(fit_predict(x, y, x_test)).ravel()
        preds.append(p)
        y_test = ft + rng.normal(0, noise_std, size=ft.shape)
        sq_errs.append((p - y_test) ** 2)
    P = np.stack(preds)
    return {
        "bias2": float(np.mean((P.mean(0) - ft) ** 2)),
        "variance": float(np.mean(P.var(0))),
        "noise": float(noise_std**2),
        "test_mse": float(np.mean(sq_errs)),
        "preds": P,
    }
