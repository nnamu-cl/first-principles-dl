"""Least squares, ridge and MAP: the problem of learning in closed form. FCV 9.5-9.7.1, 11.3.1; UDL 2.2, 9.1.

Every claim here has a closed-form answer, so the gradient-descent fits can be checked against them.
"""
from __future__ import annotations

import numpy as np


def add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, np.ones((X.shape[0], 1))])


def least_squares(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """argmin_w ||X w - y||^2. Use np.linalg.lstsq (stable), NOT inv(X^T X) (squares the condition number)."""
    # lstsq with rcond=None
    return np.linalg.lstsq(X, y, rcond=None)[0]


def ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """argmin_w ||X w - y||^2 + lam ||w||^2 = (X^T X + lam I)^{-1} X^T y. Use np.linalg.solve."""
    # solve the regularised normal equations
    d = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ y)


def map_lambda(noise_var: float, prior_var: float) -> float:
    """Ridge == MAP estimate with likelihood N(y | Xw, noise_var) and prior N(w | 0, prior_var I).

    Derive the equivalent lam from -log posterior (FCV 11.3.1, UDL 9.1.1). One line.
    """
    # lam = sigma^2 / tau^2
    return noise_var / prior_var


def gd_least_squares(X: np.ndarray, y: np.ndarray, lr: float, steps: int, lam: float = 0.0) -> tuple[np.ndarray, list[float]]:
    """Plain gradient descent on (1/n)||Xw - y||^2 + (lam/n)||w||^2 from w = 0. Returns (w, loss history).

    The (1/n) scaling makes lr comparable across dataset sizes. The minimiser equals ridge(X, y, lam).
    """
    n, d = X.shape
    w = np.zeros(d)
    hist = []
    for _ in range(steps):
        r = X @ w - y
        hist.append(float(r @ r / n + lam * w @ w / n))
        w = w - lr * (2 / n) * (X.T @ r + lam * w)
    return w, hist
