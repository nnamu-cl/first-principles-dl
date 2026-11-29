"""The perceptron (Rosenblatt 1958) and Novikoff's mistake bound. FCV 12.2.

Labels are in {-1, +1}. The classifier is sign(w.x + b). The mistake-driven update is
    if y_i (w.x_i + b) <= 0:  w <- w + y_i x_i ;  b <- b + y_i
Novikoff (1962): if some unit vector u (with bias folded in) separates the data with margin gamma and
every augmented point has norm <= R, the perceptron makes at most (R / gamma)^2 mistakes, whatever
order the data come in. That's a theorem you can TEST.
"""
from __future__ import annotations

import numpy as np


def make_separable(n: int, d: int, margin: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points in the unit ball labelled by a random hyperplane through the origin, with every point at
    distance >= margin from it. Returns (X, y, u) with u the unit normal."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=d)
    u /= np.linalg.norm(u)
    X = []
    while len(X) < n:
        x = rng.uniform(-1, 1, size=d)
        if np.linalg.norm(x) <= 1 and abs(x @ u) >= margin:
            X.append(x)
    X = np.array(X)
    return X, np.sign(X @ u), u


def perceptron_train(X: np.ndarray, y: np.ndarray, max_epochs: int = 1000, seed: int | None = None) -> tuple[np.ndarray, float, int, int]:
    """Run the perceptron until an epoch with zero mistakes (or max_epochs).

    Visit examples in index order, or in a fresh random order per epoch when seed is given.
    Returns (w, b, total_mistakes, epochs_run).
    """
    # loop epochs; count mistakes; update on y*(w.x+b) <= 0; stop on a clean epoch
    n, d = X.shape
    w, b = np.zeros(d), 0.0
    rng = np.random.default_rng(seed) if seed is not None else None
    mistakes = 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(n) if rng is not None else range(n)
        clean = True
        for i in order:
            if y[i] * (X[i] @ w + b) <= 0:
                w = w + y[i] * X[i]
                b = b + y[i]
                mistakes += 1
                clean = False
        if clean:
            return w, b, mistakes, epoch
    return w, b, mistakes, max_epochs


def novikoff_bound(X: np.ndarray, y: np.ndarray, u: np.ndarray, u_bias: float = 0.0) -> float:
    """(R / gamma)^2 for the AUGMENTED data x' = [x, 1] and separator u' = [u, u_bias] / ||[u, u_bias]||.

    R = max ||x'_i||, gamma = min_i y_i <u', x'_i>. The bias update b += y_i is exactly the update of a
    weight on a constant input of 1, which is why we augment.
    """
    # augment, normalise u', compute R and gamma, return (R/gamma)^2
    Xa = np.hstack([X, np.ones((len(X), 1))])
    ua = np.append(u, u_bias)
    ua = ua / np.linalg.norm(ua)
    R = np.linalg.norm(Xa, axis=1).max()
    gamma = (y * (Xa @ ua)).min()
    assert gamma > 0, "u does not separate the data"
    return float((R / gamma) ** 2)
