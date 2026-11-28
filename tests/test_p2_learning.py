"""Phase 2 checks: losses are likelihoods, closed forms agree with gradient descent, ERM vs true risk."""
import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal, Poisson

from principia.data import sinusoid_sampler
from principia.learning.erm import Learner, empirical_risk, monte_carlo_true_risk
from principia.learning.linear import add_bias, gd_least_squares, least_squares, map_lambda, ridge
from principia.learning.losses import (
    bernoulli_nll_from_logits,
    categorical_nll_from_logits,
    gaussian_nll,
    heteroscedastic_gaussian_nll,
    poisson_nll_from_log_rate,
)

pytestmark = pytest.mark.phase2
torch.manual_seed(0)


# ---------------------------------------------------------------- losses == negative log-likelihoods
def test_gaussian_nll_is_normal_log_prob_and_scaled_mse():
    mu, y = torch.randn(50), torch.randn(50)
    for s in (0.5, 1.0, 3.0):
        assert torch.allclose(gaussian_nll(mu, y, s), -Normal(mu, s).log_prob(y).mean())
    mse = ((mu - y) ** 2).mean()
    assert torch.allclose(gaussian_nll(mu, y, 1.0), 0.5 * mse + 0.5 * math.log(2 * math.pi))


def test_heteroscedastic_nll():
    mu, lv, y = torch.randn(40), torch.randn(40), torch.randn(40)
    assert torch.allclose(heteroscedastic_gaussian_nll(mu, lv, y), -Normal(mu, torch.exp(0.5 * lv)).log_prob(y).mean(), atol=1e-6)


def test_heteroscedastic_optimum_recovers_true_variance():
    # for fixed residual r, d/dlogvar NLL = 0 at logvar = log r^2
    r = torch.tensor([0.7])
    lv = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([lv], lr=0.5)
    for _ in range(500):
        opt.zero_grad(); heteroscedastic_gaussian_nll(torch.zeros(1), lv, r).backward(); opt.step()
    assert torch.allclose(lv.exp(), r**2, atol=1e-4)


def test_bernoulli_matches_and_is_stable():
    z = torch.tensor([-1e4, -30.0, -1.0, 0.0, 2.0, 30.0, 1e4])
    y = torch.tensor([0.0, 1, 1, 0, 1, 0, 1])
    out = bernoulli_nll_from_logits(z, y)
    assert torch.isfinite(out)
    zz, yy = z[1:-1], y[1:-1]
    assert torch.allclose(bernoulli_nll_from_logits(zz, yy), -Bernoulli(logits=zz).log_prob(yy).mean(), atol=1e-6)
    assert torch.allclose(bernoulli_nll_from_logits(torch.tensor([1e4]), torch.tensor([0.0])), torch.tensor(1e4))


def test_categorical_matches():
    z, y = torch.randn(30, 6) * 4, torch.randint(0, 6, (30,))
    assert torch.allclose(categorical_nll_from_logits(z, y), -Categorical(logits=z).log_prob(y).mean(), atol=1e-6)


def test_poisson_matches():
    lr, y = torch.randn(30), torch.poisson(torch.full((30,), 3.0))
    assert torch.allclose(poisson_nll_from_log_rate(lr, y), -Poisson(lr.exp()).log_prob(y).mean(), atol=1e-5)


# ---------------------------------------------------------------- closed forms vs gradient descent
def _linear_data(n=200, d=5, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = add_bias(rng.normal(size=(n, d)))
    w = rng.normal(size=d + 1)
    return X, X @ w + rng.normal(0, noise, n), w


def test_least_squares_recovers_weights():
    X, y, w = _linear_data(noise=0.0)
    assert np.allclose(least_squares(X, y), w, atol=1e-10)


def test_ridge_shrinks_and_limits():
    X, y, _ = _linear_data()
    assert np.allclose(ridge(X, y, 1e-12), least_squares(X, y), atol=1e-6)
    norms = [np.linalg.norm(ridge(X, y, lam)) for lam in (0.1, 10, 1000, 1e6)]
    assert all(a > b for a, b in zip(norms, norms[1:])) and norms[-1] < 0.01


def test_gd_converges_to_closed_form_ridge():
    X, y, _ = _linear_data()
    w, hist = gd_least_squares(X, y, lr=0.1, steps=3000, lam=5.0)
    assert np.allclose(w, ridge(X, y, 5.0), atol=1e-6)
    assert hist[-1] <= hist[0]


def test_map_equals_ridge():
    assert map_lambda(0.25, 1.0) == pytest.approx(0.25)
    # posterior mode by brute force: minimise -log lik - log prior numerically, compare to ridge
    X, y, _ = _linear_data(n=30, d=2, noise=0.5)
    s2, t2 = 0.25, 0.5
    w_ridge = ridge(X, y, map_lambda(s2, t2))
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    opt = torch.optim.LBFGS([w], max_iter=200, tolerance_grad=1e-12, tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        nlp = ((Xt @ w - yt) ** 2).sum() / (2 * s2) + (w**2).sum() / (2 * t2)
        nlp.backward()
        return nlp

    opt.step(closure)
    assert np.allclose(w.detach().numpy(), w_ridge, atol=1e-6)


# ---------------------------------------------------------------- empirical vs true risk
def test_true_risk_estimator_and_generalization_gap():
    sampler = sinusoid_sampler(noise_std=0.3)
    rng = np.random.default_rng(0)
    x, y = sampler(20, rng)  # tiny training set
    learner = Learner(
        hypothesis=lambda: nn.Sequential(nn.Linear(1, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)),
        objective=lambda m, a, b: ((m(a) - b) ** 2).mean(),
        optimizer=lambda ps: torch.optim.Adam(ps, lr=3e-3),
        steps=3000,
    )
    model = learner.fit(x, y)
    emp = empirical_risk(model, lambda p, t: ((p - t) ** 2).mean(), x, y)
    true, se = monte_carlo_true_risk(model, lambda p, t: (p - t) ** 2, sampler, n=50_000)
    assert se < 0.01
    assert true > 0.09 - 3 * se, "no model beats the Bayes risk = noise variance 0.09"
    assert emp < true, "with 20 points and a big net, training risk underestimates true risk"
