"""Phase 4 checks: bias-variance identity, min-norm interpolation and double descent, label corruption."""
import numpy as np
import pytest
import torch

from principia.generalize.bias_variance import bias_variance_decomposition, poly_features
from principia.generalize.labels import corrupt_labels, random_pixels, shuffle_pixels
from principia.generalize.random_features import double_descent_curve, min_norm_least_squares, relu_random_features

pytestmark = pytest.mark.phase4

F_TRUE = lambda x: np.sin(np.pi * x)  # noqa: E731
SAMPLE_X = lambda n, rng: rng.uniform(-1, 1, n)  # noqa: E731
X_TEST = np.linspace(-1, 1, 101)


def poly_fit(degree):
    def fp(x, y, xt):
        w = np.linalg.lstsq(poly_features(x, degree), y, rcond=None)[0]
        return poly_features(xt, degree) @ w

    return fp


# ---------------------------------------------------------------- bias-variance
@pytest.mark.parametrize("degree", [1, 3, 9])
def test_decomposition_identity_holds(degree):
    r = bias_variance_decomposition(poly_fit(degree), F_TRUE, SAMPLE_X, 30, 0.3, X_TEST, n_trials=2000)
    total = r["bias2"] + r["variance"] + r["noise"]
    assert r["test_mse"] == pytest.approx(total, rel=0.05), (r["test_mse"], total)
    assert r["preds"].shape == (2000, 101)


def test_bias_falls_and_variance_rises_with_degree():
    rs = {d: bias_variance_decomposition(poly_fit(d), F_TRUE, SAMPLE_X, 30, 0.3, X_TEST, n_trials=500) for d in (1, 3, 9)}
    assert rs[1]["bias2"] > rs[3]["bias2"] > 0 and rs[3]["bias2"] < 0.01
    # variance is NOT monotone in degree with a random design: degree 1 can beat degree 3. Degree 9 explodes.
    assert rs[9]["variance"] > 10 * max(rs[1]["variance"], rs[3]["variance"])


def test_noise_free_unbiased_model_has_no_bias_or_variance():
    r = bias_variance_decomposition(poly_fit(2), lambda x: 1 + 2 * x - x**2, SAMPLE_X, 10, 0.0, X_TEST, n_trials=20)
    assert r["bias2"] < 1e-20 and r["variance"] < 1e-20


# ---------------------------------------------------------------- minimum-norm interpolation
def test_min_norm_matches_pinv_and_ridge_limit():
    rng = np.random.default_rng(0)
    for n, p in [(50, 20), (20, 50)]:
        Phi, y = rng.normal(size=(n, p)), rng.normal(size=n)
        a = min_norm_least_squares(Phi, y)
        assert np.allclose(a, np.linalg.pinv(Phi) @ y, atol=1e-8)
        lam = 1e-9
        a_ridge = Phi.T @ np.linalg.solve(Phi @ Phi.T + lam * np.eye(n), y) if p > n else np.linalg.solve(Phi.T @ Phi + lam * np.eye(p), Phi.T @ y)
        assert np.allclose(a, a_ridge, atol=1e-5)


def test_min_norm_is_smallest_interpolator():
    rng = np.random.default_rng(1)
    Phi, y = rng.normal(size=(10, 40)), rng.normal(size=10)
    a = min_norm_least_squares(Phi, y)
    assert np.allclose(Phi @ a, y, atol=1e-10)
    null = np.linalg.svd(Phi)[2][-1]  # a direction in the null space
    assert np.allclose(Phi @ (a + null), y, atol=1e-10)
    assert np.linalg.norm(a + null) > np.linalg.norm(a)


def test_double_descent_peak_at_interpolation_threshold():
    rng = np.random.default_rng(0)
    d, n = 10, 100
    w = rng.normal(size=d)

    def data(m):
        X = rng.normal(size=(m, d)) / np.sqrt(d)
        return X, np.sin(3 * X @ w) + 0.3 * rng.normal(size=m)

    Xtr, ytr = data(n); Xte, yte = data(1000)
    r = double_descent_curve(Xtr, ytr, Xte, yte, [25, 100, 1000], n_seeds=5)
    under, peak, over = r["test_mse"]
    assert peak > 5 * under and peak > 5 * over, r["test_mse"]
    assert r["train_mse"][1] < 1e-8 and r["train_mse"][2] < 1e-8, "p >= n interpolates"
    ridge = double_descent_curve(Xtr, ytr, Xte, yte, [100], n_seeds=5, ridge=1e-1)
    assert ridge["test_mse"][0] < 0.1 * peak, "a little ridge removes the spike"


def test_random_features_scaling():
    X, W = np.ones((3, 2)), np.ones((2, 4))
    assert np.allclose(relu_random_features(X, W), 2 / np.sqrt(4))


# ---------------------------------------------------------------- randomisation tests
@pytest.mark.parametrize("frac", [0.0, 0.2, 0.5, 1.0])
def test_corrupt_labels_exact_fraction(frac):
    y = torch.randint(0, 10, (1000,), generator=torch.Generator().manual_seed(0))
    y0 = y.clone()
    yn, idx = corrupt_labels(y, frac, 10, seed=3)
    assert torch.equal(y, y0), "must not modify the input"
    assert (yn != y).sum().item() == round(frac * 1000) == len(idx)
    assert torch.equal((yn != y).nonzero().squeeze(1), idx)
    assert yn.min() >= 0 and yn.max() <= 9
    assert torch.equal(corrupt_labels(y, frac, 10, seed=3)[0], yn), "reproducible"


def test_pixel_randomisations():
    x = torch.rand(100, 784)
    xs = shuffle_pixels(x)
    assert torch.equal(xs.sort(1).values, x.sort(1).values)
    xr = random_pixels(x)
    assert xr.shape == x.shape and abs(xr.mean() - x.mean()) < 0.01
