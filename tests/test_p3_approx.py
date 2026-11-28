"""Phase 3 checks: constructive universal approximation, depth separation, Fourier features."""
import numpy as np
import pytest
import torch

from principia.approx.construct import (
    interpolation_error_bound,
    max_pieces_shallow,
    shallow_relu_interpolant,
    tent,
    tent_net,
)
from principia.approx.fourier import fourier_features, frequency_residuals
from principia.blocks.mlp import count_parameters
from principia.blocks.regions import count_pieces_1d, count_regions_1d

pytestmark = pytest.mark.phase3


def net_fn(net):
    return lambda x: net(torch.tensor(np.asarray(x, dtype=np.float64))[:, None]).detach().numpy().ravel()


# ---------------------------------------------------------------- universal approximation by construction
def test_interpolant_hits_knots_exactly_and_is_linear_between():
    rng = np.random.default_rng(0)
    kx = np.sort(rng.uniform(0, 1, 12)); ky = rng.normal(size=12)
    net = shallow_relu_interpolant(kx, ky)
    f = net_fn(net)
    assert np.allclose(f(kx), ky, atol=1e-10)
    xs = np.linspace(kx[0], kx[-1], 5000)
    assert np.allclose(f(xs), np.interp(xs, kx, ky), atol=1e-10)
    assert net[0].out_features == 11


@pytest.mark.parametrize("K", [4, 16, 64, 256])
def test_approximation_error_obeys_h2_bound(K):
    kx = np.linspace(0, 1, K + 1)
    f = lambda x: np.sin(2 * np.pi * x)  # noqa: E731
    net = shallow_relu_interpolant(kx, f(kx))
    xs = np.linspace(0, 1, 20001)
    err = np.abs(net_fn(net)(xs) - f(xs)).max()
    assert err <= interpolation_error_bound(4 * np.pi**2, 1 / K) * 1.0001


def test_error_decays_quadratically_in_units():
    f = lambda x: np.sin(2 * np.pi * x)  # noqa: E731
    xs = np.linspace(0, 1, 20001)
    errs = []
    for K in (16, 32, 64):
        kx = np.linspace(0, 1, K + 1)
        errs.append(np.abs(net_fn(shallow_relu_interpolant(kx, f(kx)))(xs) - f(xs)).max())
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all((ratios > 3.5) & (ratios < 4.5)), ratios  # doubling K quarters the error


# ---------------------------------------------------------------- depth separation (Telgarsky)
@pytest.mark.parametrize("L", [1, 2, 4, 6, 8])
def test_tent_net_equals_composed_tent(L):
    xs = np.linspace(0, 1, 4097)
    ref = xs.copy()
    for _ in range(L):
        ref = tent(ref)
    assert np.allclose(net_fn(tent_net(L))(xs), ref, atol=1e-9)


@pytest.mark.parametrize("L", [1, 3, 5, 7])
def test_exponential_pieces_linear_parameters(L):
    net = tent_net(L)
    pieces = count_pieces_1d(net_fn(net), 0, 1, n=2**L * 64 + 1)
    assert pieces == 2**L
    assert count_parameters(net) == 4 + 6 * (L - 1) + 3
    units_needed = 2**L - 1
    assert max_pieces_shallow(units_needed) >= pieces > max_pieces_shallow(units_needed - 1)


def test_region_counter_agrees_on_tent_net():
    # activation-pattern regions can over-count (different patterns, same affine piece), never under-count
    assert count_regions_1d(tent_net(4), 0, 1) >= 2**4


# ---------------------------------------------------------------- Fourier features
def test_fourier_features_values():
    x = torch.tensor([[0.0], [0.25]])
    B = torch.tensor([[1.0, 2.0]])
    ff = fourier_features(x, B)
    assert ff.shape == (2, 4)
    assert torch.allclose(ff[0], torch.tensor([1.0, 1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(ff[1], torch.tensor([0.0, -1.0, 1.0, 0.0]), atol=1e-6)


def test_frequency_residuals():
    x = np.linspace(0, 1, 256, endpoint=False)
    target = np.sin(2 * np.pi * 3 * x) + np.sin(2 * np.pi * 20 * x)
    pred = np.sin(2 * np.pi * 3 * x)  # captured the low frequency only
    r = frequency_residuals(pred, target, [3, 20])
    assert r[3] < 1e-10 and abs(r[20] - 1) < 1e-10
