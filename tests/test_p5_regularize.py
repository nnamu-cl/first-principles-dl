"""Phase 5 checks: dropout, L2 vs weight decay (vs torch), early stopping, label smoothing, grokking measures."""
import math

import pytest
import torch
import torch.nn.functional as F

from principia.regularize.explicit import Adam, EarlyStopping, dropout, ensemble_probs, random_shift, sgd_step, smooth_cross_entropy
from principia.regularize.grokking import fourier_energy_fraction, modular_addition_data

pytestmark = pytest.mark.phase5


# ---------------------------------------------------------------- dropout
def test_dropout_eval_identity_and_edge_cases():
    x = torch.randn(4, 5)
    assert torch.equal(dropout(x, 0.5, training=False), x)
    assert torch.equal(dropout(x, 0.0, training=True), x)
    assert torch.equal(dropout(x, 1.0, training=True), torch.zeros_like(x))


def test_dropout_preserves_expectation_and_rate():
    g = torch.Generator().manual_seed(0)
    x = torch.ones(200_000)
    out = dropout(x, 0.3, training=True, generator=g)
    assert abs(out.mean().item() - 1.0) < 0.01
    assert abs((out == 0).float().mean().item() - 0.3) < 0.01
    assert torch.allclose(out[out != 0], torch.full_like(out[out != 0], 1 / 0.7))


# ---------------------------------------------------------------- L2 vs decoupled weight decay
def _setup(seed=0):
    torch.manual_seed(seed)
    w = torch.randn(10, 5)
    X, y = torch.randn(64, 5), torch.randn(64, 10)
    return w, X, y


def _run(opt_factory, steps=20):
    w0, X, y = _setup()
    w = w0.clone().requires_grad_(True)
    opt = opt_factory([w])
    for _ in range(steps):
        opt.zero_grad()
        ((X @ w.t() - y) ** 4).mean().backward()  # non-quadratic so Adam's normalisation matters
        opt.step()
    return w.detach()


@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_adam_l2_matches_torch_adam(l2):
    ours = _run(lambda ps: Adam(ps, lr=1e-2, l2=l2))
    ref = _run(lambda ps: torch.optim.Adam(ps, lr=1e-2, weight_decay=l2))
    assert torch.allclose(ours, ref, atol=1e-6)


def test_adam_wd_matches_torch_adamw():
    ours = _run(lambda ps: Adam(ps, lr=1e-2, wd=0.1))
    ref = _run(lambda ps: torch.optim.AdamW(ps, lr=1e-2, weight_decay=0.1))
    assert torch.allclose(ours, ref, atol=1e-6)


def test_l2_equals_wd_for_sgd_but_not_for_adam():
    class SGD:
        def __init__(self, ps, **kw): self.ps, self.kw = ps, kw
        def zero_grad(self): [setattr(p, "grad", None) for p in self.ps]
        def step(self): sgd_step(self.ps, lr=1e-3, **self.kw)

    assert torch.allclose(_run(lambda ps: SGD(ps, l2=0.1)), _run(lambda ps: SGD(ps, wd=0.1)), atol=1e-6)
    a_l2 = _run(lambda ps: Adam(ps, lr=1e-2, l2=0.1))
    a_wd = _run(lambda ps: Adam(ps, lr=1e-2, wd=0.1))
    assert (a_l2 - a_wd).abs().max() > 1e-3, "Loshchilov & Hutter: not equivalent under Adam"


# ---------------------------------------------------------------- early stopping
def test_early_stopping_min_mode():
    es = EarlyStopping(patience=2, min_delta=0.01)
    seq = [1.0, 0.8, 0.795, 0.79, 0.85]
    stops = [es.step(v) for v in seq]
    # 0.795 and 0.79 do not beat 0.8 by more than 0.01 -> stop at the second non-improvement
    assert stops == [False, False, False, True, True]
    assert es.best_value == 0.8 and es.best_step == 1


def test_early_stopping_max_mode():
    es = EarlyStopping(patience=1, mode="max")
    assert [es.step(v) for v in [0.5, 0.6, 0.6]] == [False, False, True] and es.best_step == 1


# ---------------------------------------------------------------- label smoothing, augmentation, ensembles
@pytest.mark.parametrize("eps", [0.0, 0.1, 0.5])
def test_label_smoothing_matches_torch(eps):
    z, y = torch.randn(16, 7) * 3, torch.randint(0, 7, (16,))
    assert torch.allclose(smooth_cross_entropy(z, y, eps), F.cross_entropy(z, y, label_smoothing=eps), atol=1e-6)


def test_random_shift_preserves_mass_when_room():
    x = torch.zeros(3, 1, 28, 28)
    x[:, :, 10:18, 10:18] = 1.0
    out = random_shift(x, 2, torch.Generator().manual_seed(0))
    assert out.shape == x.shape and torch.allclose(out.sum((1, 2, 3)), x.sum((1, 2, 3)))


def test_ensemble_averages_probabilities():
    a, b = torch.tensor([[10.0, 0.0]]), torch.tensor([[0.0, 10.0]])
    assert torch.allclose(ensemble_probs([a, b]), torch.tensor([[0.5, 0.5]]), atol=1e-4)


# ---------------------------------------------------------------- grokking measurements
def test_modular_data_split():
    (a, b, y), (at, bt, yt) = modular_addition_data(11, 0.5, 0)
    assert len(y) + len(yt) == 121 and len(y) == 60
    assert torch.equal(y, (a + b) % 11)
    assert not set(zip(a.tolist(), b.tolist())) & set(zip(at.tolist(), bt.tolist()))


def test_fourier_fraction_detects_sparse_frequency_structure():
    p, d = 97, 32
    t = torch.arange(p, dtype=torch.float64)[:, None]
    g = torch.Generator().manual_seed(0)
    freqs = [3, 14, 41]
    E = sum(torch.cos(2 * math.pi * f * t / p) @ torch.randn(1, d, generator=g, dtype=torch.float64)
            + torch.sin(2 * math.pi * f * t / p) @ torch.randn(1, d, generator=g, dtype=torch.float64) for f in freqs)
    assert fourier_energy_fraction(E, 3) == pytest.approx(1.0, abs=1e-9)
    R = torch.randn(p, d, generator=g)
    assert fourier_energy_fraction(R, 3) < 0.15  # ~3/48 for white noise
