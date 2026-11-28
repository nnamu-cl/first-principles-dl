"""Phase 1 checks: building blocks, perceptron theory, XOR by hand, linear regions."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from principia.blocks.layers import (
    LinearFn,
    SoftmaxCrossEntropyFn,
    layer_norm,
    log_softmax,
    logsumexp,
    sigmoid,
    softmax,
    softplus,
)
from principia.blocks.mlp import MLP, xor_net
from principia.blocks.perceptron import make_separable, novikoff_bound, perceptron_train
from principia.blocks.regions import activation_pattern, count_pieces_1d, count_regions_1d

pytestmark = pytest.mark.phase1
EXTREME = torch.tensor([-1e4, -100.0, -20.0, -1.0, 0.0, 1.0, 20.0, 100.0, 1e4])


# ---------------------------------------------------------------- stable elementwise functions
def test_sigmoid_matches_and_is_stable():
    s = sigmoid(EXTREME)
    assert torch.isfinite(s).all()
    assert torch.allclose(s, torch.sigmoid(EXTREME), atol=1e-7)
    assert s[0] == 0.0 and s[-1] == 1.0


def test_softplus_matches_and_is_stable():
    x = EXTREME.double()
    s = softplus(x)
    assert torch.isfinite(s).all(), "softplus(1e4) must be 1e4, not inf"
    naive = torch.log1p(torch.exp(x))  # the textbook formula overflows
    assert not torch.isfinite(naive).all()
    assert torch.allclose(s, F.softplus(x), rtol=1e-12, atol=1e-12)


def test_logsumexp_and_log_softmax_stable():
    x = torch.tensor([[1e4, 1e4 - 1, -1e4], [0.0, 0.0, 0.0], [-1e4, -1e4, -1e4]], dtype=torch.float64)
    assert torch.allclose(logsumexp(x, -1), torch.logsumexp(x, -1))
    lsm = log_softmax(x, -1)
    assert torch.isfinite(lsm[:, :2]).all()
    assert torch.allclose(lsm, torch.log_softmax(x, -1))
    assert torch.allclose(softmax(x).sum(-1), torch.ones(3, dtype=x.dtype))


def test_softmax_shift_invariance():
    x = torch.randn(5, 7)
    assert torch.allclose(softmax(x), softmax(x + 123.4), atol=1e-6)


def test_layer_norm_matches_torch():
    torch.manual_seed(0)
    x = torch.randn(4, 3, 16) * 5 + 2
    g, b = torch.randn(16), torch.randn(16)
    ref = F.layer_norm(x, (16,), g, b, eps=1e-5)
    assert torch.allclose(layer_norm(x, g, b), ref, atol=1e-5)
    out = layer_norm(x, torch.ones(16), torch.zeros(16))
    assert torch.allclose(out.mean(-1), torch.zeros(4, 3), atol=1e-5)


# ---------------------------------------------------------------- hand-written backward passes
def test_linear_backward_gradcheck():
    torch.manual_seed(0)
    x = torch.randn(5, 4, dtype=torch.double, requires_grad=True)
    W = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
    b = torch.randn(3, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(LinearFn.apply, (x, W, b))


def test_softmax_ce_backward_gradcheck_and_value():
    torch.manual_seed(0)
    z = torch.randn(6, 5, dtype=torch.double, requires_grad=True)
    y = torch.randint(0, 5, (6,))
    assert torch.allclose(SoftmaxCrossEntropyFn.apply(z, y), F.cross_entropy(z, y))
    assert torch.autograd.gradcheck(lambda t: SoftmaxCrossEntropyFn.apply(t, y), (z,))


# ---------------------------------------------------------------- perceptron + Novikoff
@pytest.mark.parametrize("margin", [0.3, 0.1, 0.05])
@pytest.mark.parametrize("seed", [0, 1])
def test_perceptron_respects_novikoff_bound(margin, seed):
    X, y, u = make_separable(300, 5, margin, seed)
    w, b, mistakes, _ = perceptron_train(X, y, seed=seed)
    assert np.all(y * (X @ w + b) > 0), "must separate the training data"
    assert mistakes <= novikoff_bound(X, y, u), (mistakes, novikoff_bound(X, y, u))


def test_novikoff_bound_formula():
    X = np.array([[1.0, 0.0], [-1.0, 0.0]])
    y = np.array([1.0, -1.0])
    # augmented points have norm sqrt(2); u' = [1, 0, 0] gives margin 1 -> bound 2
    assert novikoff_bound(X, y, np.array([1.0, 0.0])) == pytest.approx(2.0)


def test_perceptron_cannot_solve_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([-1, 1, 1, -1], float)
    w, b, _, epochs = perceptron_train(X, y, max_epochs=200)
    assert epochs == 200 and not np.all(y * (X @ w + b) > 0)


# ---------------------------------------------------------------- MLPs
def test_xor_net_exact():
    X = torch.tensor([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    assert torch.allclose(xor_net()(X).squeeze(), torch.tensor([0.0, 1, 1, 0]))


def test_mlp_trace_shapes():
    m = MLP([2, 8, 8, 3])
    tr = m.forward_trace(torch.randn(10, 2))
    assert tr[0][1].shape == (10, 2) and tr[-1][1].shape == (10, 3) and len(tr) == 6


# ---------------------------------------------------------------- linear regions
def test_activation_pattern_shape_and_values():
    net = nn.Sequential(nn.Linear(1, 2), nn.ReLU(), nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0], [-1.0]])); net[0].bias.zero_()
    pats = activation_pattern(net, torch.tensor([[2.0], [-2.0]]))
    assert pats.shape == (2, 5)
    assert pats[0, :2].tolist() == [True, False] and pats[1, :2].tolist() == [False, True]


def test_region_count_of_known_net():
    # relu(x) + relu(x - 1) + relu(x - 2): kinks at 0, 1, 2 -> 4 regions on [-1, 3]
    net = nn.Sequential(nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1))
    with torch.no_grad():
        net[0].weight.fill_(1.0); net[0].bias.copy_(torch.tensor([0.0, -1.0, -2.0]))
        net[2].weight.fill_(1.0); net[2].bias.zero_()
    assert count_regions_1d(net, -1, 3) == 4
    net = net.double()
    assert count_pieces_1d(lambda x: net(torch.tensor(x)[:, None]).detach().numpy().ravel(), -1, 3) == 4
