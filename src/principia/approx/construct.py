"""Approximation by construction (Phase 3, Lec. 3 part 1).

Read: FCV 12.5.2-12.5.3 (universal approximators, depth vs width), UDL 3.2 (universal approximation
theorem), UDL 4.5 and 20.6, Telgarsky's Deep Learning Theory notes sec. 2 and 5 (the course reading).

Two constructions you can test exactly:
  1. Universal approximation in 1-D: ANY piecewise-linear interpolant with K pieces is a 1-hidden-
     layer ReLU net with K units. Smooth functions are approximated with error O(1/K^2).
  2. Depth separation (Telgarsky 2015/2016): composing the tent map L times gives 2^L linear pieces
     using O(L) parameters. A 1-hidden-layer ReLU net with k units has at most k + 1 pieces in 1-D,
     so it needs >= 2^L - 1 units to represent the same function.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def shallow_relu_interpolant(knots_x: np.ndarray, knots_y: np.ndarray) -> nn.Sequential:
    """Return Linear(1, K) -> ReLU -> Linear(K, 1), K = len(knots) - 1, that EXACTLY equals the
    piecewise-linear interpolant through (knots_x[i], knots_y[i]) on [knots_x[0], knots_x[-1]].

    Construction: f(x) = y_0 + sum_i c_i relu(x - x_i), i = 0..K-1, where c_0 is the first slope and
    c_i = slope_i - slope_{i-1} (the change of slope at knot i). Set the weights by hand; no training.
    knots_x must be strictly increasing.
    """
    # TODO(learner): slopes via np.diff; c = [s0, diff(s)]; hidden weight 1, bias -x_i; output weights c, bias y0
    raise NotImplementedError("construct.py:shallow_relu_interpolant - slopes via np.diff; c = [s0, diff(s)]; hidden weight 1, bias -x_i; output weights c, bias y0")


def tent(x: np.ndarray) -> np.ndarray:
    """T(x) = 2x on [0, 1/2], 2 - 2x on [1/2, 1]."""
    return np.where(x <= 0.5, 2 * x, 2 - 2 * x)


def tent_net(depth: int) -> nn.Sequential:
    """A width-2 ReLU network computing T∘T∘...∘T (depth times) on [0, 1], weights set by hand.

    One tent: T(x) = 2 relu(x) - 4 relu(x - 1/2) on [0, 1]. Stack `depth` blocks
    Linear -> ReLU (2 units each) and fold the '2h1 - 4h2' combination into the next Linear layer.
    Return float64 modules.
    """
    # TODO(learner): first Linear(1,2) w=[1,1] b=[0,-.5]; middle Linear(2,2) w=[[2,-4],[2,-4]] b=[0,-.5]; last Linear(2,1) w=[2,-4]
    raise NotImplementedError("construct.py:tent_net - first Linear(1,2) w=[1,1] b=[0,-.5]; middle Linear(2,2) w=[[2,-4],[2,-4]] b=[0,-.5]; last Linear(2,1) w=[2,-4]")


def max_pieces_shallow(units: int) -> int:
    """Upper bound on linear pieces of a 1-D-input, 1-hidden-layer ReLU net with `units` units."""
    return units + 1


def interpolation_error_bound(f_second_deriv_max: float, h: float) -> float:
    """Classical bound for piecewise-linear interpolation with spacing h: max error <= h^2/8 * max|f''|."""
    return h**2 / 8 * f_second_deriv_max
