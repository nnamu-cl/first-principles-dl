"""Every loss is a negative log-likelihood (Phase 2, Lec. 2). UDL ch. 5 (5.1-5.7), FCV 9.6.

Recipe (UDL 5.2): choose a distribution over y, let the network output its parameters, minimise
the negative log-likelihood. MSE, BCE and CE all fall out of this. So does predicting
uncertainty, which is how production systems get error bars.

Implement each from first principles with elementary ops (log, exp, softplus...) from
principia.blocks.layers. The tests compare against torch.distributions.<Dist>.log_prob.
All functions return the MEAN over the batch.
"""
from __future__ import annotations

import math

import torch

from ..blocks.layers import log_softmax, softplus


def gaussian_nll(mu: torch.Tensor, y: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """-log N(y | mu, sigma^2), averaged. With fixed sigma this is MSE / (2 sigma^2) + const."""
    # TODO(learner): 0.5*log(2 pi sigma^2) + (y-mu)^2 / (2 sigma^2)
    raise NotImplementedError("losses.py:gaussian_nll - 0.5*log(2 pi sigma^2) + (y-mu)^2 / (2 sigma^2)")


def heteroscedastic_gaussian_nll(mu: torch.Tensor, log_var: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The network predicts mean AND log-variance per input (UDL 5.3.4). Averaged NLL.

    Parameterise with log-variance so the variance stays positive without constraints.
    """
    # TODO(learner): 0.5*(log 2pi + log_var + (y-mu)^2 / exp(log_var))
    raise NotImplementedError("losses.py:heteroscedastic_gaussian_nll - 0.5*(log 2pi + log_var + (y-mu)^2 / exp(log_var))")


def bernoulli_nll_from_logits(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """-log Bernoulli(y | sigmoid(logit)) for y in {0, 1}, stable for |logit| = 1e4.

    Hint: -log sigmoid(z) = softplus(-z) and -log(1 - sigmoid(z)) = softplus(z).
    """
    # TODO(learner): y*softplus(-z) + (1-y)*softplus(z)
    raise NotImplementedError("losses.py:bernoulli_nll_from_logits - y*softplus(-z) + (1-y)*softplus(z)")


def categorical_nll_from_logits(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """-log Categorical(y | softmax(logits)) = cross-entropy. logits (B, C), y (B,) int."""
    # TODO(learner): -log_softmax(logits)[range(B), y]
    raise NotImplementedError("losses.py:categorical_nll_from_logits - -log_softmax(logits)[range(B), y]")


def poisson_nll_from_log_rate(log_rate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """-log Poisson(y | exp(log_rate)) for count data y >= 0 (demand, clicks, events per hour).

    log p(y) = y * log_rate - exp(log_rate) - log(y!) ; use torch.lgamma(y + 1) for log(y!).
    """
    # TODO(learner): negate the log-pmf above
    raise NotImplementedError("losses.py:poisson_nll_from_log_rate - negate the log-pmf above")
