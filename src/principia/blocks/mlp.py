"""Multilayer perceptrons, traced layer by layer. FCV 12.3-12.5, FCV ch. 13, UDL ch. 3-4."""
from __future__ import annotations

import torch
from torch import nn

ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU, "sigmoid": nn.Sigmoid, "identity": nn.Identity}


class MLP(nn.Module):
    """Linear -> act -> ... -> Linear. `forward_trace` returns every intermediate tensor (FCV 13: a deep
    net is a sequence of maps that move the data distribution around)."""

    def __init__(self, sizes: list[int], act: str = "relu"):
        super().__init__()
        layers: list[nn.Module] = []
        for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
            layers.append(nn.Linear(a, b))
            if i < len(sizes) - 2:
                layers.append(ACTS[act]())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    @torch.no_grad()
    def forward_trace(self, x) -> list[tuple[str, torch.Tensor]]:
        out = [("input", x)]
        for i, layer in enumerate(self.net):
            x = layer(x)
            out.append((f"{i}:{layer.__class__.__name__}", x))
        return out


def xor_net() -> nn.Sequential:
    """A 2-2-1 ReLU network, weights set BY HAND, with net(x) = XOR(x1, x2) exactly on {0,1}^2.

    Architecture: Linear(2, 2) -> ReLU -> Linear(2, 1). No training. Classic construction:
    h1 = relu(x1 + x2), h2 = relu(x1 + x2 - 1), out = h1 - 2 h2.
    Why it matters: a single perceptron cannot do this (FCV 12.5.1). One hidden layer can.
    """
    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
    with torch.no_grad():
        # copy the construction from the docstring into the weights and biases
        net[0].weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        net[0].bias.copy_(torch.tensor([0.0, -1.0]))
        net[2].weight.copy_(torch.tensor([[1.0, -2.0]]))
        net[2].bias.zero_()
    return net


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
