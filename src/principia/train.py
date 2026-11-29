"""A small, explicit classifier trainer for MNIST-sized tensors on CPU (Phases 4-5)."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .regularize.explicit import Adam, EarlyStopping, random_shift, smooth_cross_entropy


@dataclass
class TrainCfg:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    l2: float = 0.0             # coupled L2 (added to the gradient)
    wd: float = 0.0             # decoupled weight decay
    label_smoothing: float = 0.0
    augment_shift: int = 0      # pixels; needs images of shape (N, 784) reshaped to 28x28
    early_stop_patience: int | None = None
    seed: int = 0
    log: list = field(default_factory=list)


def mlp(in_dim=784, hidden=(512, 512), out=10, p_drop=0.0) -> nn.Sequential:
    from .regularize.explicit import Dropout

    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        if p_drop > 0:
            layers.append(Dropout(p_drop))
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


@torch.no_grad()
def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 4096) -> float:
    model.eval()
    correct = sum((model(x[i : i + bs]).argmax(1) == y[i : i + bs]).sum().item() for i in range(0, len(y), bs))
    return correct / len(y)


@torch.no_grad()
def mean_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return F.cross_entropy(model(x), y).item()


def fit_classifier(model: nn.Module, x, y, x_val, y_val, cfg: TrainCfg) -> dict:
    """Minibatch training with the explicit regularizers. Restores the best-val checkpoint if early stopping."""
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    opt = Adam(model.parameters(), lr=cfg.lr, l2=cfg.l2, wd=cfg.wd)
    stopper = EarlyStopping(cfg.early_stop_patience, mode="max") if cfg.early_stop_patience else None
    best_state, n = None, len(y)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, cfg.batch_size):
            idx = perm[i : i + cfg.batch_size]
            xb, yb = x[idx], y[idx]
            if cfg.augment_shift:
                xb = random_shift(xb.view(-1, 1, 28, 28), cfg.augment_shift, g).view(len(idx), -1)
            loss = smooth_cross_entropy(model(xb), yb, cfg.label_smoothing) if cfg.label_smoothing else F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        tr_acc, va_acc = accuracy(model, x, y), accuracy(model, x_val, y_val)
        cfg.log.append({"epoch": epoch, "train_acc": tr_acc, "val_acc": va_acc, "train_loss": mean_loss(model, x, y)})
        if stopper is not None:
            if stopper.best_step == -1 or va_acc > (stopper.best_value or -1):
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if stopper.step(va_acc):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"epochs_run": len(cfg.log), "log": cfg.log}
