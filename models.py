"""Models and training helpers (PyTorch)."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Day 7's architecture, rebuilt in PyTorch: every pixel connects to every neuron."""

    def __init__(self, n_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class SmallCNN(nn.Module):
    """Two conv blocks (feature extractor) + a small classifier head.

    conv 3×3 → batch norm → ReLU → 2×2 max-pool    28×28×1  → 14×14×32
    conv 3×3 → batch norm → ReLU → 2×2 max-pool    14×14×32 → 7×7×64
    flatten → dropout → dense 128 → dense n_classes
    """

    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def fit(model, X, y, epochs=10, lr=1e-3, batch_size=128, params=None, seed=0, X_val=None, y_val=None):
    """Mini-batch training with Adam. Returns validation accuracy per epoch (if a validation set is given)."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(params if params is not None else model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch_size):
            idx = order[i:i + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(X[idx]), y[idx])
            loss.backward()
            opt.step()
        if X_val is not None:
            history.append(accuracy(model, X_val, y_val))
    return history


@torch.no_grad()
def predict(model, X, batch_size=2000):
    model.eval()
    return torch.cat([model(X[i:i + batch_size]).argmax(1) for i in range(0, len(X), batch_size)])


def accuracy(model, X, y):
    return float((predict(model, X) == y).float().mean())


def sample_per_class(y, n_per_class, seed):
    """Pick n labelled examples from each class: a small-data scenario."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in np.unique(y)])
    return rng.permutation(idx)
