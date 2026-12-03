"""Dense autoencoder: compress a flow to a small code, then rebuild it.

Trained on benign flows only, it learns to rebuild *normal* traffic well. A flow it rebuilds
badly (high reconstruction error) doesn't look like anything it saw in training -> anomaly.
"""
from __future__ import annotations

import torch
from torch import nn


class Autoencoder(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32), bottleneck: int = 8):
        super().__init__()
        dims = [n_features, *hidden, bottleneck]
        enc: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        dec: list[nn.Module] = []
        rev = dims[::-1]
        for a, b in zip(rev[:-2], rev[1:-1]):
            dec += [nn.Linear(a, b), nn.ReLU()]
        # Sigmoid: benign inputs are scaled to [0, 1], so outputs live there too.
        dec += [nn.Linear(rev[-2], rev[-1]), nn.Sigmoid()]
        self.encoder = nn.Sequential(*enc)
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@torch.no_grad()
def reconstruction_errors(model: Autoencoder, x: torch.Tensor, batch: int = 8192) -> torch.Tensor:
    """Per-feature squared error, shape (n_rows, n_features). Mean over dim 1 = anomaly score."""
    model.eval()
    return torch.cat([(model(x[i:i + batch]) - x[i:i + batch]) ** 2 for i in range(0, len(x), batch)])
