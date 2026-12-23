"""LSTM encoder-decoder autoencoder baseline."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMAE(nn.Module):
    """LSTM autoencoder for windows of shape [B, win, D].

    Only the input-to-hidden weights of the first encoder layer and the output
    projection depend on D; they are client-specific under structural heterogeneity.
    """

    LOCAL_KEYS = ("enc.weight_ih_l0", "out.weight", "out.bias")

    def __init__(self, n_features: int, win: int, hidden: int = 64, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.n_features = n_features
        self.win = win
        rnn_dropout = dropout if num_layers > 1 else 0.0
        self.enc = nn.LSTM(n_features, hidden, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        self.dec = nn.LSTM(hidden, hidden, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        self.out = nn.Linear(hidden, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.enc(x)
        return h_n[-1]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        dec_out, _ = self.dec(z.unsqueeze(1).repeat(1, self.win, 1))
        return self.out(dec_out)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.forward(x)


def lstm_ae_loss(model: LSTMAE, x: torch.Tensor) -> torch.Tensor:
    xhat, _ = model(x)
    return F.mse_loss(xhat, x)
