"""Recurrent-convolutional VAE used by FedAnomaly, FedeX and (with a projection head) HAFedAD."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGRUVAE(nn.Module):
    """ConvGRU variational autoencoder for windows of shape [B, win, D].

    ``enc_conv`` and ``dec_conv`` depend on the number of input variables D and are
    therefore client-specific under structural heterogeneity; the remaining layers
    are dimension-compatible and can be shared.
    """

    LOCAL_PREFIXES = ("enc_conv.", "dec_conv.")

    def __init__(self, n_features: int, win: int, hidden: int = 64, z_dim: int = 16):
        super().__init__()
        self.n_features = n_features
        self.win = win
        self.hidden = hidden
        self.z_dim = z_dim

        self.enc_conv = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.enc_gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.fc_mu = nn.Linear(hidden, z_dim)
        self.fc_logvar = nn.Linear(hidden, z_dim)

        self.fc_z = nn.Linear(z_dim, hidden)
        self.dec_gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.dec_conv = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, n_features, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_conv(x.transpose(1, 2)).transpose(1, 2)
        _, h_last = self.enc_gru(h)
        h_last = h_last.squeeze(0)
        return self.fc_mu(h_last), self.fc_logvar(h_last)

    @staticmethod
    def reparam(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h0 = torch.tanh(self.fc_z(z)).unsqueeze(0)
        inp = h0.squeeze(0).unsqueeze(1).repeat(1, self.win, 1)
        out, _ = self.dec_gru(inp, h0)
        return self.dec_conv(out.transpose(1, 2)).transpose(1, 2)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        xhat = self.decode(self.reparam(mu, logvar))
        return xhat, mu, logvar

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Deterministic inference: decode the posterior mean. Returns (xhat, mu)."""
        mu, _ = self.encode(x)
        return self.decode(mu), mu


def vae_loss(x, xhat, mu, logvar, beta: float = 1.0) -> torch.Tensor:
    recon = F.mse_loss(xhat, x, reduction="none").mean(dim=(1, 2))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    return (recon + beta * kl / x.shape[2]).mean()
