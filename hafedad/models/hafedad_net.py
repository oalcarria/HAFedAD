"""HAFedAD network: ConvGRU-VAE with a projection head for latent consistency."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .convgru_vae import ConvGRUVAE


class HAFedADNet(ConvGRUVAE):
    """ConvGRU-VAE plus an MLP projection head on the latent mean.

    The projection head is dimension-compatible and therefore shared.
    """

    def __init__(self, n_features: int, win: int, hidden: int = 64, z_dim: int = 16, proj_dim: int = 16):
        super().__init__(n_features=n_features, win=win, hidden=hidden, z_dim=z_dim)
        self.proj_head = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.ReLU(),
            nn.Linear(z_dim, proj_dim),
        )

    def project(self, mu: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj_head(mu), dim=1)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        xhat = self.decode(self.reparam(mu, logvar))
        return xhat, mu, logvar, self.project(mu)


def weak_augment(x: torch.Tensor, noise_std: float = 0.01, scale_std: float = 0.01, mask_prob: float = 0.05):
    """Small semantics-preserving perturbation: Gaussian noise, per-variable scale jitter, random masking."""
    noise = noise_std * torch.randn_like(x)
    scale = 1.0 + scale_std * torch.randn(x.size(0), 1, x.size(2), device=x.device)
    mask = (torch.rand_like(x) > mask_prob).float()
    return (x * scale + noise) * mask


def hafedad_loss(model: HAFedADNet, x: torch.Tensor, beta: float = 1.0, lambda_cons: float = 0.1) -> torch.Tensor:
    """L = L_rec + beta * L_KL / D + lambda_cons * L_cons (consistency between x and a weak augmentation)."""
    xhat, mu, logvar, proj = model(x)
    recon = F.mse_loss(xhat, x, reduction="none").mean(dim=(1, 2))
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
    loss = recon + beta * kl / x.shape[2]
    if lambda_cons > 0:
        mu_aug, _ = model.encode(weak_augment(x))
        cons = ((proj - model.project(mu_aug)) ** 2).mean(dim=1)
        loss = loss + lambda_cons * cons
    return loss.mean()
