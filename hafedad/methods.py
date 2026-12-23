"""The four compared methods: model, training loss, and which parameters are client-specific.

* fedanomaly: ConvGRU-VAE, reconstruction-error score.
* fedex:      ConvGRU-VAE, distance of the latent mean to the centre of the normal latent means
              (the centre-distance form of the SVDD detector used by FedeX).
* lstmae:     LSTM autoencoder, reconstruction-error score.
* hafedad:    ConvGRU-VAE + projection head + latent consistency; score combines reconstruction
              error and distance to the nearest of M latent prototypes.

Client-specific ("local") parameters are the input- and output-dependent layers: the whole
input and output convolution blocks of the ConvGRU models, and the D-dependent tensors of the
LSTM-AE (as in the original implementations). All other parameters are shared under
structural heterogeneity.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from .models.convgru_vae import ConvGRUVAE, vae_loss
from .models.hafedad_net import HAFedADNet, hafedad_loss
from .models.lstm_ae import LSTMAE, lstm_ae_loss


@dataclass(frozen=True)
class Method:
    name: str
    build: Callable[[int, int, dict], nn.Module]  # (n_features, win, hparams) -> model
    loss: Callable[[nn.Module, torch.Tensor, dict], torch.Tensor]
    is_local: Callable[[str], bool]  # parameter name -> client-specific?
    scores: tuple[str, ...]  # score families computed by hafedad.scoring


def _convgru_local(key: str) -> bool:
    return key.startswith(ConvGRUVAE.LOCAL_PREFIXES)


def _vae_loss(model, x, hp):
    xhat, mu, logvar = model(x)
    return vae_loss(x, xhat, mu, logvar, beta=hp["beta"])


METHODS = {
    "fedanomaly": Method(
        name="fedanomaly",
        build=lambda d, win, hp: ConvGRUVAE(d, win, hidden=hp["hidden"], z_dim=hp["z_dim"]),
        loss=_vae_loss,
        is_local=_convgru_local,
        scores=("reconstruction",),
    ),
    "fedex": Method(
        name="fedex",
        build=lambda d, win, hp: ConvGRUVAE(d, win, hidden=hp["hidden"], z_dim=hp["z_dim"]),
        loss=_vae_loss,
        is_local=_convgru_local,
        scores=("svdd",),
    ),
    "lstmae": Method(
        name="lstmae",
        build=lambda d, win, hp: LSTMAE(d, win, hidden=hp["hidden"]),
        loss=lambda model, x, hp: lstm_ae_loss(model, x),
        is_local=lambda key: key in LSTMAE.LOCAL_KEYS,
        scores=("reconstruction",),
    ),
    "hafedad": Method(
        name="hafedad",
        build=lambda d, win, hp: HAFedADNet(d, win, hidden=hp["hidden"], z_dim=hp["z_dim"], proj_dim=hp["z_dim"]),
        loss=lambda model, x, hp: hafedad_loss(model, x, beta=hp["beta"], lambda_cons=hp["lambda_cons"]),
        is_local=_convgru_local,
        scores=("combined",),
    ),
}


def get_method(name: str) -> Method:
    try:
        return METHODS[name]
    except KeyError as exc:
        raise ValueError(f"unknown method {name!r}; available: {sorted(METHODS)}") from exc
