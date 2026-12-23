"""Anomaly scores computed from a trained model.

Training is done once; every scoring variant (reconstruction only, prototypes only, combined
scores for several prototype counts M and weights alpha) is then derived from the same
embeddings, so ablations of the score do not require retraining.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .data.windows import WindowSource


@dataclass
class Embeddings:
    recon: np.ndarray  # [N] mean squared reconstruction error per window
    latent: np.ndarray  # [N, Z] latent mean (VAE) or last hidden state (LSTM-AE)


@torch.no_grad()
def embed(model: torch.nn.Module, source: WindowSource, batch_size: int = 2048) -> Embeddings:
    model.eval()
    recons, latents = [], []
    for x in source.batches(batch_size):
        xhat, latent = model.reconstruct(x)
        recons.append(((xhat - x) ** 2).mean(dim=(1, 2)).cpu().numpy())
        latents.append(latent.cpu().numpy())
    return Embeddings(np.concatenate(recons), np.concatenate(latents))


def fit_prototypes(latent: np.ndarray, n_prototypes: int, seed: int, max_fit: int = 50_000) -> np.ndarray:
    """k-means centroids of normal latent representations (the mean when M = 1)."""
    if n_prototypes <= 1:
        return latent.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    sample = latent[rng.choice(len(latent), size=min(max_fit, len(latent)), replace=False)]
    km = KMeans(n_clusters=n_prototypes, n_init=3, random_state=seed).fit(sample)
    return km.cluster_centers_.astype(np.float32)


def nearest_prototype_distance(latent: np.ndarray, prototypes: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    out = np.empty(len(latent), dtype=np.float64)
    for i in range(0, len(latent), chunk):
        z = latent[i : i + chunk]
        out[i : i + chunk] = ((z[:, None, :] - prototypes[None, :, :]) ** 2).sum(axis=2).min(axis=1)
    return out


def silhouette_by_m(latent: np.ndarray, ms: list[int], seed: int, n_sample: int = 5_000) -> dict[int, float]:
    """Silhouette of the k-means partition of normal latents, used to choose M without attack labels."""
    rng = np.random.default_rng(seed)
    sample = latent[rng.choice(len(latent), size=min(n_sample, len(latent)), replace=False)]
    result = {}
    for m in ms:
        if m < 2:
            continue
        labels = KMeans(n_clusters=m, n_init=3, random_state=seed).fit_predict(sample)
        result[m] = float(silhouette_score(sample, labels)) if len(set(labels)) > 1 else float("nan")
    return result


def _standardise(train: np.ndarray, *others: np.ndarray) -> list[np.ndarray]:
    mean, std = float(train.mean()), float(train.std()) + 1e-12
    return [(a - mean) / std for a in others]


@dataclass
class ScoreVariant:
    meta: dict  # score_mode, n_prototypes, alpha
    val: np.ndarray
    test: np.ndarray


def score_variants(
    families: tuple[str, ...],
    train: Embeddings,
    val: Embeddings,
    test: Embeddings,
    m_grid: list[int],
    alpha_grid: list[float],
    seed: int,
) -> list[ScoreVariant]:
    variants: list[ScoreVariant] = []
    if "reconstruction" in families:
        variants.append(ScoreVariant({"score_mode": "reconstruction"}, val.recon, test.recon))
    if "svdd" in families:
        centre = fit_prototypes(train.latent, 1, seed)
        variants.append(
            ScoreVariant(
                {"score_mode": "svdd"},
                nearest_prototype_distance(val.latent, centre),
                nearest_prototype_distance(test.latent, centre),
            )
        )
    if "combined" in families:
        rec_val, rec_test = _standardise(train.recon, val.recon, test.recon)
        variants.append(ScoreVariant({"score_mode": "reconstruction", "alpha": 1.0}, rec_val, rec_test))
        for m in m_grid:
            protos = fit_prototypes(train.latent, m, seed)
            p_train, p_val, p_test = (nearest_prototype_distance(e.latent, protos) for e in (train, val, test))
            pro_val, pro_test = _standardise(p_train, p_val, p_test)
            for alpha in alpha_grid:
                if alpha >= 1.0:
                    continue  # reconstruction only: independent of M, added once above
                mode = "prototype" if alpha <= 0.0 else "combined"
                variants.append(
                    ScoreVariant(
                        {"score_mode": mode, "n_prototypes": m, "alpha": alpha},
                        alpha * rec_val + (1 - alpha) * pro_val,
                        alpha * rec_test + (1 - alpha) * pro_test,
                    )
                )
    return variants
