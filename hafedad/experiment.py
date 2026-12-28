"""One experiment = (dataset, partition, method, training mode, seed).

Outputs, written to ``<out_dir>/<dataset>/<partition>/<method>[-<tag>]/<mode>/seed<seed>/``:

* ``metrics.csv``: one row per client and scoring variant (threshold chosen on normal validation data);
* ``rounds.csv``: training / validation loss per client and round (federated) or epoch (local);
* ``run.json``: configuration, partition, timings, communication and model-selection statistics.

A run whose ``metrics.csv`` exists is skipped, so interrupted grids can be resumed.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.datasets import DataBundle, load_dataset
from .data.partitions import ClientSpec, make_partition
from .data.windows import WindowSource, window_to_point_scores
from .federated import train_federated, train_local
from .methods import get_method
from .metrics import attack_events, evaluate
from .scoring import embed, score_variants, silhouette_by_m
from .utils import set_seed


@dataclass
class ExperimentConfig:
    dataset: str = "swat"
    data_dir: str = "data/swat"
    partition: str = "process"  # process | functional | temporal
    method: str = "hafedad"  # hafedad | fedanomaly | fedex | lstmae
    mode: str = "federated"  # local | federated
    seed: int = 0
    tag: str = ""  # optional label for ablation variants, e.g. "nocons"
    n_clients: int = 4  # temporal partitioning only
    win: int | None = None  # None: dataset default
    train_stride: int = 1
    rounds: int = 20
    local_epochs: int = 1  # local mode trains rounds * local_epochs epochs (same budget)
    batch: int = 64
    lr: float = 1e-3
    beta: float = 1.0
    lambda_cons: float = 0.1
    hidden: int = 64
    z_dim: int = 16
    q: float = 0.995
    val_fraction: float = 0.15
    val_subsample: int = 10  # stride over validation windows when logging the validation loss
    m_grid: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 8])
    alpha_grid: list[float] = field(default_factory=lambda: [0.0, 0.25, 0.5, 0.75, 1.0])
    device: str = "auto"
    out_dir: str = "results"
    checkpoint: bool = True  # save after every round/epoch and resume an interrupted run
    max_train_windows: int | None = None  # smoke tests only
    threads: int = 0  # CPU threads for torch (0 = default); 1 is fastest for these small models on CPU
    check_reinit: bool = False  # federated only: also evaluate with re-initialised client-specific layers,
    # i.e. the evaluation protocol of the original Flower scripts, to quantify its effect
    train_fraction: float = 1.0  # structural partitions: train every client on a contiguous chunk with this
    # fraction of the normal training period (scarce-data experiment); see scarce_range. The fraction is
    # appended to the tag (e.g. "f5" for 5%), so these runs never share a directory or a summary group with
    # the runs on the full training data.

    def __post_init__(self):
        if not 0.0 < self.train_fraction <= 1.0:
            raise ValueError(f"train_fraction must be in (0, 1], got {self.train_fraction}")
        # the tag ends with the fraction label exactly when train_fraction < 1 (idempotent when a stored
        # configuration is reloaded, and kept consistent by dataclasses.replace)
        parts = [p for p in self.tag.split("-") if p]
        if parts and re.fullmatch(r"f\d+(\.\d+)?", parts[-1]):
            parts.pop()
        if self.train_fraction < 1.0:
            parts.append(f"f{round(100 * self.train_fraction, 4):g}")
        self.tag = "-".join(parts)

    def run_dir(self) -> Path:
        method = f"{self.method}-{self.tag}" if self.tag else self.method
        return Path(self.out_dir) / self.dataset / self.partition / method / self.mode / f"seed{self.seed}"

    def hparams(self) -> dict:
        keys = ("batch", "lr", "beta", "lambda_cons", "hidden", "z_dim")
        return {k: getattr(self, k) for k in keys}


# Settings that do not change what a run computes (paths, hardware, bookkeeping).
NON_RESULT_FIELDS = {"out_dir", "data_dir", "device", "threads", "checkpoint"}


def result_config(config: dict) -> dict:
    """The part of a configuration that determines the results; fields missing in old files take their default."""
    defaults = asdict(ExperimentConfig())
    return {k: config.get(k, defaults[k]) for k in defaults if k not in NON_RESULT_FIELDS}


def _stored_config(path: Path) -> dict | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data.get("config", data)


def is_complete(cfg: ExperimentConfig) -> bool:
    """A run is complete if its metrics exist and were produced with the same configuration."""
    out = cfg.run_dir()
    stored = _stored_config(out / "run.json") if (out / "metrics.csv").exists() else None
    return stored is not None and result_config(stored) == result_config(asdict(cfg))


def prepare_checkpoint(cfg: ExperimentConfig, out: Path) -> Path | None:
    """Checkpoint path of a run; a checkpoint written with a different configuration is discarded."""
    if not cfg.checkpoint:
        return None
    path, cfg_file = out / "checkpoint.pt", out / "config.json"
    previous = _stored_config(cfg_file)
    if path.exists() and (previous is None or result_config(previous) != result_config(asdict(cfg))):
        print(f"  discarding a checkpoint written with a different configuration: {path}", flush=True)
        path.unlink()
    cfg_file.write_text(json.dumps(asdict(cfg), indent=2))
    return path


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def scarce_range(n_steps: int, fraction: float, seed: int) -> tuple[int, int] | None:
    """Contiguous chunk with ``fraction`` of the normal training period, the same for every client of the plant.

    Seeds 0, 1 and 2 take the chunk from the start, the middle and the end of the period (seed s uses position
    s mod 3), so that the three seeds cover different parts of normal operation. Normalisation statistics and the
    normal validation data are those of the full experiments: only the training windows are restricted.
    """
    if fraction >= 1.0:
        return None
    n = int(round(fraction * n_steps))
    start = int(round((seed % 3) / 2 * (n_steps - n)))
    return start, start + n


def _client_sources(cfg, data: DataBundle, clients: list[ClientSpec], win: int, device):
    chunk = scarce_range(data.n_train_steps, cfg.train_fraction, cfg.seed)
    if chunk is not None and cfg.partition == "temporal":
        raise ValueError("train_fraction < 1 is only defined for structural partitions")
    train, val, test = {}, {}, {}
    for c in clients:
        train[c.name] = WindowSource(data.train, win, cfg.train_stride, device, c.columns, c.train_range or chunk)
        if cfg.max_train_windows:
            train[c.name].starts = train[c.name].starts[: cfg.max_train_windows]
            train[c.name].starts_np = train[c.name].starts_np[: cfg.max_train_windows]
        val[c.name] = WindowSource(data.val, win, 1, device, c.columns)
        test[c.name] = WindowSource(data.test, win, 1, device, c.columns)
    return train, val, test


def _evaluate(model, method, cfg, sources, labels, events, period_seconds, win):
    """Metrics of every scoring variant of one client model; threshold from normal validation scores."""
    train_src, val_src, test_src = sources
    emb_train, emb_val, emb_test = (embed(model, s) for s in sources)
    sil = silhouette_by_m(emb_train.latent, cfg.m_grid, cfg.seed) if "combined" in method.scores else None
    rows = []
    for variant in score_variants(method.scores, emb_train, emb_val, emb_test, cfg.m_grid, cfg.alpha_grid, cfg.seed):
        threshold = float(np.quantile(variant.val, cfg.q))
        point = window_to_point_scores(variant.test, test_src.starts_np, len(labels), win)
        rows.append(
            {
                "score_mode": variant.meta.get("score_mode"),
                "n_prototypes": variant.meta.get("n_prototypes"),
                "alpha": variant.meta.get("alpha"),
                "threshold": threshold,
                **evaluate(point, labels, threshold, events, period_seconds),
            }
        )
    return rows, sil


def run_experiment(cfg: ExperimentConfig, data: DataBundle | None = None, overwrite: bool = False) -> Path:
    out = cfg.run_dir()
    if not overwrite and is_complete(cfg):
        print(f"[skip] {out}")
        return out
    if (out / "metrics.csv").exists():
        print(f"[stale] {out}: stored results come from a different configuration, running again", flush=True)
        for name in ("metrics.csv", "run.json", "rounds.csv"):
            (out / name).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    generator = torch.Generator().manual_seed(cfg.seed)

    if data is None:
        data = load_dataset(cfg.dataset, cfg.data_dir, cfg.val_fraction)
    win = cfg.win or data.default_win
    method = get_method(cfg.method)
    hp = cfg.hparams()
    clients = make_partition(cfg.dataset, cfg.partition, data.columns, data.n_train_steps, cfg.n_clients)
    train, val, test = _client_sources(cfg, data, clients, win, device)
    models = {c.name: method.build(len(c.columns), win, hp).to(device) for c in clients}

    print(f"[run] {out} | device={device} | clients={[c.name for c in clients]}")
    temporal = cfg.partition == "temporal"
    ckpt_path = prepare_checkpoint(cfg, out)
    if cfg.mode == "local":
        if temporal:
            raise ValueError("local mode is only defined for structural partitions")
        log = train_local(models, train, val, method, hp, cfg.rounds * cfg.local_epochs, generator, cfg.val_subsample,
                          checkpoint=ckpt_path)
        comm = {"shared_params": 0, "bytes_per_message": 0, "communication_MB": 0.0}
    elif cfg.mode == "federated":
        log, comm = train_federated(
            models, train, val, method, hp, cfg.rounds, cfg.local_epochs, generator, cfg.val_subsample,
            share_all=temporal, checkpoint=ckpt_path,
        )
    else:
        raise ValueError(f"unknown mode {cfg.mode!r}")

    # With temporal partitioning all clients hold the same global model: evaluate it once.
    eval_clients = [clients[0]] if temporal else clients
    labels = np.concatenate(data.test_labels)
    events = attack_events(labels, [len(s) for s in data.test_labels])
    meta = {"dataset": cfg.dataset, "partition": cfg.partition, "method": cfg.method, "tag": cfg.tag,
            "mode": cfg.mode, "seed": cfg.seed}
    rows, selection = [], {}
    t_score = time.time()
    for c in eval_clients:
        full_train = WindowSource(data.train, win, cfg.train_stride, device, c.columns) if temporal else train[c.name]
        sources = (full_train, val[c.name], test[c.name])
        client = "global" if temporal else c.name
        client_rows, sil = _evaluate(models[c.name], method, cfg, sources, labels, events, data.period_seconds, win)
        rows += [{**meta, "client": client, "n_features": len(c.columns), "eval_protocol": "persistent", **r}
                 for r in client_rows]
        if sil is not None:
            selection[c.name] = {"silhouette": sil}
        if cfg.check_reinit and cfg.mode == "federated" and not temporal:
            set_seed(cfg.seed + 1000)
            fresh = method.build(len(c.columns), win, hp).to(device)
            fresh.load_state_dict({k: v for k, v in models[c.name].state_dict().items() if not method.is_local(k)},
                                  strict=False)
            reinit_rows, _ = _evaluate(fresh, method, cfg, sources, labels, events, data.period_seconds, win)
            rows += [{**meta, "client": client, "n_features": len(c.columns), "eval_protocol": "reinit_local", **r}
                     for r in reinit_rows]
    scoring_seconds = time.time() - t_score

    pd.DataFrame(log.rows).to_csv(out / "rounds.csv", index=False)
    info = {
        "config": asdict(cfg),
        "win": win,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "clients": {c.name: [data.columns[i] for i in c.columns] for c in clients},
        "n_train_windows": {n: len(s) for n, s in train.items()},
        "train_seconds": log.train_seconds,
        "scoring_seconds": scoring_seconds,
        "raw_train_MB": {n: len(s.series) * s.n_features * 4 / 1024**2 for n, s in train.items()},
        **comm,
        "model_selection": selection,
    }
    (out / "run.json").write_text(json.dumps(info, indent=2))
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)  # written last: marks the run as complete
    if ckpt_path is not None:
        ckpt_path.unlink(missing_ok=True)
    print(f"[done] {out} | train {log.train_seconds:.0f}s | scoring {scoring_seconds:.0f}s")
    return out
