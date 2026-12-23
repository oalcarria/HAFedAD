"""Local and federated training with persistent client models.

Each client keeps its own model object for the whole run. In every federated round the
client loads the current shared (global) parameters, trains on its local data, and sends
back only the shared parameters; its client-specific parameters stay on the client and
persist across rounds. The server aggregates shared parameters with a sample-weighted mean
(FedAvg). When every parameter is shared (temporal partitioning) this is standard FedAvg.

Both loops can write a checkpoint after every round (federated) or epoch (local) and resume
from it, so a run interrupted by a session limit continues where it stopped. The checkpoint
holds the models, optimiser, log and every random-number-generator state, so a resumed run
follows the same trajectory as an uninterrupted one.
"""
from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .data.windows import WindowSource
from .methods import Method


@dataclass
class TrainLog:
    rows: list[dict] = field(default_factory=list)  # one row per (round or epoch, client)
    train_seconds: float = 0.0


def shared_keys(model: nn.Module, method: Method, share_all: bool = False) -> list[str]:
    return [k for k in model.state_dict() if share_all or not method.is_local(k)]


def get_state(model: nn.Module, keys: list[str]) -> dict[str, torch.Tensor]:
    state = model.state_dict()
    return {k: state[k].detach().clone() for k in keys}


def set_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected keys {unexpected}"


def weighted_average(states: list[dict[str, torch.Tensor]], weights: list[int]) -> dict[str, torch.Tensor]:
    total = float(sum(weights))
    return {k: sum(s[k].float() * (w / total) for s, w in zip(states, weights)) for k in states[0]}


def _rng_state(generator: torch.Generator) -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "generator": generator.get_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def _restore_rng(state: dict, generator: torch.Generator) -> None:
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["generator"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(path: Path | None, payload: dict, generator: torch.Generator) -> None:
    if path is None:
        return
    tmp = path.with_name(path.name + ".tmp")
    torch.save({**payload, "rng": _rng_state(generator)}, tmp)
    os.replace(tmp, path)  # atomic: an interruption never leaves a half-written checkpoint


def load_checkpoint(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def state_bytes(state: dict[str, torch.Tensor]) -> int:
    return int(sum(t.numel() * t.element_size() for t in state.values()))


def train_epochs(
    model: nn.Module,
    source: WindowSource,
    method: Method,
    hp: dict,
    epochs: int,
    generator: torch.Generator,
    optimiser: torch.optim.Optimizer | None = None,
) -> float:
    """Train for ``epochs`` passes; returns the mean loss of the last epoch.

    A fresh Adam optimiser is created unless one is given (federated clients start every
    round with a fresh optimiser, as in FedAvg; local models keep one for the whole run).
    """
    model.train()
    if optimiser is None:
        optimiser = torch.optim.Adam(model.parameters(), lr=hp["lr"])
    total, n = None, 0
    for _ in range(epochs):
        total, n = torch.zeros((), device=source.series.device), 0
        for x in source.batches(hp["batch"], shuffle=True, drop_last=True, generator=generator):
            loss = method.loss(model, x, hp)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            total += loss.detach()  # accumulated on device: no host sync per step
            n += 1
    return float(total) / max(n, 1) if total is not None else float("nan")


@torch.no_grad()
def validation_loss(model: nn.Module, source: WindowSource, method: Method, hp: dict, subsample: int) -> float:
    """Training objective on held-out normal windows, with a fixed seed for the stochastic terms."""
    model.eval()
    device = source.series.device
    total, n = 0.0, 0
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(0)
        for x in source.batches(4096, subsample=subsample):
            total += float(method.loss(model, x, hp)) * len(x)
            n += len(x)
    return total / max(n, 1)


def train_local(
    models: dict[str, nn.Module],
    train: dict[str, WindowSource],
    val: dict[str, WindowSource],
    method: Method,
    hp: dict,
    epochs: int,
    generator: torch.Generator,
    val_subsample: int,
    checkpoint: Path | None = None,
) -> TrainLog:
    """Independent client models, no communication. Logged once per epoch."""
    log = TrainLog()
    names = list(models)
    first_client, first_epoch, offset, opt_state = 0, 1, 0.0, None
    ckpt = load_checkpoint(checkpoint)
    if ckpt is not None:
        for n, state in ckpt["models"].items():
            models[n].load_state_dict(state)
        log.rows, offset = ckpt["rows"], ckpt["train_seconds"]
        _restore_rng(ckpt["rng"], generator)
        first_client, first_epoch = ckpt["client_index"], ckpt["epoch"] + 1
        if first_epoch > epochs:
            first_client, first_epoch = first_client + 1, 1
        else:
            opt_state = ckpt["optimiser"]
        print(f"  resumed from checkpoint: client {first_client + 1}/{len(names)}, epoch {first_epoch}", flush=True)
    start = time.time() - offset
    for i in range(first_client, len(names)):
        name, model = names[i], models[names[i]]
        optimiser = torch.optim.Adam(model.parameters(), lr=hp["lr"])
        if opt_state is not None:
            optimiser.load_state_dict(opt_state)
            opt_state = None
        for epoch in range(first_epoch if i == first_client else 1, epochs + 1):
            train_loss = train_epochs(model, train[name], method, hp, 1, generator, optimiser)
            log.rows.append(
                {
                    "round": epoch,
                    "client": name,
                    "train_loss": train_loss,
                    "val_loss": validation_loss(model, val[name], method, hp, val_subsample),
                }
            )
            save_checkpoint(
                checkpoint,
                {"models": {n: m.state_dict() for n, m in models.items()}, "optimiser": optimiser.state_dict(),
                 "rows": log.rows, "train_seconds": time.time() - start, "client_index": i, "epoch": epoch},
                generator,
            )
        print(f"  client {name} | val loss {log.rows[-1]['val_loss']:.4f} | {time.time() - start:.0f}s", flush=True)
    log.train_seconds = time.time() - start
    return log


def train_federated(
    models: dict[str, nn.Module],
    train: dict[str, WindowSource],
    val: dict[str, WindowSource],
    method: Method,
    hp: dict,
    rounds: int,
    local_epochs: int,
    generator: torch.Generator,
    val_subsample: int,
    share_all: bool = False,
    checkpoint: Path | None = None,
) -> tuple[TrainLog, dict]:
    """Federated training of the shared parameters; client-specific parameters persist locally.

    Returns the training log and communication statistics.
    """
    names = list(models)
    keys = shared_keys(models[names[0]], method, share_all)
    for name in names[1:]:  # all clients must agree on the shared parameter shapes
        other = models[name].state_dict()
        assert all(other[k].shape == models[names[0]].state_dict()[k].shape for k in keys)
    global_state = get_state(models[names[0]], keys)
    weights = [len(train[n]) for n in names]

    log = TrainLog()
    first_round, offset = 1, 0.0
    ckpt = load_checkpoint(checkpoint)
    if ckpt is not None:
        for n, state in ckpt["models"].items():
            models[n].load_state_dict(state)
        global_state = {k: v.to(models[names[0]].state_dict()[k].device) for k, v in ckpt["global_state"].items()}
        log.rows, offset, first_round = ckpt["rows"], ckpt["train_seconds"], ckpt["round"] + 1
        _restore_rng(ckpt["rng"], generator)
        print(f"  resumed from checkpoint after round {ckpt['round']}", flush=True)
    start = time.time() - offset
    for rnd in range(first_round, rounds + 1):
        states, losses = [], {}
        for name in names:
            set_state(models[name], global_state)
            losses[name] = train_epochs(models[name], train[name], method, hp, local_epochs, generator)
            states.append(get_state(models[name], keys))
        global_state = weighted_average(states, weights)
        for name in names:
            set_state(models[name], global_state)  # deployed model after this round
            log.rows.append(
                {
                    "round": rnd,
                    "client": name,
                    "train_loss": losses[name],
                    "val_loss": validation_loss(models[name], val[name], method, hp, val_subsample),
                }
            )
        save_checkpoint(
            checkpoint,
            {"models": {n: m.state_dict() for n, m in models.items()}, "global_state": global_state,
             "rows": log.rows, "train_seconds": time.time() - start, "round": rnd},
            generator,
        )
        mean_val = sum(r["val_loss"] for r in log.rows[-len(names) :]) / len(names)
        print(f"  round {rnd}/{rounds} | mean val loss {mean_val:.4f} | {time.time() - start:.0f}s", flush=True)
    log.train_seconds = time.time() - start

    per_message = state_bytes(global_state)
    comm = {
        "shared_params": int(sum(t.numel() for t in global_state.values())),
        "bytes_per_message": per_message,
        "communication_MB": rounds * len(names) * 2 * per_message / 1024**2,  # download + upload
    }
    return log, comm
