#!/usr/bin/env python3
"""Time training steps on the current device and extrapolate the cost of a full run.

    python scripts/benchmark.py --dataset swat --data_dir data/swat --partition process

For every method it times ``--steps`` optimisation steps on each client and prints the estimated
training hours of one run (rounds x local epochs over every client) for several training strides.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from hafedad.data.datasets import load_dataset  # noqa: E402
from hafedad.data.partitions import make_partition  # noqa: E402
from hafedad.data.windows import WindowSource  # noqa: E402
from hafedad.experiment import ExperimentConfig, resolve_device  # noqa: E402
from hafedad.methods import METHODS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="swat")
    parser.add_argument("--data_dir", default="data/swat")
    parser.add_argument("--partition", default="process")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--strides", type=int, nargs="*", default=[1, 2, 5, 10])
    args = parser.parse_args()

    cfg = ExperimentConfig(dataset=args.dataset, data_dir=args.data_dir, partition=args.partition)
    device = resolve_device("auto")
    data = load_dataset(cfg.dataset, cfg.data_dir, cfg.val_fraction)
    win = data.default_win
    clients = make_partition(cfg.dataset, cfg.partition, data.columns, data.n_train_steps, cfg.n_clients)
    hp = cfg.hparams()
    print(f"device={device} | {args.dataset}/{args.partition} | clients={len(clients)} | win={win}")

    for name, method in METHODS.items():
        seconds_per_epoch_stride1 = 0.0
        for c in clients:
            src = WindowSource(data.train, win, 1, device, c.columns)
            model = method.build(len(c.columns), win, hp).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=hp["lr"])
            batches = src.batches(hp["batch"], shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(0))
            for i, x in enumerate(batches):  # warm-up + timed steps
                if i == 10:
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                loss = method.loss(model, x, hp)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if i == 10 + args.steps:
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
            per_step = (time.time() - t0) / args.steps
            seconds_per_epoch_stride1 += per_step * (len(src) // hp["batch"])
        epochs = cfg.rounds * cfg.local_epochs
        est = ", ".join(f"stride {s}: {seconds_per_epoch_stride1 * epochs / s / 3600:.2f} h" for s in args.strides)
        print(f"{name:11s} one run (training only) ~ {est}")


if __name__ == "__main__":
    main()
