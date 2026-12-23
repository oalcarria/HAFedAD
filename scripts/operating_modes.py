#!/usr/bin/env python3
"""Count the operating regimes present in the attack-free training data of every client.

A regime is a joint configuration of the discrete (actuator / status) variables of the client,
e.g. which pumps are on and which valves are open. For every client the script reports the
number of distinct configurations, how many of them cover 95% of the time, and their median
duration. This is model-independent evidence that normal behaviour is multimodal.

    python scripts/operating_modes.py --dataset swat --data_dir data/swat --partition process
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from hafedad.data.datasets import load_dataset  # noqa: E402
from hafedad.data.partitions import structural_partition  # noqa: E402

MAX_LEVELS = 4  # a variable with at most this many distinct values in training is treated as discrete


def regimes(segments: list[np.ndarray], columns: list[int]) -> dict:
    series = np.concatenate([s[:, columns] for s in segments])
    discrete = [j for j in range(series.shape[1]) if len(np.unique(series[:, j])) <= MAX_LEVELS]
    discrete = [j for j in discrete if len(np.unique(series[:, j])) > 1]
    if not discrete:
        return {"discrete_vars": 0, "configurations": 1, "configs_95": 1, "median_run": float("nan")}
    codes = pd.Series([tuple(r) for r in np.round(series[:, discrete], 3)]).astype(str)
    freq = codes.value_counts(normalize=True)
    configs_95 = int(np.searchsorted(freq.cumsum().to_numpy(), 0.95) + 1)
    runs = []  # durations of uninterrupted stays in one configuration, per segment
    start = 0
    for seg in segments:
        c = codes.iloc[start : start + len(seg)].to_numpy()
        change = np.flatnonzero(c[1:] != c[:-1]) + 1
        bounds = np.concatenate([[0], change, [len(c)]])
        runs.extend(np.diff(bounds))
        start += len(seg)
    return {
        "discrete_vars": len(discrete),
        "configurations": int(len(freq)),
        "configs_95": configs_95,
        "median_run": float(np.median(runs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--partition", default="process")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    data = load_dataset(args.dataset, args.data_dir)
    rows = []
    for c in structural_partition(args.dataset, args.partition, data.columns):
        r = regimes(data.train, list(c.columns))
        r["median_run_seconds"] = r.pop("median_run") * data.period_seconds
        rows.append({"dataset": args.dataset, "partition": args.partition, "client": c.name,
                     "n_features": len(c.columns), **r})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.out:
        df.to_csv(args.out, mode="a", header=not args.out.exists(), index=False)


if __name__ == "__main__":
    main()
