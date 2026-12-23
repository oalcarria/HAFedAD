#!/usr/bin/env python3
"""Shift of every variable between the normal training period and the attack-free part of the evaluation period.

Variables are z-scored with the statistics of the normal training data (as in the experiments). For every
non-constant variable the script reports the fraction of held-out normal validation points and of attack-free
evaluation points (label 0) that lie more than 3 standard deviations from the training mean, and the mean of
the attack-free evaluation points in training standard deviations. A variable whose attack-free evaluation
data are mostly beyond 3 standard deviations has drifted: any detector trained on the normal period will
raise alarms on it although no attack is present.

    python scripts/drift.py --dataset swat --data_dir data/swat --out analysis/drift.csv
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    data = load_dataset(args.dataset, args.data_dir)
    train = np.concatenate(data.train)
    val = np.concatenate(data.val)
    test = np.concatenate(data.test)
    normal_test = test[np.concatenate(data.test_labels) == 0]
    owner = {v: c.name for c in structural_partition(args.dataset, "process", data.columns) for v in c.columns}
    rows = []
    for j, name in enumerate(data.columns):
        if train[:, j].std() < 1e-6:
            continue  # constant during training: centred, not scaled
        rows.append({
            "dataset": args.dataset, "variable": name, "client": owner.get(j, owner.get(name, "")),
            "val_beyond_3sd": float((np.abs(val[:, j]) > 3).mean()),
            "test_normal_beyond_3sd": float((np.abs(normal_test[:, j]) > 3).mean()),
            "test_normal_mean_sd": float(normal_test[:, j].mean()),
        })
    df = pd.DataFrame(rows).sort_values("test_normal_beyond_3sd", ascending=False)
    print(df.head(12).round(3).to_string(index=False))
    if args.out:
        df.to_csv(args.out, mode="a", header=not args.out.exists(), index=False)


if __name__ == "__main__":
    main()
