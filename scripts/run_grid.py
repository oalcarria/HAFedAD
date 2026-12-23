#!/usr/bin/env python3
"""Run a grid of experiments described by a JSON file (see configs/).

Grid file format:
    {
      "base": {...ExperimentConfig fields shared by all runs...},
      "grid": {"field": [values, ...], ...},            # cartesian product
      "extra": [{"field": value or [values], ...}, ...]  # additional sub-grids (e.g. ablations)
    }

Completed runs are skipped, so a grid can be resumed after an interrupted session.
``--shard i/n`` runs every n-th experiment starting at i (to split a grid across machines).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hafedad.data.datasets import load_dataset  # noqa: E402
from hafedad.experiment import ExperimentConfig, is_complete, run_experiment  # noqa: E402


def _expand(base: dict, grid: dict) -> list[dict]:
    keys = list(grid)
    values = [v if isinstance(v, list) and k not in ("m_grid", "alpha_grid") else [v] for k, v in grid.items()]
    return [{**base, **dict(zip(keys, combo))} for combo in itertools.product(*values)]


def expand_grid(spec: dict) -> list[ExperimentConfig]:
    runs = _expand(spec.get("base", {}), spec.get("grid", {}))
    for sub in spec.get("extra", []):
        runs += _expand(spec.get("base", {}), sub)
    configs, seen = [], set()
    for run in runs:
        cfg = ExperimentConfig(**run)
        if cfg.run_dir() not in seen:
            seen.add(cfg.run_dir())
            configs.append(cfg)
    configs.sort(key=lambda c: c.seed)  # stable: every configuration of seed 0 first, then seed 1, ...
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("grid", type=Path)
    parser.add_argument("--shard", default="0/1", help="i/n: run experiments i, i+n, i+2n, ...")
    parser.add_argument("--set", nargs="*", default=[], help="override base fields, e.g. device=cpu out_dir=res")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--budget_hours", type=float, default=None,
        help="do not start a run that would likely end after this budget (longest run so far is the estimate)",
    )
    args = parser.parse_args()

    spec = json.loads(args.grid.read_text())
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        spec.setdefault("base", {})[key] = value

    shard, n_shards = (int(x) for x in args.shard.split("/"))
    configs = expand_grid(spec)[shard::n_shards]
    todo = [c for c in configs if not is_complete(c)]  # missing, or produced with another configuration
    print(f"{len(configs)} runs in shard {shard}/{n_shards}, {len(todo)} pending")
    if args.dry_run:
        for c in todo:
            print(" ", c.run_dir())
        return

    cache: dict[tuple, object] = {}
    failures, start, longest = 0, time.time(), 0.0
    for i, cfg in enumerate(todo, 1):
        elapsed = time.time() - start
        if args.budget_hours and elapsed + 1.2 * longest > args.budget_hours * 3600:
            print(f"time budget reached after {elapsed / 3600:.2f} h: {len(todo) - i + 1} run(s) left for the next session")
            break
        run_start = time.time()
        key = (cfg.dataset, cfg.data_dir, cfg.val_fraction)
        if key not in cache:
            cache.clear()  # keep a single dataset in memory
            cache[key] = load_dataset(cfg.dataset, cfg.data_dir, cfg.val_fraction)
        print(f"=== [{i}/{len(todo)}]")
        try:
            run_experiment(cfg, data=cache[key])
        except Exception:  # keep going: one failing configuration must not stop a long session
            failures += 1
            traceback.print_exc()
        longest = max(longest, time.time() - run_start)
    print(f"finished with {failures} failure(s)")


if __name__ == "__main__":
    main()
