#!/usr/bin/env python3
"""Run a single experiment. Every field of ExperimentConfig is available as a --flag.

Example:
    python scripts/run_experiment.py --dataset swat --data_dir data/swat --partition process \
        --method hafedad --mode federated --seed 0
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hafedad.experiment import ExperimentConfig, run_experiment  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in dataclasses.fields(ExperimentConfig):
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
        if isinstance(default, list):
            parser.add_argument(f"--{f.name}", type=json.loads, default=default, help="JSON list")
        elif f.type in ("int | None",):
            parser.add_argument(f"--{f.name}", type=int, default=default)
        else:
            parser.add_argument(f"--{f.name}", type=type(default), default=default)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = vars(build_parser().parse_args())
    overwrite = args.pop("overwrite")
    run_experiment(ExperimentConfig(**args), overwrite=overwrite)


if __name__ == "__main__":
    main()
