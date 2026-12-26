"""Results and checkpoints written with a different configuration must never be reused."""
import json
from dataclasses import asdict, replace

import numpy as np
import torch

import pytest

from hafedad.data.windows import WindowSource
from hafedad.experiment import ExperimentConfig, is_complete, prepare_checkpoint, scarce_range


def _fake_complete_run(cfg):
    out = cfg.run_dir()
    out.mkdir(parents=True)
    (out / "run.json").write_text(json.dumps({"config": asdict(cfg)}))
    (out / "metrics.csv").write_text("client,pa_f1\nP1,0.5\n")
    return out


def test_completed_run_is_stale_after_a_result_relevant_change(tmp_path):
    cfg = ExperimentConfig(out_dir=str(tmp_path), train_stride=5)
    _fake_complete_run(cfg)
    assert is_complete(cfg)
    assert is_complete(replace(cfg, device="cpu", threads=2, data_dir="elsewhere"))  # bookkeeping only
    assert not is_complete(replace(cfg, train_stride=1))
    assert not is_complete(replace(cfg, rounds=40))


def test_completed_run_from_older_code_without_new_fields(tmp_path):
    cfg = ExperimentConfig(out_dir=str(tmp_path))
    out = _fake_complete_run(cfg)
    stored = asdict(cfg)
    del stored["checkpoint"], stored["check_reinit"]  # fields added later, at their defaults
    (out / "run.json").write_text(json.dumps({"config": stored}))
    assert is_complete(cfg)


def test_checkpoint_from_another_configuration_is_discarded(tmp_path):
    cfg = ExperimentConfig(out_dir=str(tmp_path), train_stride=5)
    out = cfg.run_dir()
    out.mkdir(parents=True)
    torch.save({"round": 2}, out / "checkpoint.pt")  # written by older code: no config.json
    assert not prepare_checkpoint(cfg, out).exists()

    torch.save({"round": 3}, out / "checkpoint.pt")  # same configuration: kept for resuming
    assert prepare_checkpoint(cfg, out).exists()

    other = replace(cfg, train_stride=1)  # different configuration: discarded
    assert not prepare_checkpoint(other, out).exists()


def test_scarce_runs_get_their_own_tag_and_directory(tmp_path):
    full = ExperimentConfig(out_dir=str(tmp_path))
    scarce = replace(full, train_fraction=0.05)
    assert scarce.tag == "f5" and scarce.run_dir() != full.run_dir()
    assert replace(full, tag="nocons", train_fraction=0.2).tag == "nocons-f20"
    assert replace(scarce, train_fraction=0.01).tag == "f1"  # the label follows the fraction
    assert replace(scarce, train_fraction=1.0).tag == ""
    assert ExperimentConfig(**asdict(scarce)).tag == "f5"  # reloading a stored configuration is idempotent
    _fake_complete_run(full)
    assert not is_complete(scarce)  # a scarce run never reuses (or overwrites) a full-data run
    with pytest.raises(ValueError):
        ExperimentConfig(train_fraction=0.0)


def test_scarce_chunks_cover_start_middle_and_end():
    assert scarce_range(1000, 1.0, 0) is None
    assert [scarce_range(1000, 0.1, s) for s in (0, 1, 2, 3)] == [(0, 100), (450, 550), (900, 1000), (0, 100)]
    segments = [np.zeros((500, 3), np.float32), np.zeros((500, 3), np.float32)]
    src = WindowSource(segments, win=10, stride=1, device="cpu", time_range=scarce_range(1000, 0.1, 1))
    assert len(src) == 2 * (50 - 10 + 1)  # chunk [450, 550): windows never cross the segment border at t=500
