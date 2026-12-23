"""Results and checkpoints written with a different configuration must never be reused."""
import json
from dataclasses import asdict, replace

import torch

from hafedad.experiment import ExperimentConfig, is_complete, prepare_checkpoint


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
