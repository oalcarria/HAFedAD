"""Federated training must keep client-specific layers on the client across rounds and use them at evaluation."""
import numpy as np
import pytest
import torch

from hafedad.data.windows import WindowSource
from hafedad.federated import shared_keys, train_federated, weighted_average  # noqa: F401
from hafedad.methods import METHODS

HP = {"batch": 16, "lr": 1e-3, "beta": 1.0, "lambda_cons": 0.1, "hidden": 8, "z_dim": 4}
WIN = 6


def _clients(dims=(3, 5)):
    rng = np.random.default_rng(0)
    train, val = {}, {}
    for i, d in enumerate(dims):
        x = rng.normal(size=(200, d)).astype(np.float32)
        train[f"c{i}"] = WindowSource([x[:160]], WIN, 1, "cpu")
        val[f"c{i}"] = WindowSource([x[160:]], WIN, 1, "cpu")
    return train, val


@pytest.mark.parametrize("name", sorted(METHODS))
def test_local_layers_persist_and_shared_layers_agree(name):
    method = METHODS[name]
    train, val = _clients()
    torch.manual_seed(0)
    models = {n: method.build(s.n_features, WIN, HP) for n, s in train.items()}
    ids = {n: id(m) for n, m in models.items()}
    init = {n: {k: v.clone() for k, v in m.state_dict().items()} for n, m in models.items()}

    train_federated(models, train, val, method, HP, rounds=3, local_epochs=1,
                    generator=torch.Generator().manual_seed(0), val_subsample=1)

    keys = shared_keys(models["c0"], method)
    local = [k for k in models["c0"].state_dict() if k not in keys]
    assert local, "structural heterogeneity needs client-specific parameters"
    for n, m in models.items():
        assert id(m) == ids[n], "client models must not be re-created between rounds"
        state = m.state_dict()
        # client-specific parameters were trained (not left at, or reset to, an initialisation)
        assert any(not torch.equal(state[k], init[n][k]) for k in local)
        # and have the client's own input dimension
        assert state[local[0]].shape != models["c1" if n == "c0" else "c0"].state_dict()[local[0]].shape
    for k in keys:  # after the last aggregation every client holds the global shared parameters
        assert torch.allclose(models["c0"].state_dict()[k], models["c1"].state_dict()[k])


def test_local_layers_survive_rounds():
    """The local layers at the end of round r are the starting point of round r + 1."""
    method = METHODS["hafedad"]
    train, val = _clients()
    torch.manual_seed(0)
    models = {n: method.build(s.n_features, WIN, HP) for n, s in train.items()}
    g = torch.Generator().manual_seed(0)
    train_federated(models, train, val, method, HP, 1, 1, g, 1)
    after_one = models["c0"].enc_conv[0].weight.detach().clone()
    train_federated(models, train, val, method, HP, 1, 1, g, 1)
    after_two = models["c0"].enc_conv[0].weight.detach()
    # a second round continues from the trained weights: the change is small, not a re-initialisation
    assert (after_two - after_one).abs().max() < 0.1 * after_one.abs().max()


def test_weighted_average():
    a = {"w": torch.tensor([0.0, 2.0])}
    b = {"w": torch.tensor([4.0, 6.0])}
    out = weighted_average([a, b], [1, 3])
    assert torch.allclose(out["w"], torch.tensor([3.0, 5.0]))


class _Interrupt(Exception):
    pass


@pytest.mark.parametrize("mode,stop_after", [("federated", 2), ("local", 4)])
def test_resume_from_checkpoint_matches_uninterrupted(tmp_path, monkeypatch, mode, stop_after):
    """A run interrupted after a checkpoint and resumed with fresh models and RNG ends identically."""
    import hafedad.federated as fed

    method = METHODS["hafedad"]
    train, val = _clients()

    def run(init_seed, rng_seed, checkpoint):
        torch.manual_seed(init_seed)
        models = {n: method.build(s.n_features, WIN, HP) for n, s in train.items()}
        torch.manual_seed(rng_seed)
        g = torch.Generator().manual_seed(rng_seed)
        if mode == "federated":
            log, _ = fed.train_federated(models, train, val, method, HP, 3, 1, g, 1, checkpoint=checkpoint)
        else:
            log = fed.train_local(models, train, val, method, HP, 3, g, 1, checkpoint=checkpoint)
        return models, log

    reference, ref_log = run(0, 0, None)

    ckpt = tmp_path / "checkpoint.pt"
    real_save, calls = fed.save_checkpoint, {"n": 0}

    def save_then_stop(*args, **kwargs):
        real_save(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == stop_after:
            raise _Interrupt

    monkeypatch.setattr(fed, "save_checkpoint", save_then_stop)
    with pytest.raises(_Interrupt):
        run(0, 0, ckpt)
    monkeypatch.undo()
    resumed, log = run(123, 77, ckpt)  # different init and RNG: everything must come from the checkpoint

    assert [(r["round"], r["client"]) for r in log.rows] == [(r["round"], r["client"]) for r in ref_log.rows]
    for name in reference:
        for k, v in reference[name].state_dict().items():
            assert torch.allclose(resumed[name].state_dict()[k], v, atol=1e-6), (name, k)
