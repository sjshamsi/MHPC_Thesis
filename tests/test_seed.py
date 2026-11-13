import os.path as osp
import pathlib
import random

import numpy as np
import torch
from hydra import compose, initialize
from hydra.utils import instantiate

from walrus.train import CONFIG_DIR, CONFIG_NAME
from walrus.utils.experiment_utils import seed_all, seed_from


def _compose(default_conf):
    overrides = [f"{key}={val}" for key, val in default_conf.items()]
    cfg_dir = osp.relpath(CONFIG_DIR, pathlib.Path(__file__).resolve().parent)
    with initialize(config_path=str(cfg_dir)):
        return compose(config_name=CONFIG_NAME, overrides=overrides)


def _all_params(cfg, seed):
    """Build a model under a given seed and flatten every parameter into one vector.

    Not just the first parameter: `IsotropicModel.encoder_dummy` is `torch.ones(1)`, so
    it is identical under any seed and would make the comparison vacuous.
    """
    seed_all(seed)
    model = instantiate(cfg.model, n_states=8)
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_seed_all_covers_every_rng():
    """torch, numpy and python random are all drawn from in the training path."""
    seed_all(1234)
    draws = (torch.randn(3), np.random.rand(3), [random.random() for _ in range(3)])
    seed_all(1234)
    again = (torch.randn(3), np.random.rand(3), [random.random() for _ in range(3)])

    assert torch.equal(draws[0], again[0])
    assert np.array_equal(draws[1], again[1])
    assert draws[2] == again[2]


def test_seed_from_separates_streams():
    """Different key tuples give different seeds, including the ones `100e + 10s + r` merged."""
    assert seed_from(1, 0, 0, 1) == seed_from(1, 0, 0, 1)
    assert seed_from(2, 10, 0, 0) != seed_from(2, 0, 1, 0)  # old formula: both 100
    assert seed_from(1, 0, 0, 1) != seed_from(2, 0, 0, 1)  # stream tags keep streams apart


def test_config_exposes_a_seed(default_conf):
    assert _compose(default_conf).seed == 0


def test_same_seed_gives_identical_weights(default_conf):
    """Weight init must be a pure function of the seed.

    It is also load-bearing across ranks: `distribute_model` builds FSDP without
    `sync_module_states`, so ranks that initialise differently never reconcile.
    """
    cfg = _compose(default_conf)
    first = _all_params(cfg, seed=0)
    same = _all_params(cfg, seed=0)
    different = _all_params(cfg, seed=1)

    assert torch.equal(first, same)
    assert not torch.equal(first, different)
