from pathlib import Path

import pytest

from cellogpt.config import config_from_dict, load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "name,layers,d_model,seq_len",
    [("debug_mps.yaml", 4, 192, 512), ("train_15m_aws.yaml", 8, 512, 1024)],
)
def test_load_configs(name, layers, d_model, seq_len):
    cfg = load_config(ROOT / "configs" / name)
    assert cfg.model.n_layers == layers
    assert cfg.model.d_model == d_model
    assert cfg.model.max_seq_len == seq_len
    assert cfg.model.vocab_size == 128
    assert cfg.train.betas == (0.9, 0.95)


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        config_from_dict({"model": {"n_layerz": 3}})


def test_bad_head_dim_rejected():
    with pytest.raises(ValueError):
        config_from_dict({"model": {"d_model": 100, "n_heads": 3}})
