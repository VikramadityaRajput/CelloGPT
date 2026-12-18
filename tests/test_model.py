"""Model architecture tests: shapes, weight tying, no bias, and causal masking invariance."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cellogpt.config import ModelConfig, load_config
from cellogpt.model import CelloGPT

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("cfg_name", ["debug_mps.yaml", "train_15m_aws.yaml"])
def test_instantiation_and_invariants(cfg_name: str):
    cfg = load_config(ROOT / "configs" / cfg_name).model
    model = CelloGPT(cfg)
    model.eval()

    # Weight tying
    assert model.lm_head.weight is model.tok_emb.weight

    # No bias parameters anywhere in the model
    for name, p in model.named_parameters():
        assert "bias" not in name, f"Unexpected bias parameter: {name}"

    # Forward shape check
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss, kvs = model(x, targets=y)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
    assert kvs is None


def test_causal_masking_invariance():
    """Modifying tokens at indices > t must produce zero change (atol=1e-5) in logits at <= t."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=128, max_seq_len=64, n_layers=3, n_heads=4, d_model=64, d_ff=128, dropout=0.0)
    model = CelloGPT(cfg)
    model.eval()

    seq_len = 24
    x1 = torch.randint(0, cfg.vocab_size, (2, seq_len))
    x2 = x1.clone()
    t = 10
    # Mutate every token strictly after position t
    x2[:, t + 1 :] = (x2[:, t + 1 :] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits1, _, _ = model(x1)
        logits2, _, _ = model(x2)

    assert torch.allclose(logits1[:, : t + 1], logits2[:, : t + 1], atol=1e-5, rtol=0.0)
    # And later positions should actually change
    assert not torch.allclose(logits1[:, t + 1 :], logits2[:, t + 1 :], atol=1e-3)


def test_exceeding_max_seq_len_raises():
    cfg = ModelConfig(vocab_size=128, max_seq_len=16, n_layers=2, n_heads=2, d_model=32, d_ff=64, dropout=0.0)
    model = CelloGPT(cfg)
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.randint(0, 128, (1, 17)))
