"""KV-cache equivalence tests: cached sequential / chunked logits == full forward logits."""

from __future__ import annotations

import torch

from cellogpt.config import ModelConfig
from cellogpt.model import CelloGPT


def test_kv_cache_token_by_token_matches_full_forward():
    """PRD §8: Logits generated sequentially with use_cache=True match full forward pass (atol=1e-4)."""
    torch.manual_seed(42)
    cfg = ModelConfig(vocab_size=128, max_seq_len=64, n_layers=3, n_heads=4, d_model=64, d_ff=128, dropout=0.0)
    model = CelloGPT(cfg)
    model.eval()

    idx = torch.randint(0, cfg.vocab_size, (2, 20))
    with torch.no_grad():
        full_logits, _, _ = model(idx, use_cache=False)

        # Prefill 6 tokens, then decode remaining 14 one token at a time
        prefill_len = 6
        logits_parts = []
        out, _, kvs = model(idx[:, :prefill_len], use_cache=True)
        logits_parts.append(out)
        assert kvs is not None and len(kvs) == cfg.n_layers

        for t in range(prefill_len, idx.size(1)):
            out, _, kvs = model(idx[:, t : t + 1], past_kvs=kvs, use_cache=True)
            logits_parts.append(out)

        cached_logits = torch.cat(logits_parts, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert torch.allclose(full_logits, cached_logits, atol=1e-4, rtol=0.0), f"max_diff={max_diff}"


def test_kv_cache_chunked_prefill_matches_full_forward():
    """Multi-token chunked prefill with existing KV-cache also matches full forward pass."""
    torch.manual_seed(7)
    cfg = ModelConfig(vocab_size=128, max_seq_len=64, n_layers=2, n_heads=4, d_model=64, d_ff=128, dropout=0.0)
    model = CelloGPT(cfg)
    model.eval()

    idx = torch.randint(0, cfg.vocab_size, (2, 18))
    with torch.no_grad():
        full_logits, _, _ = model(idx, use_cache=False)

        out1, _, kvs = model(idx[:, :7], use_cache=True)
        out2, _, kvs = model(idx[:, 7:13], past_kvs=kvs, use_cache=True)
        out3, _, kvs = model(idx[:, 13:], past_kvs=kvs, use_cache=True)
        chunked_logits = torch.cat([out1, out2, out3], dim=1)

    assert torch.allclose(full_logits, chunked_logits, atol=1e-4, rtol=0.0)
