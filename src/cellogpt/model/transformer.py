"""CelloGPT: Pre-norm decoder-only Transformer with RoPE, RMSNorm, SwiGLU, and KV-cache."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cellogpt.config import ModelConfig
from cellogpt.model.layers import RMSNorm, TransformerBlock, precompute_rope_cache

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


class CelloGPT(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying between token embedding and output projection
        self.lm_head.weight = self.tok_emb.weight

        # Non-persistent RoPE cos/sin buffers (automatically move with .to(device))
        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2 * n_layers)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.wo.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_kvs: KVCache | None = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None, KVCache | None]:
        """Forward pass.

        Args:
            idx: token IDs of shape (B, T).
            targets: optional next-token targets of shape (B, T) for cross-entropy loss.
            past_kvs: optional list of per-layer (K, V) tensors from previous steps.
            use_cache: if True, returns updated KV-cache list; otherwise None.

        Returns:
            (logits, loss, present_kvs)
        """
        _, seq_len = idx.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if past_len + seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {past_len + seq_len} exceeds max_seq_len ({self.cfg.max_seq_len})"
            )

        cos = self.rope_cos[past_len : past_len + seq_len]
        sin = self.rope_sin[past_len : past_len + seq_len]

        x = self.drop(self.tok_emb(idx))
        present_kvs: KVCache | None = [] if use_cache else None

        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, layer_present = block(x, cos, sin, past_kv=layer_past, use_cache=use_cache)
            if use_cache and layer_present is not None:
                present_kvs.append(layer_present)  # type: ignore[union-attr]

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return logits, loss, present_kvs
