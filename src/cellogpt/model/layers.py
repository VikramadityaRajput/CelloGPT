"""Core Transformer building blocks: RMSNorm, RoPE, SwiGLU, CausalSelfAttention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cellogpt.config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (no bias)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope_cache(
    max_seq_len: int, head_dim: int, theta: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute (cos, sin) tables of shape (max_seq_len, head_dim // 2)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to x of shape (B, n_heads, T, head_dim) with cos/sin of shape (T, head_dim // 2)."""
    orig_dtype = x.dtype
    x_f = x.float()
    x1, x2 = x_f[..., 0::2], x_f[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D/2)
    sin = sin.unsqueeze(0).unsqueeze(0)
    out_even = x1 * cos - x2 * sin
    out_odd = x1 * sin + x2 * cos
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(orig_dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network: W_down(SiLU(W_gate(x)) * W_up(x)), bias=False."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, SDPA, and optional KV-cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.wo = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, d_model = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv = (k, v) if use_cache else None
        attn_drop = self.dropout if self.training else 0.0

        if past_kv is None:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=True)
        elif seq_len == 1:
            # Single-token decode attends to all cached keys + itself
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop, is_causal=False)
        else:
            # Multi-token chunked prefill with existing KV cache
            total_k = k.size(2)
            past_len = total_k - seq_len
            q_pos = torch.arange(past_len, total_k, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # (seq_len, total_k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask, dropout_p=attn_drop)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_drop(self.wo(out)), present_kv


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: RMSNorm -> CausalSelfAttention -> RMSNorm -> SwiGLU."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present_kv
