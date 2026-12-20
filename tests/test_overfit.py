"""1-piece overfit sanity test (PRD §8): debug_mps.yaml drives loss < 0.15 within 150 steps."""

from __future__ import annotations

from pathlib import Path

import torch

from cellogpt.config import load_config
from cellogpt.data.ingest import ingest_file
from cellogpt.data.schema import Bar, Note, Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.model import CelloGPT
from cellogpt.train import TokenShardDataset, Trainer

ROOT = Path(__file__).resolve().parents[1]
BACH_PRELUDE = ROOT / "data" / "raw" / "mutopia" / "bach_bwv1007" / "bwv1007.mid"


def _load_16bar_snippet() -> torch.Tensor:
    tok = RemiCelloTokenizer()
    if BACH_PRELUDE.exists():
        piece = ingest_file(BACH_PRELUDE, piece_id="bwv1007_16", work_id="bwv1007")
        piece.bars = piece.bars[:16]
    else:
        # Self-contained fallback: 16-bar C-major Prelude-style arpeggio pattern
        pattern = [36, 43, 52, 55, 60, 55, 52, 43, 36, 43, 52, 55, 60, 55, 52, 43]
        bars = [
            Bar("4_4", [Note(pos, p + (i % 4), 1, 4) for pos, p in enumerate(pattern)])
            for i in range(16)
        ]
        piece = Piece(piece_id="fallback_16", work_id="fallback", bars=bars)
    return torch.tensor(tok.encode(piece, add_bos=True, add_eos=True), dtype=torch.int16)


def test_overfit_single_16bar_piece(tmp_path: Path):
    cfg = load_config(ROOT / "configs" / "debug_mps.yaml")
    cfg.model.dropout = 0.0  # disable regularization for single-piece memorization sanity check
    cfg.train.max_steps = 150
    cfg.train.warmup_steps = 10
    cfg.train.grad_accum_steps = 1
    cfg.train.micro_batch_size = 8
    cfg.train.eval_interval = 50
    cfg.train.ckpt_interval = 150
    cfg.paths.ckpt_dir = str(tmp_path / "ckpts")
    cfg.paths.log_dir = str(tmp_path / "logs")

    tokens = _load_16bar_snippet()
    train_ds = TokenShardDataset(tokens, seq_len=cfg.model.max_seq_len, random_crop=True, samples_per_epoch=64, bos_prob=0.0)
    val_ds = TokenShardDataset(tokens, seq_len=cfg.model.max_seq_len, random_crop=False)

    torch.manual_seed(cfg.train.seed)
    model = CelloGPT(cfg.model)
    trainer = Trainer(cfg, model, train_ds, val_ds)
    stats = trainer.train(save_checkpoints=True, log_metrics=True)

    assert stats["train_loss"] < 0.15, f"Expected train_loss < 0.15, got {stats['train_loss']:.4f}"
    assert stats["val_loss"] < 0.15, f"Expected val_loss < 0.15, got {stats['val_loss']:.4f}"
    assert (tmp_path / "ckpts" / "latest.pt").exists()
    assert (tmp_path / "ckpts" / "best_val.pt").exists()
    assert (tmp_path / "logs" / "train_metrics.jsonl").exists()

    # Verify seamless resume from latest.pt
    resumed_model = CelloGPT(cfg.model)
    cfg.train.max_steps = 155
    resumed = Trainer(cfg, resumed_model, train_ds, val_ds)
    resumed.resume(tmp_path / "ckpts" / "latest.pt")
    assert resumed.step == 150
    resumed_stats = resumed.train(save_checkpoints=False, log_metrics=False)
    assert resumed_stats["step"] == 155
    assert resumed_stats["train_loss"] < 0.15
