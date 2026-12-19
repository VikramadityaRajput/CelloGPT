"""Stage-2 fine-tuning: specialize a pretrained CelloGPT checkpoint on unaccompanied solo repertoire.

Strips out `CHAMBER` ensemble accompaniment parts (which caused Trommelbass repetition) and
fine-tunes in two stages against the same held-out solo-cello validation shard (`val.pt`):
  - Stage 2a: `SOLO` + `SOLO_STRING` (~2.7M tokens of unaccompanied solo strings), lr=8e-5
  - Stage 2b: `SOLO` only (~522K tokens of unaccompanied solo cello), lr=2.5e-5

Usage:
    python scripts/finetune_solo.py --base-ckpt checkpoints/aws_25m/best_val.pt
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch

from cellogpt.config import config_from_dict
from cellogpt.data.schema import Piece
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.model import CelloGPT
from cellogpt.train import TokenShardDataset, Trainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("finetune_solo")


def build_filtered_shard(train_jsonl: Path, allowed_styles: set[str], tok: RemiCelloTokenizer) -> torch.Tensor:
    ids: list[int] = []
    n_pieces = 0
    for line in train_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        p = Piece.from_json(line)
        if p.style in allowed_styles:
            ids.extend(tok.encode(p, add_bos=True, add_eos=True))
            n_pieces += 1
    log.info("Built shard for styles=%s: %d pieces, %d tokens", sorted(allowed_styles), n_pieces, len(ids))
    return torch.tensor(ids, dtype=torch.int16)


def run_stage(
    name: str,
    model: CelloGPT,
    base_cfg_dict: dict,
    train_tokens: torch.Tensor,
    val_ds: TokenShardDataset,
    out_dir: Path,
    log_dir: Path,
    device: str,
    precision: str,
    seq_len: int,
    micro_batch_size: int,
    grad_accum_steps: int,
    lr: float,
    min_lr: float,
    max_steps: int,
    eval_interval: int,
    dropout: float,
) -> Path:
    cfg = config_from_dict(base_cfg_dict)
    cfg.run_name = name
    cfg.model.dropout = dropout
    cfg.train.device = device
    cfg.train.precision = precision
    cfg.train.micro_batch_size = micro_batch_size
    cfg.train.grad_accum_steps = grad_accum_steps
    cfg.train.learning_rate = lr
    cfg.train.min_lr = min_lr
    cfg.train.warmup_steps = max(5, max_steps // 10)
    cfg.train.max_steps = max_steps
    cfg.train.eval_interval = eval_interval
    cfg.train.ckpt_interval = max_steps
    cfg.paths.ckpt_dir = str(out_dir / name)
    cfg.paths.log_dir = str(log_dir / name)

    train_ds = TokenShardDataset(train_tokens, seq_len=seq_len, random_crop=True)
    trainer = Trainer(cfg, model, train_ds, val_ds)
    init_loss, init_ppl = trainer.evaluate()
    log.info("[%s] initial val_loss=%.4f val_ppl=%.3f", name, init_loss, init_ppl)
    trainer.best_val_loss = init_loss
    trainer.save_checkpoint(Path(cfg.paths.ckpt_dir) / "best_val.pt")

    stats = trainer.train(save_checkpoints=True, log_metrics=True)
    log.info(
        "[%s] done step=%d | train_loss=%.4f | val_loss=%.4f | val_ppl=%.3f | best_val_loss=%.4f",
        name,
        int(stats["step"]),
        stats["train_loss"],
        stats["val_loss"],
        stats["val_ppl"],
        stats["best_val_loss"],
    )
    return Path(cfg.paths.ckpt_dir) / "best_val.pt"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ckpt", type=Path, default=Path("checkpoints/aws_25m/best_val.pt"))
    ap.add_argument("--train-jsonl", type=Path, default=Path("data/processed/train.jsonl"))
    ap.add_argument("--val-shard", type=Path, default=Path("data/shards/val.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/solo_ft"))
    ap.add_argument("--log-dir", type=Path, default=Path("logs/solo_ft"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--precision", default="bfloat16", choices=["float32", "bfloat16"])
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=4)
    ap.add_argument("--stage2a-steps", type=int, default=100)
    ap.add_argument("--stage2b-steps", type=int, default=40)
    args = ap.parse_args()

    tok = RemiCelloTokenizer()
    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    base_cfg_dict = ckpt["config"]
    cfg = config_from_dict(base_cfg_dict)

    model = CelloGPT(cfg.model)
    model.load_state_dict(ckpt["model_state_dict"])
    log.info("Loaded base checkpoint %s (%s params)", args.base_ckpt, f"{model.num_parameters():,}")

    val_ds = TokenShardDataset(args.val_shard, seq_len=cfg.model.max_seq_len, random_crop=False)

    # Stage 2a: SOLO + SOLO_STRING (all unaccompanied solo string repertoire, zero CHAMBER)
    solo_str_tokens = build_filtered_shard(args.train_jsonl, {"SOLO", "SOLO_STRING"}, tok)
    best_2a = run_stage(
        name="stage2a_solo_strings",
        model=model,
        base_cfg_dict=base_cfg_dict,
        train_tokens=solo_str_tokens,
        val_ds=val_ds,
        out_dir=args.out_dir,
        log_dir=args.log_dir,
        device=args.device,
        precision=args.precision,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=8e-5,
        min_lr=1e-5,
        max_steps=args.stage2a_steps,
        eval_interval=20,
        dropout=0.20,
    )

    # Reload best Stage 2a weights for Stage 2b pure SOLO cello polish
    ckpt_2a = torch.load(best_2a, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt_2a["model_state_dict"])

    solo_only_tokens = build_filtered_shard(args.train_jsonl, {"SOLO"}, tok)
    best_2b = run_stage(
        name="stage2b_solo_cello",
        model=model,
        base_cfg_dict=base_cfg_dict,
        train_tokens=solo_only_tokens,
        val_ds=val_ds,
        out_dir=args.out_dir,
        log_dir=args.log_dir,
        device=args.device,
        precision=args.precision,
        seq_len=args.seq_len,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=2.5e-5,
        min_lr=5e-6,
        max_steps=args.stage2b_steps,
        eval_interval=10,
        dropout=0.25,
    )
    log.info("Stage-2 fine-tuning complete! Best checkpoints: %s and %s", best_2a, best_2b)


if __name__ == "__main__":
    main()
