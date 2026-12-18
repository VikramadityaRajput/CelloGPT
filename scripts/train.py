"""CLI: train CelloGPT from a YAML config, with optional --resume and S3 checkpoint sync.

Usage:
    python scripts/train.py --config configs/debug_mps.yaml
    python scripts/train.py --config configs/train_15m_aws.yaml --resume --s3-bucket <bucket>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cellogpt.config import load_config
from cellogpt.model import CelloGPT
from cellogpt.train import TokenShardDataset, Trainer
from cellogpt.train.s3_sync import S3Sync

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("train")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="Path to YAML config")
    ap.add_argument("--resume", action="store_true", help="Resume from latest.pt (local or S3)")
    ap.add_argument("--s3-bucket", default=None, help="Override S3 bucket name")
    ap.add_argument("--no-s3", action="store_true", help="Disable S3 sync even if enabled in config")
    ap.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.s3_bucket:
        cfg.s3.bucket = args.s3_bucket
        cfg.s3.enabled = True
    if args.no_s3:
        cfg.s3.enabled = False
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps

    s3: S3Sync | None = None
    if cfg.s3.enabled:
        if not cfg.s3.bucket:
            raise SystemExit("S3 is enabled in config, but no bucket was set (--s3-bucket or CELLOGPT_S3_BUCKET).")
        s3 = S3Sync(bucket=cfg.s3.bucket, prefix=cfg.s3.prefix)

    shards_dir = Path(cfg.paths.shards_dir)
    if not (shards_dir / "train.pt").exists() or not (shards_dir / "val.pt").exists():
        if s3 is not None:
            log.info("Shards missing locally; downloading from s3://%s/%s/shards/", s3.bucket, s3.prefix)
            s3.download_shards(shards_dir)
        else:
            raise SystemExit(f"Shards not found in {shards_dir}. Run scripts/prepare_data.py first.")

    train_ds = TokenShardDataset(shards_dir / "train.pt", seq_len=cfg.model.max_seq_len, random_crop=True)
    val_ds = TokenShardDataset(shards_dir / "val.pt", seq_len=cfg.model.max_seq_len, random_crop=False)

    model = CelloGPT(cfg.model)
    log.info(
        "Initialized CelloGPT (%s) with %s parameters | train_tokens=%d | val_tokens=%d",
        cfg.run_name,
        f"{model.num_parameters():,}",
        int(train_ds.tokens.numel()),
        int(val_ds.tokens.numel()),
    )

    on_ckpt = s3.sync_checkpoint_and_logs if s3 is not None else None
    trainer = Trainer(cfg, model, train_ds, val_ds, on_checkpoint=on_ckpt)
    log.info("Training on device=%s, precision=%s", trainer.device, cfg.train.precision)

    if args.resume:
        latest = Path(cfg.paths.ckpt_dir) / "latest.pt"
        if not latest.exists() and s3 is not None:
            s3.download_file("checkpoints/latest.pt", latest, missing_ok=True)
        if latest.exists():
            trainer.resume(latest)
            log.info("Resumed from %s at step=%d (best_val_loss=%.4f)", latest, trainer.step, trainer.best_val_loss)
        else:
            log.info("--resume requested, but no existing latest.pt found; starting from step 0")

    stats = trainer.train(save_checkpoints=True, log_metrics=True)
    log.info(
        "Finished at step=%d | train_loss=%.4f | val_loss=%.4f | val_ppl=%.3f | best_val_loss=%.4f",
        int(stats["step"]),
        stats["train_loss"],
        stats["val_loss"],
        stats["val_ppl"],
        stats["best_val_loss"],
    )


if __name__ == "__main__":
    main()
