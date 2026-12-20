"""CLI: ingest -> deduplicate -> piece-level split -> augment (train only) -> tokenize.

Reads all `data/raw/manifest_*.jsonl` files (e.g. manifest_symbolic.jsonl and, once OMR
has been run on manual IMSLP PDFs, manifest_omr.jsonl), then writes:
  - data/processed/train.jsonl
  - data/processed/val.jsonl
  - data/processed/stats.json
  - data/shards/train.pt   (1D torch.int16 tensor of concatenated token IDs)
  - data/shards/val.pt     (1D torch.int16 tensor of concatenated token IDs)
  - data/shards/vocab.json

Usage:
    python scripts/prepare_data.py [--val-frac 0.10] [--max-shift 6] [--seed 1337]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import torch

from cellogpt.data.augment import augment
from cellogpt.data.ingest import IngestError, content_hash, ingest_file
from cellogpt.data.schema import MAX_PITCH, MIN_PITCH, Piece
from cellogpt.data.split import split_by_work
from cellogpt.data.tokenizer import RemiCelloTokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SHARDS = ROOT / "data" / "shards"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("prepare_data")


def load_manifests(raw_dir: Path) -> list[dict]:
    records: list[dict] = []
    for path in sorted(raw_dir.glob("manifest_*.jsonl")):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def save_jsonl(pieces: list[Piece], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in pieces:
            f.write(p.to_json() + "\n")


def pack_shard(pieces: list[Piece], tok: RemiCelloTokenizer) -> tuple[torch.Tensor, list[int]]:
    ids: list[int] = []
    lengths: list[int] = []
    for p in pieces:
        seq = tok.encode(p, add_bos=True, add_eos=True)
        ids.extend(seq)
        lengths.append(len(seq))
    return torch.tensor(ids, dtype=torch.int16), lengths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW)
    ap.add_argument("--processed-dir", type=Path, default=PROCESSED)
    ap.add_argument("--shards-dir", type=Path, default=SHARDS)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--max-shift", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--exclude-styles", nargs="*", default=[], help="Styles to drop (e.g. CHAMBER)")
    args = ap.parse_args()

    records = load_manifests(args.raw_dir)
    if args.exclude_styles:
        excl = set(args.exclude_styles)
        records = [r for r in records if r.get("style", "SOLO") not in excl]
    if not records:
        raise SystemExit(f"No manifest_*.jsonl records found in {args.raw_dir}. Run scripts/fetch_data.py first.")
    # Process SOLO records first so dedup always preserves SOLO over CHAMBER/SOLO_STRING duplicates
    records.sort(key=lambda r: (0 if r.get("style", "SOLO") == "SOLO" else 1))

    # 1. Ingest & deduplicate
    pieces: list[Piece] = []
    seen_hashes: dict[str, str] = {}
    skipped: list[dict] = []
    for idx, rec in enumerate(records):
        rel_path = rec["path"]
        file_path = ROOT / rel_path
        if not file_path.exists():
            skipped.append({"path": rel_path, "reason": "missing"})
            continue
        piece_id = f"{rec['source']}_{idx:04d}_{file_path.stem}"
        try:
            piece = ingest_file(
                file_path,
                piece_id=piece_id,
                work_id=rec["work_id"],
                target_program=rec.get("target_program"),
                composer=rec.get("composer", ""),
                title=rec.get("title", ""),
                source=rec.get("source", ""),
                license=rec.get("license", ""),
                style=rec.get("style", "SOLO"),
            )
        except (IngestError, Exception) as exc:
            skipped.append({"path": rel_path, "reason": str(exc)})
            continue

        h = content_hash(piece)
        if h in seen_hashes:
            skipped.append({"path": rel_path, "reason": f"duplicate of {seen_hashes[h]}"})
            continue
        seen_hashes[h] = piece.piece_id
        pieces.append(piece)

    log.info("Ingested %d unique pieces (%d skipped)", len(pieces), len(skipped))
    if skipped:
        for s in skipped[:15]:
            log.info("  skipped %s: %s", s["path"], s["reason"])
        if len(skipped) > 15:
            log.info("  ... and %d more skipped", len(skipped) - 15)

    # 2. Strict piece-level (work_id) split — validation is 100% held-out SOLO cello works
    solo_pieces = [p for p in pieces if p.style == "SOLO"]
    extra_pieces = [p for p in pieces if p.style != "SOLO"]
    train_solo, val_pieces = split_by_work(solo_pieces, val_frac=args.val_frac, seed=args.seed)
    val_works = {p.work_id for p in val_pieces}
    # Guard against any extra piece sharing a work_id with a validation work
    extra_train = [p for p in extra_pieces if p.work_id not in val_works]
    train_raw = train_solo + extra_train
    train_works = {p.work_id for p in train_raw}
    assert not (train_works & val_works), "work_id leakage detected!"

    # 3. Key transposition augmentation (train ONLY)
    train_aug = augment(train_raw, max_shift=args.max_shift)

    # Verify pitch bounds across all train_aug and val pieces
    for split_name, split_pieces in (("train_aug", train_aug), ("val", val_pieces)):
        for p in split_pieces:
            ps = p.pitches()
            if ps and (min(ps) < MIN_PITCH or max(ps) > MAX_PITCH):
                raise RuntimeError(f"Out-of-range pitch in {split_name} piece {p.piece_id}: [{min(ps)}, {max(ps)}]")

    # 4. Save processed JSONL
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_aug, args.processed_dir / "train.jsonl")
    save_jsonl(val_pieces, args.processed_dir / "val.jsonl")

    # 5. Tokenize & save shards
    tok = RemiCelloTokenizer()
    train_tensor, train_lens = pack_shard(train_aug, tok)
    val_tensor, val_lens = pack_shard(val_pieces, tok)

    args.shards_dir.mkdir(parents=True, exist_ok=True)
    torch.save(train_tensor, args.shards_dir / "train.pt")
    torch.save(val_tensor, args.shards_dir / "val.pt")
    tok.save(args.shards_dir / "vocab.json")

    stats = {
        "vocab_size": len(tok),
        "n_manifest_records": len(records),
        "n_ingested": len(pieces),
        "n_skipped": len(skipped),
        "n_works_train": len(train_works),
        "n_works_val": len(val_works),
        "work_id_overlap": len(train_works & val_works),
        "n_pieces_train_raw": len(train_raw),
        "n_pieces_train_aug": len(train_aug),
        "n_pieces_val": len(val_pieces),
        "n_tokens_train": int(train_tensor.numel()),
        "n_tokens_val": int(val_tensor.numel()),
        "sources": dict(Counter(p.source for p in pieces)),
        "val_work_ids": sorted(val_works),
        "skipped": skipped,
    }
    (args.processed_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    log.info(
        "Split: %d train works (%d raw -> %d aug pieces, %d tokens) | %d val works (%d pieces, %d tokens)",
        len(train_works),
        len(train_raw),
        len(train_aug),
        int(train_tensor.numel()),
        len(val_works),
        len(val_pieces),
        int(val_tensor.numel()),
    )
    log.info("Val works: %s", sorted(val_works))
    log.info("Saved shards -> %s", args.shards_dir)


if __name__ == "__main__":
    main()
