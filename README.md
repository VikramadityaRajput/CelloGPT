# CelloGPT

Solo cello symbolic music generator: a from-scratch decoder-only Transformer (RoPE, RMSNorm, SwiGLU) trained on public-domain solo cello repertoire, with playability-constrained sampling and MusicXML export. See [PRD.md](PRD.md) for the full spec.

## Setup (Phase 0)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Status

- [x] Phase 0 — Repository scaffold & environment
- [x] Phase 1 — Data pipeline & REMI-Cello tokenizer
- [x] Phase 2 — Model architecture & local MPS sanity check
- [ ] Phase 3 — AWS Spot infrastructure & baseline training *(scripts & S3 shards ready; awaiting AWS GPU quota)*
- [x] Phase 4 — Constrained inference, evaluation & MusicXML export
- [ ] Phase 5 — Engraving, recording & portfolio package
