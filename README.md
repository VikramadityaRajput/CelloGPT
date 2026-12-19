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
- [x] Phase 3 — AWS Spot infrastructure & baseline training *(g6.xlarge `us-east-2c`, `val_ppl = 2.889` @ step 500)*
- [x] Phase 4 — Constrained inference, evaluation & MusicXML export
- [ ] Phase 5 — Engraving, recording & portfolio package *(plots & KPI table generated; ready for MuseScore engraving & acoustic cello recording)*
