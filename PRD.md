# Product Requirements Document (PRD): Solo Cello Symbolic Music Generator

**Project Codename:** `cello-gpt`  
**Version:** 1.0  
**Target Environment:** macOS (Apple Silicon MPS) for prototyping/debugging; AWS EC2 Spot (`g6.xlarge` / `g5.xlarge`) + S3 for training  
**Primary Stack:** Python 3.12, PyTorch 2.x, `music21`, `mido`/`pretty_midi`, `pytest`, `boto3`  
**Agent Usage Note:** Execute sequentially from **Phase 0 → Phase 5**. Do not scaffold future phases or add web-app boilerplate until the current phase's Definition of Done (DoD) passes.

---

## 1. Project Overview & Success Criteria

### 1.1 Objective
Build a decoder-only Transformer (GPT-style) from scratch in PyTorch to generate idiomatic, unaccompanied solo cello music. Outputs are constrained for physical playability, exported to MusicXML via `music21`, engraved in MuseScore, performed and recorded on acoustic cello, and embedded with a technical breakdown on a personal portfolio website.

### 1.2 Quantitative KPIs
| Metric | Target | Measurement Method |
| :--- | :--- | :--- |
| **Model Scale** | 14M–18M parameters (baseline) | `sum(p.numel() for p in model.parameters())` |
| **Validation Perplexity** | `< 8.0` (on held-out pieces) | Evaluated over non-overlapping val chunks at final checkpoint |
| **Out-of-Range Rate** | `0.0%` post-filter (`< 2.0%` raw) | `%` of emitted pitches outside MIDI `[36, 81]` (C2–A5) |
| **Rhythm Validity Rate** | `≥ 98.0%` | `%` of generated measures summing to exact time signature duration |
| **Pitch-Class Entropy** | Within `±15%` of validation corpus | Shannon entropy over 12 pitch classes |
| **Interval Jump Distribution** | `≥ 85%` of melodic steps `≤ 7` semitones (P5) | Pairwise absolute semitone delta on monophonic melody line |
| **Total AWS Compute Cost** | `< $25` | AWS Budgets / Cost Explorer (Spot instances + S3 storage) |
| **Portfolio Deliverable** | 1 playable, engraved piece (16–32 bars) | `.musicxml`, `.pdf`, `.mp3`/`.wav` recording, evaluation plots |

### 1.3 Non-Goals
- Multi-instrument / polyphonic orchestral generation (strictly solo cello).
- Audio-domain synthesis (no WaveNet, EnCodec, or diffusion audio generation).
- Full-stack web application or live inference API hosted on AWS.
- Training on copyrighted commercial recordings or scraping paywalled sheet music.

---

## 2. System Architecture & Data Flow

```text
[Raw Public-Domain MIDI / MusicXML]
  (Bach Cello Suites, Classical/Romantic Etudes, Monophonic String Works)
                 │
                 ▼
┌─────────────────────────────────┐
│ 1. Data Preprocessing & Split   │
│  - Deduplicate & normalize      │
│  - Strict piece-level train/val │
│  - Filter/clamp to C2–A5 (36–81)│
│  - Quantize to 16th-note grid   │
│  - Key transposition augment    │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 2. REMI-Cello Tokenizer         │
│  - Deterministic event stream   │
│  - Compact vocab (~260 tokens)  │
│  - Save packed .bin / .pt shards│
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐     ┌─────────────────────────────┐
│ 3. PyTorch Decoder-Only GPT     │◄────┤ AWS S3 Sync & Checkpointing │
│  - RoPE, RMSNorm, SwiGLU        │────►│  - Datasets & shards        │
│  - Causal Flash/SDPA attention  │     │  - Periodic checkpoints     │
│  - Local MPS (debug) /          │     │  - Auto-shutdown trap       │
│    AWS Spot GPU (train)         │     └─────────────────────────────┘
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 4. Constrained Sampler          │
│  - Seed motif prompt            │
│  - KV-cache autoregressive gen  │
│  - Temp / Top-k / Top-p         │
│  - Hard C2–A5 mask + leap pen.  │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ 5. Export & Portfolio Assets    │
│  - Token stream -> music21      │
│  - .musicxml -> MuseScore PDF   │
│  - Quantitative eval report     │
│  - Acoustic cello recording     │
└─────────────────────────────────┘
```

---

## 3. Repository Structure

```text
cello-gpt/
├── PRD.md
├── pyproject.toml                 # Python 3.12, pinned dependencies
├── README.md
├── configs/
│   ├── debug_mps.yaml             # ~1.5M param config for local MacBook Pro MPS
│   └── train_15m_aws.yaml         # ~15M param baseline for AWS Spot GPU
├── data/
│   ├── raw/                       # Gitignored: downloaded MIDI/MusicXML sources
│   ├── processed/                 # Gitignored: cleaned, transposed, piece-split JSONL
│   └── shards/                    # Gitignored: tokenized train.pt, val.pt, vocab.json
├── src/
│   └── cellogpt/
│       ├── __init__.py
│       ├── config.py              # Dataclass config loader (YAML -> typed config)
│       ├── data/
│       │   ├── __init__.py
│       │   ├── ingest.py          # Parse raw MIDI/MusicXML, deduplicate, filter
│       │   ├── split.py           # Strict piece-level train/val split (zero leakage)
│       │   ├── augment.py         # Key transposition keeping notes in C2–A5
│       │   └── tokenizer.py       # REMI-Cello encode/decode + vocab definition
│       ├── model/
│       │   ├── __init__.py
│       │   ├── layers.py          # RMSNorm, RoPE, SwiGLU, CausalSelfAttention
│       │   └── transformer.py     # CelloGPT model, KV-cache support, weight tying
│       ├── train/
│       │   ├── __init__.py
│       │   ├── dataset.py         # Memory-mapped/chunked PyTorch Dataset
│       │   ├── trainer.py         # Training loop, AMP, grad accum, cosine LR, ckpt
│       │   └── s3_sync.py         # boto3 upload/download for checkpoints & shards
│       ├── generate/
│       │   ├── __init__.py
│       │   ├── constraints.py     # Range masking (C2–A5), leap penalty, bar state
│       │   ├── sampler.py         # KV-cached sampling (temp, top-k, top-p)
│       │   └── export_xml.py      # Token stream -> music21 Score -> .musicxml
│       └── eval/
│           ├── __init__.py
│           └── metrics.py         # PPL, OOR rate, entropy, rhythm & interval stats
├── scripts/
│   ├── prepare_data.py            # CLI: ingest -> split -> augment -> tokenize
│   ├── train.py                   # CLI: train using --config YAML
│   ├── generate.py                # CLI: prompt -> constrained sample -> .musicxml
│   ├── evaluate.py                # CLI: evaluate checkpoint on val set + samples
│   └── aws/
│       ├── launch_spot.sh         # User-data / Spot launch helper
│       ├── run_train_job.sh       # Sync S3 -> train -> upload ckpts -> poweroff
│       └── shutdown_trap.sh       # EXIT/ERR trap: final S3 sync + sudo shutdown -h now
├── tests/
│   ├── test_tokenizer.py          # Round-trip encode/decode fidelity
│   ├── test_model.py              # Causal masking invariance, shape checks
│   ├── test_kv_cache.py           # KV-cache logits == full forward pass logits
│   ├── test_constraints.py        # C2–A5 hard mask, leap penalty logic
│   └── test_overfit.py            # 1-piece overfit sanity test (loss -> <0.1)
└── outputs/                       # Gitignored: generated .musicxml, .mid, eval JSON
```

---

## 4. Data Pipeline & Tokenization Spec

### 4.1 Tokenization Choice: REMI-Cello (Committed Primary Schema)
**Decision:** Commit to a custom **REMI-style (Revamped MIDI)** discrete event vocabulary rather than ABC notation.
- **Rationale:** REMI explicitly encodes bar boundaries, metric grid positions, pitch, duration, and velocity/articulation as orthogonal tokens. This makes hard logit masking (e.g., blocking out-of-range `PITCH_*` tokens outside `C2–A5` or forcing valid `BAR` transitions) trivial, exact, and zero-overhead during sampling. ABC notation relies on context-sensitive key signatures and accidentals, complicating constrained decoding.

### 4.2 Dataset Curation Sources (Public Domain)
1. **J.S. Bach — 6 Cello Suites (BWV 1007–1012):** Core stylistic anchor (via Mutopia Project / OpenScore / `music21` corpus).
2. **Solo String / Cello Etudes & Sonatas (Public Domain MIDI/MusicXML):** Duport, Popper, Dotzauer, Reger, and Kodály-style monophonic/double-stop excerpts from Mutopia / MuseScore public-domain archives.
3. **Fallback / Pre-training Expansion (Optional):** Monophonic classical melody corpora (e.g., Bach chorale bass lines extracted as monophonic parts, Essen folk song collection transposed to C2–A5) strictly tagged with `<STYLE_BASS>` / `<STYLE_CELLO>` if solo cello token count `< 200K`.

### 4.3 Preprocessing & Zero-Leakage Split Rules
- **Piece-Level Split:** Group all movements/files belonging to a single work under a unique `work_id`. Split `90%` train / `10%` validation **by `work_id`**. Never split by bar, measure, or sliding window.
- **Polyphony Handling:** Solo cello is predominantly monophonic with occasional 2-note double stops (rarely 3–4 note rolled chords). Collapse simultaneous notes exceeding 2 voices by keeping the lowest and highest playable notes (or top melodic line if interval > 12 semitones unless valid open-string chord).
- **Quantization:** Snap note onsets and durations to a **16th-note grid** (`4 steps per quarter note`, `16 steps per 4/4 bar`).
- **Key Transposition Augmentation (Train Set ONLY):** For each training piece, compute `[min_pitch, max_pitch]`. Shift by all semitone offsets `k ∈ [-6, +6]` such that `min_pitch + k >= 36 (C2)` and `max_pitch + k <= 81 (A5)`. Never augment the validation set.

### 4.4 Exact Token Vocabulary (~260 Tokens)
| Category | Token Format | Range / Count | Notes |
| :--- | :--- | :--- | :--- |
| **Special** | `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>` | 4 | Standard sequence control |
| **Structure** | `<BAR>` | 1 | Start of measure |
| **Time Sig** | `<TS_4_4>`, `<TS_3_4>`, `<TS_2_4>`, `<TS_6_8>`, `<TS_3_8>` | 5 | Explicit meter context |
| **Position** | `<POS_0>` … `<POS_15>` | 16 | 16th-note onset position within bar |
| **Pitch** | `<PITCH_36>` … `<PITCH_81>` | 46 | Exact C2 (MIDI 36) to A5 (MIDI 81) |
| **Duration** | `<DUR_1>` … `<DUR_32>` | 32 | Duration in 16th-note steps (1 = 16th, 16 = whole, 32 = tied 2 bars) |
| **Velocity** | `<VEL_0>` … `<VEL_7>` | 8 | 8 quantized dynamic bins (`pp` to `ff`) |
| **Total** | | **~112 core tokens** | Reserve up to 128/256 for clean tensor-core alignment |

---

## 5. Model Architecture & Training Spec

### 5.1 Architecture (From Scratch in PyTorch)
- **Backbone:** Pre-norm Decoder-Only Transformer.
- **Normalization:** `RMSNorm` (`eps=1e-6`).
- **Positional Encoding:** **Rotary Positional Embeddings (RoPE)** applied to Query/Key projections (base `theta=10000.0`).
- **Feed-Forward Network:** **SwiGLU** (`W_down(SiLU(W_gate(x)) * W_up(x))`).
- **Attention:** Scaled Dot-Product Attention (`F.scaled_dot_product_attention(..., is_causal=True)`) for FlashAttention/SDPA kernel dispatch on CUDA and optimal perf on MPS.
- **Weight Tying:** Tie `token_embedding.weight` and `lm_head.weight`.
- **Bias:** `bias=False` in all linear and norm layers.

### 5.2 Hyperparameter Configurations
| Parameter | `debug_mps.yaml` (Local Mac) | `train_15m_aws.yaml` (AWS Spot) |
| :--- | :--- | :--- |
| `vocab_size` | `128` | `128` |
| `max_seq_len` | `512` | `1024` |
| `n_layers` | `4` | `8` |
| `n_heads` | `4` | `8` |
| `d_model` | `192` | `512` |
| `d_ff` (SwiGLU hidden) | `512` | `1344` (`~8/3 * d_model`, mult of 64) |
| `dropout` | `0.1` | `0.15` |
| **Approx. Parameters** | **~1.5M** | **~15.2M** |
| `micro_batch_size` | `8` | `16` |
| `grad_accum_steps` | `2` | `4` (effective batch = 64 seqs / 65K tokens) |
| `precision` | `float32` / `bfloat16` (if supported) | `bfloat16` (AMP on L4/A10G) |
| `learning_rate` (max) | `6e-4` | `4e-4` |
| `min_lr` | `6e-5` | `4e-5` |
| `weight_decay` | `0.1` | `0.1` |
| `warmup_steps` | `50` | `200` |
| `max_steps` | `500` | `5000` (early stop on val PPL plateau) |
| `grad_clip` | `1.0` | `1.0` |
| `eval_interval` | `100` | `250` |
| `ckpt_interval` | `250` | `250` (sync to S3 immediately) |

### 5.3 Optimizer & LR Schedule
- **Optimizer:** `AdamW` (`betas=(0.9, 0.95)`, `eps=1e-8`, fused=True on CUDA).
- **Schedule:** Linear warmup for `warmup_steps`, followed by cosine decay to `min_lr`.
- **Checkpointing:** Save dict containing `model_state_dict`, `optimizer_state_dict`, `step`, `best_val_loss`, and `config`. Resume seamlessly from latest S3 checkpoint after Spot interruption.

---

## 6. AWS Infrastructure & Cost-Guardrails

### 6.1 S3 Bucket Layout
```text
s3://<bucket-name>/cello-gpt/
├── shards/
│   ├── train.pt
│   ├── val.pt
│   └── vocab.json
├── checkpoints/
│   ├── latest.pt
│   └── best_val.pt
├── logs/
│   └── train_metrics.jsonl
└── outputs/
    └── generated_samples/
```

### 6.2 Compute & Instance Selection
- **Target Instance:** EC2 **Spot** `g6.xlarge` (1x NVIDIA L4, 24GB VRAM, ~$0.30–$0.40/hr Spot) or `g5.xlarge` (1x A10G, 24GB VRAM).
- **Storage:** Minimal `30 GB gp3` EBS root volume (delete on termination enabled). All durable artifacts live in S3.
- **Region:** `us-east-1` or `us-east-2` (lowest Spot interruption rates / best quota availability).

### 6.3 Spot Launch, Checkpointing & Auto-Shutdown Workflow
1. **Budget Alarms:** Configure AWS Budgets with email alerts at **$10** (warning) and **$25** (hard stop reminder).
2. **Pre-flight:** Upload `shards/` from MacBook to S3 using `aws s3 sync`.
3. **Training Wrapper (`scripts/aws/run_train_job.sh`):**
   - Pull `shards/` and optional `checkpoints/latest.pt` from S3.
   - Launch `python scripts/train.py --config configs/train_15m_aws.yaml --resume`.
   - Every `ckpt_interval` steps, upload `latest.pt` and `train_metrics.jsonl` to S3 asynchronously/safely.
4. **Mandatory Shutdown Trap (`scripts/aws/shutdown_trap.sh`):**
   ```bash
   trap 'echo "Exiting: syncing logs/checkpoints to S3 and shutting down..."; \
         aws s3 sync checkpoints/ s3://$BUCKET/cello-gpt/checkpoints/ || true; \
         aws s3 cp logs/train_metrics.jsonl s3://$BUCKET/cello-gpt/logs/ || true; \
         sudo shutdown -h now' EXIT ERR INT TERM
   ```
5. **Post-run:** Download `best_val.pt` locally to MacBook Pro for inference, filtering, and MusicXML export.

---

## 7. Inference, Playability Constraints & Sheet Music Export

### 7.1 Autoregressive Sampling Pipeline
- **Prompting:** Seed with a short opening motif (e.g., `<BOS> <TS_4_4> <BAR> <POS_0> <PITCH_48> <DUR_2> ...` for a C-major/D-minor opening arpeggio).
- **Decoding Controls:** Support `--temperature` (default `0.9`), `--top_k` (default `40`), `--top_p` (default `0.92`), `--max_bars` (default `32`).
- **KV-Cache:** Maintain per-layer `(K, V)` cache tensors during token-by-token generation to avoid quadratic recomputation.

### 7.2 Playability Constraints (Domain-Specific Engineering Hook)
Applied directly to raw logits prior to softmax during sampling:
1. **Grammar Masking (Finite State Machine):** Enforce valid REMI token transitions (`BAR -> TS or POS`, `POS -> PITCH`, `PITCH -> DUR`, `DUR -> VEL or POS or BAR or PITCH(double-stop)`).
2. **Hard Range Masking:** Set logits for any pitch token outside MIDI `[36, 81]` (`C2–A5`) to `-inf`.
3. **Interval Leap Penalty:** Track `last_pitch`. For candidate pitch `p`, if `|p - last_pitch| > 12` semitones (1 octave), subtract `leap_penalty` (default `2.5`); if `|p - last_pitch| > 19`, subtract `6.0` (unless `p` is an open string: `36, 43, 50, 57`).
4. **Double-Stop Cap:** Allow at most 2 simultaneous pitches at the same `<POS_k>`. If a 2nd pitch is emitted at the same onset, penalize intervals `> 16` semitones unless one note is an open string.

### 7.3 MusicXML Export (`music21`)
- Convert decoded token events into a `music21.stream.Score` with:
  - Instrument assigned to `music21.instrument.Violoncello()`.
  - Explicit **Bass Clef** (`Clef.Bass`) with automatic Tenor/Treble clef suggestions or clean single-clef formatting for MuseScore import.
  - Key signature estimation via `score.analyze('key')`.
  - Exact measure duration checks; pad final partial measure with a rest to satisfy `measure.isFull`.
- Export to `outputs/<run_name>.musicxml`. Open in MuseScore for final bowing/slur engraving and PDF export.

---

## 8. Testing & Evaluation Suite

All tests live in `tests/` and must pass via `pytest` on local Apple Silicon (`cpu` or `mps`) before launching AWS training.

| Test File | Assertion / Invariant |
| :--- | :--- |
| `tests/test_tokenizer.py` | **Round-trip integrity:** `decode(encode(score))` preserves exact pitch set, bar count, and quantized onset positions within 0-step drift. |
| `tests/test_model.py` | **Causal masking:** Modifying tokens at indices `> t` produces zero change (`atol=1e-5`) in output logits at positions `<= t`. |
| `tests/test_kv_cache.py` | **KV-cache equivalence:** Logits generated sequentially with `use_cache=True` match full parallel forward pass logits (`atol=1e-4`). |
| `tests/test_constraints.py` | **Playability filter:** Assert `P(out_of_range) == 0.0`, valid FSM transitions only, and leap penalty strictly lowers probability of jumps `> 12` semitones. |
| `tests/test_overfit.py` | **1-piece sanity check:** Training `debug_mps.yaml` on a single 16-bar Bach snippet drives training loss below `0.15` within 150 steps. |

---

## 9. Phased Execution Plan (Milestones)

### Phase 0: Repository Scaffold & Environment
- **Deliverables:** `pyproject.toml`, directory tree, `src/cellogpt/config.py`, `configs/debug_mps.yaml`, `configs/train_15m_aws.yaml`.
- **Definition of Done:**
  - [ ] Python 3.12 virtualenv created and packages installed (`torch`, `music21`, `mido`, `pyyaml`, `pytest`, `boto3`).
  - [ ] `pytest --version` works and `torch.backends.mps.is_available()` returns `True` locally.

### Phase 1: Data Pipeline & REMI-Cello Tokenizer
- **Deliverables:** `ingest.py`, `split.py`, `augment.py`, `tokenizer.py`, `scripts/prepare_data.py`, `tests/test_tokenizer.py`.
- **Definition of Done:**
  - [ ] Raw public-domain solo cello MIDIs parsed into `data/processed/`.
  - [ ] Piece-level split verified: zero `work_id` overlap between `train` and `val`.
  - [ ] Key transposition verified: zero augmented notes outside MIDI `[36, 81]`.
  - [ ] `train.pt`, `val.pt`, and `vocab.json` saved to `data/shards/`.
  - [ ] `pytest tests/test_tokenizer.py` passes.

### Phase 2: Model Architecture & Local MPS Sanity Check
- **Deliverables:** `layers.py`, `transformer.py`, `dataset.py`, `trainer.py`, `tests/test_model.py`, `tests/test_kv_cache.py`, `tests/test_overfit.py`.
- **Definition of Done:**
  - [ ] Model instantiates cleanly for both `debug_mps.yaml` (~1.5M) and `train_15m_aws.yaml` (~15M).
  - [ ] `pytest tests/test_model.py tests/test_kv_cache.py tests/test_overfit.py` all pass.
  - [ ] 1-piece overfit sanity test reaches loss `< 0.15`.

### Phase 3: AWS Spot Infrastructure & Baseline Training
- **Deliverables:** `s3_sync.py`, `scripts/train.py`, `scripts/aws/*`.
- **Definition of Done:**
  - [ ] S3 bucket created and `shards/` uploaded.
  - [ ] AWS Budget alarm configured at `$10` and `$25`.
  - [ ] Spot `g6.xlarge` run completes (or resumes cleanly from S3 checkpoint after test interruption).
  - [ ] `best_val.pt` achieves validation perplexity `< 8.0` and is downloaded to local machine.
  - [ ] Auto-shutdown trap verified (instance terminated, no orphan EBS/GPU running).

### Phase 4: Constrained Inference, Evaluation & MusicXML Export
- **Deliverables:** `constraints.py`, `sampler.py`, `export_xml.py`, `metrics.py`, `scripts/generate.py`, `scripts/evaluate.py`, `tests/test_constraints.py`.
- **Definition of Done:**
  - [ ] `pytest tests/test_constraints.py` passes.
  - [ ] Quantitative evaluation JSON generated comparing baseline raw vs. constrained samples.
  - [ ] At least 3 candidate pieces (16–32 bars) exported to `.musicxml` and opened cleanly in MuseScore with zero import errors.

### Phase 5: Engraving, Acoustic Recording & Portfolio Package
- **Deliverables:** Selected piece PDF, audio recording (`.wav`/`.mp3`), technical breakdown assets (loss curve PNG, interval distribution plot PNG, before/after constraint metrics table).
- **Definition of Done:**
  - [ ] One generated piece engraved in MuseScore with bowings, slurs, and dynamics.
  - [ ] Acoustic solo cello performance recorded and exported.
  - [ ] Evaluation plots + audio + PDF ready to embed on personal portfolio website.

---

## 10. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| **Data scarcity (limited solo cello MIDI)** | High (overfitting / repetitive phrasing) | Use key-transposition augmentation (`±6` semitones constrained to C2–A5), higher dropout (`0.15`), and optionally include monophonic Bach bass lines tagged separately. |
| **Rhythmic drift / incomplete bars** | Medium (unplayable / broken MusicXML) | Explicit `<BAR>` and `<POS_k>` tokens in REMI-Cello + FSM grammar masking during sampling + `music21` bar-fill validation. |
| **Unplayable double stops / awkward leaps** | Medium (unperformable on cello) | Enforce C2–A5 hard logit mask, octave+ leap penalty with open-string exceptions (`C2, G2, D3, A3`), and max 2 concurrent pitches at any onset. |
| **AWS Spot interruption or runaway bill** | High (lost credits / lost run) | Upload checkpoint every 250 steps to S3, design `train.py --resume` to recover seamlessly, enforce `EXIT/ERR` auto-shutdown trap, and set `$10`/`$25` AWS Budget alarms. |
| **Train/val data leakage** | High (misleadingly low PPL) | Group by canonical `work_id` prior to splitting and never apply transposition augmentation to the validation set. |