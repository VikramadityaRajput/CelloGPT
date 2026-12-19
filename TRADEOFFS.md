# Engineering Tradeoffs & Design Decisions

Running log of architectural, data, training, and infrastructure decisions for `cello-gpt`, why each choice was made, and what alternatives were rejected.

---

## 1. Data & Curation

### 1.1 No Automated Scraping of IMSLP
- **Decision:** Do not script downloads from IMSLP; use Mutopia + Zenodo PDMX programmatically and provide a manual download checklist ([data/IMSLP_DOWNLOADS.md](data/IMSLP_DOWNLOADS.md)) + OMR wrapper ([scripts/run_omr.py](scripts/run_omr.py)) for IMSLP PDFs.
- **Why:** IMSLP's `robots.txt` explicitly disallows automated access to `/wiki/Special:ImagefromIndex`, `/images/`, and `/imglnks/`, and IMSLP's holdings are primarily scanned PDFs rather than symbolic MIDI/MusicXML. Respecting `robots.txt` avoids IP bans and policy violations.
- **Alternative rejected:** Automated IMSLP crawler + disclaimer-cookie bypass.

### 1.2 License Policy (US Public Domain)
- **Decision:** Include works that are public domain worldwide (composer died > 70 years ago) plus US-public-domain works published before 1931, recording `license` per file in the manifest. Filter PDMX strictly to `subset:no_license_conflict == True` and `subset:deduplicated == True`, and filter out modern film/pop/game composers.
- **Why:** Keeps the dataset legally clean while allowing landmark early-20th-century solo cello works (e.g., Kodály Op. 8, Hindemith Op. 25 No. 3) if added via manual OMR.

### 1.3 Style-Tagged Pre-training Expansion vs. Solo-Only Corpus
- **Decision:** Expand the 67 unaccompanied solo cello pieces (~522K augmented tokens) with ~600 classical chamber cello parts (GM program 42 extracted from 2–5 track classical works in PDMX) and ~100 classical solo violin/viola works shifted into `C2–A5`, prepending an explicit style token (`<STYLE_SOLO>`, `<STYLE_CHAMBER>`, `<STYLE_SOLO_STRING>`) after `<BOS>`.
- **Why:** 522K tokens is far too small for a 25.4M-parameter Transformer (training 5,000 steps at 65K tokens/step would be >600 epochs and severely overfit). Chamber cello parts and solo string works provide ~10M–15M tokens of idiomatic classical harmony, rhythm, and string writing without diluting output quality: at inference we prompt with `<BOS> <STYLE_SOLO>`, and validation remains **100% held-out `<STYLE_SOLO>` works**.
- **Alternative rejected:**
  - *Solo-only 522K tokens:* Severe overfitting and heavy Bach bias.
  - *Mixing ensemble cello parts untagged:* Would bias generation toward accompaniment bass lines and long rests.
  - *Pulling pop/soundtrack/anime MIDI to reach 100M+ tokens:* Degrades idiomatic classical cello style.

### 1.4 Strict `work_id`-Level Train/Val Split
- **Decision:** Group all movements and transpositions by canonical `work_id`, split works before augmentation, and never augment validation pieces.
- **Why:** Prevents data leakage where one movement or transposed copy of a suite appears in both train and val, which would produce misleadingly low validation perplexity.

### 1.5 PDMX `mid.tar.gz` (214 MB) vs. `mxl.tar.gz` (1.9 GB) for Expansion
- **Decision:** Stream `mid.tar.gz` from Zenodo for the multi-track chamber expansion and extract `inst.program == 42` via `pretty_midi`.
- **Why:** ~9× smaller download and ~50× faster parsing than `music21` MusicXML, with exact GM program-number isolation of the cello track.

---

## 2. Tokenization

### 2.1 REMI-Cello Event Stream vs. ABC Notation
- **Decision:** Custom REMI-style discrete event stream (`<BAR>`, `<TS_*>`, `<POS_*>`, `<PITCH_*>`, `<DUR_*>`, `<VEL_*>`, plus 3 `<STYLE_*>` tokens; 115 tokens total, padded to `vocab_size: 128`).
- **Why:** Orthogonal event tokens make finite-state-machine grammar masking, exact C2–A5 range masking, leap penalties, and double-stop caps trivial and exact at the logit level during decoding. Padding the embedding table to 128 aligns cleanly with GPU tensor cores.
- **Alternative rejected:** ABC notation (context-sensitive key signatures/accidentals complicate hard playability constraints).

---

## 3. Model Architecture

### 3.1 Keeping 25.4M Parameters Instead of Shrinking to 15M
- **Decision:** Keep the exact PRD §5.2 layer dimensions (`n_layers=8, n_heads=8, d_model=512, d_ff=1376`), which yields **25,371,136** parameters with SwiGLU's 3 linear projections (`w_gate`, `w_up`, `w_down`), rather than shrinking to match the PRD §1.2 14M–18M estimate.
- **Why:** With the expanded ~10M+ token corpus and AWS GPU credits on a 24GB L4 (`g6.xlarge`), 25.4M trains quickly in `bfloat16` (~20–60 min) and has better capacity for multi-era classical phrasing.
- **Note on `d_ff = 1376`:** 1376 is a multiple of 32 (not 64); kept as specified in the PRD config.

### 3.2 Pre-Norm + RMSNorm + RoPE + SwiGLU + SDPA + Weight Tying
- **Decision:** Modern LLaMA-style decoder-only Transformer with `bias=False` everywhere, `F.scaled_dot_product_attention`, and tied token embedding / LM head weights.
- **Why:** Faster convergence and lower memory than post-norm learned-PE GPT-2; native FlashAttention/SDPA dispatch on CUDA and MPS; non-persistent RoPE buffers keep checkpoints compact; KV-cache supports both single-token decode and multi-token chunked prefill.

---

## 4. Training & AWS Infrastructure

### 4.1 Dedicated IAM User (`cello-gpt-dev`) + EC2 Instance Role (`CelloGPTSpotRole`)
- **Decision:** Create a dedicated IAM user/group (`cello-gpt-dev` under `--profile cellogpt`) separate from other projects, and attach an EC2 IAM Instance Profile (`CelloGPTSpotRole`) to the Spot GPU.
- **Why:** Least-privilege isolation between projects; personal AWS access keys never touch the EC2 instance.

### 4.2 `us-east-2` Spot `g6.xlarge` vs. `us-east-1`
- **Decision:** Prefer `us-east-2` (`g6.xlarge` Spot ~\$0.54–\$0.63/hr) over `us-east-1` (~\$0.70–\$0.76/hr), with `30 GB gp3` (`DeleteOnTermination=true`), `InstanceInitiatedShutdownBehavior=terminate`, and a mandatory `EXIT/ERR/INT/TERM` S3-sync + shutdown trap.
- **Why:** ~25% lower Spot cost for identical NVIDIA L4 24GB hardware, and guaranteed termination on completion or error prevents idle GPU/EBS charges.

### 4.3 Spending Extra Credits on Data Expansion + Two-Stage Fine-Tuning vs. More Steps Alone
- **Decision:** Expand the corpus to 7.55M tokens for Stage-1 pre-training on Spot `g6.xlarge`, then run **Stage-2 unaccompanied solo fine-tuning** (`scripts/finetune_solo.py`) on `SOLO` + `SOLO_STRING` (2.75M tokens, zero `CHAMBER`) followed by pure `SOLO` cello (522K tokens), paired with a progressive consecutive-pitch repetition penalty in `constraints.py`.
- **Empirical Findings:**
  1. **Run 1 (`i-0d1c0953c7fa7c9ae`):** Validation loss bottomed out at **step 500** (~4.3 epochs) with `val_loss = 1.0611` (`val_ppl = 2.889`), then rose monotonically through step 5,250 (`val_ppl = 13.25`). Terminated early (< \$1.00 total).
  2. **Chamber Accompaniment Degeneration:** Inspection of Run 1 MuseScore outputs revealed 12-bar repeated-note *Trommelbass* loops. Root cause: `CHAMBER` quartet accompaniment parts made up **62.0%** of Stage-1 training notes (with a `13.9%` same-pitch repeat rate vs. `6.1%` for solo cello), and random 1024-token crops rarely included the leading `<STYLE_SOLO>` token.
  3. **Stage-2 Solo Fine-Tuning + Repetition Penalty:** Stripping `CHAMBER` parts for Stage-2 fine-tuning improved held-out solo cello perplexity further (`2.889 → 2.861` after Stage 2a → **`2.832`** after Stage 2b, 3m 20s on local MPS) and eliminated repeated-note loops completely (`max_same_pitch_run = 2` across all generated pieces).
