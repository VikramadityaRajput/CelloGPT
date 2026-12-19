"""Generate Phase 5 portfolio technical breakdown assets (PRD §9):

  1. loss_curve.png              - Training & validation loss + validation perplexity over steps
  2. interval_distribution.png   - Melodic interval jump distribution (Val Corpus vs. Raw vs. Constrained)
  3. constraint_metrics_table.md - Markdown comparison table of PRD §1.2 KPIs

Usage:
    python scripts/plot_portfolio.py \
      --metrics logs/train_metrics.jsonl \
      --eval-report outputs/eval_report.json \
      --out-dir outputs/portfolio
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_curve(metrics_path: Path, out_path: Path) -> None:
    rows = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
    if not rows:
        raise ValueError(f"No rows in {metrics_path}")

    steps = [r["step"] for r in rows]
    train_loss = [r["train_loss"] for r in rows]
    val_loss = [r["val_loss"] for r in rows if r.get("val_loss") is not None]
    val_steps = [r["step"] for r in rows if r.get("val_loss") is not None]
    val_ppl = [r["val_ppl"] for r in rows if r.get("val_ppl") is not None]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
    fig.patch.set_facecolor("white")

    ax1.plot(steps, train_loss, label="Train Loss", color="#2563eb", linewidth=2.0)
    if val_loss:
        ax1.plot(val_steps, val_loss, label="Val Loss (Solo Cello)", color="#dc2626", linewidth=2.0, marker="o", markersize=3)
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Loss (nats)")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False)

    if val_ppl:
        ax2.plot(val_steps, val_ppl, label="Val Perplexity", color="#059669", linewidth=2.0, marker="o", markersize=3)
        ax2.axhline(8.0, color="#6b7280", linestyle="--", linewidth=1.2, label="PRD Target (< 8.0)")
        best_idx = int(np.argmin(val_ppl))
        ax2.annotate(
            f"Best: {val_ppl[best_idx]:.2f} @ {val_steps[best_idx]}",
            xy=(val_steps[best_idx], val_ppl[best_idx]),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#065f46",
            fontweight="bold",
        )
    ax2.set_title("Held-Out Solo Cello Perplexity")
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Perplexity")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_interval_distribution(report: dict, out_path: Path, max_interval: int = 16) -> None:
    def norm_hist(hist: dict[str, int]) -> np.ndarray:
        arr = np.zeros(max_interval + 1, dtype=float)
        for k, v in hist.items():
            idx = min(int(k), max_interval)
            arr[idx] += v
        total = arr.sum()
        return (100.0 * arr / total) if total > 0 else arr

    val_p = norm_hist(report["val_corpus"]["interval_hist"])
    raw_p = norm_hist(report["raw_samples"]["interval_hist"])
    con_p = norm_hist(report["constrained_samples"]["interval_hist"])

    xs = np.arange(max_interval + 1)
    width = 0.27
    labels = [str(i) for i in range(max_interval)] + [f"{max_interval}+"]

    fig, ax = plt.subplots(figsize=(10.5, 4.4), dpi=180)
    ax.bar(xs - width, val_p, width, label="Validation Corpus", color="#374151")
    ax.bar(xs, raw_p, width, label="Raw Unconstrained", color="#f59e0b")
    ax.bar(xs + width, con_p, width, label="Playability-Constrained", color="#2563eb")
    ax.axvline(7.5, color="#dc2626", linestyle="--", linewidth=1.1, label="P5 Threshold (≤ 7 st)")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Melodic Interval Jump (semitones)")
    ax.set_ylabel("Share of Melodic Steps (%)")
    ax.set_title("Monophonic Melodic Interval Distribution")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def write_metrics_table(report: dict, out_path: Path) -> None:
    vc = report["val_corpus"]
    raw = report["raw_samples"]
    con = report["constrained_samples"]
    val_ent = float(vc["pitch_class_entropy"])
    con_ent_pct = 100.0 * (float(con["pitch_class_entropy"]) - val_ent) / val_ent if val_ent else 0.0

    md = f"""# CelloGPT Evaluation Summary

- **Checkpoint:** `{report['checkpoint']}` (step `{report['step']}`)
- **Model Scale:** `{report['num_parameters']:,}` parameters
- **Held-Out Validation Loss / Perplexity:** `{report['val_loss']:.4f}` / **`{report['val_ppl']:.3f}`** (PRD target `< 8.0`)

| Metric | PRD Target | Validation Corpus | Raw Samples | Constrained Samples |
| :--- | :---: | :---: | :---: | :---: |
| **Grammar Validity** | `100%` | `100.0%` | `{100 * raw['grammar_validity_rate']:.1f}%` | **`{100 * con['grammar_validity_rate']:.1f}%`** |
| **Out-of-Range Rate (`C2–A5`)** | `0.0%` | `{100 * vc['out_of_range_rate']:.1f}%` | `{100 * raw['out_of_range_rate']:.1f}%` | **`{100 * con['out_of_range_rate']:.1f}%`** |
| **Rhythm Validity Rate** | `≥ 98.0%` | `{100 * vc['rhythm_validity_rate']:.1f}%` | `{100 * raw['rhythm_validity_rate']:.1f}%` | **`{100 * con['rhythm_validity_rate']:.1f}%`** |
| **Pitch-Class Entropy (bits)** | Within `±15%` of val | `{val_ent:.3f}` | `{raw['pitch_class_entropy']:.3f}` | **`{con['pitch_class_entropy']:.3f}`** (`{con_ent_pct:+.1f}%`) |
| **Melodic Steps `≤ 7` semitones** | `≥ 85.0%` | `{100 * vc['interval_le_7_rate']:.1f}%` | `{100 * raw['interval_le_7_rate']:.1f}%` | **`{100 * con['interval_le_7_rate']:.1f}%`** |
| **Large Leaps `> 12` semitones** | Minimized | `{100 * vc['interval_gt_12_rate']:.1f}%` | `{100 * raw['interval_gt_12_rate']:.1f}%` | **`{100 * con['interval_gt_12_rate']:.1f}%`** |
| **Double-Stop Rate** | Idiomatic | `{100 * vc['double_stop_rate']:.1f}%` | `{100 * raw['double_stop_rate']:.1f}%` | `{100 * con['double_stop_rate']:.1f}%` |
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", type=Path, default=Path("logs/train_metrics.jsonl"))
    ap.add_argument("--eval-report", type=Path, default=Path("outputs/eval_report.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/portfolio"))
    args = ap.parse_args()

    if args.metrics.exists():
        plot_loss_curve(args.metrics, args.out_dir / "loss_curve.png")
        print(f"Wrote {args.out_dir / 'loss_curve.png'}")
    else:
        print(f"Skipping loss_curve.png ({args.metrics} not found)")

    if args.eval_report.exists():
        report = json.loads(args.eval_report.read_text())
        plot_interval_distribution(report, args.out_dir / "interval_distribution.png")
        write_metrics_table(report, args.out_dir / "constraint_metrics_table.md")
        print(f"Wrote {args.out_dir / 'interval_distribution.png'}")
        print(f"Wrote {args.out_dir / 'constraint_metrics_table.md'}")
    else:
        print(f"Skipping interval plot & table ({args.eval_report} not found)")


if __name__ == "__main__":
    main()
