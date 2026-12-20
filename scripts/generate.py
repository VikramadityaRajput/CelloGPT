"""CLI: generate constrained solo cello pieces and export to MusicXML (and optional MIDI).

Usage:
    python scripts/generate.py --checkpoint checkpoints/best_val.pt --num-samples 3 --max-bars 24 --also-midi
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cellogpt.config import config_from_dict
from cellogpt.data.tokenizer import RemiCelloTokenizer
from cellogpt.eval import compute_piece_metrics, token_stream_grammar_validity
from cellogpt.generate import (
    ConstraintConfig,
    SamplingConfig,
    export_musicxml,
    generate_tokens,
    make_seed_prompt,
    parse_note_prompt,
    prompt_from_file,
)
from cellogpt.model import CelloGPT
from cellogpt.train import resolve_device


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device) -> CelloGPT:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = CelloGPT(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path, help="Path to trained .pt checkpoint")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--run-name", default="cello_sample")
    ap.add_argument(
        "--motif",
        default="romantic_cantabile",
        choices=[
            "c_major", "d_minor", "g_major", "a_minor",
            "romantic_cantabile", "concerto_heroic", "elegy_3_4", "baroque_16ths", "empty",
        ],
    )
    ap.add_argument("--prompt-file", type=Path, default=None, help="Continue from a user .musicxml/.mxl/.mid file")
    ap.add_argument("--prompt-bars", type=int, default=4, help="Number of opening bars to take from --prompt-file")
    ap.add_argument("--prompt-notes", default=None, help="Shorthand notes, e.g. 'D2:q. A2:e F3:q E3:e D3:e | C2+G2:h'")
    ap.add_argument("--era", default="ROMANTIC", choices=["BAROQUE", "CLASSICAL", "ROMANTIC"])
    ap.add_argument("--register", default="HIGH", choices=["LOW", "MID", "HIGH"])
    ap.add_argument("--density", default="MID", choices=["LOW", "MID", "HIGH"])
    ap.add_argument("--double-stops", default="YES", choices=["YES", "NO"])
    ap.add_argument("--ts", default="4_4", choices=["4_4", "3_4", "2_4", "6_8", "3_8"])
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top_k", "--top-k", dest="top_k", type=int, default=40)
    ap.add_argument("--top_p", "--top-p", dest="top_p", type=float, default=0.92)
    ap.add_argument("--max_bars", "--max-bars", dest="max_bars", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--no-constraints", action="store_true", help="Disable playability & FSM constraints")
    ap.add_argument("--double-stop-boost", type=float, default=0.0, help="Logit boost for consonant double stops on strong beats (e.g. 1.5)")
    ap.add_argument("--also-midi", action="store_true", help="Also export sibling .mid files")
    args = ap.parse_args()

    device = resolve_device(args.device)
    model = load_model_from_checkpoint(args.checkpoint, device)
    tok = RemiCelloTokenizer()

    if args.prompt_file is not None:
        prompt = prompt_from_file(
            tok,
            args.prompt_file,
            max_bars=args.prompt_bars,
            style="SOLO",
            era=args.era,
            register=args.register,
            density=args.density,
            double_stops=args.double_stops,
        )
    elif args.prompt_notes is not None:
        prompt = parse_note_prompt(
            tok,
            args.prompt_notes,
            ts=args.ts,
            style="SOLO",
            era=args.era,
            register=args.register,
            density=args.density,
            double_stops=args.double_stops,
        )
    else:
        prompt = make_seed_prompt(
            tok,
            motif=args.motif,
            ts=args.ts,
            style="SOLO",
            era=args.era,
            register=args.register,
            density=args.density,
            double_stops=args.double_stops,
        )
    ccfg = ConstraintConfig(enabled=not args.no_constraints, double_stop_boost=args.double_stop_boost)

    for i in range(args.num_samples):
        scfg = SamplingConfig(
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_bars=args.max_bars,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed + i,
        )
        ids = generate_tokens(model, tok, prompt, sampling_cfg=scfg, constraint_cfg=ccfg)
        piece = tok.decode(ids, strict=False, piece_id=f"{args.run_name}_{i + 1:02d}")
        xml_path = args.out_dir / f"{args.run_name}_{i + 1:02d}.musicxml"
        export_musicxml(
            piece,
            xml_path,
            title=f"CelloGPT {args.motif.replace('_', ' ').title()} #{i + 1}",
            also_midi=args.also_midi,
        )
        m = compute_piece_metrics(piece)
        gram = token_stream_grammar_validity(ids, tok)
        print(
            f"[{i + 1}/{args.num_samples}] {xml_path} | bars={m['n_bars']} notes={m['n_notes']} "
            f"grammar={gram:.1%} rhythm={m['rhythm_validity_rate']:.1%} "
            f"step<=7={m['interval_le_7_rate']:.1%} entropy={m['pitch_class_entropy']:.2f}"
        )


if __name__ == "__main__":
    main()
