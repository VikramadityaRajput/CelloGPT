"""Batch OMR wrapper for manually downloaded IMSLP solo-cello PDFs.

Reads PDFs placed under `data/raw/imslp_pdf/<work_id>/*.pdf` (see data/IMSLP_DOWNLOADS.md),
runs Audiveris (or `homr`) in parallel to produce MusicXML under
`data/raw/imslp_mxl/<work_id>/`, and writes `data/raw/manifest_omr.jsonl` (tagged
`style="SOLO"`) so `scripts/prepare_data.py` automatically includes them on the next run.

Usage:
    python scripts/run_omr.py [--workers 3] [--engine audiveris|homr] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "raw" / "imslp_pdf"
MXL_DIR = ROOT / "data" / "raw" / "imslp_mxl"
MANIFEST = ROOT / "data" / "raw" / "manifest_omr.jsonl"
DOWNLOAD_LIST = ROOT / "data" / "IMSLP_DOWNLOADS.md"

ROW_RE = re.compile(
    r"^\|\s*\[[ xX]\]\s*\|\s*`([^`]+)`\s*\|\s*\[([^\]]+)\]\(([^)]+)\)\s*\|(.*)\|$"
)


def parse_imslp_table(md_path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    if not md_path.exists():
        return meta
    for line in md_path.read_text().splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        work_id, label, url, rest = (g.strip() for g in m.groups())
        composer, _, title = label.partition(" – ")
        lic = "us-pd" if "us pd" in rest.lower() else "public-domain"
        meta[work_id] = {
            "work_id": work_id,
            "composer": composer,
            "title": title or label,
            "url": url,
            "license": lic,
        }
    return meta


def find_exported_mxls(out_dir: Path, pdf_stem: str) -> list[Path]:
    if not out_dir.exists():
        return []
    found = sorted(
        p
        for p in out_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".mxl", ".musicxml") and pdf_stem in p.name
    )
    if found:
        return found
    return sorted(p for p in out_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".mxl", ".musicxml"))


def run_audiveris(pdf: Path, out_dir: Path, bin_path: str) -> list[Path]:
    # Each PDF gets its own subdir so concurrent runs never collide
    pdf_out = out_dir / pdf.stem
    pdf_out.mkdir(parents=True, exist_ok=True)
    cmd = [bin_path, "-batch", "-transcribe", "-export", "-output", str(pdf_out), str(pdf)]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    mxls = find_exported_mxls(pdf_out, pdf.stem)
    if proc.returncode != 0 and not mxls:
        tail = "\n".join(proc.stdout.splitlines()[-8:])
        raise RuntimeError(f"Audiveris exited {proc.returncode}: {tail}")
    return mxls


def run_homr(pdf: Path, out_dir: Path, bin_path: str) -> list[Path]:
    pdf_out = out_dir / pdf.stem
    pdf_out.mkdir(parents=True, exist_ok=True)
    subprocess.run([bin_path, str(pdf)], check=True, cwd=str(pdf_out))
    return find_exported_mxls(pdf_out, pdf.stem)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["audiveris", "homr"], default="audiveris")
    ap.add_argument("--bin", default=None, help="Path to OMR executable (defaults to searching PATH / /Applications)")
    ap.add_argument("--workers", type=int, default=3, help="Parallel OMR worker processes")
    ap.add_argument("--overwrite", action="store_true", help="Re-run OMR even if MusicXML already exists")
    args = ap.parse_args()

    meta_by_work = parse_imslp_table(DOWNLOAD_LIST)
    pdfs = sorted(PDF_DIR.glob("*/*.pdf")) if PDF_DIR.exists() else []
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR.relative_to(ROOT)}/<work_id>/.")
        return

    bin_name = args.bin or ("Audiveris" if args.engine == "audiveris" else "homr")
    resolved = shutil.which(bin_name) or (bin_name if Path(bin_name).exists() else None)
    if resolved is None and args.engine == "audiveris":
        for candidate in (
            Path("/Applications/Audiveris.app/Contents/MacOS/Audiveris"),
            Path.home() / "Applications/Audiveris.app/Contents/MacOS/Audiveris",
        ):
            if candidate.exists():
                resolved = str(candidate)
                break
    if resolved is None:
        raise SystemExit(
            f"OMR binary '{bin_name}' not found. Install Audiveris or pass --bin <path>."
        )

    def process_one(pdf: Path) -> tuple[Path, list[Path], str | None]:
        work_id = pdf.parent.name
        out_dir = MXL_DIR / work_id
        existing = find_exported_mxls(out_dir / pdf.stem, pdf.stem)
        if existing and not args.overwrite:
            return pdf, existing, None
        t0 = time.perf_counter()
        try:
            mxls = (
                run_audiveris(pdf, out_dir, resolved)
                if args.engine == "audiveris"
                else run_homr(pdf, out_dir, resolved)
            )
            dt = time.perf_counter() - t0
            print(f"  [OK {dt:5.1f}s] {work_id}/{pdf.name} -> {len(mxls)} mxl file(s)", flush=True)
            return pdf, mxls, None
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"  [ERR {dt:4.1f}s] {work_id}/{pdf.name}: {exc}", flush=True)
            return pdf, [], str(exc)

    print(f"Running {args.engine} on {len(pdfs)} PDF(s) with {args.workers} worker(s)...", flush=True)
    records: list[dict] = []
    failed: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process_one, pdf) for pdf in pdfs]
        for fut in as_completed(futures):
            pdf, mxls, err = fut.result()
            if err is not None:
                failed.append(f"{pdf.parent.name}/{pdf.name}: {err}")
                continue
            work_id = pdf.parent.name
            info = meta_by_work.get(
                work_id,
                {"work_id": work_id, "composer": "", "title": work_id, "url": "", "license": "us-pd"},
            )
            for mxl in mxls:
                records.append(
                    {
                        "path": str(mxl.relative_to(ROOT)),
                        "work_id": work_id,
                        "composer": info["composer"],
                        "title": f"{info['title']} [{mxl.stem}]",
                        "source": "imslp_omr",
                        "license": info["license"],
                        "url": info["url"],
                        "style": "SOLO",
                    }
                )
            # Save manifest incrementally so partial progress is always preserved
            records_sorted = sorted(records, key=lambda r: r["path"])
            MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records_sorted))

    print(f"Done: {len(records)} MusicXML file(s) -> {MANIFEST.relative_to(ROOT)} ({len(failed)} PDF(s) failed)")


if __name__ == "__main__":
    main()
