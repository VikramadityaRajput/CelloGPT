"""Batch OMR wrapper for manually downloaded IMSLP solo-cello PDFs.

Reads PDFs placed under `data/raw/imslp_pdf/<work_id>/*.pdf` (see data/IMSLP_DOWNLOADS.md),
runs an OMR CLI (`audiveris` or `homr`) to produce MusicXML under
`data/raw/imslp_mxl/<work_id>/`, and writes `data/raw/manifest_omr.jsonl` so that
`scripts/prepare_data.py` automatically includes them on the next run.

Install one of:
  - Audiveris (recommended for clean engraved scores): https://github.com/Audiveris/audiveris/releases
  - homr (Python CLI): pip install homr

Usage:
    python scripts/run_omr.py [--engine audiveris|homr] [--audiveris-bin /path/to/Audiveris]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "raw" / "imslp_pdf"
MXL_DIR = ROOT / "data" / "raw" / "imslp_mxl"
MANIFEST = ROOT / "data" / "raw" / "manifest_omr.jsonl"
DOWNLOAD_LIST = ROOT / "data" / "IMSLP_DOWNLOADS.md"

ROW_RE = re.compile(
    r"^\|\s*\[[ xX]\]\s*\|\s*`([^`]+)`\s*\|\s*\[([^\]]+)\]\(([^)]+)\)\s*\|[^|]*\|\s*([^|]+)\|"
)


def parse_imslp_table(md_path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    if not md_path.exists():
        return meta
    for line in md_path.read_text().splitlines():
        m = ROW_RE.match(line.strip())
        if not m:
            continue
        work_id, label, url, pd_basis = (g.strip() for g in m.groups())
        composer, _, title = label.partition(" – ")
        lic = "us-pd" if "us pd" in pd_basis.lower() else "public-domain"
        meta[work_id] = {
            "work_id": work_id,
            "composer": composer,
            "title": title or label,
            "url": url,
            "license": lic,
        }
    return meta


def run_audiveris(pdf: Path, out_dir: Path, bin_path: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [bin_path, "-batch", "-export", "-output", str(out_dir), str(pdf)]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob(f"{pdf.stem}*.mxl"))


def run_homr(pdf: Path, out_dir: Path, bin_path: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [bin_path, str(pdf)]
    subprocess.run(cmd, check=True, cwd=str(out_dir))
    return sorted(out_dir.glob(f"{pdf.stem}*.musicxml")) + sorted(out_dir.glob(f"{pdf.stem}*.mxl"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["audiveris", "homr"], default="audiveris")
    ap.add_argument("--bin", default=None, help="Path to OMR executable (defaults to searching PATH)")
    ap.add_argument("--overwrite", action="store_true", help="Re-run OMR even if MusicXML already exists")
    args = ap.parse_args()

    meta_by_work = parse_imslp_table(DOWNLOAD_LIST)
    pdfs = sorted(PDF_DIR.glob("*/*.pdf")) if PDF_DIR.exists() else []
    if not pdfs:
        print(f"No PDFs found in {PDF_DIR.relative_to(ROOT)}/<work_id>/.")
        print(f"Download engraved solo-cello PDFs listed in {DOWNLOAD_LIST.relative_to(ROOT)} first.")
        return

    bin_name = args.bin or ("Audiveris" if args.engine == "audiveris" else "homr")
    resolved = shutil.which(bin_name) or (bin_name if Path(bin_name).exists() else None)
    if resolved is None and args.engine == "audiveris":
        mac_app = Path("/Applications/Audiveris.app/Contents/MacOS/Audiveris")
        if mac_app.exists():
            resolved = str(mac_app)
    if resolved is None:
        raise SystemExit(
            f"OMR binary '{bin_name}' not found on PATH. Install Audiveris (or pass --engine homr / --bin <path>)."
        )

    records: list[dict] = []
    for pdf in pdfs:
        work_id = pdf.parent.name
        out_dir = MXL_DIR / work_id
        existing = sorted(out_dir.glob(f"{pdf.stem}*.mxl")) + sorted(out_dir.glob(f"{pdf.stem}*.musicxml"))
        if existing and not args.overwrite:
            mxls = existing
        else:
            print(f"OMR ({args.engine}): {pdf.relative_to(ROOT)}")
            mxls = (
                run_audiveris(pdf, out_dir, resolved)
                if args.engine == "audiveris"
                else run_homr(pdf, out_dir, resolved)
            )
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
                }
            )

    MANIFEST.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Wrote {len(records)} OMR records -> {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
