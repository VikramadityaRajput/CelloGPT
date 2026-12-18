"""Fetch PDMX classical chamber cello (GM 42) and solo violin/viola MIDIs for pre-training expansion.

Streams the 214 MB `mid.tar.gz` from Zenodo (record 15571083) and writes only matching
clean, deduplicated, classical public-domain MIDIs into `data/raw/pdmx/mid/`, indexing
them in `data/raw/manifest_pdmx_expansion.jsonl`.

Each record is tagged with:
  - style="CHAMBER",     target_program=42  (cello line extracted from 2-5 track classical works)
  - style="SOLO_STRING", target_program=None (solo violin/viola works fitted to C2-A5)

Usage:
    python scripts/fetch_pdmx_expansion.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PDMX_DIR = RAW / "pdmx"
PDMX_MID_URL = "https://zenodo.org/records/15571083/files/mid.tar.gz?download=1"
UA = {"User-Agent": "CelloGPT-research/0.1 (personal non-commercial research)"}

# Exclude modern film/game/pop composers that occasionally get tagged "classical" on MuseScore
MODERN_BLOCKLIST = re.compile(
    r"williams|zimmer|hisaishi|toby fox|c418|nobuo|uematsu|kondo|shimomura|"
    r"ludovico einaudi|yiruma|max richter|ramin djawadi|howard shore|ennio morricone|"
    r"alan menken|lin-manuel|justin hurwitz|joe hisaishi|koji kondo|disney|ghibli|"
    r"zelda|pokemon|mario|minecraft|undertale|harry potter|star wars|pirates of|"
    r"interstellar|inception|game of thrones|lord of the rings|anime|naruto|attack on titan|"
    r"coldplay|beatles|queen|ed sheeran|taylor swift|adele|billie eilish|piazzolla",
    re.I,
)
BACH_SUITES = re.compile(r"cello\s*suite|suite.*cell|bwv\s*10(0[7-9]|1[0-2])|cellosuite", re.I)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")[:60]


def select_expansion(csv_path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    picked: list[dict] = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["subset:no_license_conflict"] != "True" or r["subset:deduplicated"] != "True":
                continue
            if "classical" not in (r["genres"] or "").lower():
                continue
            mid_rel = (r.get("mid") or "").lstrip("./")
            if not mid_rel or mid_rel == "NA":
                continue
            tracks = r["tracks"].split("-") if r["tracks"] and r["tracks"] != "NA" else []
            n_tracks = int(r["n_tracks"] or 0)
            n_notes = int(float(r["n_notes"] or 0))
            composer = r["composer_name"] if r["composer_name"] != "NA" else r["artist_name"]
            text = " ".join([r["title"], r["song_name"], r["subtitle"], composer or ""])

            if MODERN_BLOCKLIST.search(text) or BACH_SUITES.search(text):
                continue

            if "42" in tracks and 2 <= n_tracks <= 5 and n_notes >= 120:
                style = "CHAMBER"
                target_program = 42
            elif n_tracks == 1 and tracks and tracks[0] in ("40", "41") and n_notes >= 100:
                style = "SOLO_STRING"
                target_program = None
            else:
                continue

            picked.append(
                {
                    "mid": mid_rel,
                    "work_id": f"pdmx_exp_{_slug(composer or 'anon')}_{_slug(r['title'])}",
                    "composer": composer or "",
                    "title": r["title"],
                    "license": r["license"],
                    "url": r["license_url"],
                    "style": style,
                    "target_program": target_program,
                }
            )
    return picked


def main() -> None:
    csv_path = PDMX_DIR / "PDMX.csv"
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}. Run scripts/fetch_data.py first.")

    picked = select_expansion(csv_path)
    n_chamber = sum(1 for p in picked if p["style"] == "CHAMBER")
    n_solo_str = sum(1 for p in picked if p["style"] == "SOLO_STRING")
    print(f"Selected {len(picked)} expansion MIDIs ({n_chamber} CHAMBER cello, {n_solo_str} SOLO_STRING)")

    wanted = {p["mid"]: p for p in picked}
    missing = {k for k in wanted if not (PDMX_DIR / k).exists()}
    if missing:
        print(f"Streaming mid.tar.gz (~214 MB) to extract {len(missing)} MIDI files...")
        req = urllib.request.Request(PDMX_MID_URL, headers=UA)
        extracted = 0
        with urllib.request.urlopen(req, timeout=1800) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                name = member.name.lstrip("./")
                if name in missing and member.isfile():
                    dest = PDMX_DIR / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tf.extractfile(member).read())
                    missing.discard(name)
                    extracted += 1
                    if extracted % 100 == 0:
                        print(f"  extracted {extracted} files ({len(missing)} remaining)...", flush=True)
                    if not missing:
                        break
        print(f"Extraction finished: {extracted} extracted, {len(missing)} not found in archive.")

    records: list[dict] = []
    for key, p in wanted.items():
        dest = PDMX_DIR / key
        if not dest.exists():
            continue
        records.append(
            {
                "path": str(dest.relative_to(ROOT)),
                "work_id": p["work_id"],
                "composer": p["composer"],
                "title": p["title"],
                "source": "pdmx_expansion",
                "license": p["license"],
                "url": p["url"],
                "style": p["style"],
                "target_program": p["target_program"],
            }
        )

    manifest = RAW / "manifest_pdmx_expansion.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Wrote {len(records)} records -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
