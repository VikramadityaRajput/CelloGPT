"""Fetch PDMX Romantic/Classical Violin (GM 40) & Viola (GM 41) + Piano sonatas/concertos.

Extracts ONLY the solo violin/viola melody line (`target_program=40` or `41`) and tags
each record `style="SOLO_STRING"`. During `ingest.py`, `fit_range()` automatically shifts
viola down 1 octave (exact C2-G2-D3-A3 cello range) and violin down 1 octave into cello
tenor & thumb position (G2-E5), teaching high-register climbs, mixed rhythms, and double stops.

Writes `data/raw/manifest_string_sonatas.jsonl`.

Usage:
    python scripts/fetch_string_sonatas.py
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

MODERN_BLOCK = re.compile(
    r"soundtrack|rock|pop|electronic|jazz|hiphop|ghibli|anime|zelda|pokemon|mario|"
    r"minecraft|undertale|harry potter|star wars|pirates|interstellar|game of thrones|"
    r"disney|coldplay|beatles|queen|taylor swift|adele|zimmer|williams|hisaishi|toby fox|"
    r"c418|einaudi|yiruma|piazzolla|shrek|clannad|naruto|attack on titan|christmas|"
    r"bergersen|blessings|laura story|cacciapaglia|kevin jiang",
    re.I,
)
CLASSICAL_COMP = re.compile(
    r"brahms|beethoven|mendelssohn|tchaikovsky|schubert|schumann|grieg|franck|bruch|"
    r"paganini|sarasate|saint-sa|mozart|haydn|bach|vivaldi|handel|händel|corelli|"
    r"tartini|vitali|kreisler|wieniawski|lalo|dvo[rř]|elgar|faur[eé]|debussy|ravel|"
    r"sibelius|glazunov|chopin|liszt|rachmaninoff|boccherini|telemann|ysaye|ysaÿe|"
    r"reger|marais|vieuxtemps|dancla|benda|satie|rieding|wohlfahrt",
    re.I,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")[:60]


def select_string_sonatas(csv_path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    picked: list[dict] = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["subset:no_license_conflict"] != "True" or r["subset:deduplicated"] != "True":
                continue
            mid_rel = (r.get("mid") or "").lstrip("./")
            if not mid_rel or mid_rel == "NA":
                continue
            tracks = r["tracks"].split("-") if r["tracks"] and r["tracks"] != "NA" else []
            n_tracks = int(r["n_tracks"] or 0)
            n_notes = int(float(r["n_notes"] or 0))
            if n_tracks != 2 or n_notes < 250:
                continue
            if "40" in tracks:
                prog = 40
            elif "41" in tracks:
                prog = 41
            else:
                continue
            other = [t for t in tracks if t != str(prog)]
            if not other or other[0] not in ("0", "1", "2", "6"):
                continue
            composer = r["composer_name"] if r["composer_name"] != "NA" else r["artist_name"]
            txt = f"{r['title']} {r['song_name']} {r['subtitle']} {composer or ''} {r['genres']}"
            if MODERN_BLOCK.search(txt):
                continue
            if not ("classical" in (r["genres"] or "").lower() or CLASSICAL_COMP.search(txt)):
                continue
            picked.append(
                {
                    "mid": mid_rel,
                    "work_id": f"pdmx_str_sonata_{_slug(composer or 'anon')}_{_slug(r['title'])}",
                    "composer": composer or "",
                    "title": r["title"],
                    "license": r["license"],
                    "url": r["license_url"],
                    "target_program": prog,
                }
            )
    return picked


def main() -> None:
    csv_path = PDMX_DIR / "PDMX.csv"
    picked = select_string_sonatas(csv_path)
    print(f"Selected {len(picked)} Romantic/Classical violin & viola sonatas/concertos")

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
                    if not missing:
                        break
        print(f"Extracted {extracted} files ({len(missing)} not found).")

    records = []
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
                "source": "pdmx_string_sonatas",
                "license": p["license"],
                "url": p["url"],
                "style": "SOLO_STRING",
                "target_program": p["target_program"],
            }
        )

    manifest = RAW / "manifest_string_sonatas.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Wrote {len(records)} records -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
