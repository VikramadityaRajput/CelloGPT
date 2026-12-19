"""Fetch public-domain cello sonatas, cello concertos, and Romantic solo cello+piano works.

Sources:
  1. Mutopia Project: Beethoven Cello Sonata No. 3, Op. 69 (all 3 mvts) & Variations Op. 66.
  2. PDMX `mid.tar.gz`: Clean classical 2-track Cello + Piano/Harpsichord/Organ works
     (Saint-Saens Concerto No. 1, Chopin Polonaise Brillante, Dvorak Silent Woods,
     Mendelssohn Op. 109, Boccherini Sonata, Breval Concertino, Kreisler Liebesleid,
     Faure Elegie, Bach Gamba Sonata BWV 1027, Picard Cello Sonatas, etc.) plus
     Vivaldi Double Cello Concertos.

Extracts ONLY the GM-42 cello track (`target_program=42`) and tags every record as
`style="SOLO"` so they directly enrich unaccompanied solo cello generation and dilute
the Baroque Bach-suite dominance.

Writes `data/raw/manifest_sonatas_concertos.jsonl`.

Usage:
    python scripts/fetch_cello_sonatas_concertos.py
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PDMX_DIR = RAW / "pdmx"
PDMX_MID_URL = "https://zenodo.org/records/15571083/files/mid.tar.gz?download=1"
UA = {"User-Agent": "CelloGPT-research/0.1 (personal non-commercial research)"}

MUTOPIA_SONATAS = [
    (
        "beethoven_op69",
        "L. V. Beethoven",
        "Cello Sonata No. 3 in A Major, Op. 69 - Mvt 1",
        "public-domain",
        "https://www.mutopiaproject.org/ftp/BeethovenLv/O69/Cellosonata_No3_1/Cellosonata_No3_1.mid",
    ),
    (
        "beethoven_op69",
        "L. V. Beethoven",
        "Cello Sonata No. 3 in A Major, Op. 69 - Mvt 2",
        "public-domain",
        "https://www.mutopiaproject.org/ftp/BeethovenLv/O69/Cellosonata_No3_2/Cellosonata_No3_2.mid",
    ),
    (
        "beethoven_op69",
        "L. V. Beethoven",
        "Cello Sonata No. 3 in A Major, Op. 69 - Mvt 3",
        "public-domain",
        "https://www.mutopiaproject.org/ftp/BeethovenLv/O69/Cellosonata_No3_3/Cellosonata_No3_3.mid",
    ),
    (
        "beethoven_op66",
        "L. V. Beethoven",
        "12 Variations on Ein Madchen oder Weibchen, Op. 66",
        "public-domain",
        "https://www.mutopiaproject.org/ftp/BeethovenLv/O66/beethoven_op66/beethoven_op66.mid",
    ),
]

MODERN_OR_JUNK = re.compile(
    r"soundtrack|rock|pop|electronic|jazz|hiphop|xenoblade|undertale|toby fox|"
    r"ghibli|merry go round|bergersen|empire of angels|milkman|iluminati|god almighty|"
    r"never far away|dreams in peril|home 2am|song 1\b|figured bass guide|christmas|"
    r"game of thrones|shrek|clannad|mission impossible|thousand years|zimmer|williams|"
    r"hisaishi|disney|anime|zelda|pokemon|minecraft|harry potter|star wars|coldplay|"
    r"beatles|queen|sheeran|taylor swift|adele|piazzolla|c418|einaudi|yiruma",
    re.I,
)

CONCERTO_OR_SONATA_TITLE = re.compile(
    r"sonat|concert|polonaise|waldesruhe|silent woods|klid|lied ohne worte|"
    r"song without words|liebesleid|eleg|élég|romanc|nocturn|rhapsod|ballad|"
    r"fantas|capric|varia|pas de deux|asturias|gavotte|adagio|largo|allegro|"
    r"andante|presto|scherzo|minuet|menuet|sarabande|courante|gigue|prelude|"
    r"boccherini|vivaldi|saint-sa|chopin|dvo[rř]|mendelssohn|brahms|beethoven|"
    r"schubert|schumann|faur[eé]|tchaikovsky|haydn|mozart|handel|händel|br[eé]val|"
    r"kreisler|ornstein|picard|elgar|rachmaninoff|debussy|franck|grieg|popper|"
    r"duport|dotzauer|piatti|romberg|servais|franchomme|squire|goltermann|klengel",
    re.I,
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").lower()).strip("_")[:60]


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_mutopia_sonatas(records: list[dict]) -> None:
    out_dir = RAW / "mutopia_sonatas"
    out_dir.mkdir(parents=True, exist_ok=True)
    for work_id, composer, title, lic, url in MUTOPIA_SONATAS:
        dest = out_dir / work_id / Path(url).name
        if not dest.exists():
            try:
                data = _get(url)
            except Exception as exc:
                print(f"  skip {url}: {exc}")
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            time.sleep(0.5)
        records.append(
            {
                "path": str(dest.relative_to(ROOT)),
                "work_id": work_id,
                "composer": composer,
                "title": title,
                "source": "mutopia_sonatas",
                "license": lic,
                "url": url,
                "style": "SOLO",
                "target_program": 42,
            }
        )
        print(f"  mutopia {work_id}: {dest.name}")


def select_pdmx_sonatas_concertos(csv_path: Path) -> list[dict]:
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
            if "42" not in tracks:
                continue
            n_tracks = int(r["n_tracks"] or 0)
            n_notes = int(float(r["n_notes"] or 0))
            gen = (r["genres"] or "").lower()
            composer = r["composer_name"] if r["composer_name"] != "NA" else r["artist_name"]
            text = f"{r['title']} {r['song_name']} {r['subtitle']} {composer or ''} {gen}"

            if MODERN_OR_JUNK.search(text):
                continue

            other = [t for t in tracks if t != "42"]
            is_cello_piano = n_tracks == 2 and bool(other) and other[0] in ("0", "1", "2", "6", "19")
            is_cello_concerto_orch = (
                n_tracks >= 3
                and bool(re.search(r"cello.*concert|concert.*cello|violoncel.*concert|concert.*violoncel", text, re.I))
            )

            if not (is_cello_piano or is_cello_concerto_orch):
                continue
            if n_notes < 200:
                continue
            if not ("classical" in gen or CONCERTO_OR_SONATA_TITLE.search(text)):
                continue

            picked.append(
                {
                    "mid": mid_rel,
                    "work_id": f"pdmx_solo_sc_{_slug(composer or 'anon')}_{_slug(r['title'])}",
                    "composer": composer or "",
                    "title": r["title"],
                    "license": r["license"],
                    "url": r["license_url"],
                }
            )
    return picked


def main() -> None:
    records: list[dict] = []
    print("Mutopia sonatas:")
    fetch_mutopia_sonatas(records)

    csv_path = PDMX_DIR / "PDMX.csv"
    picked = select_pdmx_sonatas_concertos(csv_path)
    print(f"PDMX cello sonatas/concertos selected: {len(picked)}")

    wanted = {p["mid"]: p for p in picked}
    missing = {k for k in wanted if not (PDMX_DIR / k).exists()}
    if missing:
        print(f"Streaming mid.tar.gz (~214 MB) to extract {len(missing)} new MIDI files...")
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
        print(f"Extracted {extracted} new files ({len(missing)} not found).")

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
                "source": "pdmx_sonatas_concertos",
                "license": p["license"],
                "url": p["url"],
                "style": "SOLO",
                "target_program": 42,
            }
        )

    manifest = RAW / "manifest_sonatas_concertos.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Wrote {len(records)} records -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
