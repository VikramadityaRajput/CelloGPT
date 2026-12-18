"""Fetch symbolic (MIDI/MusicXML) public-domain solo cello sources into data/raw/.

Sources:
  * Mutopia Project  - curated solo cello entries (direct MIDI downloads).
  * PDMX (Zenodo)    - MuseScore public-domain scores, filtered to single-track solo cello
                       by public-domain composers (streamed; only matching files are written).

IMSLP is NOT scraped (robots.txt disallows its file handlers); see data/IMSLP_DOWNLOADS.md
for the manual download list consumed by the OMR step.

Writes data/raw/manifest_symbolic.jsonl: one record per file with work_id + license.

Usage: python scripts/fetch_data.py [--skip-pdmx-mxl]
"""

from __future__ import annotations

import argparse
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
UA = {"User-Agent": "CelloGPT-research/0.1 (personal non-commercial research)"}

PDMX_RECORD = "https://zenodo.org/records/15571083/files"

# (work_id, composer, title, license, url). Mutopia "transposed" duplicates and accompanied
# parts (e.g. Beethoven Op.69 cello part) are deliberately excluded.
MUTOPIA = [
    ("bach_bwv1007", "J. S. Bach", "Cello Suite No.1", "public-domain", "https://www.mutopiaproject.org/ftp/BachJS/BWV1007/bwv1007/bwv1007-mids.zip"),
    ("bach_bwv1008", "J. S. Bach", "Cello Suite No.2", "cc-by-sa-3.0", "https://www.mutopiaproject.org/ftp/BachJS/BWV1008/bwv1008/bwv1008-mids.zip"),
    ("bach_bwv1009", "J. S. Bach", "Cello Suite No.3", "public-domain", "https://www.mutopiaproject.org/ftp/BachJS/BWV1009/cellosuite3/cellosuite3-mids.zip"),
    ("bach_bwv1010", "J. S. Bach", "Cello Suite No.4", "public-domain", "https://www.mutopiaproject.org/ftp/BachJS/BWV1010/bwv1010/bwv1010-mids.zip"),
    ("bach_bwv1011", "J. S. Bach", "Cello Suite No.5", "public-domain", "https://www.mutopiaproject.org/ftp/BachJS/BWV1011/bwv1011/bwv1011-mids.zip"),
    *[
        ("bach_bwv1012", "J. S. Bach", f"Cello Suite No.6 - {mv}", "cc-by-sa-3.0",
         f"https://www.mutopiaproject.org/ftp/BachJS/BWV1012/bwv-1012-{n}/bwv-1012-{n}.mid")
        for n, mv in [("1", "Prelude"), ("2", "Allemande"), ("3", "Courante"), ("4", "Sarabande"),
                      ("5-1", "Gavotte I"), ("5-2", "Gavotte II"), ("6", "Gigue")]
    ],
    ("brey_haydn_cadenza", "C. Brey", "Cadenza for Haydn Cello Concerto in D", "public-domain", "https://www.mutopiaproject.org/ftp/BreyC/cadenza/cadenza.mid"),
    ("brown_little_tune_book", "C. J. Brown", "A Little Tune Book", "cc-by-4.0", "https://www.mutopiaproject.org/ftp/BrownCJ/tunebook/tunebook-mids.zip"),
]

# ---- PDMX curation rules -----------------------------------------------------------
# Composers who are public domain (died > 70 years ago, or works published pre-1931).
PD_COMPOSERS = re.compile(
    r"gabrielli|vivaldi|corelli|marcello|handel|händel|purcell|telemann|boccherini|"
    r"dall'?abaco|sacchini|martini|haydn|mozart|beethoven|schubert|schumann|mendelssohn|"
    r"brahms|grieg|tchaikovsky|dvo[rř][aá]k|saint-sa[eë]ns|faur[eé]|squire|popper|"
    r"s[eé]bastian lee|duport|dotzauer|piatti|romberg|servais|franchomme|grützmacher|grutzmacher|"
    r"merk|kummer|offenbach|albeniz|albéniz|elgar|w[oó]łkow|wolkow|teike|arbeau|"
    r"jenkins|hume|byrd|esterh[aá]zy|goess|ziegler|zeuner",
    re.I,
)
# Not solo cello: ensemble parts, accompaniments, duets, non-cello transcriptions.
NOT_SOLO = re.compile(
    r"\bpart\b|partie|violoncelle 2|cello 2\b|accomp|duo|duet|dueto|trio|quartet|for 2|two cellos|2 voices|"
    r"concerto grosso|brandenburg|horn|viol\b|viola|viol1|tab\b|mandolin|clarinet|"
    r"flute|flûte|fluÌte|sax|harp|mallet|bass viol|for viol\b|ffeff|fedef|plainway",
    re.I,
)
# Bach cello suites come from Mutopia; PDMX copies would duplicate (and leak) them.
BACH_SUITES = re.compile(r"cello\s*suite|suite.*cell|bwv\s*10(0[7-9]|1[0-2])|cellosuite", re.I)
MIN_NOTES = 100
# Map PDMX titles onto work_ids shared with other sources so the split never leaks a work.
WORK_ID_OVERRIDES = [(re.compile(r"gabrielli.*ricerca", re.I), "gabrielli_ricercari")]


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:60]


def fetch_mutopia(records: list[dict]) -> None:
    out_dir = RAW / "mutopia"
    out_dir.mkdir(parents=True, exist_ok=True)
    for work_id, composer, title, lic, url in MUTOPIA:
        data = _get(url)
        files: list[tuple[str, bytes]] = []
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                files = [
                    (Path(n).name, zf.read(n))
                    for n in sorted(zf.namelist())
                    if n.lower().endswith((".mid", ".midi")) and "viola" not in Path(n).name.lower()
                ]
        else:
            files = [(Path(url).name, data)]
        for name, blob in files:
            dest = out_dir / work_id / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            records.append({
                "path": str(dest.relative_to(ROOT)), "work_id": work_id, "composer": composer,
                "title": f"{title} [{Path(name).stem}]", "source": "mutopia", "license": lic, "url": url,
            })
        print(f"  mutopia {work_id}: {len(files)} file(s)")
        time.sleep(1.0)


def select_pdmx(csv_path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    picked = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["n_tracks"] != "1" or r["tracks"] != "42":  # single GM-cello track
                continue
            if r["subset:no_license_conflict"] != "True" or r["subset:deduplicated"] != "True":
                continue
            if int(float(r["n_notes"] or 0)) < MIN_NOTES:
                continue
            composer = r["composer_name"] if r["composer_name"] != "NA" else r["artist_name"]
            text = " ".join([r["title"], r["song_name"], r["subtitle"]])
            if not PD_COMPOSERS.search(composer or "") or NOT_SOLO.search(text) or BACH_SUITES.search(text):
                continue
            picked.append({
                "mxl": r["mxl"].lstrip("./"), "composer": composer, "title": r["title"],
                "license": r["license"], "license_url": r["license_url"],
            })
    return picked


def fetch_pdmx(records: list[dict], skip_mxl: bool) -> None:
    pdmx_dir = RAW / "pdmx"
    pdmx_dir.mkdir(parents=True, exist_ok=True)
    csv_path = pdmx_dir / "PDMX.csv"
    if not csv_path.exists():
        print("  downloading PDMX.csv (~225 MB)...")
        csv_path.write_bytes(_get(f"{PDMX_RECORD}/PDMX.csv?download=1", timeout=1800))
    picked = select_pdmx(csv_path)
    print(f"  PDMX curated solo-cello PD selections: {len(picked)}")
    wanted = {p["mxl"]: p for p in picked}
    missing = {k for k in wanted if not (pdmx_dir / k).exists()}
    if missing and not skip_mxl:
        print(f"  streaming mxl.tar.gz (~1.9 GB) to extract {len(missing)} file(s)...")
        req = urllib.request.Request(f"{PDMX_RECORD}/mxl.tar.gz?download=1", headers=UA)
        with urllib.request.urlopen(req, timeout=3600) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                name = member.name.lstrip("./")
                if name in missing and member.isfile():
                    dest = pdmx_dir / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(tf.extractfile(member).read())
                    missing.discard(name)
                    if not missing:
                        break
    for key, p in wanted.items():
        dest = pdmx_dir / key
        if not dest.exists():
            continue
        records.append({
            "path": str(dest.relative_to(ROOT)),
            "work_id": next((wid for rx, wid in WORK_ID_OVERRIDES if rx.search(f"{p['composer']} {p['title']}")),
                            f"pdmx_{_slug(p['composer'])}_{_slug(p['title'])}"),
            "composer": p["composer"], "title": p["title"], "source": "pdmx",
            "license": p["license"], "url": p["license_url"],
        })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-pdmx-mxl", action="store_true", help="Only select from PDMX.csv; don't stream mxl tarball")
    args = ap.parse_args()
    records: list[dict] = []
    print("Mutopia:")
    fetch_mutopia(records)
    print("PDMX:")
    fetch_pdmx(records, args.skip_pdmx_mxl)
    manifest = RAW / "manifest_symbolic.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"Wrote {len(records)} records -> {manifest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
