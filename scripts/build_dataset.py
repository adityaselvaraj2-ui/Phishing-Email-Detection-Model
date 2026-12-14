"""Rebuild the bundled dataset from public email corpora.

The project ships with data/emails.csv so it runs offline. This script shows
exactly where that file comes from, and can rebuild it.

Sources (all public research corpora):
  * Enron        - legitimate corporate mail.  https://zenodo.org/records/8339691
  * SpamAssassin - public mail corpus, we keep the legitimate part only.
  * Ling         - legitimate mailing-list mail. https://zenodo.org/records/8339691
  * Nazario      - phishing emails.            https://zenodo.org/records/8339691
  * Nigerian     - advance fee fraud mail (phishing family).

Usage:
    python scripts/build_dataset.py                 # download, build, write
    python scripts/build_dataset.py --source-dir d  # use CSV files already in d
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
import tempfile
import urllib.request
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "emails.csv"

SEED = 42
BODY_LIMIT = 1500

SOURCES = {
    "enron": "https://zenodo.org/records/8339691/files/Enron.csv?download=1",
    "nazario": "https://zenodo.org/records/8339691/files/Nazario.csv?download=1",
    "spamassassin": "https://raw.githubusercontent.com/rokibulroni/Phishing-Email-Dataset/main/SpamAssasin.csv",
    "nigerian": "https://raw.githubusercontent.com/rokibulroni/Phishing-Email-Dataset/main/Nigerian_Fraud.csv",
    "ling": "https://zenodo.org/records/8339691/files/Ling.csv?download=1",
}

# How many rows to keep per source, and the label that source maps to.
PLAN = {
    "enron": (1200, 0),         # legitimate
    "spamassassin": (800, 0),   # legitimate only
    "ling": (800, 0),           # legitimate mailing lists and newsletters
    "nazario": (1400, 1),       # phishing
    "nigerian": (1100, 1),      # fraud / phishing
}


def download(name: str, url: str, folder: Path) -> Path:
    path = folder / f"{name}.csv"
    if path.exists() and path.stat().st_size > 1000:
        print(f"  {name}: cached ({path.stat().st_size // 1024} KB)")
        return path
    print(f"  {name}: downloading ...")
    request = urllib.request.Request(url, headers={"User-Agent": "phishguard-dataset/1.0"})
    with urllib.request.urlopen(request, timeout=180) as response:
        path.write_bytes(response.read())
    print(f"  {name}: {path.stat().st_size // 1024} KB")
    return path


def clean(text: str) -> str:
    text = " ".join((text or "").split())
    if len(text) > BODY_LIMIT:
        cut = text[:BODY_LIMIT]
        space = cut.rfind(" ")
        if space > BODY_LIMIT - 200:
            cut = cut[:space]
        text = cut + " ..."
    return text


def read_rows(path: Path, want_label: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for raw in csv.DictReader(handle):
            if (raw.get("label") or "").strip() != str(want_label):
                continue
            body = clean(raw.get("body", ""))
            if len(body) < 60:
                continue
            rows.append(
                {
                    "subject": clean(raw.get("subject", ""))[:200],
                    "body": body,
                    "label": str(want_label),
                }
            )
    return rows


def build(source_dir: Path, cache: Path, out: Path) -> None:
    print("Preparing source files")
    paths = {}
    for name, url in SOURCES.items():
        if source_dir is not None:
            paths[name] = source_dir / f"{name}.csv"
            if not paths[name].exists():
                raise SystemExit(f"missing {paths[name]}")
        else:
            paths[name] = download(name, url, cache)

    rng = random.Random(SEED)
    picked: list[dict[str, str]] = []
    origins: dict[str, int] = {}

    for name, (limit, label) in PLAN.items():
        rows = read_rows(paths[name], label)
        rng.shuffle(rows)
        rows = rows[:limit]
        for row in rows:
            row["source"] = name
        picked.extend(rows)
        origins[name] = len(rows)
        print(f"  kept {len(rows):5d} from {name}")

    rng.shuffle(picked)

    # Drop exact duplicates so the same mail cannot land in train and test.
    seen: set[str] = set()
    unique: list[dict[str, str]] = []
    for row in picked:
        digest = hashlib.sha1((row["subject"] + "\n" + row["body"]).encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(row)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["subject", "body", "label", "source"])
        writer.writeheader()
        writer.writerows(unique)

    phishing = sum(1 for row in unique if row["label"] == "1")
    legit = len(unique) - phishing
    print(f"\nWrote {len(unique)} emails ({phishing} phishing, {legit} legitimate)")
    print(f"  -> {out}  ({out.stat().st_size // 1024} KB)")
    print(f"  per source: {origins}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/emails.csv from public corpora.")
    parser.add_argument("--source-dir", type=Path, help="folder that already holds enron.csv, nazario.csv, ...")
    parser.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "phishguard-cache")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    if args.source_dir is not None:
        args.source_dir = args.source_dir.resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    build(args.source_dir, args.cache, args.out)


if __name__ == "__main__":
    main()
