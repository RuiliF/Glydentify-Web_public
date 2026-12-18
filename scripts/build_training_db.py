#!/usr/bin/env python3
"""Build the MMseqs2 training DB from Glydentify's tracked training CSVs."""
from __future__ import annotations

import argparse
import ast
import csv
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1] / "agent"
SOURCES = {fold: (f"{fold}/train.csv", f"{fold}_train.csv") for fold in ("gta", "gtb")}


def training_sources(data_dir: Path) -> dict[str, Path]:
    """Prefer tracked paths; support legacy flat filenames without requiring them."""
    sources = {}
    for fold, candidates in SOURCES.items():
        path = next((data_dir / name for name in candidates if (data_dir / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {fold} training CSV: expected {data_dir / candidates[0]}")
        sources[fold] = path
    return sources


def _clean_donor(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            value = ast.literal_eval(text)
            if isinstance(value, (list, tuple)):
                return ",".join(str(v).strip() for v in value if str(v).strip())
        except (ValueError, SyntaxError):
            text = text.strip("[]")
    return text.replace("'", "").replace('"', "").strip()


def build_fasta(data_dir: Path, out_fasta: Path) -> int:
    sources = training_sources(data_dir)
    seen: set[tuple[str, str]] = set()
    written = 0
    csv.field_size_limit(10_000_000)
    with out_fasta.open("w") as fh:
        for fold, path in sources.items():
            fold_count = 0
            with path.open(newline="") as src:
                reader = csv.DictReader(src)
                if "Sequence" not in (reader.fieldnames or []):
                    raise ValueError(f"{path} has no Sequence column")
                for row in reader:
                    seq = "".join((row.get("Sequence") or "").split()).upper()
                    acc = (row.get("Uniprot") or "").strip() or f"{fold}_{written}"
                    if not seq or (acc, fold) in seen:
                        continue
                    seen.add((acc, fold))
                    donor = _clean_donor(row.get("Nucleotide_Sugars") or row.get("Donor") or "")
                    fh.write(f">{acc}|{fold} fold={fold} donor={donor.replace(' ', '_') or 'NA'}\n")
                    for i in range(0, len(seq), 60):
                        fh.write(seq[i:i + 60] + "\n")
                    written += 1
                    fold_count += 1
            if not fold_count:
                raise ValueError(f"No training sequences found for {fold} in {path}")
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="Glydentify data/ with gta/train.csv and gtb/train.csv")
    db_root = Path(os.environ.get("RAG_DB_DIR") or AGENT_ROOT / "db").expanduser()
    if not db_root.is_absolute():
        db_root = AGENT_ROOT / db_root
    parser.add_argument("--out", type=Path, default=db_root / "training")
    args = parser.parse_args()
    if not shutil.which("mmseqs"):
        parser.error("mmseqs is not on PATH; install MMseqs2 (Ubuntu: sudo apt install mmseqs2)")
    try:
        training_sources(args.data_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    # Stage both FASTA and indexes so invalid input / a failed createdb leaves the
    # existing database alone. Do not rebuild while the service is querying it.
    with tempfile.TemporaryDirectory(prefix="training-build-", dir=args.out) as tmp:
        staged = Path(tmp)
        try:
            n = build_fasta(args.data_dir, staged / "training.fasta")
            subprocess.run(["mmseqs", "createdb", str(staged / "training.fasta"),
                            str(staged / "trainingDB")], check=True)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            parser.error(str(exc))
        # An optional precomputed index belongs to the old sequences.
        for old in args.out.glob("trainingDB.idx*"):
            old.unlink()
        for path in staged.iterdir():
            path.replace(args.out / path.name)
    print(f"Built {n} training entries at {args.out / 'trainingDB'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
