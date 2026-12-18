"""Compare a query sequence against the Glydentify training set.

A donor prediction for a sequence nearly identical to a training example is
close to recall; the same prediction for a remote sequence is extrapolation.
Reporting that distance lets a reader weight the prediction accordingly, so it
is provenance rather than an accuracy metric.

The database is built by scripts/build_training_db.py and lives under db/, which
is gitignored -- if it is absent this returns a result saying so rather than
failing the run.
"""
from __future__ import annotations
from src.utils.paths import database_path

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

TRAINING_DB = os.getenv("GLYDENTIFY_TRAINING_DB") or database_path("training/trainingDB")

# Search settings, reported alongside the result. They matter for interpreting a
# negative: "no hit" means no alignment passed these thresholds, which is not the
# same as measuring 0% identity.
SEARCH_SENSITIVITY = "5.7"
SEARCH_EVALUE = 0.001

# Bands used to phrase the disclaimer. Chosen to separate "the model has
# effectively seen this" from "this is a genuine extrapolation".
_BANDS = [
    (95.0, "near-identical", "A near-identical sequence is in the training set; treat the prediction as close to recall rather than generalisation."),
    (70.0, "close", "A close relative is in the training set, so the prediction is well supported by training data."),
    (40.0, "moderate", "The closest training sequence is a moderate homolog; the prediction generalises beyond memorisation."),
    (0.0,  "remote", "No close training relative was found; the prediction is an extrapolation and warrants more scepticism."),
]


def _band(identity: float) -> tuple[str, str]:
    for threshold, label, note in _BANDS:
        if identity >= threshold:
            return label, note
    return _BANDS[-1][1], _BANDS[-1][2]


def _parse_header(header: str) -> dict[str, str]:
    parts = header.split()
    # Ids are "<accession>|<fold>" so a sequence present in both training sets
    # can appear once per fold; the fold is also carried as its own key below.
    raw_id = parts[0] if parts else ""
    out: dict[str, str] = {"accession": raw_id.split("|", 1)[0]}
    for token in parts[1:]:
        if "=" in token:
            key, _, value = token.partition("=")
            out[key] = value.replace("_", " ")
    return out


def training_set_similarity(sequence: str, work_dir: str | None = None,
                            db_path: str | None = None,
                            fold_hint: str | None = None) -> dict[str, Any]:
    """Return the closest training-set match for ``sequence``.

    ``fold_hint`` ("gta"/"gtb") selects which model's training set the headline
    figure describes; the per-fold breakdown is always included.
    """
    db = Path(db_path or TRAINING_DB)
    if not Path(str(db) + ".dbtype").exists() and not db.exists():
        return {
            "available": False,
            "reason": (
                f"training database not found at {db}; "
                "build it with scripts/build_training_db.py"
            ),
        }
    if not sequence or not shutil.which("mmseqs"):
        return {"available": False, "reason": "mmseqs not installed or empty sequence"}

    tmp = Path(work_dir or tempfile.mkdtemp(prefix="trainsim-"))
    tmp.mkdir(parents=True, exist_ok=True)
    query = tmp / "query.fasta"
    query.write_text(f">query\n{sequence}\n")
    result = tmp / "training_similarity.m8"

    try:
        subprocess.run(
            ["mmseqs", "easy-search", str(query), str(db), str(result),
             str(tmp / "mmseqs_tmp"),
             "--format-output", "target,pident,alnlen,qcov,tcov,evalue,bits,theader",
             "-s", "5.7", "-e", str(SEARCH_EVALUE), "--max-seqs", "50", "-v", "1"],
            check=True, capture_output=True, text=True, timeout=600,
        )
    except subprocess.CalledProcessError as exc:
        return {"available": False, "reason": f"mmseqs failed: {(exc.stderr or '')[-300:]}"}
    except subprocess.TimeoutExpired:
        return {"available": False, "reason": "mmseqs timed out"}

    hits: list[dict[str, Any]] = []
    if result.exists():
        for line in result.read_text().splitlines():
            f = line.split("\t")
            if len(f) < 7:
                continue
            meta = _parse_header(f[7]) if len(f) > 7 else {"accession": f[0]}
            hits.append({
                "accession": meta.get("accession") or f[0],
                "identity": float(f[1]) * (100.0 if float(f[1]) <= 1.0 else 1.0),
                "alignment_length": int(f[2]),
                "query_coverage": round(float(f[3]) * 100, 1),
                "target_coverage": round(float(f[4]) * 100, 1),
                "evalue": float(f[5]),
                "bits": float(f[6]),
                "fold": meta.get("fold", ""),
                "donor": meta.get("donor", ""),
            })

    if not hits:
        # No alignment cleared the threshold. Identity is undefined here, not
        # zero: reporting 0.0 would imply a measurement was made and came back
        # empty, when in fact nothing was comparable enough to align.
        return {
            "available": True,
            "detected": False,
            "max_identity": None,
            "band": "none detected",
            "interpretation": (
                f"No training sequence aligned at MMseqs2 sensitivity "
                f"{SEARCH_SENSITIVITY} with E-value <= {SEARCH_EVALUE}. Similarity is "
                "below the detection threshold rather than measured at zero; in "
                "practice this means no recognisable homolog in the training set, "
                "and the query may not be a glycosyltransferase. A prediction will "
                "still be produced but has no training support behind it."
            ),
            "closest": None,
            "hits_considered": 0,
            "search": {
                "sensitivity": SEARCH_SENSITIVITY,
                "evalue": SEARCH_EVALUE,
                "max_seqs": 50,
            },
        }

    hits.sort(key=lambda h: h["identity"], reverse=True)

    # The two folds are separate models trained on separate sets, so similarity
    # to the *other* fold's training data says nothing about how much this
    # prediction leans on memorised examples. Report per fold and let the caller
    # use the one matching the model that ran.
    by_fold: dict[str, Any] = {}
    for fold in ("gta", "gtb"):
        fold_hits = [h for h in hits if (h.get("fold") or "").lower() == fold]
        if not fold_hits:
            continue
        top = fold_hits[0]
        f_label, f_note = _band(top["identity"])
        by_fold[fold] = {
            "max_identity": round(top["identity"], 1),
            "band": f_label,
            "interpretation": f_note,
            "closest": top,
            "hits_considered": len(fold_hits),
        }

    best = hits[0]
    label, note = _band(best["identity"])
    result = {
        "available": True,
        "detected": True,
        "search": {
            "sensitivity": SEARCH_SENSITIVITY,
            "evalue": SEARCH_EVALUE,
            "max_seqs": 50,
        },
        "max_identity": round(best["identity"], 1),
        "band": label,
        "interpretation": note,
        "closest": best,
        "hits_considered": len(hits),
        "database": str(db),
        "by_fold": by_fold,
    }

    # When the caller knows which model ran, lead with that fold's number.
    fold_key = (fold_hint or "").lower()
    if fold_key in by_fold:
        result.update(
            {
                "fold": fold_key,
                "max_identity": by_fold[fold_key]["max_identity"],
                "band": by_fold[fold_key]["band"],
                "interpretation": by_fold[fold_key]["interpretation"],
                "closest": by_fold[fold_key]["closest"],
                "hits_considered": by_fold[fold_key]["hits_considered"],
            }
        )
    elif fold_key:
        # Nothing from the requested fold aligned. Reporting the overall best
        # here would label another fold's hit as this fold's similarity -- the
        # headline number would be identical whichever fold was selected, and
        # attributed to the wrong training set. Report it as undetected for this
        # fold and carry the cross-fold hit separately.
        other = {
            "fold": best.get("fold"),
            "max_identity": round(best["identity"], 1),
            "closest": best,
        }
        result.update(
            {
                "fold": fold_key,
                "detected": False,
                "max_identity": None,
                "band": "none detected",
                "closest": None,
                "hits_considered": 0,
                "other_fold_best": other,
                "interpretation": (
                    f"No {fold_key.upper()} training sequence aligned at MMseqs2 "
                    f"sensitivity {SEARCH_SENSITIVITY} with E-value <= {SEARCH_EVALUE}. "
                    f"The {fold_key.upper()} model has no recognisable relative of this "
                    "sequence to draw on. "
                    + (
                        f"(The closest match in the whole training set is "
                        f"{other['closest'].get('accession')} at {other['max_identity']}% "
                        f"identity, but it belongs to the "
                        f"{str(other['fold']).upper()} set, which is a different model.)"
                        if other.get("fold")
                        else ""
                    )
                ),
            }
        )
    return result
