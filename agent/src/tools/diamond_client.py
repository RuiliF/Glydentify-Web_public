from src.utils.paths import database_path
import os
import subprocess
from typing import List, Dict
import re

_CAZY_FAMILY = re.compile(r"^(GT|GH|PL|CE|AA|CBM)\d+$", re.I)


def run_diamond_blastp(
    query_sequence: str,
    out_dir: str,
    db_path: str = database_path("CAZy.dmnd"),
    evalue: float = 0.01,
    max_target_seqs: int = 20,
    identity: float = 0.0,
    query_cover: float = 0.0,
) -> List[Dict]:
    """
    Runs DIAMOND BLASTp against a .dmnd database and returns hits as a list of dicts.

    Args:
        query_sequence:  Raw protein sequence string.
        out_dir:         Directory for intermediate files.
        db_path:         Path to the DIAMOND database (.dmnd).
        evalue:          Maximum e-value threshold.
        max_target_seqs: Maximum number of hits to return.
        identity:        Minimum % identity (0 = no filter, let evalue decide).
        query_cover:     Minimum query coverage % (0 = no filter).

    Returns:
        List of hit dicts with keys:
            id, identity, align_len, query_cover, evalue, bit_score, function, organism
    """
    if not query_sequence:
        return []

    os.makedirs(out_dir, exist_ok=True)

    query_fasta = os.path.join(out_dir, "diamond_query.fasta")
    with open(query_fasta, "w") as f:
        f.write(f">query\n{query_sequence}\n")

    tsv_out = os.path.join(out_dir, f"diamond_{os.path.basename(db_path)}.tsv")

    # Fields: query id, subject id, % identity, alignment length, query length,
    #         subject length, evalue, bitscore, subject title, query coverage
    cmd = [
        "diamond", "blastp",
        "--query",         query_fasta,
        "--db",            db_path,
        "--out",           tsv_out,
        "--outfmt", "6",
        "qseqid", "sseqid", "pident", "length", "qlen", "slen",
        "evalue", "bitscore", "stitle", "qcovhsp",
        "--evalue",        str(evalue),
        "--max-target-seqs", str(max_target_seqs),
        "--sensitive",
        "--quiet",
    ]

    if identity > 0:
        cmd += ["--id", str(identity)]
    if query_cover > 0:
        cmd += ["--query-cover", str(query_cover)]

    print(f"Running DIAMOND BLASTp against {os.path.basename(db_path)}...")
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        print(f"DIAMOND failed: {e.stderr}")
        return []
    except FileNotFoundError:
        print("diamond not found in PATH.")
        return []

    if not os.path.exists(tsv_out):
        return []

    return parse_diamond_tsv(tsv_out)


def parse_diamond_tsv(tsv_path: str) -> List[Dict]:
    """
    Parse DIAMOND tabular output (outfmt 6 with custom fields).

    Expected columns:
        qseqid sseqid pident length qlen slen evalue bitscore stitle [qcovhsp]
    """
    hits = []

    with open(tsv_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split("\t")
            if len(parts) < 9:
                continue

            try:
                sseqid    = parts[1]
                pident    = float(parts[2])
                align_len = int(parts[3])
                qlen      = int(parts[4])
                evalue    = float(parts[6])
                bitscore  = float(parts[7])
                stitle    = parts[8]
            except (ValueError, IndexError):
                continue

            # Alignment length counts gaps, so it can exceed the query length;
            # DIAMOND's own per-HSP query coverage does not. Older outputs
            # without that column fall back to the capped ratio.
            try:
                query_cover = round(float(parts[9]), 1)
            except (IndexError, ValueError):
                query_cover = round(min(100.0, align_len / qlen * 100.0), 1) if qlen > 0 else 0.0

            # Parse hit ID and description from stitle
            # CAZy format examples:
            #   "AAA12345.1 | GH13 | Glycoside hydrolase | Homo sapiens"
            #   "sp|P12345|GENE_ORG Description OS=Org"
            #   "AAA12345.1 hypothetical protein [Bacteroides thetaiotaomicron]"
            hit_id, function, organism = _parse_stitle(sseqid, stitle)

            hits.append({
                "id":          hit_id,
                "identity":    round(pident, 1),
                "align_len":   align_len,
                "query_cover": query_cover,
                "evalue":      evalue,
                "bit_score":   bitscore,
                "function":    function,
                "organism":    organism,
                "source":      "CAZy (DIAMOND)",
            })

    return hits


def _parse_stitle(sseqid: str, stitle: str) -> tuple:
    """
    Extract (hit_id, function, organism) from a DIAMOND subject title.
    Handles SwissProt (sp|...) and generic NCBI/CAZy formats.
    """
    hit_id   = sseqid
    function = stitle
    organism = "Unknown"

    if not stitle:
        return hit_id, function, organism

    # SwissProt: "sp|P12345|GENE_ORG Description OS=Organism OX=..."
    if stitle.startswith("sp|"):
        parts = stitle.split(" ", 1)
        id_block = parts[0]
        desc     = parts[1] if len(parts) > 1 else ""
        id_parts = id_block.split("|")
        if len(id_parts) >= 2:
            hit_id = id_parts[1]
        if "OS=" in desc:
            function = desc.split(" OS=")[0]
            rest = desc.split(" OS=")[1]
            for tag in (" OX=", " GN=", " PE=", " SV="):
                if tag in rest:
                    organism = rest.split(tag)[0]
                    break
            else:
                organism = rest
        else:
            function = desc
        return hit_id, function, organism

    # Pipe-delimited CAZy format: "ID | family | description | organism"
    if "|" in stitle:
        pipe_parts = [p.strip() for p in stitle.split("|")]
        # JGI genome entries lead with the family (sometimes repeated), not an
        # accession: "GT71|2306|Sacce1_GeneCatalog_proteins_20101210.aa.fasta",
        # "GT71|GT71|4034|Torde1_...". Name them by genome and protein id so a
        # family is never reported as a hit.
        families = 0
        while families < len(pipe_parts) and _CAZY_FAMILY.match(pipe_parts[families]):
            families += 1
        if families and len(pipe_parts) - families >= 2 and pipe_parts[families]:
            protein, genome = pipe_parts[families], pipe_parts[families + 1].split("_")[0]
            return f"{genome}:{protein}" if genome else protein, pipe_parts[0], organism
        hit_id   = pipe_parts[0] if pipe_parts[0] else sseqid
        function = pipe_parts[2] if len(pipe_parts) > 2 else pipe_parts[-1]
        organism = pipe_parts[-1] if len(pipe_parts) >= 4 else "Unknown"
        return hit_id, function, organism

    # NCBI generic: "ACC.1 description [Organism]"
    # hit_id comes from sseqid — more reliable than parsing stitle
    import re

    bracket_match = re.search(r'\[(.+?)\]', stitle)
    if bracket_match:
        organism = bracket_match.group(1)
        desc_part = stitle[:bracket_match.start()].strip()
    else:
        desc_part = stitle.strip()

    # Strip leading accession token from description.
    # NCBI stitle typically begins with the accession: "ACC.1 some description [Org]"
    # We remove it so function shows only the protein description.
    acc_prefix = re.match(r'^[A-Za-z0-9]+(?:\.[0-9]+)?\s+', desc_part)
    if acc_prefix:
        stripped = desc_part[acc_prefix.end():].strip()
        if stripped:                           # only strip if something remains
            desc_part = stripped

    function = desc_part if desc_part else stitle

    return hit_id, function, organism
