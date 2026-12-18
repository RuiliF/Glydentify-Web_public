import json
import os
import requests
from src.utils.esm_client import predict_structure

# CCD codes for nucleotide-sugar donors and their diphosphate products as they
# commonly appear in glycosyltransferase active sites.

_AA3_TO_1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z", "XLE": "J", "UNK": "X",
    "MSE": "M", "SEP": "S", "TPO": "T", "PTR": "Y", "CSO": "C",
}


def _longest_chain_sequence(chains: dict[str, list[str]]) -> tuple[str | None, str | None]:
    best_chain = None
    best_seq = ""
    for chain_id, residues in chains.items():
        seq = "".join(residues)
        if len(seq) > len(best_seq):
            best_chain = chain_id
            best_seq = seq
    return (best_seq or None), best_chain


def extract_sequence_from_structure(pdb_path: str) -> dict:
    """
    Recover a protein sequence from a PDB file.

    SEQRES is preferred because it represents the declared polymer sequence.
    If SEQRES is absent, ordered unique ATOM residues are used as a fallback.
    """
    result = {"sequence": None, "source": None, "chain_id": None, "length": 0}
    if not pdb_path or not os.path.exists(pdb_path):
        return result

    seqres_chains: dict[str, list[str]] = {}
    atom_chains: dict[str, list[str]] = {}
    seen_atom_residues: set[tuple[str, str, str]] = set()

    try:
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                rec = line[:6].strip()
                if rec == "SEQRES":
                    chain_id = (line[11].strip() if len(line) > 11 else "") or "_"
                    residues = line[19:].split()
                    if residues:
                        seqres_chains.setdefault(chain_id, []).extend(
                            _AA3_TO_1.get(res.upper(), "X") for res in residues
                        )
                elif rec == "ATOM":
                    if len(line) < 27:
                        continue
                    resname = line[17:20].strip().upper()
                    aa = _AA3_TO_1.get(resname)
                    if not aa:
                        continue
                    chain_id = (line[21].strip() if len(line) > 21 else "") or "_"
                    resseq = line[22:26].strip()
                    icode = line[26].strip()
                    key = (chain_id, resseq, icode)
                    if key in seen_atom_residues:
                        continue
                    seen_atom_residues.add(key)
                    atom_chains.setdefault(chain_id, []).append(aa)
    except Exception as e:
        print(f"Structure sequence extraction failed for {pdb_path}: {e}")
        return result

    seq, chain_id = _longest_chain_sequence(seqres_chains)
    if seq:
        return {"sequence": seq, "source": "structure_seqres", "chain_id": chain_id, "length": len(seq)}

    seq, chain_id = _longest_chain_sequence(atom_chains)
    if seq:
        return {"sequence": seq, "source": "structure_atom", "chain_id": chain_id, "length": len(seq)}

    return result


_NUCLEOTIDE_SUGAR_CCDS: frozenset[str] = frozenset({
    # Nucleotide diphosphate cores (product after sugar transfer / analog structures)
    "UDP", "GDP", "TDP", "CDP", "CMP",
    # Intact nucleotide-sugar CCD codes catalogued in the PDB CCD
    "UPG",   # UDP-D-glucose
    "GFL",   # GDP-beta-L-fucose
    "GOM",   # GDP-alpha-D-mannose
    "UAG",   # UDP-D-GalNAc-related
    "DTP",   # dTDP
})


def download_pdb(pdb_id: str, output_path: str) -> bool:
    """Download PDB file from RCSB."""
    if os.path.exists(output_path):
        return True
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    print(f"Downloading PDB {pdb_id} from {url}...")
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            with open(output_path, "w") as f:
                f.write(r.text)
            return True
        print(f"PDB fetch failed: {r.status_code}")
    except Exception as e:
        print(f"Error downloading PDB: {e}")
    return False


def download_afdb_structure(uniprot_id: str, output_path: str):
    """Download AlphaFold structure using API or version fallback."""
    if os.path.exists(output_path):
        return True

    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
    try:
        print(f"Querying AFDB API for {uniprot_id}...")
        resp = requests.get(api_url, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and len(data) > 0:
                pdb_url = data[0].get("pdbUrl")
                if pdb_url:
                    r = requests.get(pdb_url, timeout=30)
                    if r.status_code == 200:
                        with open(output_path, "w") as f:
                            f.write(r.text)
                        print("Successfully downloaded structure from AFDB API")
                        return True
    except Exception as e:
        print(f"AFDB API query failed: {e}")

    print("Falling back to version guessing...")
    for v in ["v6", "v5", "v4", "v3", "v2", "v1"]:
        url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_{v}.pdb"
        print(f"Downloading AFDB structure for {uniprot_id} ({v})...")
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200:
                with open(output_path, "w") as f:
                    f.write(r.text)
                print(f"Successfully downloaded {v}")
                return v
        except Exception as e:
            print(f"Error downloading AFDB {v}: {e}")

    print(f"AFDB fetch failed for all versions.")
    return False


def _query_pdb_ligands(pdb_ids: list[str]) -> dict[str, list[str]]:
    """
    Query RCSB GraphQL for non-polymer entity CCD IDs for a batch of PDB entries.
    Returns {PDBID: [ccd_id, ...]} (keys are upper-cased).
    """
    if not pdb_ids:
        return {}
    ids_json = json.dumps([pid.upper() for pid in pdb_ids])
    query = (
        "{ entries(entry_ids: " + ids_json + ") {"
        "  rcsb_id"
        "  nonpolymer_entities {"
        "    nonpolymer_comp { chem_comp { id } }"
        "  }"
        "} }"
    )
    try:
        resp = requests.post(
            "https://data.rcsb.org/graphql",
            json={"query": query},
            timeout=15,
        )
        if not resp.ok:
            return {}
        result: dict[str, list[str]] = {}
        for entry in (resp.json().get("data") or {}).get("entries") or []:
            eid = (entry.get("rcsb_id") or "").upper()
            ccds: list[str] = []
            for npe in entry.get("nonpolymer_entities") or []:
                cid = (
                    ((npe.get("nonpolymer_comp") or {}).get("chem_comp") or {})
                    .get("id")
                )
                if cid:
                    ccds.append(cid.upper())
            result[eid] = ccds
        return result
    except Exception as e:
        print(f"RCSB GraphQL ligand query failed: {e}")
        return {}


def _select_best_pdb(pdb_refs: list[dict]) -> dict | None:
    """
    Choose the best PDB ref from a list.

    Priority:
      1. Has a nucleotide-sugar / nucleotide-diphosphate ligand (donor sugar).
      2. Within each tier: X-ray first, then sorted by ascending resolution.

    Falls back to the first entry if none have nucleotide-sugar ligands.
    """
    if not pdb_refs:
        return None

    ligand_map = _query_pdb_ligands([r["id"] for r in pdb_refs])

    def _rank(r: dict) -> tuple:
        method = r.get("method", "").upper()
        is_xray = 1 if ("X-RAY" in method or "XRAY" in method) else 0
        try:
            res = float(r.get("resolution", "99").split()[0])
        except Exception:
            res = 99.0
        return (-is_xray, res)

    with_sugar, without_sugar = [], []
    for ref in pdb_refs:
        ccds = set(ligand_map.get(ref["id"].upper(), []))
        if ccds & _NUCLEOTIDE_SUGAR_CCDS:
            with_sugar.append(ref)
        else:
            without_sugar.append(ref)

    pool = with_sugar if with_sugar else without_sugar
    pool.sort(key=_rank)
    chosen = pool[0] if pool else None
    if chosen:
        tier = "with nucleotide-sugar ligand" if with_sugar else "no nucleotide-sugar ligand found"
        print(f"Selected PDB {chosen['id']} ({tier})")
    return chosen


def _extract_chains(pdb_path: str, chain_ids: list[str], output_path: str) -> bool:
    """
    Write a new PDB containing only ATOM/HETATM/SEQRES records for `chain_ids`.
    Header/REMARK/CRYST1 records are preserved.  Returns True on success.
    """
    if not chain_ids:
        return False
    wanted = {c.upper() for c in chain_ids}
    kept: list[str] = []
    try:
        with open(pdb_path, "r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                rec = line[:6].strip()
                if rec in ("ATOM", "HETATM"):
                    ch = line[21] if len(line) > 21 else " "
                    if ch.upper() in wanted:
                        kept.append(line)
                elif rec == "SEQRES":
                    ch = line[11] if len(line) > 11 else " "
                    if ch.upper() in wanted:
                        kept.append(line)
                elif rec in (
                    "HEADER", "TITLE", "COMPND", "SOURCE", "REMARK",
                    "CRYST1", "ORIGX1", "ORIGX2", "ORIGX3",
                    "SCALE1", "SCALE2", "SCALE3",
                ):
                    kept.append(line)
                elif rec == "END":
                    kept.append(line)
        # Only write if we actually have ATOM records for the requested chains
        if not any(l[:6].strip() == "ATOM" for l in kept):
            print(f"Chain extraction: no ATOM records found for chains {chain_ids} in {pdb_path}")
            return False
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.writelines(kept)
        return True
    except Exception as e:
        print(f"Chain extraction error: {e}")
        return False


def acquire_structure(metadata: dict, sequence: str, primary_id: str, output_dir: str = "results") -> dict:
    """
    Attempt to acquire a structure for the query protein.

    Order of preference:
      1. RCSB PDB — best entry selected by nucleotide-sugar ligand presence,
         then by X-ray / resolution; query chain extracted from the full assembly.
      2. AlphaFold DB.
      3. ESMFold (sequences ≤ 400 aa).

    Returns dict with {path: str, source: str}.
    """
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. RCSB PDB ──────────────────────────────────────────────────────────
    pdb_refs: list[dict] = metadata.get("pdb_refs") or []

    # Backward compatibility: older metadata may only have pdb_structure string.
    if not pdb_refs:
        pdb_id_raw = metadata.get("pdb_structure") or ""
        if pdb_id_raw and not pdb_id_raw.startswith("AFDB:"):
            clean = pdb_id_raw.split(":")[1] if ":" in pdb_id_raw else pdb_id_raw
            pdb_refs = [{"id": clean, "chains": [], "method": "", "resolution": ""}]

    # Strip any AFDB entries that were accidentally stored in pdb_refs
    pdb_refs = [r for r in pdb_refs if r.get("id") and not str(r["id"]).upper().startswith("AF-")]

    if pdb_refs:
        best = _select_best_pdb(pdb_refs)
        if best:
            pid = best["id"].upper()
            raw_path = os.path.join(output_dir, f"{pid}_raw.pdb")
            if os.path.exists(raw_path) or download_pdb(pid, raw_path):
                chains = best.get("chains") or []
                if chains:
                    chain_tag = "".join(chains)
                    out_path = os.path.join(output_dir, f"{pid}_chain{chain_tag}.pdb")
                    if os.path.exists(out_path) or _extract_chains(raw_path, chains, out_path):
                        chain_str = "/".join(chains)
                        return {
                            "path": out_path,
                            "source": f"RCSB ({pid}, chain{('s' if len(chains) > 1 else '')} {chain_str})",
                        }
                # No chain annotation — use full assembly
                return {"path": raw_path, "source": f"RCSB ({pid})"}

    # ── 2. AlphaFold DB ───────────────────────────────────────────────────────
    target_af_id = None
    pdb_id_raw = metadata.get("pdb_structure") or ""
    if pdb_id_raw.startswith("AFDB:"):
        target_af_id = pdb_id_raw.split(":")[1]
    elif primary_id:
        target_af_id = primary_id

    if target_af_id:
        path = os.path.join(output_dir, f"AF-{target_af_id}.pdb")
        version_used = "Cached"
        if not os.path.exists(path):
            res = download_afdb_structure(target_af_id, path)
            version_used = res if (isinstance(res, str) and res.startswith("v")) else "API/Main"
        if os.path.exists(path):
            return {"path": path, "source": f"AlphaFold DB ({version_used})"}

    # ── 3. ESMFold (≤ 400 aa) ────────────────────────────────────────────────
    if sequence:
        seq_len = len(sequence)
        safe_id = primary_id.replace(":", "_") if primary_id else "predicted"
        path = os.path.join(output_dir, f"{safe_id}.pdb")
        if os.path.exists(path):
            return {"path": path, "source": "ESMFold (Cached)"}
        print(f"No existing structure found. Checking sequence length: {seq_len} aa")
        if seq_len <= 400:
            print("Sequence within limit. Triggering ESMFold...")
            pdb_content = predict_structure(sequence)
            if pdb_content:
                with open(path, "w") as f:
                    f.write(pdb_content)
                return {"path": path, "source": "ESMFold (Predicted)"}
        else:
            print(f"Sequence too long for ESMFold ({seq_len} > 400). Skipping.")

    return {"path": None, "source": None}
