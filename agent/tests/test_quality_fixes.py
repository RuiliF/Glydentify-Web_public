import json
from pathlib import Path

from src.nodes import taxonomy
from src.nodes.report import ReferenceManager, generate_report
from src.tools.structure_client import extract_sequence_from_structure
from src.tools.uniprot_client import fetch_uniparc_sequence


def test_extract_sequence_from_structure_prefers_seqres(tmp_path):
    pdb = tmp_path / "model.pdb"
    pdb.write_text(
        "SEQRES   1 A    4  MET GLY SER THR\n"
        "ATOM      1  N   MET A   1      11.104  13.207  12.091  1.00 90.00           N\n"
        "ATOM      2  CA  MET A   1      12.000  13.000  12.000  1.00 90.00           C\n"
        "ATOM      3  N   GLY A   2      13.000  13.000  12.000  1.00 90.00           N\n"
        "END\n",
        encoding="utf-8",
    )

    recovered = extract_sequence_from_structure(str(pdb))

    assert recovered["sequence"] == "MGST"
    assert recovered["source"] == "structure_seqres"
    assert recovered["chain_id"] == "A"
    assert recovered["length"] == 4


def test_extract_sequence_from_structure_atom_fallback(tmp_path):
    pdb = tmp_path / "model.pdb"
    pdb.write_text(
        "ATOM      1  N   MSE B   1      11.104  13.207  12.091  1.00 90.00           N\n"
        "ATOM      2  CA  MSE B   1      12.000  13.000  12.000  1.00 90.00           C\n"
        "ATOM      3  N   GLY B   2      13.000  13.000  12.000  1.00 90.00           N\n"
        "END\n",
        encoding="utf-8",
    )

    recovered = extract_sequence_from_structure(str(pdb))

    assert recovered["sequence"] == "MG"
    assert recovered["source"] == "structure_atom"
    assert recovered["chain_id"] == "B"


def test_fetch_uniparc_sequence_parses_fasta(monkeypatch):
    class Response:
        status_code = 200
        text = ">UPI000 test\nMASE\n QV\n"

    monkeypatch.setattr("src.tools.uniprot_client.requests.get", lambda *args, **kwargs: Response())

    assert fetch_uniparc_sequence("upi0000000001") == "MASEQV"


def test_foldseek_uses_tm_score_not_identity(tmp_path, monkeypatch):
    query = tmp_path / "query.pdb"
    query.write_text("HEADER test\n", encoding="utf-8")

    def fake_run(cmd, check, capture_output, text):
        out_file = Path(cmd[4])
        out_file.write_text(
            "q\t1KWS.pdb_A\t0.07\t210\t1e-20\t80\t0.50\t0.52\n"
            "q\t1JG7.pdb_A\t0.25\t190\t1e-10\t60\t0.30\t0.31\n",
            encoding="utf-8",
        )
        return object()

    monkeypatch.setattr(taxonomy, "prepare_templates", lambda: None)
    monkeypatch.setattr(taxonomy.subprocess, "run", fake_run)

    result = taxonomy.run_foldseek_fallback(str(query), work_dir=str(tmp_path))

    assert result["hit"] == "GT-A"
    assert result["score"] == 0.52
    assert result["fident"] == 0.07


def test_reference_manager_ignores_genomic_context_placeholder():
    refs = ReferenceManager()

    assert refs.add("N/A (Genomic Context)") is None
    assert refs.refs == []


def test_reference_manager_renders_list_valued_assay():
    refs = ReferenceManager(
        pub_lookup={
            "12345": {
                "title": "Assay paper",
                "authors": "Smith et al.",
                "journal": "Journal",
                "year": "2026",
            }
        },
        evidence_by_pmid={
            "12345": [
                {
                    "donors_positive": ["UDP-Gal"],
                    "acceptors": ["glycan"],
                    "assay_type": ["recombinant expression", "kinetic assay"],
                }
            ]
        },
    )
    refs.add("Smith et al. (PMID:12345)")

    bibliography = "\n".join(refs.get_bibliography())

    assert "recombinant expression, kinetic assay" in bibliography
    assert "['recombinant expression', 'kinetic assay']" not in bibliography


def test_report_ignores_unknown_fold_glydentify_and_separates_context(tmp_path):
    state = {
        "input_query": "A0A0A9XTR6",
        "primary_id": "A0A0A9XTR6",
        "input_type": "UniProt",
        "organism": "Unknown",
        "canonical_sequence": "MASE",
        "sequence_source": "uniparc",
        "metadata": {
            "sequence_source": "uniparc",
            "accession_status": "Inactive",
            "local_structure_path": None,
            "structure_source": None,
        },
        "cazy_family": None,
        "predicted_fold": None,
        "family_confidence": "None",
        "taxonomy_evidence": {},
        "tier_a_hits": [],
        "tier_b_hits": [],
        "identical_accessions": [],
        "relevant_publications": [],
        "extracted_evidence": [
            {
                "entity_assayed": "Genomic Context Prediction",
                "donors_positive": ["UDP-GlcNAc"],
                "assay_type": "Genomic Neighborhood Analysis (Guilt by Association)",
                "source_paper": "N/A (Genomic Context)",
                "acceptors": [],
                "product_validation": "neighboring sugar genes",
            }
        ],
        "cluster_analysis_result": None,
        "glydentify_predictions": [{"UDP-GlcNAc": 0.99, "id": "A0A0A9XTR6"}],
        "session_dir": str(tmp_path),
        "messages": [],
    }

    result = generate_report(state)
    report = result["final_report"]
    artifacts = json.loads((tmp_path / "artifacts.json").read_text(encoding="utf-8"))

    assert "Untitled" not in report
    assert "Genomic Context Inference" in report
    assert "not publication-backed experimental evidence" in report
    assert artifacts["predicted_donor"] == "Unknown"
    assert artifacts["donor_scores"] == {}
    assert artifacts["glydentify_skip_reason"]
