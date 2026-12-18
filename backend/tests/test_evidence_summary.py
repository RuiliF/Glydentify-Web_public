from app.evidence_service import EvidenceService


def test_extract_summary_uses_inferred_fold_when_predicted_fold_missing():
    summary = EvidenceService._extract_summary(
        {
            "predicted_fold": None,
            "taxonomy_evidence": {"Inferred_Fold": "GT-A"},
            "literature_evidence": {},
        }
    )

    assert summary["predicted_fold"] is None
    assert summary["display_fold"] == "GT-A"
    assert summary["fold_source"] == "family_mapping"


def test_extract_summary_prefers_family_fold_over_structural_fold():
    summary = EvidenceService._extract_summary(
        {
            "predicted_fold": "GT-B",
            "taxonomy_evidence": {"Inferred_Fold": "GT-A"},
            "literature_evidence": {},
        }
    )

    assert summary["display_fold"] == "GT-A"
    assert summary["fold_source"] == "family_mapping"


def test_extract_summary_falls_back_to_structural_fold():
    summary = EvidenceService._extract_summary(
        {
            "predicted_fold": "GT-C",
            "taxonomy_evidence": {"Inferred_Fold": None},
            "literature_evidence": {},
        }
    )

    assert summary["display_fold"] == "GT-C"
    assert summary["fold_source"] == "foldseek"


def test_extract_summary_keeps_the_fold_a_run_recorded():
    summary = EvidenceService._extract_summary(
        {
            "predicted_fold": "GT-B",
            "display_fold": "GT-B",
            "fold_source": "foldseek",
            "taxonomy_evidence": {"Inferred_Fold": "GT-A"},
            "literature_evidence": {},
        }
    )

    assert summary["display_fold"] == "GT-B"
    assert summary["fold_source"] == "foldseek"


def test_extract_summary_canonicalizes_direct_donor_evidence():
    raw = [
        "UDP-GalNAc for A-transferase activity; UDP-Gal for B-transferase activity",
        "UDP-galactose (for B-transferase activity)",
        "UDP-N-acetylgalactosamine (for A-transferase activity)",
        "UDP, UDP-GalNAc, UDP-Gal",
        "UDP-Gal (B-donor), UDP-GalNAc (A-donor)",
    ]

    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "direct_donors": raw,
                "homolog_donors": [],
            }
        }
    )

    assert summary["direct_donors"] == ["UDP-GalNAc", "UDP-Gal"]
    assert summary["direct_donor_chips"] == ["UDP-GalNAc", "UDP-Gal"]
    assert summary["direct_donor_raw"] == raw



def test_extract_summary_canonicalizes_direct_acceptor_evidence():
    raw = [
        "Synthetic H-antigen analog Fucα1-2Gal-O(CH2)7CH3",
        "Fucalpha1-2Gal acceptor substrate",
    ]

    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "direct_acceptors": raw,
                "homolog_acceptors": [],
            }
        }
    )

    assert summary["direct_acceptors"] == ["H-antigen"]
    assert summary["direct_acceptor_chips"] == ["H-antigen"]
    assert summary["direct_acceptor_raw"] == raw


def test_extract_summary_preserves_inferred_acceptor_context():
    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "acceptor_evidence_level": "Inferred from Context",
                "acceptor_basis": "organism lineage context",
                "inferred_acceptor_chips": ["cell-wall polysaccharide"],
            }
        }
    )

    assert summary["acceptor_evidence_level"] == "Inferred from Context"
    assert summary["acceptor_basis"] == "organism lineage context"
    assert summary["inferred_acceptors"] == ["cell-wall polysaccharide"]

def test_extract_predictions_uses_top_probability_not_selected_attention_donor():
    rows = EvidenceService._extract_predictions(
        {
            "donor": "GDP-Mannose",
            "selected_probability": 0.07,
            "probabilities": [
                {"donor": "UDP-Galactose", "probability": 0.91},
                {"donor": "UDP-N-Acetylglucosamine", "probability": 0.90},
                {"donor": "GDP-Mannose", "probability": 0.07},
            ],
        }
    )

    assert rows == [
        {
            "UDP-Galactose": 0.91,
            "UDP-N-Acetylglucosamine": 0.90,
            "GDP-Mannose": 0.07,
            "predicted_donor": "UDP-Galactose",
            "score": 0.91,
            "selected_attention_donor": "GDP-Mannose",
            "selected_attention_score": 0.07,
        }
    ]


def test_extract_summary_marks_legacy_aggregate_homolog_donor_unattributed():
    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "homolog_donor_chips": ["UDP-Gal"],
                "homolog_donor_raw": ["UDP-Galactose"],
                "homolog_papers": [],
            }
        }
    )

    assert summary["homolog_donor_claims"] == []
    assert summary["unattributed_homolog_donors"] == ["UDP-Gal"]


def test_extract_summary_passes_source_linked_claims():
    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "donor_claims": [
                    {
                        "kind": "donor",
                        "scope": "homolog",
                        "value": "UDP-Glc",
                        "pmid": "123",
                        "title": "Example paper",
                        "via_homolog": "Q1ABC2",
                        "identity": "82.5",
                    }
                ],
                "homolog_donor_chips": ["UDP-Glc"],
            }
        }
    )

    assert summary["homolog_donor_claims"] == [
        {
            "kind": "donor",
            "scope": "homolog",
            "value": "UDP-Glc",
            "pmid": "123",
            "title": "Example paper",
            "via_homolog": "Q1ABC2",
            "identity": "82.5",
        }
    ]
    assert summary["unattributed_homolog_donors"] == []


def test_extract_summary_filters_placeholder_acceptors():
    summary = EvidenceService._extract_summary(
        {
            "literature_evidence": {
                "direct_acceptor_chips": ["Unknown N/A GT31", "N-glycan"],
                "inferred_acceptor_chips": ["Unknown", "cell-wall polysaccharide"],
            }
        }
    )

    assert summary["direct_acceptors"] == ["N-glycan"]
    assert summary["inferred_acceptors"] == ["cell-wall polysaccharide"]


def test_extract_summary_exposes_attribution_review_status():
    summary = EvidenceService._extract_summary({
        "evidence_validation_version": 2,
        "literature_evidence": {"unresolved_extractions_count": 2},
    })
    assert summary["unresolved_extractions_count"] == 2
    assert summary["legacy_attribution"] is False
    assert EvidenceService._extract_summary({"literature_evidence": {}})["legacy_attribution"] is True
