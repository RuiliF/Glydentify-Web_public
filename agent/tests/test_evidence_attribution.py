"""Offline regression tests: replay malformed model responses, never call a server."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.nodes import literature
from src.nodes.report import generate_report

class FixedLLM:
    def __init__(self, data): self.data = data
    def invoke(self, messages): return SimpleNamespace(content=json.dumps(self.data))

class EvidenceAttributionTests(unittest.TestCase):
    def test_protein_names_are_not_donors(self):
        out = literature.run_extraction_stage(FixedLLM({'donor': 'MNT1/KRE2 family (specifically CaMnt3, CaMnt4, CaMnt5)'}),
            'The Candida albicans MNT1/KRE2 mannosyl transferase family is represented by five members.')
        self.assertEqual(out['donors_positive'], [])

    def test_extraction_does_not_assume_target(self):
        out = literature.run_extraction_stage(FixedLLM({'donor': 'UDP-glucose'}),
            'Purified SiUGT03 used UDP-glucose as a donor in the assay.')
        self.assertNotEqual(out['entity_assayed'], 'Target')

    def test_unknown_query_does_not_launch_generic_fallback(self):
        with patch.object(literature, 'search_pubmed', return_value=[]) as search:
            literature.triage_literature({'primary_id': 'Unknown', 'metadata': {}, 'relevant_publications': []})
        search.assert_not_called()

    def test_legacy_target_flag_is_not_direct_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = {'primary_id': 'Unknown', 'metadata': {}, 'taxonomy_evidence': {},
                'session_dir': tmp, 'relevant_publications': [], 'tier_a_hits': [], 'tier_b_hits': [],
                'extracted_evidence': [{'entity_assayed': 'Target', 'donors_positive': ['UDP-Glc'],
                    'pmid': '43027907', 'source_paper': 'Unrelated plant study [PMID: 43027907]'}]}
            generate_report(state)
            data = json.loads((Path(tmp)/'artifacts.json').read_text())
            self.assertNotEqual(data['literature_evidence']['evidence_level'], 'Direct Experimental Evidence')

    def test_source_supported_target_survives(self):
        from src.utils.evidence_validation import evidence_scope
        quote = 'Purified Saccharomyces cerevisiae Mnt2 used GDP-mannose as donor in an assay.'
        data = {'donor': 'GDP-Man', 'donor_quotes': [quote], 'entity_assayed': 'Mnt2',
                'entity_relation': 'target', 'entity_ambiguous': False, 'identity_quotes': [quote]}
        context = {'target': {'id': 'P53059', 'gene_name': 'Mnt2', 'organism': 'Saccharomyces cerevisiae'}}
        out = literature.run_extraction_stage(FixedLLM(data), quote, context)
        self.assertEqual(out['donors_positive'], ['GDP-Man'])
        self.assertEqual(evidence_scope(out), 'direct')

    def test_same_gene_wrong_species_is_unresolved(self):
        from src.utils.evidence_validation import evidence_scope
        quote = 'Purified Candida albicans Mnt2 used GDP-mannose as donor in an assay.'
        data = {'donor': 'GDP-Man', 'donor_quotes': [quote], 'entity_assayed': 'Mnt2',
                'entity_relation': 'target', 'entity_ambiguous': False, 'identity_quotes': [quote]}
        out = literature.run_extraction_stage(FixedLLM(data), quote,
            {'target': {'id': 'P53059', 'gene_name': 'Mnt2', 'organism': 'Saccharomyces cerevisiae'}})
        self.assertEqual(evidence_scope(out), 'unresolved')

    def test_homolog_needs_identity_support_not_search_route(self):
        from src.utils.evidence_validation import evidence_scope
        quote = 'Purified protein Q12345 used UDP-GalA as donor in an assay.'
        data = {'donor': 'UDP-GalA', 'donor_quotes': [quote], 'entity_assayed': 'Q12345',
                'matched_entity_id': 'Q12345', 'entity_relation': 'homolog',
                'entity_ambiguous': False, 'identity_quotes': [quote]}
        context = {'target': {}, 'homologs': [{'id': 'Q12345'}], 'found_via': 'homolog_Q12345'}
        out = literature.run_extraction_stage(FixedLLM(data), quote, context)
        self.assertEqual(evidence_scope(out), 'homolog')
        self.assertEqual(out['donors_positive'], ['UDP-GalA'])
        data['identity_quotes'] = []
        out = literature.run_extraction_stage(FixedLLM(data), quote, context)
        self.assertEqual(evidence_scope(out), 'unresolved')

    def test_fabricated_quote_does_not_support_donor(self):
        out = literature.run_extraction_stage(FixedLLM({'donor': 'UDP-Glc',
            'donor_quotes': ['Purified enzyme used UDP-glucose as donor.']}), 'No substrate assay was reported.')
        self.assertEqual(out['donors_positive'], [])
        self.assertEqual(out['unverified_donors'], ['UDP-Glc'])

    def test_ambiguous_construct_is_not_direct(self):
        from src.utils.evidence_validation import validate_attribution
        quote = 'P16442 and its B mutant used different donors in activity assays.'
        data = {'entity_assayed': 'P16442', 'entity_relation': 'target',
                'entity_ambiguous': True, 'identity_quotes': [quote]}
        self.assertEqual(validate_attribution(data, quote, {'target': {'id': 'P16442'}})[0], 'unresolved')

    def test_unknown_target_still_searches_known_homolog(self):
        with patch.object(literature, 'search_pubmed', return_value=[]) as search:
            literature.retrieve_publications({'primary_id': 'Unknown', 'metadata': {},
                'tier_a_hits': [{'id': 'Q12345', 'identity': 80, 'gene_name': 'ABC1', 'organism': 'Homo sapiens'}],
                'literature_search_mode': 'fast'})
        queries = [c.args[0] for c in search.call_args_list]
        # Searched by gene name in its species; the accession rides along.
        self.assertEqual(queries, ['(Q12345[tiab] OR (("ABC1"[tiab]) AND "Homo sapiens"[tiab]))'])

    def test_homolog_without_gene_name_does_not_spend_the_search_budget(self):
        with patch.object(literature, 'search_pubmed', return_value=[]) as search:
            out = literature.retrieve_publications({'primary_id': 'Unknown', 'metadata': {},
                'tier_a_hits': [{'id': 'Q12345', 'identity': 80}], 'literature_search_mode': 'fast'})
        search.assert_not_called()
        self.assertEqual(out['homolog_search_scope']['skipped_no_gene_name'], 1)

    def test_curated_homologs_are_searched_before_closer_unstudied_orthologs(self):
        tier_a = [
            {'id': 'QID84852.1', 'identity': 99.6, 'gene_name': 'MNT2', 'organism': 'Saccharomyces pastorianus'},
            {'id': 'AHX23994.1', 'identity': 74.6, 'gene_name': 'MNT2', 'organism': 'Saccharomyces uvarum'},
            {'id': 'P53745', 'identity': 61.2, 'gene_name': 'MNT4', 'reviewed': True,
             'organism': 'Saccharomyces cerevisiae (strain ATCC 204508 / S288c)'},
            {'id': 'QAB12345.1', 'identity': 65.0, 'gene_name': 'KTR1', 'ec_number': '2.4.1.131',
             'organism': 'Kluyveromyces lactis'},
        ]

        def searched(mode):
            with patch.object(literature, 'search_pubmed', return_value=[]):
                out = literature.retrieve_publications({'primary_id': 'Unknown', 'metadata': {},
                    'tier_a_hits': tier_a, 'literature_search_mode': mode})
            return [s['id'] for s in out['homolog_search_scope']['searched']]

        # One search in fast mode: it goes to a curated homolog, not the 99.6% ortholog.
        self.assertEqual(searched('fast'), ['QAB12345.1'])
        # Curated first, then the rest; each group by identity.
        self.assertEqual(searched('deep'), ['QAB12345.1', 'P53745', 'QID84852.1', 'AHX23994.1'])

if __name__ == '__main__': unittest.main()
