"""Offline regressions; synthetic model outputs are not biological evidence."""
import unittest
from unittest.mock import patch
from src.nodes import literature
from src.tools import pdf_client
from src.utils.evidence_validation import validate_attribution

class Mnt2RetrievalTests(unittest.TestCase):
    def test_fast_search_includes_protein_alias(self):
        state={'primary_id':'P53059','metadata':{'gene_name':'MNT2'},'organism':'Saccharomyces cerevisiae','literature_search_mode':'fast'}
        with patch.object(literature,'search_pubmed',return_value=[]) as search:
            literature.retrieve_publications(state)
        query=search.call_args_list[1].args[0]
        self.assertIn('"MNT2p"[tiab]',query)
        self.assertNotIn('[orgn]',query)
    def test_alias_identity_requires_matching_species(self):
        quote='Purified Saccharomyces cerevisiae Mnt2p catalyzed the reaction.'
        data={'entity_assayed':'Mnt2p','entity_relation':'target','entity_ambiguous':False,'identity_quotes':[quote]}
        context={'target':{'gene_name':'MNT2','organism':'Saccharomyces cerevisiae'}}
        self.assertEqual(validate_attribution(data,quote,context)[0],'direct')
        wrong=quote.replace('Saccharomyces cerevisiae','Candida albicans'); data['identity_quotes']=[wrong]
        self.assertEqual(validate_attribution(data,wrong,context)[0],'unresolved')
    def test_abstract_donor_does_not_skip_construct_lookup(self):
        cfg={'full_text_policy':'selective'}
        self.assertTrue(literature._should_fetch_full_text({'found_via':'gene_organism'},{'confidence':0.9},{'donors_positive':['GDP-Man']},cfg,'Mnt2p','Recombinant enzyme assay'))
    def test_ncbi_resolution_survives_europe_pmc_outage(self):
        with patch.object(pdf_client.LiteratureClient,'get_pmcid_via_elink',return_value='PMC13756512'), patch.object(pdf_client.requests,'get',side_effect=RuntimeError('offline')) as get:
            self.assertEqual(pdf_client._resolve_pmcid('42849732'),'PMC13756512')
            get.assert_not_called()
    def test_construct_quote_stays_attached_to_extraction(self):
        import json
        from types import SimpleNamespace
        quote = 'Recombinant Mnt2p lacking amino acids 1–25 was purified.'
        data = {'construct_details': 'deletion 1–25', 'construct_quotes': [quote], 'assay_type': 'recombinant assay'}
        llm = SimpleNamespace(invoke=lambda messages: SimpleNamespace(content=json.dumps(data)))
        result = literature.run_extraction_stage(llm, quote)
        self.assertEqual(result['construct_quotes'], [quote])
        self.assertIn(quote, result['assay_type'])
        data['construct_quotes'] = ['Invented deletion of residues 30–80.']
        result = literature.run_extraction_stage(llm, quote)
        self.assertEqual(result['construct_quotes'], [])
        self.assertEqual(result['construct_details'], 'Unknown')

    def test_abbreviated_species_needs_unambiguous_expansion(self):
        from src.utils.evidence_validation import organism_in_quote
        q = 'Mnt2p from S. cerevisiae was studied.'
        self.assertTrue(organism_in_quote(q, 'Saccharomyces cerevisiae', 'Saccharomyces cerevisiae. ' + q))
        self.assertFalse(organism_in_quote(q, 'Saccharomyces cerevisiae', q))
        self.assertFalse(organism_in_quote(q, 'Saccharomyces cerevisiae', 'Saccharomyces cerevisiae and Syntheticgenus cerevisiae. ' + q))
        self.assertFalse(organism_in_quote(q, 'Candida albicans', 'Candida albicans. ' + q))

    # Quotes qwen3.5:27b chose for PMID 42849732: they name Mnt2p, never its species.
    HIRA_QUOTES = [
        'Mnt2p, a member of glycosyltransferase family 71 (GT71), catalyzes the transfer of the fourth and fifth mannose residues of O -glycans via α-(1 → 3)-linkages.',
        'Using recombinant Mnt2p expressed in Escherichia coli , we biochemically demonstrated its α-(1 → 3)-mannosyltransferase activity.',
    ]
    HIRA_LINK = 'Mnt2p is a Golgi-localized α-(1 → 3)-mannosyltransferase that transfers the fourth and fifth mannose residues of O -glycans in S. cerevisiae .'
    HIRA_TEXT = ('The biosynthesis of O-mannose-type glycans in the budding yeast Saccharomyces cerevisiae requires several enzymes. '
                 + HIRA_QUOTES[0] + ' ' + HIRA_LINK + ' ' + HIRA_QUOTES[1])
    TARGET = {'target': {'id': 'P53059', 'gene_name': 'MNT2', 'locus_tag': 'YGL257C',
                         'organism': 'Saccharomyces cerevisiae (strain ATCC 204508 / S288c)'}}

    def _hira(self, **overrides):
        data = {'entity_assayed': 'Mnt2p', 'matched_entity_id': 'P53059', 'entity_relation': 'target',
                'entity_ambiguous': False, 'identity_quotes': list(self.HIRA_QUOTES)}
        data.update(overrides)
        return data

    def test_species_link_found_when_model_quotes_omit_it(self):
        scope, quotes = validate_attribution(self._hira(), self.HIRA_TEXT, self.TARGET)
        self.assertEqual(scope, 'direct')
        self.assertIn(self.HIRA_LINK, quotes)

    def test_species_link_search_keeps_model_gates(self):
        for overrides in ({'entity_ambiguous': True}, {'entity_relation': 'unresolved'},
                          {'identity_quotes': ['An invented sentence about Mnt2p activity.']}):
            self.assertEqual(validate_attribution(self._hira(**overrides), self.HIRA_TEXT, self.TARGET)[0], 'unresolved')

    def test_species_link_search_requires_target_species(self):
        text = self.HIRA_TEXT.replace('Saccharomyces cerevisiae', 'Candida albicans').replace('S. cerevisiae', 'C. albicans')
        self.assertEqual(validate_attribution(self._hira(), text, self.TARGET)[0], 'unresolved')
        abstract_only = self.HIRA_TEXT.replace(self.HIRA_LINK, '')
        self.assertEqual(validate_attribution(self._hira(), abstract_only, self.TARGET)[0], 'unresolved')

    def test_pmc_full_text_prefers_eutilities(self):
        import io
        xml = ('<pmc-articleset><article><body><p>' + 'Mnt2p text. ' * 100 + '</p></body></article></pmc-articleset>').encode()
        with patch.object(pdf_client, '_resolve_pmcid', return_value='PMC13756512'), \
             patch.object(pdf_client.Entrez, 'efetch', return_value=io.BytesIO(xml)) as efetch, \
             patch.object(pdf_client.requests, 'get') as get, \
             patch.object(pdf_client.time, 'sleep'):
            self.assertIn('Mnt2p text.', pdf_client._pmc_full_text('42849732'))
            efetch.assert_called_once_with(db='pmc', id='PMC13756512', retmode='xml')
            get.assert_not_called()

    def test_fulltext_xml_keeps_title_and_abstract(self):
        xml = (b'<article><front><article-meta><title-group><article-title>Mnt2p structure</article-title></title-group>'
               b'<abstract><p>In <italic>S. cerevisiae</italic>, Mnt2p adds mannose.</p></abstract></article-meta></front>'
               b'<body><p>Recombinant <italic>O</italic>-glycan assays.</p></body><back><p>References</p></back></article>')
        text = pdf_client._extract_text_from_fulltext_xml(xml)
        self.assertEqual(text, 'Mnt2p structure In S. cerevisiae , Mnt2p adds mannose. Recombinant O -glycan assays.')

    def test_pmc_html_fallback_retries_transient_failure_only(self):
        from types import SimpleNamespace
        body = '<html><body><article><p>' + 'Mnt2p text. ' * 100 + '</p></article></body></html>'
        captcha = '<!doctype html><html><head><base href="https://www.google.com/recaptcha/challengepage/">' + 'x' * 500
        cases = [([SimpleNamespace(ok=False, status_code=429, text=''), SimpleNamespace(ok=True, status_code=200, text=body)], True, 2),
                 ([SimpleNamespace(ok=False, status_code=404, text='')], False, 1),
                 ([SimpleNamespace(ok=True, status_code=200, text=captcha)], False, 1)]
        for responses, found, calls in cases:
            with patch.object(pdf_client.requests, 'get', side_effect=responses) as get, \
                 patch.object(pdf_client.time, 'sleep'):
                self.assertEqual(bool(pdf_client._pmc_article_html('PMC13756512')), found)
                self.assertEqual(get.call_count, calls)

    def test_jgi_cazy_hit_is_not_named_after_its_family(self):
        from src.tools.diamond_client import _parse_stitle
        jgi = 'GT71|2306|Sacce1_GeneCatalog_proteins_20101210.aa.fasta'
        self.assertEqual(_parse_stitle(jgi, jgi)[0], 'Sacce1:2306')
        self.assertEqual(_parse_stitle('AJR92696.1|GT71', 'AJR92696.1|GT71')[0], 'AJR92696.1')
        twice = 'GT71|GT71|4034|Torde1_GeneCatalog_proteins_20150128.aa.fasta'
        self.assertEqual(_parse_stitle(twice, twice)[0], 'Torde1:4034')

    def test_same_protein_from_other_strains_is_set_aside(self):
        from src.nodes.homology import _same_protein_ids
        query = 'Saccharomyces cerevisiae (strain ATCC 204508 / S288c)'
        hits = [{'id': 'AJS01082.1', 'identity': 99.8, 'organism': 'Saccharomyces cerevisiae YJM1439'},
                {'id': 'CAD6624544.1', 'identity': 99.8, 'organism': 'Saccharomyces cerevisiae'},
                {'id': 'ORTHOLOG.1', 'identity': 99.0, 'organism': 'Saccharomyces paradoxus'},
                {'id': 'PARALOG.1', 'identity': 60.0, 'organism': 'Saccharomyces cerevisiae S288C'},
                {'id': 'NOORG.1', 'identity': 99.9, 'organism': 'Unknown'}]
        self.assertEqual(_same_protein_ids(hits, query), {'AJS01082.1', 'CAD6624544.1'})
        self.assertEqual(_same_protein_ids(hits, ''), set())

    def test_strain_copies_of_a_homolog_collapse_but_curated_paralogs_do_not(self):
        from src.nodes.homology import _copy_of
        mnt4 = {'id': 'AJT26816.1', 'identity': 42.0, 'align_len': 500, 'organism': 'Saccharomyces cerevisiae YJM1', 'source': 'CAZy (DIAMOND)'}
        copy = dict(mnt4, id='AJT14954.1', organism='Saccharomyces cerevisiae YJM2')
        other_species = dict(mnt4, id='X1.1', organism='Saccharomyces paradoxus')
        self.assertIs(_copy_of(copy, [mnt4]), mnt4)
        self.assertIsNone(_copy_of(other_species, [mnt4]))
        mnn12 = {'id': 'Q5APQ8', 'identity': 26.5, 'align_len': 400, 'organism': 'Candida albicans (strain SC5314)'}
        mnn1 = {'id': 'Q5AGA0', 'identity': 27.0, 'align_len': 400, 'organism': 'Candida albicans (strain SC5314)'}
        self.assertIsNone(_copy_of(mnn1, [mnn12]))

    def test_homolog_search_uses_gene_name_and_species(self):
        q = literature._homolog_query({'id': 'Q59YS7', 'gene_name': 'MNN14',
                                       'organism': 'Candida albicans (strain SC5314 / ATCC MYA-2876)'})
        self.assertEqual(q, '(Q59YS7[tiab] OR (("MNN14"[tiab]) AND "Candida albicans"[tiab]))')
        self.assertEqual(literature._homolog_query({'id': 'CCE90145.1', 'gene_name': '', 'organism': 'Torulaspora delbrueckii'}), '')

    def test_homolog_gene_symbol_rejects_locus_ids_and_titles(self):
        from src.nodes.homology import _gene_symbol
        self.assertEqual([_gene_symbol(x) for x in ['MNT2_2', 'Mnt2 [Saccharomyces paradoxus]', 'TDEL0B00160',
                                                   'alpha-1,2-mannosyltransferase KRE2']],
                         ['MNT2', 'Mnt2', '', ''])
        self.assertIn('"Saccharomyces bayanus"[tiab]',
                      literature._homolog_query({'id': 'AHX23993.1', 'gene_name': 'MNT2', 'organism': 'Saccharomyces x bayanus'}))

    def _part_llm(self, calls):
        """Answers from whatever part of the paper it is shown, as a model would."""
        import json, re
        from types import SimpleNamespace
        ident = 'Saccharomyces cerevisiae Mnt2p is a Golgi mannosyltransferase.'
        donor = 'Recombinant Mnt2p transferred mannose from GDP-Man to the acceptor.'
        acceptor = 'Mnt2p used alpha-1,3-mannobiose as an acceptor substrate.'
        def invoke(messages):
            seen = messages[0].content.split('Source text: ', 1)[1]
            calls.append(seen)
            data = {'entity_assayed': 'Mnt2p', 'entity_relation': 'target', 'entity_ambiguous': False,
                    'identity_quotes': [ident] if ident in seen else [],
                    'donor': 'GDP-Man' if donor in seen else 'N/A', 'donor_quotes': [donor] if donor in seen else [],
                    'acceptors_positive': ['alpha-1,3-mannobiose'] if acceptor in seen else [],
                    'acceptor_quotes': [acceptor] if acceptor in seen else []}
            return SimpleNamespace(content=json.dumps(data), usage_metadata={'input_tokens': 100})
        return SimpleNamespace(invoke=invoke), ident, donor, acceptor

    def test_long_full_text_is_read_in_parts_and_merged(self):
        calls = []
        llm, ident, donor, acceptor = self._part_llm(calls)
        filler = ' '.join(f'Unrelated sentence number {i}.' for i in range(400))
        text = ident + ' ' + donor + ' ' + filler + ' ' + acceptor
        with patch.object(literature, '_text_budget_chars', return_value=6000):
            result = literature.run_extraction_stage(llm, text, self.TARGET, header=ident)
        self.assertGreater(result['parts_read'], 1)
        self.assertEqual(result['attribution_scope'], 'direct')
        self.assertEqual(result['donors_positive'], ['GDP-Man'])
        self.assertEqual(result['acceptors'], ['alpha-1,3-mannobiose'])
        self.assertEqual(result['source_text_chars'], len(text))
        # Every sentence of the paper reached the model in some part.
        shown = ' '.join(calls)
        self.assertTrue(all(f'Unrelated sentence number {i}.' in shown for i in range(400)))

    def test_short_text_is_read_in_one_call(self):
        calls = []
        llm, ident, donor, acceptor = self._part_llm(calls)
        result = literature.run_extraction_stage(llm, ident + ' ' + donor, self.TARGET)
        self.assertEqual((len(calls), result['parts_read'], result['context_overflow']), (1, 1, False))

    def test_parts_that_disagree_on_the_protein_leave_the_paper_unresolved(self):
        homolog = {'attribution_scope': 'homolog', 'donors_positive': ['GDP-Man'], 'acceptors': []}
        target = {'attribution_scope': 'direct', 'donors_positive': [], 'acceptors': ['O-glycan']}
        self.assertEqual(literature._merge_extractions([target, homolog], 'text')['attribution_scope'], 'unresolved')

    def test_public_candidate_limit_is_honored(self):
        self.assertEqual(literature._literature_config({'max_literature_candidates':3})['max_candidates'],3)

if __name__=='__main__': unittest.main()
