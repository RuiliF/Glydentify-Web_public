import json
from unittest.mock import patch
import pytest
from src.nodes import literature
from src.nodes.report import generate_report
from src.utils.evidence_validation import SCHEMA_VERSION


@pytest.mark.parametrize('full_text', [None, 'full experimental text ' * 30])
def test_triage_records_the_source_actually_read(full_text):
    state={'primary_id':'P53059','literature_search_mode':'deep','relevant_publications':[{'pmid':'123','title':'Assay'}]}
    with patch.object(literature,'get_llm'), patch.object(literature,'get_abstract',return_value='abstract '*10), patch.object(literature,'run_triage_stage',return_value={'decision':'PASS'}), patch.object(literature,'run_extraction_stage',return_value={}), patch.object(literature,'fetch_and_extract_full_text',return_value=full_text):
        result=literature.triage_literature(state)
    assert result['extracted_evidence'][0]['has_full_text'] is bool(full_text)


@pytest.mark.parametrize('explicit_flag', [None, False, True])
def test_report_preserves_source_type_and_excludes_attention_metadata(tmp_path, explicit_flag):
    evidence={'pmid':'123','source_paper':'Assay [PMID: 123]','validation_version':SCHEMA_VERSION,
              'attribution_scope':'direct','identity_quotes':['Source identifies the target protein.'],
              'entity_assayed':'Mnt2p','donors_positive':['GDP-Man'],'donor_quotes':['Mnt2p used GDP-Man in the assay.'],
              'source_text_chars':70000,'construct_details':'deletion 1–25','construct_quotes':['Mnt2p lacking amino acids 1–25 was purified.']}
    if explicit_flag is not None:
        evidence['has_full_text']=explicit_flag
    state={'primary_id':'P53059','metadata':{},'session_dir':str(tmp_path),
           'taxonomy_evidence':{'Inferred_Fold':'GT-A'},'cazy_family':'GT71',
           'glydentify_predictions':[{'GDP-Man':0.8,'UDP-Glc':0.2,'selected_attention_donor':'UDP-Glc','selected_attention_score':0.99}],
           'relevant_publications':[{'pmid':'123','title':'Assay','has_full_text':True}],
           'extracted_evidence':[evidence]}
    generate_report(state)
    a=json.loads((tmp_path/'artifacts.json').read_text())
    assert a['donor_scores']=={'GDP-Man':80.0,'UDP-Glc':20.0}
    assert a['predicted_donor']=='GDP-Man'
    assert a['predicted_donor_score']==0.8
    assert a['selected_attention_donor']=='UDP-Glc'
    assert a['selected_attention_score']==0.99
    expected=explicit_flag is not False
    assert a['literature_evidence']['donor_claims'][0]['has_full_text'] is expected
    assert a['literature_evidence']['donor_claims'][0]['construct_details']=='deletion 1–25'
    for extension in ['md','html']:
        report=(tmp_path/f'report_P53059.{extension}').read_text()
        assert 'selected_attention_score' not in report
        assert ('read full text, 70000 chars' if expected else 'read abstract, 70000 chars') in report
    assert ('has_full_text' in evidence) is (explicit_flag is not None)
