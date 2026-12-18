import json
from pathlib import Path

from src.nodes import taxonomy
from src.nodes.report import generate_report


def test_gt71_mapping_survives_rejected_structural_hit(tmp_path, monkeypatch):
    structure = tmp_path / 'query.pdb'
    structure.write_text('HEADER test\n')
    monkeypatch.setattr(taxonomy, 'run_local_dbcan', lambda _: {'family':'GT71','evalue':7.1e-64,'score':200})
    monkeypatch.setattr(taxonomy, 'run_foldseek_fallback', lambda *a, **k: {'hit':None,'best_hit':'GT-B','score':0.31,'threshold':0.45,'reason':'below_tm_threshold'})
    state={'primary_id':'P53059','canonical_sequence':'MASE','metadata':{'local_structure_path':str(structure)},'session_dir':str(tmp_path)}
    result=taxonomy.assign_family(state)
    assert result['predicted_fold'] is None
    assert result['taxonomy_evidence']['Inferred_Fold']=='GT-A'
    assert result['taxonomy_evidence']['Family_Fold_Mapping']['reference'].endswith('PMID 42849732')
    # Render without a structure path: this test must not run prediction.
    state.update(result)
    state['metadata']={}
    generate_report(state)
    artifact=json.loads((tmp_path/'artifacts.json').read_text())
    assert artifact['display_fold']=='GT-A'
    assert artifact['fold_source']=='family_mapping'
    assert artifact['predicted_fold'] is None
    report=(tmp_path/'report_P53059.html').read_text()
    assert 'Family-to-fold mapping' in report
    assert 'PMC13756512' in report


def test_unknown_family_does_not_acquire_a_fold():
    assert taxonomy.infer_fold_from_family('GT9999') is None
    assert taxonomy.infer_fold_from_family('GT71_1')=='GT-A'


def test_template_fold_counts_only_the_catalytic_chain():
    assert taxonomy.template_fold('1KWS.pdb_A') == 'GT-A'
    assert taxonomy.template_fold('1JG7.pdb') == 'GT-B'
    assert taxonomy.template_fold('3RCE.pdb_A') == 'GT-C'
    # 3RCE chain B is the seven-residue acceptor peptide; 1KWS chain B a dimer copy.
    assert taxonomy.template_fold('3RCE.pdb_B') is None
    assert taxonomy.template_fold('1KWS.pdb_B') is None
    assert taxonomy.template_fold('other.pdb') is None


def test_foldseek_ignores_the_peptide_chain_of_3rce(tmp_path, monkeypatch):
    query = tmp_path / 'query.pdb'
    query.write_text('HEADER test\n')

    def fake_run(cmd, check, capture_output, text):
        Path(cmd[4]).write_text(
            'q\t3RCE.pdb_B\t0.50\t7\t1e-1\t10\t0.01\t0.95\n'
            'q\t1JG7.pdb\t0.20\t300\t1e-10\t60\t0.48\t0.50\n')
        return object()

    monkeypatch.setattr(taxonomy, 'prepare_templates', lambda: None)
    monkeypatch.setattr(taxonomy.subprocess, 'run', fake_run)
    result = taxonomy.run_foldseek_fallback(str(query), work_dir=str(tmp_path))
    assert result['hit'] == 'GT-B'
    assert result['target'] == '1JG7.pdb'


def test_mapped_family_skips_foldseek(tmp_path, monkeypatch):
    structure = tmp_path / 'query.pdb'
    structure.write_text('HEADER test\n')
    monkeypatch.setattr(taxonomy, 'run_local_dbcan', lambda _: {'family': 'GT4', 'evalue': 1e-50, 'score': 150})

    def must_not_run(*a, **k):
        raise AssertionError('Foldseek ran although the family gives the fold')

    monkeypatch.setattr(taxonomy, 'run_foldseek_fallback', must_not_run)
    state = {'primary_id': 'X', 'canonical_sequence': 'MASE',
             'metadata': {'local_structure_path': str(structure)}, 'session_dir': str(tmp_path)}
    result = taxonomy.assign_family(state)
    assert result['taxonomy_evidence']['Inferred_Fold'] == 'GT-B'
    assert result['predicted_fold'] is None
    assert result['taxonomy_evidence']['Foldseek_Status'].startswith('Skipped')


def test_unmapped_family_falls_back_to_foldseek(tmp_path, monkeypatch):
    structure = tmp_path / 'query.pdb'
    structure.write_text('HEADER test\n')
    monkeypatch.setattr(taxonomy, 'run_local_dbcan', lambda _: {'family': 'GT9999', 'evalue': 1e-30, 'score': 90})
    monkeypatch.setattr(taxonomy, 'run_foldseek_fallback', lambda *a, **k: {
        'hit': 'GT-C', 'score': 0.58, 'qtm': 0.58, 'ttm': 0.5, 'fident': 0.1,
        'target': '3RCE.pdb_A', 'threshold': 0.45})
    state = {'primary_id': 'Y', 'canonical_sequence': 'MASE',
             'metadata': {'local_structure_path': str(structure)}, 'session_dir': str(tmp_path)}
    result = taxonomy.assign_family(state)
    assert result['taxonomy_evidence']['Inferred_Fold'] is None
    assert result['predicted_fold'] == 'GT-C'
    state.update(result)
    state['metadata'] = {}
    generate_report(state)
    artifact = json.loads((tmp_path / 'artifacts.json').read_text())
    assert artifact['display_fold'] == 'GT-C'
    assert artifact['fold_source'] == 'foldseek'


def test_report_prefers_family_fold_over_structural_fold(tmp_path):
    state = {'primary_id': 'Z', 'metadata': {}, 'session_dir': str(tmp_path), 'cazy_family': 'GT71',
             'predicted_fold': 'GT-B', 'taxonomy_evidence': {'Inferred_Fold': 'GT-A'}}
    generate_report(state)
    artifact = json.loads((tmp_path / 'artifacts.json').read_text())
    assert artifact['display_fold'] == 'GT-A'
    assert artifact['fold_source'] == 'family_mapping'
    assert '**GT-A** (Inferred from Family GT71 mapping)' in (tmp_path / 'report_Z.md').read_text()
