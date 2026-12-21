"""Confirm file identity without letting an annotation file stand in for a sequence."""
from copy import deepcopy
import json
import hashlib

import pytest

from aso_agents.isoform_outcome_contract import complete_isoform_outcomes
import run_goal_intake as intake

from aso_agents.intake import services as intake_services
from aso_agents.intake import splice_plan as intake_splice_plan
from aso_agents.intake import strategy as intake_strategy
from aso_agents.intake import transcript_choice as intake_transcript_choice
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import tiling as pipeline_tiling


def fixture(tmp_path, monkeypatch):
    first, second = 'ENST00000000841', 'ENST00000000842'
    path = tmp_path / 'two annotated products.JSON'
    records = {first+'.3': {'gene': 'DEMO', 'chrom': 'chr3', 'strand': '+', 'exons': [[10, 20], [40, 50]]},
               second+'.1': {'gene': 'DEMO', 'chrom': 'chr3', 'strand': '+', 'exons': [[10, 20], [60, 70]]}}
    path.write_text(json.dumps(records))
    listing = {key.split('.')[0]: {'id': key.split('.')[0], 'versioned_id': key,
               'seq_region_name': '3', 'strand': 1,
               'exons_tx': [{'index': i, 'start': a, 'end': b} for i, (a, b) in enumerate(item['exons'], 1)]}
               for key, item in records.items()}
    objectives = [{'objective_scope': 'specific_transcript', 'isoform_label': label, 'transcript_id': tid,
                   'desired_abundance': direction, 'artifact_ref_path': str(path)}
                  for label, tid, direction in [('first', first, 'decrease'), ('other', second, 'increase')]]
    goal = {'gene_symbol': 'DEMO', 'species': 'human', 'intent': 'splice_modulation',
            'transcript_policy': 'agent_choice', 'splice_isoform_objectives': objectives,
            'artifact_refs': [{'path': str(path), 'artifact_type': 'transcript_models'}]}
    monkeypatch.setattr(intake_services, 'list_transcripts', lambda **_: {'transcripts': deepcopy(list(listing.values()))})
    monkeypatch.setattr(intake_transcript_choice, '_fetch_transcript_structure', lambda tid: deepcopy(listing[tid.partition('.')[0]]))
    monkeypatch.setattr(intake_strategy, '_should_skip_splice_strategy', lambda *_: True)
    monkeypatch.setattr(intake_splice_plan, '_compute_splice_site_plan', lambda *_: pytest.fail('unexpected site selection'))
    monkeypatch.setattr(intake_services, 'auto_match_isoform_transcript', lambda *a, **k: pytest.fail('unexpected matching'))
    return goal, path, records


def resolve(goal):
    return intake._resolve_isoform_transcripts(goal, deepcopy(goal), allow_interactive=False,
            user_request='Products are ENST00000000841 and ENST00000000842.')


@pytest.mark.parametrize('kind', ['transcript_models', 'transcript annotation', 'transcript_catalog'])
def test_two_named_ids_share_a_catalog_but_keep_their_own_annotation(tmp_path, monkeypatch, kind):
    goal, path, records = fixture(tmp_path, monkeypatch)
    goal['artifact_refs'][0]['artifact_type'] = kind
    before = deepcopy(goal)
    assert all(not intake._objective_uses_snapgene(o, goal) for o in goal['splice_isoform_objectives'])
    resolve(goal)
    assert goal['splice_isoform_objectives'] == before['splice_isoform_objectives']
    for objective, version in zip(before['splice_isoform_objectives'], records):
        result = goal['isoform_transcripts'][objective['isoform_label']]
        assert result['transcript_id'] == objective['transcript_id']
        record = result['metadata']['annotation_catalog']
        assert record['transcript_id'] == version
        assert record['path'] == str(path)
        assert record['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert record['exons_checked'] == 2


def test_common_catalog_path_does_not_merge_opposing_outcomes(tmp_path, monkeypatch):
    goal, _, _ = fixture(tmp_path, monkeypatch)
    goal['evaluation_targets'] = [{**o, 'target_type': 'transcript', 'objective_type': 'primary_outcome',
                                   'desired_delta': o['desired_abundance']} for o in goal['splice_isoform_objectives']]
    original = deepcopy(goal)
    assert not complete_isoform_outcomes(goal)
    assert goal == original


@pytest.mark.parametrize('invalid', ['wrong_gene', 'wrong_strand', 'other_chromosome', 'other_exon',
                                    'reversed_exons', 'ambiguous', 'missing', 'version', 'duplicate_json',
                                    'garbage', 'no_file', 'file_sequence', 'empty', 'malformed_interval'])
def test_missing_or_disagreeing_annotation_is_never_replaced_by_a_lookup(tmp_path, monkeypatch, invalid):
    goal, path, records = fixture(tmp_path, monkeypatch)
    first = next(iter(records))
    row = records[first]
    if invalid == 'wrong_gene':
        row['gene'] = 'OTHER'
    if invalid == 'wrong_strand':
        row['strand'] = '-'
    if invalid == 'other_chromosome':
        row['chrom'] = '4'
    if invalid == 'other_exon':
        row['exons'][1][0] += 1
    if invalid == 'reversed_exons':
        row['exons'].reverse()
    if invalid == 'malformed_interval':
        row['exons'] = [[True, 20], [40]]
    if invalid in {'ambiguous', 'version'}:
        records[first[:-1]+'7'] = row
    if invalid in {'version', 'missing'}:
        del records[first]
    if invalid == 'file_sequence':
        row['sequence'] = 'user-defined'
    if invalid == 'empty':
        records[first] = {}
    path.write_text(json.dumps(records))
    if invalid == 'duplicate_json':
        path.write_text('{"'+first+'":{},'+json.dumps(records)[1:])
    if invalid == 'garbage':
        path.write_text('[')
    if invalid == 'no_file':
        path.unlink()
    with pytest.raises(ValueError, match='transcript catalog'):
        resolve(goal)
    assert 'isoform_transcripts' not in goal


@pytest.mark.parametrize('extension', ['.dna', '.gb', '.gbk', '.genbank', '.snapgene', '.unknown'])
def test_other_supplied_definitions_keep_their_original_resolution_path(extension):
    obj = {'isoform_label': 'defined by file', 'transcript_id': 'ENST00000000842',
           'artifact_ref_path': 'sample' + extension}
    goal = {'artifact_refs': [{'artifact_type': 'transcript_models', 'path': obj['artifact_ref_path']}]}
    assert intake._objective_uses_snapgene(obj, goal)


def test_filename_alone_cannot_reclassify_an_input(tmp_path, monkeypatch):
    goal, path, _ = fixture(tmp_path, monkeypatch)
    obj = goal['splice_isoform_objectives'][0]
    assert intake._objective_uses_snapgene(obj, {})
    assert intake._objective_uses_snapgene(obj, {'artifact_refs': [{'artifact_type': 'other', 'path': str(path)}]})
    assert intake._objective_uses_snapgene({**obj, 'source': 'snapgene'}, goal)
    assert intake._objective_uses_snapgene({**obj, 'snapgene_path': 'sample.dna'}, goal)
    assert intake._objective_uses_snapgene({**obj, 'transcript_id': ''}, goal)


def test_cached_resolution_is_rechecked_after_a_change_to_the_file(tmp_path, monkeypatch):
    goal, path, records = fixture(tmp_path, monkeypatch)
    resolve(goal)
    before = deepcopy(goal['isoform_transcripts'])
    goal['isoform_resolution_locked'] = True
    records[next(iter(records))]['exons'][0][0] += 1
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='transcript catalog'):
        resolve(goal)
    assert goal['isoform_transcripts'] == before


def test_catalog_binding_prevents_swapping_an_absent_id_for_the_canonical_record(tmp_path, monkeypatch):
    goal, _, _ = fixture(tmp_path, monkeypatch)
    goal.pop('species')
    goal['splice_isoform_objectives'] = goal['splice_isoform_objectives'][:1]
    before = deepcopy(goal)
    with pytest.raises(ValueError, match='transcript catalog'):
        intake._reconcile_inferred_splice_reference(goal, {}, [{'id': 'ENST00000000342', 'is_canonical': True}],
                                                   'Use an annotated reference.')
    assert goal == before


def test_explicit_version_selects_only_its_own_record(tmp_path, monkeypatch):
    goal, path, records = fixture(tmp_path, monkeypatch)
    key = next(iter(records))
    goal['splice_isoform_objectives'][0]['transcript_id'] = key
    records[key[:-1] + '7'] = deepcopy(records[key])
    records[key[:-1] + '7']['gene'] = 'OTHER'
    path.write_text(json.dumps(records))
    resolve(goal)
    assert goal['isoform_transcripts']['first']['metadata']['annotation_catalog']['transcript_id'] == key


@pytest.mark.parametrize('bad', [{'metadata': ['unusable']}, {'id': 'ENST00000000842.1'},
                                 {'version': 7}, {'versioned_id': 'ENST00000000841.2'},
                                 {'assembly_name': 'other'}, {'species': 'mouse'}, {'strand': True}])
def test_conflicting_or_malformed_metadata_blocks_a_catalog_record(tmp_path, monkeypatch, bad):
    goal, path, records = fixture(tmp_path, monkeypatch)
    goal['assembly_name'] = 'test-assembly'
    records[next(iter(records))].update(bad)
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError, match='transcript catalog'):
        resolve(goal)


def test_wrong_input_is_explained_instead_of_repeating_the_id_question(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from aso_agents import pipeline_tools as pipeline, transcript_rules
    from aso_agents.annotation_catalog import AnnotationCatalogError
    goal, _, _ = fixture(tmp_path, monkeypatch)
    goal['target_context'] = 'general human baseline'
    run = tmp_path/'run'
    run.mkdir()
    state_path = tmp_path/'state.json'
    state = {'status': 'goal_schema_ready', 'phase': 'goal_schema_ready', 'request': 'Check the transcript catalog.',
             'run_dir': str(run), 'active_runner': {'tool': 'tool_resolve_isoforms_and_sites'}, 'force_rerun_stages': []}
    state_path.write_text(json.dumps(state))
    context = {'payload': {}, 'structured_goal': goal, 'final_payload': {'structured_goal': goal}, 'request_envelope': {}}
    monkeypatch.setattr(transcript_rules, 'resolve_transcript_rule', lambda *args: {'status': 'not_applicable'})
    monkeypatch.setattr(pipeline_runtime, 'provider_credentials_available', lambda: False)
    monkeypatch.setattr(pipeline_stage, '_prepare_execution_stage', lambda **_: {'status': 'ok', 'state': state, 'run_dir': str(run)})
    monkeypatch.setattr(pipeline_tiling, '_load_goal_context_from_run_dir', lambda _: context)

    def mismatch(*_, **__):
        raise AnnotationCatalogError('contains duplicate keys.')

    monkeypatch.setattr(pipeline_runtime, '_goal_runtime_module', lambda: SimpleNamespace(_resolve_isoform_transcripts=mismatch))
    result = pipeline.tool_resolve_isoforms_and_sites(str(state_path))
    assert result.get('needs_user_input') and 'contains duplicate keys' in result['questions'][0], result
    assert result['clarification_kind'] == 'goal_intake'
    assert pipeline._load_state(str(state_path))['clarification']['restart_stage'] == 'intake'


def test_evidence_is_attached_only_after_checking_every_record(tmp_path, monkeypatch):
    from aso_agents.annotation_catalog import verify_catalogs, AnnotationCatalogError
    goal, path, records = fixture(tmp_path, monkeypatch)
    resolve(goal)
    entries = deepcopy(goal['isoform_transcripts'])
    for entry in entries.values():
        del entry['metadata']['annotation_catalog']
    records[list(records)[-1]]['exons'].pop()
    path.write_text(json.dumps(records))
    before = deepcopy(entries)
    with pytest.raises(AnnotationCatalogError, match='ordered exon boundaries'):
        verify_catalogs(goal, goal['splice_isoform_objectives'], entries)
    assert entries == before


def test_two_annotations_with_same_label_and_different_ids_still_conflict(tmp_path, monkeypatch):
    goal, path, _ = fixture(tmp_path, monkeypatch)
    goal['evaluation_targets'] = [{'target_type': 'transcript', 'objective_type': 'primary_outcome',
                                  'desired_delta': 'decrease', 'isoform_label': 'first',
                                  'transcript_id': 'ENST00000000849', 'artifact_ref_path': str(path)}]
    before = deepcopy(goal)
    with pytest.raises(ValueError, match='reference_conflict'):
        complete_isoform_outcomes(goal)
    assert before == goal
