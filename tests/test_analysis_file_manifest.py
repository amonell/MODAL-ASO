"""Generated programs must find their own files using the keys shown to the model."""
import json
from copy import deepcopy

import pytest

from aso_agents.analysis_input_paths import write_analysis_manifest
from aso_agents.analysis_execution import execute_analysis_program


@pytest.mark.parametrize('lookup', [
    "refs = m.get('declared_inputs', {}).get('artifact_refs', [])",
    "inputs = m.get('declared_inputs') or {}\nrefs = inputs.get('artifact_refs') or []",
    "refs = [r for r in m.get('declared_inputs', {}).get('artifact_refs', []) if r['exists']]",
    "refs = m.get('declared_inputs', {}).get('artifact_refs') or m.get('artifact_refs') or []",
    "refs = [r for r in m.get('declared_inputs', {}).get('artifact_refs', []) if Path(r['path']).name == 'rows.txt']",
    "refs = m['artifact_refs']",
])
def test_file_lookups_work_on_first_execution(tmp_path, lookup):
    source = tmp_path / 'user files' / 'rows.txt'
    source.parent.mkdir()
    source.write_text('0\n\n3\n')
    output = tmp_path / 'delivery' / 'rows.txt'
    output.parent.mkdir()
    declared = {'artifact_refs': [{'path': str(source), 'exists': True}], 'request_text': 'Copy all rows.'}
    original = deepcopy(declared)
    directory = tmp_path / 'task'
    write_analysis_manifest(directory, declared, [output], [])
    assert declared == original
    code = """import json
from pathlib import Path
m = json.loads(Path('declared_inputs.json').read_text())
""" + lookup + """
source = Path(refs[0]['path'])
out, = m.get('requested_output_paths', [])
Path(out).write_bytes(source.read_bytes())
Path('sandbox_result.json').write_text('{}')
Path('sandbox_summary.md').write_text('Copied all rows.')
"""
    def generate(request):
        assert request['requested_output_paths'] == [str(output)]
        assert request['declared_inputs'] == original
        return {'python_code': code}

    result = execute_analysis_program(directory=directory, payload={'declared_inputs': declared},
        generate=generate, required_outputs=[output], max_attempts=1)
    assert result['ok'], result.get('error')
    assert output.read_bytes() == source.read_bytes() == b'0\n\n3\n'


def test_paths_only_no_sibling_sources_or_rows_and_only_pending_writes(tmp_path):
    first, second = [tmp_path / parent / 'data.csv' for parent in ['first', 'second']]
    first.parent.mkdir()
    first.write_text('sample\n0\n')
    supplied = {'path': str(first), 'name': first.name, 'table_summary': {'sample_rows': ['sample']}}
    delivered, pending = tmp_path / 'done.csv', tmp_path / 'pending.csv'
    delivered.write_text('source\n')
    declared = {'provided_input_files': [supplied],
                'artifact_refs': [{'path': str(pending), 'exists': False}],
                'task_inputs': [{'task_id': 'second', 'declared_inputs': {
                    'artifact_refs': [{'path': str(second), 'exists': False}]}}]}
    write_analysis_manifest(tmp_path, declared, [pending], [delivered])
    data = json.loads((tmp_path / 'declared_inputs.json').read_text())
    assert data['requested_output_paths'] == [str(pending)]
    assert data['readonly_output_paths'] == [str(delivered)]
    assert data['provided_input_files'] == [supplied]
    assert data['task_inputs'] == declared['task_inputs']
    assert data['declared_inputs']['provided_input_files'] == [{'path': str(first), 'name': first.name}]
    assert data['declared_inputs']['artifact_refs'] == []
    assert str(second) not in json.dumps(data['declared_inputs'])


def test_missing_source_remains_unavailable_and_clarification_is_retained(tmp_path):
    missing = tmp_path / 'missing.csv'
    data = {'artifact_refs': [{'path': str(missing), 'exists': False}]}
    write_analysis_manifest(tmp_path, data, [], [])
    code = """import json
from pathlib import Path
source, = json.loads(Path('declared_inputs.json').read_text())['declared_inputs']['artifact_refs']
assert source['exists'] is False and not Path(source['path']).exists()
Path('sandbox_result.json').write_text(json.dumps(
    {'request_outcome': {'status': 'needs_input', 'question': 'Please supply the missing table.'}}))
"""
    result = execute_analysis_program(directory=tmp_path, payload={'declared_inputs': data},
        generate=lambda _: {'python_code': code}, allow_input_clarification=True,
        required_outputs=[], max_attempts=1)
    assert result['clarification']['question'] == 'Please supply the missing table.'
    assert not missing.exists()


def test_never_offer_protected_or_manifest_paths_for_writing(tmp_path):
    source = tmp_path / 'completed.csv'
    source.write_bytes(b'unchanged')
    manifest = tmp_path / 'declared_inputs.json'
    for output in [source, manifest]:
        with pytest.raises(ValueError, match='read-only'):
            write_analysis_manifest(tmp_path, {}, [output], [source])
        assert not manifest.exists()
        assert source.read_bytes() == b'unchanged'


def test_same_name_in_sibling_task_does_not_change_this_program(tmp_path, monkeypatch):
    from test_analysis_user_contract import prepared_task
    from aso_agents import pipeline_tools as pipeline, analysis_execution
    from aso_agents.pipeline import tasks

    build = tasks._build_sandbox_declared_inputs
    prepared = prepared_task(tmp_path, monkeypatch)
    monkeypatch.setattr(tasks, '_build_sandbox_declared_inputs', build)
    paths = [tmp_path / name / 'values.csv' for name in ['numbers', 'chart']]
    for path in paths:
        path.parent.mkdir()
        path.write_text('value\n1\n')
    envelope = prepared['state']['request_envelope']
    for task, path in zip(envelope['tasks'], paths):
        task['context'] = {'artifact_refs': [{'path': str(path)}]}
    prepared['task_request_envelope'] = pipeline._task_scoped_request_envelope(envelope, prepared['task'])
    monkeypatch.setattr(analysis_execution, 'execute_analysis_program',
                        lambda **kwargs: {'ok': False, 'error': 'stop before model', 'attempts': []})
    pipeline._execute_sandbox_analysis(prepared, tool_name='analysis')
    manifest = json.loads((tmp_path / 'task/sandbox/declared_inputs.json').read_text())
    assert manifest['declared_inputs']['artifact_refs'] == [{'path': str(paths[0]), 'exists': True}]
    assert str(paths[1]) not in json.dumps(manifest['declared_inputs'])
    assert manifest['requested_output_paths'] == [str(tmp_path / 'analysis.json')]
