import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from aso_agents.analysis_execution import execute_analysis_program
from aso_agents.analysis_process import analysis_timeout_seconds, run_program, TIMEOUT_ENV


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("launcher", [False, True])
def test_controller_input_is_reserved_for_user_questions(tmp_path, nested, launcher):
    """Use a private parent pipe so a broken child cannot read the test runner's input."""
    env = os.environ.copy()
    env.pop("ASO_ANALYSIS_LAUNCHER", None)
    if launcher:
        if os.name != "posix":
            pytest.skip("This test launcher is a shell script.")
        wrapper = tmp_path / "launcher"
        wrapper.write_text('#!/bin/sh\nexec "$@"\n')
        wrapper.chmod(0o700)
        env["ASO_ANALYSIS_LAUNCHER"] = str(wrapper)
    child = "import sys; print(repr(sys.stdin.readline()))"
    if nested:
        child = (
            "import subprocess,sys\n"
            f"command = [sys.executable, '-c', {child!r}]\n"
            "subprocess.run(command, check=True)\n"
            "subprocess.run(command, input='explicit', text=True, check=True)\n"
        )
    driver = (
        "import sys\n"
        "from pathlib import Path\n"
        "from aso_agents.analysis_process import run_program\n"
        "d = Path(sys.argv[1])\n"
        "result = run_program([sys.executable, '-c', sys.argv[2]], directory=d, timeout=10, "
        "stdout_path=d/'out', stderr_path=d/'err')\n"
        "result.check_returncode()\n"
        "print(sys.stdin.readline().strip())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", driver, str(tmp_path), child],
        input="reserved reply\n", text=True, capture_output=True, check=True, env=env, timeout=20,
    )
    assert result.stdout.strip() == "reserved reply"
    assert (tmp_path / "out").read_text().splitlines() == (["''", "'explicit'"] if nested else ["''"])


def test_generated_python_and_its_children_do_not_inherit_controller_secrets(tmp_path, monkeypatch):
    private = ['OPENROUTER_API_KEY', 'ANTHROPIC_API_KEY', 'ANTHROPIC_AUTH_TOKEN',
               'OPENAI_API_KEY', 'ASO_EVAL_BUDGET_FILE', 'ASO_EVAL_LIVE_EVENTS',
               'HTTP_PROXY', 'Unrelated_Private_Value']
    for name in private:
        monkeypatch.setenv(name, 'test-only-placeholder')
    monkeypatch.setenv('TMPDIR', str(tmp_path))
    monkeypatch.setenv('OMP_NUM_THREADS', '2')
    child = 'import json, os; print(json.dumps(sorted(os.environ.keys())))'
    code = (
        "import json, os, subprocess, sys\nfrom pathlib import Path\n"
        f"keys = json.loads(subprocess.check_output([sys.executable, '-c', {child!r}]))\n"
        "data = dict(keys=list(os.environ), child_keys=keys, temp=os.environ['TMPDIR'], "
        "threads=os.environ['OMP_NUM_THREADS'])\n"
        "Path('sandbox_result.json').write_text(json.dumps(data))\n"
        "Path('sandbox_summary.md').write_text('Inspected environment names.')\n"
    )
    result = execute_analysis_program(
        directory=tmp_path, payload={}, required_outputs=[],
        generate=lambda _: {'python_code': code}, max_attempts=1)
    assert result['ok']
    data = result['result']
    for keys in (data['keys'], data['child_keys']):
        assert not {k.upper() for k in private}.intersection(k.upper() for k in keys)
    assert data['temp'] == str(tmp_path) and data['threads'] == '2'
    assert all(os.environ[k] == 'test-only-placeholder' for k in private)


@pytest.mark.skipif(os.name != 'posix', reason='Uses a POSIX executable script')
def test_launcher_gets_an_argument_vector_and_sets_exit_status(tmp_path, monkeypatch):
    from aso_agents.analysis_process import LAUNCHER_ENV
    wrapper = tmp_path / 'launch with spaces'
    wrapper.write_text('#!/bin/sh\n[ -z "$OPENROUTER_API_KEY" ] || exit 95\n'
                       '[ -z "$ASO_ANALYSIS_LAUNCHER" ] || exit 94\n'
                       'export WRAPPED_ANALYSIS=yes\nexec "$@"\n')
    wrapper.chmod(0o700)
    monkeypatch.setenv('OPENROUTER_API_KEY', 'dummy')
    monkeypatch.setenv(LAUNCHER_ENV, str(wrapper))
    code = "import os, sys; print(os.environ['WRAPPED_ANALYSIS'], sys.argv[1]); sys.exit(7)"
    result = run_program([sys.executable, '-c', code, 'literal ; $HOME'], directory=tmp_path,
                         timeout=10, stdout_path=tmp_path / 'out', stderr_path=tmp_path / 'err')
    assert result.returncode == 7 and result.stdout.strip() == 'yes literal ; $HOME'


def test_invalid_analysis_launcher_never_falls_back_to_unrestricted_execution(tmp_path, monkeypatch):
    from aso_agents.analysis_process import LAUNCHER_ENV
    existing = tmp_path / 'not-executable'
    existing.write_text('unusable')
    for value in ('relative', str(tmp_path), str(tmp_path / 'missing'), str(existing) + ' --arg'):
        monkeypatch.setenv(LAUNCHER_ENV, value)
        with pytest.raises(ValueError, match=LAUNCHER_ENV):
            run_program([sys.executable, '-c', 'raise AssertionError()'], directory=tmp_path,
                        timeout=10, stdout_path=tmp_path / 'out', stderr_path=tmp_path / 'err')
        assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf', '86401', 'invalid', '', True])
def test_invalid_execution_budgets_are_rejected(value, monkeypatch):
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    with pytest.raises(ValueError):
        analysis_timeout_seconds(value)


def test_budget_default_override_and_payload_agree(tmp_path, monkeypatch):
    monkeypatch.delenv(TIMEOUT_ENV, raising=False)
    assert analysis_timeout_seconds() == 300
    monkeypatch.setenv(TIMEOUT_ENV, '12.5')
    assert analysis_timeout_seconds() == 12.5
    assert analysis_timeout_seconds(3) == 3
    requests = []
    def generate(payload):
        requests.append(payload)
        return {'python_code': "from pathlib import Path\n"
                "Path('sandbox_result.json').write_text('{}')\n"
                "Path('sandbox_summary.md').write_text('Finished.')"}
    result = execute_analysis_program(directory=tmp_path, payload={'resource_limits': {'timeout_seconds': None}},
        generate=generate, required_outputs=[])
    assert result['ok']
    assert requests[0]['resource_limits']['timeout_seconds'] == 12.5
    assert result['attempts'][0]['timeout_seconds'] == 12.5


def test_timeout_preserves_logs_restores_inputs_and_stops_repair(tmp_path):
    protected = tmp_path / 'observations.txt'
    protected.write_text('original observations')
    calls = []
    def generate(payload):
        calls.append(payload)
        return {'python_code': "from pathlib import Path\nimport time\n"
                "Path('observations.txt').write_text('changed')\n"
                "print('partial output', flush=True)\n"
                "time.sleep(60)"}
    started = time.monotonic()
    result = execute_analysis_program(directory=tmp_path, payload={}, generate=generate,
        # Include interpreter and sandbox-helper startup before the sleeping
        # program, including installations with the optional GUI dependencies.
        required_outputs=[], readonly_outputs=[protected], timeout_seconds=2, max_attempts=5)
    assert time.monotonic() - started < 10
    assert not result['ok'] and result['error_code'] == 'analysis_timeout'
    assert len(calls) == len(result['attempts']) == 1
    assert protected.read_text() == 'original observations'
    local = tmp_path / 'execution_attempts/01'
    assert 'partial output' in (local / 'stdout.log').read_text()
    receipt = json.loads((local / 'execution.json').read_text())
    assert receipt['status'] == 'timed_out' and receipt['exit_code'] == 124
    assert receipt['restored_output_paths'] == [str(protected)]


@pytest.mark.skipif(os.name != 'posix', reason='Process sessions are supported on Linux, macOS and WSL')
def test_timeout_terminates_children_that_inherit_streams(tmp_path):
    sentinel = tmp_path / 'child-finished'
    child = f"import time; from pathlib import Path; time.sleep(1); Path({str(sentinel)!r}).touch()"
    parent = f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {child!r}])\nprint('started', flush=True)\ntime.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired) as failure:
        run_program([sys.executable, '-c', parent], directory=tmp_path, timeout=.3,
                    stdout_path=tmp_path/'stdout.log', stderr_path=tmp_path/'stderr.log')
    assert 'started' in failure.value.stdout
    time.sleep(1.1)
    assert not sentinel.exists()


def test_production_analysis_advertises_enforced_budget(tmp_path, monkeypatch):
    from aso_agents import analysis_execution, pipeline_tools
    from test_analysis_user_contract import prepared_task
    monkeypatch.setenv(TIMEOUT_ENV, '21')
    calls = []
    def capture(**kwargs):
        calls.append(kwargs)
        return {'ok': False, 'error': 'captured', 'attempts': []}
    monkeypatch.setattr(analysis_execution, 'execute_analysis_program', capture)
    pipeline_tools._execute_sandbox_analysis(prepared_task(tmp_path, monkeypatch), tool_name='analysis')
    assert calls[0]['timeout_seconds'] == calls[0]['payload']['resource_limits']['timeout_seconds'] == 21
