"""Only synthetic tool requests, without executing generated code."""
import pytest

from agents import _build_function_schema, function_tool
from aso_agents.research_tools import root_traversal, scoped_analysis, tool_returned


@pytest.mark.parametrize("code", [
    "import glob\nx = [p for p in glob.glob('/**/model*', recursive=True)][:20]",
    "import glob as g\nlist(g.iglob('**/*.txt', root_dir='/', recursive=True))",
    "from glob import glob as files\nfiles(pathname='/**',recursive=True)",
    "from pathlib import Path as P\nP('/').rglob('x')",
    "import pathlib\npathlib.Path('/').glob('**/*.txt')",
    "from os import walk\nwalk('/')",
    "import os\nos.fwalk(top='/')",
    "from pathlib import Path\nPath('/').walk()",
])
def test_walks_rejected_before_invocation(code):
    @function_tool
    def analysis(code: str) -> str:
        """Read from the supplied working directory."""
        pytest.fail("Unscoped command reached the host")

    tool = scoped_analysis(analysis)
    assert _build_function_schema(tool) == _build_function_schema(analysis)
    assert tool(code=code)["error"] == "unbounded_directory_search"
    assert tool(code)["error"] == "unbounded_directory_search"


@pytest.mark.parametrize("source", [
    "import glob\nglob.glob('/data/**/model*',recursive=True)",
    "import os\nos.walk('/input')",
    "from pathlib import Path\nPath('/').glob('data/**/*.txt')",
    "from pathlib import Path\nPath('/').iterdir()",
    "import glob\nglob.glob('/**/config')",
    "import glob\nglob.glob('/**/config',recursive=False)",
    "print('glob.glob(\"/**\",recursive=True)')",
    "def malformed(:\n  pass  # /",
    "from os import walk\nwalk('/output')",
    None,
])
def test_scoped_paths_do_not_change_tool_results(source):
    @function_tool
    def run(code, label):
        return code, label

    assert not root_traversal(source)
    assert scoped_analysis(run)(source, label=7) == (source, 7)


def test_unrelated_tools_are_not_wrapped():
    @function_tool
    def read_file(path):
        return path

    assert scoped_analysis(read_file) is read_file


@pytest.mark.parametrize("source", [
    "import subprocess as sp\nfor q in questions:\n sp.run(['search', '-x', 'db', q])",
    "from subprocess import run as start\n[start(['search','--index','catalog', s]) for s in batch]",
    "import subprocess\ndef lookup(x):\n return subprocess.check_output(['/opt/search', '-db', 'db', x])\n"
    "for x in batch:\n print(lookup(x))",
    "import subprocess\nfor n in range(100):\n subprocess.run(['search', 'file'], input=str(n))",
    "import subprocess\nfor x in items:\n subprocess.run(['/opt/bin/bowtie2', x])",
    "import subprocess\nprogram='bowtie'\nfor x in batch:\n subprocess.run([program, x])",
    "import subprocess as sp\nfor part in records.values():\n sp.run(['bash', '-lc', f'bowtie --quiet {part}'])",
    "import subprocess\nfor row in sections:\n subprocess.call(['/bin/sh', '-c', f'/opt/bin/lookup -x index {row}'])",
    "from subprocess import run\nfor item in files:\n run(['bash', '-c', f'search --index=store {item}'])",
    "import subprocess\nfor i in range(1, len(items) - size + 1):\n subprocess.run(['filter'], input=items[i])",
    "from subprocess import run as start\ndef compute(x):\n return start(['filter'], input=x, text=True)\n"
    "def process(data):\n return [compute(data[j]) for j in range(len(data))]",
])
def test_warn_before_restarting_an_external_command_per_item(source):
    called = []

    @function_tool
    def analysis(code: str):
        called.append(code)
        return "ok"

    tool = scoped_analysis(analysis)
    assert _build_function_schema(tool) == _build_function_schema(analysis)
    first = tool(code=source)
    assert first["error"] == "repeated_process_launch"
    assert "did not run" in first["details"] and "batch" in first["details"]
    assert not called
    assert tool(code=source) == "ok"
    assert called == [source]
    assert scoped_analysis(analysis)(code=source) == first


@pytest.mark.parametrize("source", [
    "import subprocess\nsubprocess.run(['search', 'queries.txt'])",
    "import subprocess\nfor x in ('a','b'):\n subprocess.run(['search', x])",
    "import subprocess\nfor i in range(3):\n subprocess.run(['search', str(i)])",
    "import subprocess\nfor x in queries:\n results.append(x)\nsubprocess.run(['search', results])",
    "import subprocess\nfor x in queries:\n subprocess.run(['echo', 'constant'])",
    "import subprocess\nfor x in queries:\n subprocess.run(['head', x])",
    "import subprocess\nfor x in queries:\n subprocess.run(['echo', x])\nsubprocess.run(['bowtie', 'data'])",
    "import subprocess\nfor x in queries:\n subprocess.run(['echo', 'bowtie', x])",
    "import subprocess\nfor x in queries:\n subprocess.run(['echo', '--indexing', x])",
    "import subprocess\nfor x in queries:\n subprocess.run(['sh', '-c', f'echo bowtie {x}'])",
    "import subprocess\nfor x in queries:\n subprocess.run(['bash', '-l', f'bowtie {x}'])",
    "import subprocess\nfor x in queries:\n subprocess.run(['other', '-c', f'bowtie {x}'])",
    "import subprocess\nfor x in ('a', 'b'):\n subprocess.run(['sh', '-c', f'bowtie {x}'])",
    "import subprocess\nfor x in queries:\n subprocess.run(['bash', '-c', f'lookup --indexing {x}'])",
    "import subprocess\nfor i in range(len(items)):\n subprocess.run(['echo', str(i)])",
    "import subprocess\nfor i in range(len(items)):\n subprocess.run(['grep'], input='fixed')",
    "import subprocess\nfor n in range(3):\n subprocess.run(['grep'], input=str(n))",
    "import subprocess\ndef run(x): return subprocess.run(['test', x])\nfor x in queries: tmp.append(x)",
    "import subprocess\nprint('subprocess.run()')",
    "from tasks import run\nfor x in data:\n run(['search', x])",
    "for x in queries:\n subprocess = object()\n subprocess.run(['search', x])",
    "def nope(:\n import subprocess",
])
def test_process_check_leaves_small_or_unrelated_loops_alone(source):
    @function_tool
    def analysis(code: str):
        return code

    assert scoped_analysis(analysis)(source) == source


@pytest.mark.parametrize("timed_out", [False, True])
def test_local_recovery_never_resets_the_review_clock(monkeypatch, timed_out):
    from aso_agents import review_limits
    from aso_agents.provider_recovery import ProviderInterruption, interrupt, interruptible_turn

    now = [0]
    monkeypatch.setattr(review_limits, "monotonic", lambda: now[0])
    monkeypatch.setenv("ASO_REVIEW_MAX_SECONDS", "3")

    @function_tool
    def analyze(code):
        now[0] += 4
        if timed_out:
            interrupt("analysis_timeout", "timeout")
        return "result"

    with pytest.raises(ProviderInterruption) as caught:
        with review_limits.review_window("example"), interruptible_turn():
            scoped_analysis(analyze)("calculation")
    assert caught.value.reason == "review_time_limit"


def test_analysis_timeout_is_distinct_from_an_unclassified_timeout():
    @function_tool
    def analyze(code):
        raise TimeoutError("unknown cause")

    with pytest.raises(TimeoutError, match="unknown cause"):
        scoped_analysis(analyze)("calculation")


@pytest.mark.parametrize("value", [
    "", "   ", "{}", "invalid\n[exit 137]", "  [exit 0]\n", '{"error":"failed"}\n[exit 0]',
    {"ok": False}, {"success": False}, {"status": "interrupted"}, {"status": " TIMEOUT "},
    {"status": 200}, {"status": "200", "body": "  "}, {"status": 200, "bytes": ""},
    {"status_code": 200, "headers": {}, "url": "example"}, {"status": "429 Too Many Requests"},
    {"status_code": 600, "body": "unexpected"}, {"status_code": 0, "data": "partial"},
    {"returncode": "0", "error": None}, {"status_code": "302 Found", "data": "redirect"},
    {"ok": True}, {"success": True}, {"status": "completed"}, {"status": "ok"}, "null", "[]",
    {"returncode": False}, {"exit_code": 0}, {"returncode": 0, "stdout": "  "},
    {"returncode": 0, "stderr": "warning"}, "partial\r\n[exit 1]\r\n",
    {"status": "timed out"}, {"status": "failure", "count": 0},
    {"status_code": "403"}, {"status": 204}, {"status": "205"},
    {"returncode": -9}, {"status": 404}, {"status": "503"}, {"status": 200, "body": ""},
    {"exit_code": "1"}, '{"status": "timed_out"}', '{"error":broken}',
    {"status": "pending", "job_id": "123"}, {"status": "RUNNING", "data": "partial"},
    {"status": "unavailable", "details": "none"}, {"status": "skipped"}, {"status": "in_progress"},
    {"status_code": 202, "job_id": "123"}, {"status": "202 Accepted", "body": "queued"},
    {"stderr": "warning"}, {"headers": {"Content-Type": "text"}, "url": "example"},
    {"warning": "the source file was missing"}, {"warnings": ["unreadable"]},
    '{"status":"completed","warnings":["check logs"]}\n[exit 0]',
    {"progress": 1, "job_id": "123"}, {"elapsed_seconds": 0, "returncode": 0},
    {"status_code": 200, "elapsed_ms": 18}, {"duration_ms": 23, "duration_seconds": 0.023},
    {"exit_code": 0, "warning": "only a warning", "stderr": "no output"},
    {"returncode": 0, "pid": 912}, {"status": 200, "bytes": 0}, {"status_code": 200, "bytes": 127},
    {"status_code": 200, "content_length": 17}, {"status": 200, "body": "", "bytes": 16},
    {"data": None}, {"data": []}, {"stdout": " "}, {"result": None},
    {"ok": True, "data": None, "request_id": "abc"}, {"job_id": 0}, {"error": None},
    {"status": "queued", "count": 0}, " [  ] ", "[\n  ]\n[exit 0]", {"message": "OK"},
    {"exit_code": 0, "stdout": None, "status": "pending"}, {"count": False}, {"count": True},
    {"status": "200 OK", "count": -2}, {"status_code": "403\tForbidden", "data": 1},
    {"status": "503\tService Unavailable", "body": "temporary failure"},
])
def test_failure_or_empty_result_is_not_an_inspection(value):
    assert tool_returned(value) is False


@pytest.mark.parametrize("value", [
    {"status": 200, "bytes": "MA=="}, {"status_code": 200, "data": 0},
    {"status": "200 OK", "body": "[]"}, {"exit_code": 0, "stdout": "0"},
    "first line\r\n[exit 2]\r\nnew result\r\n[exit 0]\r\n", "0\n[exit 0]",
    "No matches.\n[exit 0]", "The output mentions [exit 1].", "[exit 2]\nactual result\n[exit 0]",
    {"exit_code": 0, "count": 0}, {"returncode": "0", "error": None, "result": "ok"},
    {"status": "completed", "result": 0}, {"ok": True, "count": 0}, 0, "A result in [brackets]",
    {"data": [{"error": "one missing measurement"}]}, '{"status":200,"body":"0"}',
    {"status": "no_matches", "count": 0}, {"count": 0, "data": []},
    {"status": "200\tOK", "body": "0"}, {"status": "ok", "count": "0"},
    {"status": "200", "bytes": b"0"}, {"returncode": 0, "stderr": "warning", "stdout": "found"},
    {"status": "ok", "score": 0}, {"count": 23}, {"result": 0}, {"data": 0}, {"response": [0]},
    {"warning": "check coverage", "count": 0}, {"warnings": ["partial"], "records": [0]},
    {"returncode": 0, "warning": "check logs", "stdout": "result"},
    {"progress": 1, "score": 0}, {"elapsed_ms": 12, "status": 200, "body": "data"},
    {"status": "200", "body": "OK", "bytes": 2}, {"sequence": "A"}, {"records": [0]},
    '{"count":0,"error":null}\n[exit 0]', "0", "No records found.",
])
def test_nonempty_results_and_measured_zero_counts_are_preserved(value):
    assert tool_returned(value) is True


@pytest.mark.parametrize("text, expected", [
    ('{"ok": false, "data": "partial"}', False),
    ('{"status": "failed", "data": "partial"}', False),
    ('{"status_code": 503, "body": "unavailable"}', False),
    ('{"returncode": 1, "stdout": "partial"}', False),
    ('{"error": "exception"}\n', False),
    ('{"message":"waiting"}', False),
    ('{"exit_code": 0, "warnings": ["diagnostic only"]}', False),
    ('{"count":0}', True), ('{"data":[{"error":"one missing observation"}]}', True),
    ('{"value": 0}', True), ("0", True), ("read 0 rows", True),
    ("[]\n", False), ("null\n", False), ("{}", False), ('{"error":broken}', False),
])
@pytest.mark.parametrize("field", ["exit_code", "returncode"])
def test_wrapped_process_output_matches_direct_json(text, expected, field):
    assert tool_returned(text) is expected
    assert tool_returned({field: 0, "stdout": text}) is expected
    assert tool_returned({field: 0, "stdout": text.encode()}) is expected


def test_explicit_counts_http_bodies_and_other_data_are_separate_from_process_stdout():
    assert tool_returned({"exit_code": 0, "stdout": "", "count": 0})
    assert tool_returned({"status_code": 200, "body": "[]"})
    assert tool_returned({"data": [{"error": "one field unavailable"}]})
    assert tool_returned({"exit_code": 0, "stdout": "first\n[exit 1]\nsuccess"})
    assert tool_returned({"exit_code": 1, "stdout": '{"count":12}'}) is False


@pytest.mark.parametrize("text, expected", [
    ("{'count': 0, 'note': None}\n\nSummary\nGroup: {'size': 0}", True),
    ('{"baseline": 0}\r\nMetrics: {"score": 0}', True),
    ("{'data': [1]}\n" + "row\n" * 80 + "Last row: {}", True),
    ("{'items': 2}\nRecords: [\n  {\n    \"x\":1\n  }\n]\nLast row: {}", True),
    ('{"count": 0}\n  {"error": "aborted"}', False),
    ('{"count": 0}\n  {\n    "status":"failed"\n  }', False),
    ("{'ok': False, 'count': 4}\nPartial results: {'found': 4}", False),
    ('{"status": "pending", "count": 0}\nDetails: {"time": 2}', False),
    ('{"status": "failed"}\npartial report', False),
    ("{'error': 'aborted'}\npartial report", False),
    ('{"count": 0}\n{"error": "aborted"}', False),
    ('{"status": "pending"}\n{"message":"waiting"}', False),
    ('{"reported":\nno value}', False),
    ('{\n"returncode": 12,\n"count": 3\n}', False),
    ('{"note": broken}\nDetails: {"remaining": 0}', False),
    ('{"count": 0}\n[exit 2]', False),
    ('{"data": [{"warning":"partial row"}, {"count":0}]}', True),
])
def test_printed_record_preceding_a_text_report(text, expected):
    assert tool_returned(text) is expected
    assert tool_returned({"exit_code": 0, "stdout": text.encode()}) is expected
    if "[exit " not in text:
        assert tool_returned(text + "\n[exit 0]") is expected
