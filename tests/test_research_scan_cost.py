"""Read request syntax only, without executing any user scripts."""
import pytest

from agents import _build_function_schema, function_tool
from aso_agents import research_tools
from aso_agents.research_tools import scoped_analysis


SCAN = """from Bio import SeqIO
path = '/input/example.fa'
for record in SeqIO.parse(path, 'fasta'):
    print(len(record))
"""


def simulated(monkeypatch, seconds=35, result="ok"):
    calls = []
    tick = [10.0]
    monkeypatch.setattr(research_tools, "monotonic", lambda: tick[0], raising=False)

    @function_tool
    def analysis(code: str) -> str:
        """Use a file in the work directory."""
        calls.append(code)
        tick[0] += seconds
        return result
    wrapped = scoped_analysis(analysis)
    assert _build_function_schema(wrapped) == _build_function_schema(analysis)
    return wrapped, calls


@pytest.mark.parametrize("source", [
    "from Bio import SeqIO as records\nfor rec in records.parse('/input/example.fa','fasta'): pass",
    "from Bio.SeqIO import parse as read\nn=sum(1 for record in read('/input/example.fa',format='fasta'))",
    "import Bio.SeqIO as io\nrows=list(io.parse(handle='/input/example.fa',format='fasta'))",
    "import Bio.SeqIO\nsrc='/input/example.fa'\nfor r in Bio.SeqIO.parse(src,'fasta'): pass",
    SCAN.replace("path", "file_name").replace("len(record)", "record.id"),
])
def test_new_code_scanning_the_same_slow_source_warns_before_execution(monkeypatch, source):
    tool, calls = simulated(monkeypatch)
    assert tool(SCAN) == "ok"
    result = tool(code=source)
    assert result["error"] == "repeated_file_scan" and "35" in result["details"]
    assert "index" in result["details"] and "same code" in result["details"]
    assert "/input" not in result["details"] and len(calls) == 1
    assert tool(source) == "ok" and calls == [SCAN, source]


@pytest.mark.parametrize("source", [
    SCAN.replace("example.fa", "second.fa"),
    SCAN.replace("fasta", "fastq"), SCAN.replace("from Bio", "from fake"),
    SCAN.replace("SeqIO.parse", "SeqIO.index"),
    "from Bio import SeqIO\nfirst=next(SeqIO.parse('/input/example.fa', 'fasta'))",
    "from Bio import SeqIO\nfor r in SeqIO.parse('/input/example.fa', 'fasta'):\n    break",
    "from Bio import SeqIO\nfor rec in SeqIO.parse(dynamic(), 'fasta'): pass",
    SCAN.replace("for record", "path=other\nfor record"),
    "print('SeqIO.parse(path, format)')", "def bad(:", None,
])
def test_other_paths_or_ambiguous_sources_pass_through(monkeypatch, source):
    tool,calls = simulated(monkeypatch)
    assert tool(SCAN) == tool(source) == "ok"
    assert len(calls) == 2


def test_slow_record_is_private_to_each_registered_tool(monkeypatch):
    first, _ = simulated(monkeypatch)
    assert first(SCAN) == "ok"
    second, _ = simulated(monkeypatch)
    assert second(SCAN) == "ok"
    assert first(SCAN)["error"] == "repeated_file_scan"


def test_cheap_scan_and_non_scanning_calculations_do_not_trigger_warning(monkeypatch):
    tool, calls = simulated(monkeypatch, seconds=2)
    assert tool(SCAN) == tool(SCAN) == "ok"
    assert len(calls) == 2


def test_warning_for_slow_file_does_not_override_a_timeout(monkeypatch):
    tool, calls = simulated(monkeypatch, seconds=300, result={"error": "analysis_timeout"})
    assert tool(SCAN)["error"] == "analysis_timeout"
    assert tool(SCAN)["error"] == "previous_timeout" and len(calls) == 1
    assert tool(SCAN + "\n")["error"] == "repeated_file_scan"
    assert len(calls) == 1
