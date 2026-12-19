"""Only synthetic tool requests, without executing generated code."""
import pytest

from agents import _build_function_schema, function_tool
from aso_agents.research_tools import root_traversal, scoped_analysis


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
