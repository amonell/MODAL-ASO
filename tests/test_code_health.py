"""Exercise the advisory source report with small, synthetic repositories."""

from pathlib import Path

from ci.code_health import duplicates, private_functions, report, sources


def checkout(root: Path, body: str):
    folder = root / "aso_agents" / "nested"
    folder.mkdir(parents=True)
    (root / "pyproject.toml").write_text('[tool.setuptools]\npy-modules = ["entry"]\n')
    (root / "entry.py").write_text("import sys\n")
    (folder / "step.py").write_text(body)
    return root


def test_private_names_account_for_callbacks_and_quoted_lookups(tmp_path):
    root = checkout(tmp_path, """
def _unreferenced(): pass
def _loaded_by_name(): pass
async def _imported(): pass
@register
def _callback(): pass
class Container:
    def _method(self): pass
""")
    (root / "tests").mkdir()
    (root / "tests" / "test_example.py").write_text('getattr(module, "_loaded_by_name")\n')
    (root / "entry.py").write_text("from aso_agents.nested.step import _imported\n")
    assert private_functions(root, sources(root)) == [
        (Path("aso_agents/nested/step.py"), 2, "_unreferenced")
    ]


def test_long_repeats_cover_each_later_line_once_and_keep_source_locations(tmp_path):
    block = "a = 1\nb = 2\nc = 3\nd = 4\n"
    root = checkout(tmp_path, block)
    (root / "entry.py").write_text("# heading\n" + block + "\n" + block)
    matches = list(duplicates(root, sources(root), minimum=2))
    assert matches == [
        (4, "entry.py", 2, "aso_agents/nested/step.py", 1),
        (4, "entry.py", 7, "aso_agents/nested/step.py", 1),
    ]
    assert not list(duplicates(root, sources(root), minimum=5))


def test_report_compares_module_sizes_with_first_parent(tmp_path, capsys):
    base = checkout(tmp_path / "earlier", "n = 1\n")
    current = checkout(tmp_path / "current", "n = 1\nn += 2\n")
    (current / "scripts").mkdir()
    (current / "scripts" / "extra.py").write_text("n = 1\nn += 2\n")
    report(current, base, minimum=2)
    output = capsys.readouterr().out
    assert "Packaged Python has 3 lines (+1)" in output
    assert "Repository scripts have 2 lines (+2)" in output
    assert "aso_agents/nested/step.py  2 (+1)" in output
    assert "scripts/extra.py:1  2 lines also at aso_agents/nested/step.py:1" in output
    report(current, None, minimum=2)
    assert "(+" not in capsys.readouterr().out
