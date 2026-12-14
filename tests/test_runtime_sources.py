"""Check infrequent runtime paths without imports, reference files or provider calls."""

import ast
import builtins
from pathlib import Path
import symtable
import tomllib
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
IMPLICIT = set(vars(builtins)) | set(vars(ModuleType("module"))) | {
    "__annotations__", "__builtins__", "__cached__", "__file__",
}


def missing_globals(scope, declared):
    for symbol in scope.get_symbols():
        if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in declared:
            yield f"{scope.get_name()} uses undefined name {symbol.get_name()}"
    for child in scope.get_children():
        yield from missing_globals(child, declared)


def problems(source, filename):
    table = symtable.symtable(source, filename, "exec")
    declared = {s.get_name() for s in table.get_symbols() if s.is_imported() or s.is_assigned()}
    yield from missing_globals(table, declared | IMPLICIT)

    tree = ast.parse(source, filename)
    functions = {}
    for definition in tree.body:
        if isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if definition.name in functions:
                yield (f"line {definition.lineno} redefines {definition.name} "
                       f"from line {functions[definition.name]}")
            functions[definition.name] = definition.lineno

    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list):
                continue
            for previous, statement in zip(block, block[1:]):
                if isinstance(previous, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                    yield f"line {statement.lineno} is unreachable after line {previous.lineno}"


def runtime_files(root):
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    for module in config["tool"]["setuptools"]["py-modules"]:
        yield root / f"{module}.py"
    yield from sorted((root / "aso_agents").rglob("*.py"))


def test_runtime_functions_and_bindings():
    failures = []
    for file in runtime_files(ROOT):
        name = str(file.relative_to(ROOT))
        failures.extend(f"{name} {issue}" for issue in problems(file.read_text(encoding="utf-8"), name))
    assert not failures, "\n".join(failures)


def test_check_recognizes_stranded_code_and_missing_globals():
    source = """def save(x):
    return x
    print(missing)
def save(x):
    return x
"""
    assert set(problems(source, "fixture.py")) == {
        "save uses undefined name missing",
        "line 3 is unreachable after line 2",
        "line 4 redefines save from line 1",
    }


def test_check_accepts_forward_references_and_loop_state():
    source = """def review(rows):
    for value in rows:
        if value:
            return convert(value)
    return None

def convert(value):
    return str(value)
"""
    assert not list(problems(source, "fixture.py"))
