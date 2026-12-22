"""Print source size and possible maintenance issues without changing any source."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from pathlib import Path
import re
import tomllib


def sources(root: Path) -> list[Path]:
    """Match the installed Python sources, including standalone resource scripts."""
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    modules = config["tool"]["setuptools"]["py-modules"]
    paths = [root / f"{name}.py" for name in modules]
    paths.extend((root / "aso_agents").rglob("*.py"))
    return sorted(paths)


def sizes(root: Path, paths: list[Path]) -> dict[str, int]:
    return {path.relative_to(root).as_posix(): len(path.read_bytes().splitlines()) for path in paths}


def private_functions(root: Path, paths: list[Path]):
    """Report only undecorated private functions with no other textual name match."""
    uses = Counter()
    definitions = []
    for path in paths:
        source = path.read_text(encoding="utf-8")
        uses.update(re.findall(r"\b_[a-zA-Z]\w*\b", source))
        for node in ast.parse(source, filename=str(path)).body:
            if (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and re.fullmatch(r"_[a-zA-Z]\w*", node.name) and not node.decorator_list):
                definitions.append((path.relative_to(root), node.lineno, node.name))
    # Count literal names used by getattr, test patches, and compatibility imports.
    for folder in ("tests", "ci", "evals", "scripts", "examples"):
        for path in (root / folder).rglob("*.py"):
            uses.update(re.findall(r"\b_[a-zA-Z]\w*\b", path.read_text(encoding="utf-8")))
    return [item for item in definitions if uses[item[2]] == 1]


def duplicates(root: Path, paths: list[Path], minimum: int):
    """Match the first occurrence of each window and count later lines only once."""
    first = {}
    files = {}
    for path in paths:
        name = path.relative_to(root).as_posix()
        lines = path.read_text(encoding="utf-8").splitlines()
        rows = [(i, text.strip()) for i, text in enumerate(lines, 1)
                if text.strip() and not text.lstrip().startswith("#")]
        files[name] = rows
        covered = 0
        for start in range(len(rows) - minimum + 1):
            window = tuple(text for _, text in rows[start:start + minimum])
            other, index = first.setdefault(window, (name, start))
            if start < covered or (name == other and start - index < minimum):
                continue
            original = files[other]
            length = minimum
            limit = min(len(rows) - start, len(original) - index)
            if name == other:
                limit = min(limit, start - index)
            while length < limit and rows[start + length][1] == original[index + length][1]:
                length += 1
            covered = start + length
            yield length, name, rows[start][0], other, original[index][0]


def report(root: Path, baseline: Path | None, minimum: int):
    paths = sources(root)
    scripts = sorted((root / "scripts").rglob("*.py"))
    current = sizes(root, paths)
    previous = sizes(baseline, sources(baseline)) if baseline else {}

    def change(value, old):
        return f" ({value - old:+,})" if baseline else ""

    total = sum(current.values())
    print(f"Packaged Python has {total:,} lines{change(total, sum(previous.values()))}.")
    count = sum(sizes(root, scripts).values())
    old_scripts = sorted((baseline / "scripts").rglob("*.py")) if baseline else []
    old_count = sum(sizes(baseline, old_scripts).values()) if baseline else 0
    print(f"Repository scripts have {count:,} lines{change(count, old_count)}.")
    print("Largest packaged modules by line count")
    for name in sorted(current, key=lambda p: (-current[p], p))[:10]:
        relative = change(current[name], previous.get(name, 0))
        print(f"  {name}  {current[name]:,}{relative}")

    private = private_functions(root, paths)
    print(f"Private functions without a second name match ({len(private)})")
    for name, line, function in private:
        print(f"  {name}:{line}  {function}")
    repeated = sorted(duplicates(root, paths + scripts, minimum), key=lambda item: -item[0])
    lines = sum(match[0] for match in repeated)
    print(f"Repeated blocks of at least {minimum} nonblank lines ({len(repeated)} blocks, {lines:,} later lines)")
    for length, name, line, other, index in repeated:
        print(f"  {name}:{line}  {length} lines also at {other}:{index}")
    print("Inspect external callers, dynamic imports and differences in behavior before acting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline", type=Path, help="Earlier checkout to compare sizes against")
    parser.add_argument("--minimum", type=int, default=12, help="Minimum repeated block length")
    args = parser.parse_args()
    if args.minimum < 1:
        parser.error("--minimum must be positive")
    report(args.root, args.baseline, args.minimum)
