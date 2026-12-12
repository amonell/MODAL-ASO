"""Check literal CSV/TSV output declarations against files, independent of model review."""
from __future__ import annotations

import csv
from pathlib import Path
import re

from aso_agents.delimited_tables import open_table


# This is deliberately a small declaration grammar. Free prose, input fields,
# shorthand filenames and lists of examples remain with the normal reviewer.
_START = r"(?:^|[.?!;\n])[ \t]*(?i:(?:please\s+)?(?:write|save|export|return|deliver|report|list))\s+"
_FIELDS = r"(?i:(?:exactly\s+)?(?:columns?|fields?|headers?))\s*:?\s+"
_END = r"(?=[ \t]*(?:[;?!\n]|\.(?:\s|$)|$))"
_NAME = r"""(?:[^\W\d]\w*|_[\w]+|`[^`\r\n,]+`|"[^"\r\n,]+"|'[^'\r\n,]+')"""
_NAMES = rf"(?P<names>{_NAME}(?:[ \t]*,[ \t]*(?:(?i:and)\s+)?{_NAME})*)"
_OPEN = re.compile(
    r"\b(?:additional|other|more|extra|optional|minimum|remaining|further)\s+(?:\w+\s+)?"
    r"(?:columns?|fields?|headers?)\b|\b(?:also include|append|insert)\b|\badd\b[^.?!\n]*"
    r"\b(?:column|field|header)s?\b|\b(?:at least|for example|such as)\b", re.I)


def literal_headers(request: str, outputs: list[Path]) -> dict[Path, list[str]]:
    """Bind a closed field list only to the exact file named in the instruction."""
    if not request or _OPEN.search(request):
        return {}
    declarations = {}
    for output in outputs:
        if output.suffix.lower() not in {".csv", ".tsv"}:
            continue
        path = re.escape(str(output))
        dest = rf"""(?:{path}|"{path}"|'{path}'|`{path}`)"""
        patterns = (
            rf"{_START}{_FIELDS}{_NAMES}\s+(?i:to|in|as)\s+{dest}{_END}",
            rf"{_START}(?:[^.?!;\n]{{1,180}}?\s+(?i:in|to|as)\s+)?{dest}"
            rf"(?:\s*,\s*|\s+(?i:with)\s+){_FIELDS}{_NAMES}{_END}",
        )
        matches = [m for pattern in patterns for m in re.finditer(pattern, request)]
        if len(matches) != 1 or request.count(str(output)) != 1:
            continue
        fields = re.split(r"[ \t]*,[ \t]*(?:(?i:and)\s+)?", matches[0]["names"])
        names = [field[1:-1] if field[0] in "'\"`" else field for field in fields]
        if (len(set(names)) == len(names) and
                all(name.strip() and name.casefold() not in {"etc", "more", "others"} for name in names)):
            declarations[output] = names
    return declarations


def validate_headers(declarations: dict[Path, list[str]]) -> None:
    """Ask for a normal program repair on disagreement. Never rewrite the data."""
    for path, expected in declarations.items():
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        try:
            with open_table(path) as handle:
                actual = next(csv.reader(handle, delimiter=delimiter, strict=True), [])
        except csv.Error as exc:
            raise ValueError(f"Cannot read requested header in {path.name}: {exc}") from exc
        if actual != expected:
            raise ValueError(
                f"Requested header in {path.name} is {expected!r} in that order. "
                f"Exported header is {repr(actual)[:1024]}. Match the literal declaration. "
                "Preserve the source values. Keep any supporting identifiers or audit notes "
                "outside this table unless the user explicitly includes them as columns."
            )
