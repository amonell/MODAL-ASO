"""The versioned requests, independent answer keys and inputs for agent evals."""

from collections import Counter
import json
import math
from pathlib import Path
import re

from aso_agents.artifact_io import file_sha256, json_sha256

ROOT = Path(__file__).resolve().parent
INPUT = re.compile(r"\{input:([^{}]+)\}")
CASE_ID = re.compile(r"[a-z][a-z0-9_]*")


def input_names(case):
    return sorted(set(INPUT.findall(case["request"] + "\n" + case.get("reply", {}).get("text", ""))))


def render(text, case, workspace):
    def input_path(match):
        return '"' + str(workspace / "inputs" / match[1]) + '"'

    return INPUT.sub(input_path, text).replace("{output}", '"' + str(delivery(case, workspace)) + '"')


def delivery(case, workspace):
    return workspace / "delivery" / ("answer." + case.get("format", "csv"))


def validate(case):
    identity, gold = case["id"], case["gold"]
    if not CASE_ID.fullmatch(identity) or not case["request"].strip() or not case["source"].strip():
        raise ValueError(f"Invalid case identity, request or source for {identity!r}")
    names = input_names(case)
    missing = set(case.get("missing", []))
    if not missing.issubset(names):
        raise ValueError(f"{identity}: unused missing input")
    for name in names:
        if not re.fullmatch(r"[\w .-]+", name) or name in {".", ".."}:
            raise ValueError(f"{identity}: invalid fixture name {name!r}")
        if (ROOT / "inputs" / name).is_file() == (name in missing):
            raise ValueError(f"{identity}: missing or unexpectedly present fixture {name!r}")
    if "reply" in case:
        if not case["reply"]["text"].strip() or not case["reply"]["match"]:
            raise ValueError(f"{identity}: missing clarification script")
        re.compile(case["reply"]["match"], re.I)
    kind = gold.get("type")
    if kind == "table":
        columns, rows = gold["columns"], gold["rows"]
        if (
            not columns
            or not all(isinstance(c, str) and c for c in columns)
            or len(columns) != len(set(columns))
            or not isinstance(rows, list)
            or any(len(row) != len(columns) for row in rows)
            or "{output}" not in case["request"]
            or case.get("format", "csv") not in {"csv", "xlsx"}
        ):
            raise ValueError(f"{identity}: invalid output table")
        for row in rows:
            for cell in row:
                if cell is not None and type(cell) not in (int, float, str):
                    raise ValueError(f"{identity}: invalid table cell")
                if isinstance(cell, float) and not math.isfinite(cell):
                    raise ValueError(f"{identity}: non-finite expected value")
    elif kind in {"answer", "pause"}:
        if not gold["example"] or not gold["require"]:
            raise ValueError(f"{identity}: empty answer key")
        for pattern in gold["require"] + gold.get("reject", []):
            re.compile(pattern, re.I)
    elif kind == "native":
        if (
            not gold["goal"]
            or not gold["program"]
            or type(gold["panel_count"]) is not int
            or gold["panel_count"] < 1
        ):
            raise ValueError(f"{identity}: incomplete native output contract")
        if "confirmed_exon" in gold:
            expected = gold["confirmed_exon"]
            if (
                not case.get("reply")
                or not gold["program"].get("exon_label")
                or not expected.get("transcript") or not expected.get("chrom")
                or not all(type(expected.get(k)) is int and expected[k] > 0
                           for k in ("ordinal", "start", "end"))
                or expected["start"] > expected["end"]
            ):
                raise ValueError(f"{identity}: incomplete exon clarification contract")
        if gold["chemistry"] not in {"moe_ps", "pmo"}:
            raise ValueError(f"{identity}: unknown native chemistry contract")
    else:
        raise ValueError(f"{identity}: unknown answer key {kind!r}")


def load_suite():
    cases = {}
    for path in sorted((ROOT / "cases").glob("*.json")):
        group = json.loads(path.read_text(encoding="utf-8"))
        for item in group["cases"]:
            case = {"group": path.stem, "source": group["source"], **item}
            validate(case)
            if case["id"] in cases:
                raise ValueError(f"Duplicate case {case['id']}")
            cases[case["id"]] = case
    if not cases:
        raise ValueError("No cases found")
    repeats = Counter(c["request"] for c in cases.values())
    if any(count > 1 for count in repeats.values()):
        raise ValueError("Duplicate request")
    hashes = {
        name: file_sha256(ROOT / "inputs" / name)
        for case in cases.values()
        for name in input_names(case)
        if name not in case.get("missing", [])
    }
    return cases, hashes, json_sha256({"cases": cases, "inputs": hashes})
