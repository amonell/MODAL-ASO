import csv

import pytest

from aso_agents.analysis_columns import literal_headers, validate_headers
from aso_agents.analysis_execution import execute_analysis_program


@pytest.mark.parametrize("template", [
    'Please export columns sample_code, reading, and "Unit name" to "{path}".',
    'Write {path} with fields sample_code, reading, `Unit name`.',
    'Save one row per time point in "{path}", headers: sample_code, reading, \'Unit name\'; preserve IDs.',
    'Summarize the measurements. Return exactly columns sample_code, reading, "Unit name" in {path}',
])
@pytest.mark.parametrize("suffix,delimiter", [("tsv", "\t"), ("CSV", ",")])
def test_literal_header_is_bound_to_requested_path(tmp_path, template, suffix, delimiter):
    output = tmp_path / f"(batch 2)+report.{suffix}"
    names = ["sample_code", "reading", "Unit name"]
    declarations = literal_headers(template.format(path=output), [output, tmp_path / "other.csv"])
    assert declarations == {output: names}
    for header in [names, names[1:], names[::-1], ["audit", *names], [*names, names[0]], []]:
        with output.open("w", encoding="utf-8-sig", newline="") as handle:
            csv.writer(handle, delimiter=delimiter).writerow(header)
        if header == names:
            validate_headers(declarations)
        else:
            saved = output.read_bytes()
            with pytest.raises(ValueError, match="Requested header"):
                validate_headers(declarations)
            assert saved == output.read_bytes()


@pytest.mark.parametrize("template", [
    "Read {path} with columns x, y.",
    "Do not export columns x, y to {path}.",
    "Write {path} with at least columns x, y.",
    "Write {path} with columns x, y or similar.",
    "Write {path} with columns x, y, etc.",
    "Write {path} with columns x, y. Other relevant columns are fine.",
    "Export fields x, y to {path}. Also include a column for observations.",
    "Write {path} with columns x, y. Please also include dates in this table.",
    "Save {path}, columns x, y, using one row per site.",
    "Save {path}, columns x, y. Instead write {path} with columns a, b.",
    "Save {path}, columns x, x.",
    "Write {path}.csv with columns x, y.",
    "Write report.csv with columns x, y.",
    "Write {path} with columns as listed below.",
    "Write {path} with columns x, y. Add further columns as needed.",
])
def test_unbound_or_open_ended_request_does_not_enforce_a_list(tmp_path, template):
    path = tmp_path / "report.csv"
    assert literal_headers(template.format(path=path), [path]) == {}


def test_multiple_declarations_separate_files_and_leave_workbooks_alone(tmp_path):
    a, b, c = (tmp_path / name for name in ("a.csv", "b.tsv", "c.xlsx"))
    request = f"Write {a}, columns x, y. Export column z to {b}. Save {c}, columns a, b."
    assert literal_headers(request, [a, b, c]) == {a: ["x", "y"], b: ["z"]}


def test_extra_field_repaired_before_review(tmp_path):
    export = tmp_path / "observations.csv"
    request = f'Export columns subject, assessment to "{export}". Keep the source labels.'
    seen = []
    reviewed = []

    def generate(context):
        seen.append(context)
        assert context["execution_contract"]["requested_headers_in_order"] == {
            str(export): ["subject", "assessment"]}
        if len(seen) == 1:
            content = "row_index,subject,assessment\n19,A,unknown\n"
        else:
            assert "Requested header" in context["execution_repair"]["error"]
            content = "subject,assessment\nA,unknown\n"
        return {"python_code": (
            "from pathlib import Path\n"
            "Path('sandbox_result.json').write_text('{}')\n"
            "Path('sandbox_summary.md').write_text('Source row 19')\n"
            f"Path({str(export)!r}).write_text({content!r})\n"
        )}

    def review(context):
        reviewed.append(export.read_text())
        return {"program_sha256": context["program_sha256"], "checks": [{
            "requirement_quote": request, "obligation": "export table",
            "status": "satisfied", "implementation_evidence": "exported two columns",
            "problem": None, "suggested_fix": None}]}

    outcome = execute_analysis_program(
        directory=tmp_path / "analysis", payload={"request_text": request},
        generate=generate, required_outputs=[export], max_attempts=2, review_program=review)
    assert outcome["ok"] and len(outcome["attempts"]) == 2
    assert reviewed == ["subject,assessment\nA,unknown\n"]
    assert export.read_text() == reviewed[0]
    assert "row_index" in outcome["attempts"][0]["error"]
    assert outcome["attempts"][1]["contract_review"]["status"] == "no_concrete_violation_identified"
