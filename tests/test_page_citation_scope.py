"""A reviewer must identify the source record on its own page."""
from copy import deepcopy

import pytest
from jsonschema import Draft7Validator
from aso_agents import shortlist_paging as pages, shortlist_review as review
from aso_agents.structured_outputs import portable_strict_json_schema


def record(number):
    return {"id": number, "path": "/contexts/0/fact_" + str(number), "value": {"id": 850 + number}}


def audited(ids):
    return {
        "reviewed_count": 3,
        "issues": [
            {
                "field": "summary",
                "record_ids": ids,
                "problem": "Check the reported unit.",
                "replacement": None,
                "selection_impact": "uncertain",
                "source_paths": [],
            }
        ],
    }


@pytest.mark.parametrize("numbers", [[3, 4, 7], [0, 1, 2], [68, 69, 70]])
def test_output_contract_only_allows_ids_printed_on_the_current_page(numbers, tmp_path):
    payload = {"records": [record(i) for i in numbers]}
    entry = {"id": "subject", "facts": {}}
    originals = deepcopy((payload, pages.AUDIT_SCHEMA))

    def call(kind, data, schema, check, *args):
        assert kind == "evidence_audit"
        validator = Draft7Validator(portable_strict_json_schema(schema))
        for number in numbers:
            assert validator.is_valid(audited([number]))
        for bad in set([0, 2, 3, 5, 11, 71, 853]) - set(numbers):
            assert not validator.is_valid(audited([bad]))
            errors = review._validate(audited([bad]), schema, check)
            assert any(
                f"/issues/0/record_ids/0" in error and f"ID {bad}" in error and "page" in error
                for error in errors
            )
            assert any(f"ID {bad}" in msg for msg in check(audited([bad])))
        duplicate = audited([numbers[0], numbers[0]])
        assert check(duplicate) and review._validate(duplicate, schema, check)
        return audited([numbers[0], numbers[2]])

    findings, receipt = pages.audit_source_page(entry, payload, tmp_path, {}, call)
    assert receipt["reviewed_count"] == 3
    assert [r["id"] for r in findings[0]["source_records"]] == [numbers[0], numbers[2]]
    assert originals == (payload, pages.AUDIT_SCHEMA)


@pytest.mark.parametrize("which", ["evidence", "evidence_audit"])
def test_record_schema_keeps_exact_ids_and_rejects_duplicates(which):
    records = [record(i) for i in [110, 111, 120, 121, 125]]
    initial = deepcopy(records)
    schema = pages.page_schema(which, records)
    props = schema["properties"]
    slot = (
        props["selected_ids"]
        if which == "evidence"
        else props["issues"]["items"]["properties"]["record_ids"]
    )
    assert slot["items"] == {"type": "integer", "enum": [110, 111, 120, 121, 125]}
    assert props["reviewed_count"]["enum"] == [len(records)]
    assert slot["uniqueItems"] is True and not Draft7Validator(slot).is_valid([110, 110])
    slot["items"]["enum"].append(77)
    assert records == initial and pages.page_schema(which, records) != schema
    for rejected in ([], [record(1)] * 2, [record(-1)], [record(True)]):
        with pytest.raises(pages.EvidencePagingError):
            pages.page_schema(which, rejected)


def test_invalid_source_ids_require_a_corrected_submission_without_losing_valid_findings(
    tmp_path, monkeypatch
):
    page = {"candidate_id": "owner", "records": [record(i) for i in [10, 11, 12]]}
    original = audited([11])
    original["issues"].append({**original["issues"][0], "field": "tradeoff", "record_ids": [13, 15]})
    seen = []

    def present(kind, payload, schema):
        seen.append(deepcopy(payload))
        if len(seen) == 1:
            return deepcopy(original), []
        assert payload["previous_response"] == original
        errors = " ".join(payload["corrections_needed"])
        assert all(f"ID {x}" in errors for x in [13, 15]) and "10" in errors and "12" in errors
        assert "/issues/1/record_ids/1" in errors
        corrected = deepcopy(original)
        corrected["issues"][1]["record_ids"] = [10, 12]
        return corrected, []

    monkeypatch.setattr(review, "_model_call", present)

    def ask():
        return pages.audit_source_page({"id": "owner", "facts": {}}, page, tmp_path, {}, review._call)

    findings, receipt = ask()
    assert (
        receipt["issue_count"] == 2
        and len(seen) == 2
        and ask() == (findings, receipt)
        and len(seen) == 2
    )
    assert [[r["id"] for r in f["source_records"]] for f in findings] == [[11], [10, 12]]
