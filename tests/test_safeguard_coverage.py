import json
from copy import deepcopy

import pytest

from aso_agents import safeguard_review as review
from aso_agents.safeguard_review import _review_batch as send_batch
from aso_agents.pipeline_tools import _routing_measurements
from aso_agents.provider_recovery import ProviderInterruption
from aso_agents.report_explainer import _shared_review_lines
from aso_agents.safeguard_coverage import MeasurementCoverage, grouped_proposals, shared_review_summary


def site(position):
    return {
        "label": f"donor@{position}",
        "position": position,
        "chrom": "chr1",
        "site": "donor",
        "strand": "+",
        "exon_indices": {"TX": position},
        "objective_membership_complete": True,
        "reference_scope": {"compared_transcript_ids": ["TX"], "present_in": ["TX"]},
        "beneficial_isoforms": ["TX"],
        "delta_direction": "increase",
    }


def proposals(count=6, candidates=(200,)):
    coverage = MeasurementCoverage()
    cases = []
    for pos in candidates:
        check = dict(site(pos), suggested_guard="no_decrease")
        coverage.add(pos, [{"label": check["label"], "delta_replacement": 0.01}])
        for i in range(1, count + 1):
            primary = site(i)
            coverage.add(i, [{"label": primary["label"], "delta_deletion": 0.0}])
            cases.append(review.review_case(primary, check, "keep", "reciprocal_directional_guard"))
    return cases, coverage


def reply(case, *, confirm=True):
    decision = {"case_id": case["case_id"], "candidate_label": case["candidate_label"]}
    if "primary_sites" in case:
        decision["covers_all_primary_sites"] = confirm
        if not confirm:
            return decision
    return dict(
        decision,
        policy="limit_decrease",
        increase_role="intended",
        decrease_role="unwanted",
        rationale="A decrease at the candidate is unwanted.",
    )


def run(pair, **kwargs):
    cases, coverage = pair
    request = kwargs.pop("request", "Compare candidates.")
    return review.review_plan({"user_request": request}, cases, measurement_coverage=coverage, **kwargs)


def grouped(pair, limit=60000):
    return grouped_proposals(*pair, {}, limit)


def test_skips_are_labels_only_and_atomic_and_saved_rows_agree(tmp_path):
    rows = [
        {"delta_names": ["a", "b", "x"], "delta_deletion": ["0.00", "nan", None]},
        {"delta_names": "a,b,c", "delta_replacement": ",-0.1,0"},
        {"delta_names": "a,b,y", "delta_deletion": "1,2,3", "splice_eval_status": "skipped: missing"},
    ]
    file = tmp_path / "scores.json"
    file.write_text(json.dumps({"rows": rows}))
    stream = MeasurementCoverage.from_table(file)
    atomic = MeasurementCoverage()
    assert _routing_measurements(rows, atomic) == _routing_measurements(rows)
    assert stream.labels == atomic.labels == set("abcxy")
    assert stream.rows == atomic.rows == {"a": {1}, "b": {2}, "c": {2}}
    assert stream.disjoint("a", "b")
    assert not stream.disjoint("b", "c")
    assert not stream.disjoint("b", "x")
    assert not stream.disjoint("a", "unknown")
    file.write_text('{"rows": [], "rows": []}')
    with pytest.raises(ValueError):
        MeasurementCoverage.from_table(file)


@pytest.mark.parametrize("field", ["delta_deletion", "delta_replacement"])
def test_partial_and_zero_measurements_keep_pairs_separate(field):
    pair = proposals()
    cases, coverage = pair
    coverage.add(1, [{"label": "donor@200", field: 0.0}])
    coverage.add(2, [{"label": "donor@200", field: -0.2}])
    for value in ("", None, float("nan"), float("inf"), True):
        coverage.add(3, [{"label": "donor@200", field: value}])
    (group,) = grouped(pair)
    assert [i["case_id"] for i in group["primary_sites"]] == [c["case_id"] for c in cases[2:]]
    coverage.rows["donor@3"].clear()
    assert grouped(pair) == []
    assert not grouped((cases, None))


@pytest.mark.parametrize(
    "changes",
    [
        {"locked": True},
        {"required": True},
        {"paired_exon": {"index": 1}},
        {"explicit_bounds": {"max_increase": 0}},
        {"physical_identity_available": False},
        {"proposal_reason": "neighborhood"},
        {"proposed_policy": "observe"},
        {"proposed_policy": "protect_both"},
    ],
)
def test_special_cases_remain_individual(changes):
    pair = proposals(4)
    pair[0][1].update(changes)
    assert not grouped(pair)


@pytest.mark.parametrize("part", ["primary", "candidate"])
@pytest.mark.parametrize(
    "changes",
    [
        {"objective_membership_complete": False},
        {"preserved_isoforms": ["TX"]},
        {"monitoring_purpose": "preservation"},
        {"conflict_between_objectives": True},
        {"unresolved_objective_transcript_ids": ["TX"]},
        {"reference_scope": {}},
        {"reference_scope": {"compared_transcript_ids": ["TX"], "unresolved_transcript_ids": ["TX"]}},
        {"delta_direction": "context"},
        {"label": "other"},
    ],
)
def test_ambiguous_or_unresolved_never_grouped(part, changes):
    pair = proposals(4)
    for c in pair[0]:
        c[part].update(changes)
    assert not grouped(pair)


def test_round_trip_split_and_identifier():
    pair = proposals(24)
    cases = pair[0]
    (group,) = grouped(pair)
    common = {
        k: v for k, v in group.items() if k not in ("primary_sites", "case_id", "shared_primary_fields")
    }
    for item, original in zip(group["primary_sites"], cases, strict=True):
        primary = {**group["shared_primary_fields"], **{k: v for k, v in item.items() if k != "case_id"}}
        assert original == dict(
            common, primary=primary, primary_label=primary["label"], case_id=item["case_id"]
        )
    limit = len(json.dumps({"context": {}, "cases": [group]})) - 1
    halves = grouped(pair, limit)
    assert len(halves) == 2
    assert [m for g in halves for m in g["primary_sites"]] == group["primary_sites"]
    cases[0]["primary"]["exon_indices"]["TX"] += 1
    assert grouped(pair)[0]["case_id"] != group["case_id"]
    cases[1]["primary"]["beneficial_isoforms"] = ["TX2"]
    assert len(grouped(pair)[0]["primary_sites"]) == 23
    assert not grouped(pair, 1)


def test_group_approval_decline_and_joint_observation(monkeypatch):
    pair = proposals(6, (200, 201))
    cases, coverage = pair
    coverage.add(1, [{"label": "donor@200", "delta_replacement": 0}])
    calls = []

    def respond(payload, traces=None):
        calls.append(deepcopy(payload))
        return {
            "decisions": [
                reply(c, confirm=c["candidate_label"] == "donor@200") for c in payload["cases"]
            ]
        }

    monkeypatch.setattr(review, "_review_batch", respond)
    saved = deepcopy(cases)
    record = run(pair)
    assert saved == record["cases"] == cases
    assert record["reviewed_count"] == 12 and record["status"] == "completed"
    assert len(calls) == 2 and "covers_all_primary_sites" in review._instructions(calls[0])
    assert review._instructions(calls[1]) == review.INSTRUCTIONS
    assert calls[1]["cases"] == [cases[0]] + cases[6:]
    group_id = calls[0]["cases"][0]["case_id"]
    for i, c in enumerate(cases):
        decision = record["decisions"][c["case_id"]]
        assert decision["case_id"] == c["case_id"]
        assert decision["policy"] == c["proposed_policy"]
        assembled = review.apply_decision(c["candidate"], decision)
        assert assembled["suggested_guard"] == "no_decrease"
        if 0 < i < 6:
            assert decision["shared_review_id"] == group_id
            assert assembled["safeguard_review"]["joint_measurement_status"] == "no_common_row"
        else:
            assert "shared_review_id" not in decision
    manifest = shared_review_summary({"model_review": record})
    lines = _shared_review_lines({"jobs": [manifest]})
    assert lines == _shared_review_lines({"meta": manifest})
    assert "5 pairs of sites using 1 shared rule." in lines[0]
    assert "cannot establish" in lines[0]
    assert not _shared_review_lines({})
    assert not shared_review_summary({})


@pytest.mark.parametrize(
    "change",
    [
        {"covers_all_primary_sites": 1},
        {"covers_all_primary_sites": "true"},
        {"case_id": "other"},
        {"policy": "observe"},
        {"increase_role": "unwanted"},
        {"candidate_label": "donor@3"},
        {"rationale": ""},
        {"other": True},
        None,
    ],
)
def test_invalid_scope_retry_then_individual(monkeypatch, change):
    pair = proposals()
    calls = []

    def respond(payload, traces=None):
        calls.append(payload)
        results = []
        for case in payload["cases"]:
            d = reply(case)
            if "primary_sites" in case:
                if change is None:
                    del d["covers_all_primary_sites"]
                else:
                    d.update(change)
            results.append(d)
        return {"decisions": results}

    monkeypatch.setattr(review, "_review_batch", respond)
    record = run(pair)
    assert len(calls) == 3 and "corrections_needed" in calls[1]
    assert calls[-1]["cases"] == pair[0]
    assert record["reviewed_count"] == 6 and record["shared_policy_review"]["confirmed_pairs"] == 0


def test_transport_interruption_never_approves_or_starts_individual_requests(monkeypatch):
    pair = proposals()
    calls = []

    def unavailable(payload, traces=None):
        calls.append(payload)
        raise RuntimeError("no reply")

    monkeypatch.setattr(review, "_review_batch", unavailable)
    audit = run(pair)
    assert len(calls) == 1 and audit["status"] == "unavailable" and audit["decisions"] == {}
    assert audit["unreviewed_case_ids"] == [c["case_id"] for c in pair[0]]
    manifest = shared_review_summary({"model_review": audit})
    assert "6 of 6" in _shared_review_lines({"jobs": [manifest]})[0]

    def paused(*args):
        raise ProviderInterruption("provider", "pause")

    monkeypatch.setattr(review, "_review_batch", paused)
    with pytest.raises(ProviderInterruption):
        run(pair)


def test_malformed_json_is_a_reply_and_needs_repair(monkeypatch):
    from types import SimpleNamespace
    from aso_agents.splice_strategy_agent import Runner

    calls = []

    def respond(agent, input, max_steps):
        payload = json.loads(input)
        calls.append(payload)
        if "primary_sites" in payload["cases"][0]:
            return SimpleNamespace(final_output="not json")
        return SimpleNamespace(final_output=json.dumps({"decisions": [reply(c) for c in payload["cases"]]}))

    monkeypatch.setattr(Runner, "_run_sync", respond)
    monkeypatch.setattr(review, "_review_batch", send_batch)
    record = run(proposals())
    assert len(calls) == 3 and "corrections_needed" in calls[1]
    assert record["reviewed_count"] == 6 and not record["shared_policy_review"]["unavailable_groups"]


def test_checkpoint_requires_exact_members_and_request(monkeypatch, tmp_path):
    calls = []

    def respond(payload, traces=None):
        calls.append(payload)
        return {"decisions": [reply(c) for c in payload["cases"]]}

    monkeypatch.setattr(review, "_review_batch", respond)
    for n, request in [(6, "one"), (6, "one"), (7, "one"), (7, "two")]:
        record = run(proposals(n), request=request, checkpoint_directory=tmp_path)
        assert record["reviewed_count"] == n
    assert len(calls) == 3
