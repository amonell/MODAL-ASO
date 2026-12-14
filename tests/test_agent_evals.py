import csv
import json
import shutil

import pytest
from openpyxl import Workbook

from aso_agents.artifact_io import write_json
from evals import grading, review, run, suite


def capture(root, case, text=None, questions=None):
    work = root / "work"
    inputs = work / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    (work / "delivery").mkdir(exist_ok=True)
    for name in suite.input_names(case):
        if name not in case.get("missing", []):
            shutil.copyfile(suite.ROOT / "inputs" / name, inputs / name)
    prompt = suite.render(case["request"], case, work)
    (root / "prompt.txt").write_text(prompt)
    native = root / "output" / "goal_1"
    native.mkdir(parents=True, exist_ok=True)
    (native / "report.md").write_text(text or "Report")
    # Exercise portability of paths recorded by the native CLI.
    result = {"status": "run_complete", "run_dir": "/some/old/location/output/goal_1"}
    if questions is not None:
        result.update(status="needs_user_input", pending_questions=questions)
    write_json(root / "result.json", result)
    if text is not None:
        write_json(native / "artifacts/intake/answer_question.json", {"answer_summary": text})
    write_json(
        root / "capture.json",
        {
            "case": case["id"],
            "repeat": 1,
            "mode": "live",
            "exit_code": 0,
            "workspace_at_start": str(work),
            "checkout": {"commit": "ab", "changes": []},
            "finished_checkout": {"commit": "ab", "changes": []},
        },
    )
    return native


def test_answer_contract_and_judge_read_the_delivered_report(tmp_path):
    cases, hashes, _ = suite.load_suite()
    case = cases["screen_scope"]
    body = "A blank means no count was recorded. A reported zero means no hits in this reference."
    summary = "Read each reported value with the recorded settings."
    run_dir = capture(tmp_path, case, text=summary)
    report = run_dir / "report.md"
    report.write_text(body)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "pass"
    packet = review.output_snapshot(case, tmp_path)["text"]
    assert summary in packet and body in packet
    incorrect = "Blank means zero. A measured zero means no hits in the reference."
    metadata = run_dir / "artifacts/intake/answer_question.json"
    write_json(metadata, {"answer_summary": incorrect})
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"
    write_json(metadata, {"answer_summary": body})
    for omitted in (incorrect, summary, case["request"]):
        report.write_text(omitted)
        assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"


def test_snapshots_keep_reference_filenames_without_private_machine_roots(tmp_path):
    case = suite.load_suite()[0]["screen_scope"]
    answer = (
        "Genome `/home/private/My data/build.7.fa.gz`. Annotation `D:\\work\\local\\models.v7.gtf`. "
        "Read https://example.org/models.v7.gtf or inputs/my.gff3. "
        "The ratio is 3/4 and the JSON pointer is /tasks/0."
    )
    capture(tmp_path, case, text=answer)
    assert review.output_snapshot(case, tmp_path)["text"] == (
        "Genome `references/build.7.fa.gz`. Annotation `references/models.v7.gtf`. "
        "Read https://example.org/models.v7.gtf or inputs/my.gff3. "
        "The ratio is 3/4 and the JSON pointer is /tasks/0."
    )
    assert (tmp_path / "output/goal_1/artifacts/intake/answer_question.json").read_text().find("/home/private") >= 0


def test_delta_counts_cover_all_rows_including_unavailable(tmp_path):
    cases, hashes, _ = suite.load_suite()
    case = cases["effect_direction"]
    capture(tmp_path, case)
    with (tmp_path / "work/inputs/site_scores.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["task"] == "E1"]
    values = [float(row["observed_delta"]) for row in rows if row["score_status"] == "scored"]
    unavailable = sum(row["score_status"] == "unavailable" for row in rows)
    assert unavailable and 0 in values and len(values) + unavailable == len(rows)
    counts = [sum(x > 0 for x in values), sum(x < 0 for x in values), values.count(0), unavailable]
    assert case["gold"]["rows"] == [counts]
    answer = suite.delivery(case, tmp_path / "work")
    for last, expected in [(unavailable, "pass"), (0, "fail")]:
        with answer.open("w", newline="") as stream:
            csv.writer(stream).writerows([case["gold"]["columns"], [*counts[:3], last]])
        assert grading.grade_attempt(case, tmp_path, hashes)["status"] == expected


def test_catalog_has_independent_historical_sources_and_unique_requests():
    cases, hashes, fingerprint = suite.load_suite()
    assert 50 <= len(cases) <= 100
    assert len({c["group"] for c in cases.values()}) >= 6
    assert len(fingerprint) == 64 and len(cases) == len({c["request"] for c in cases.values()})
    assert hashes["readout_series.csv"] == "4563c710edf70ee830689e8e37cc5a5f1ec5e686a401713f4a931b30266fc6e1"
    with (suite.ROOT / "inputs/readout_series.csv").open() as f:
        accepted = [r for r in csv.DictReader(f) if r["status"] == "accepted"]
    assert cases["accepted_series"]["gold"]["rows"] == [
        [
            len(accepted),
            sum(int(r["signal"]) for r in accepted),
            max(accepted, key=lambda r: int(r["signal"]))["sample_code"],
        ]
    ]
    for name in ("psi_change", "screen_scope"):
        assert not grading.check_text(review.incumbent(cases[name])["text"], cases[name]["gold"])


def test_grades_delivered_files_and_pause_even_after_move(tmp_path):
    cases, hashes, _ = suite.load_suite()
    case = cases["condition_summary"]
    trial = tmp_path / "old"
    capture(trial, case)
    output = suite.delivery(case, trial / "work")
    output.write_text("mean_signal,condition,n_used\n7.0,treated,4\n4,vehicle,3\n")
    moved = tmp_path / "copy"
    trial.rename(moved)
    assert grading.grade_attempt(case, moved, hashes)["status"] == "pass"
    output = suite.delivery(case, moved / "work")
    output.write_text("mean_signal,condition,n_used\n7,treated,4\n4,vehicle,2\n")
    assert grading.grade_attempt(case, moved, hashes)["status"] == "fail"
    output.write_text("mean_signal,condition,n_used\n7,treated,4\n4,vehicle,3\n")
    (moved / "work/inputs/measurements.csv").write_text("replaced\n")
    assert "Fixture changed" in str(grading.grade_attempt(case, moved, hashes)["issues"])
    case = cases["missing_readings"]
    pause = tmp_path / "pause"
    capture(pause, case, questions=["Could you upload the CSV file?"])
    assert grading.grade_attempt(case, pause, hashes)["status"] == "pass"
    write_json(pause / "result.json", {"status": "run_complete", "run_dir": "output/goal_1"})
    assert grading.grade_attempt(case, pause, hashes)["status"] == "fail"


def test_table_comparison_retains_zero_duplicates_and_workbook_values(tmp_path):
    path = tmp_path / "out.csv"
    gold = {"columns": ["sample", "value"], "rows": [["01", 0], ["01", None], ["01", 0]]}
    path.write_text("sample,value\n01,\n01,0\n01,0.0\n")
    assert grading.check_table(path, gold) == []
    path.write_text("sample,value\n01,\n01,\n01,0\n")
    assert grading.check_table(path, gold)
    case = suite.load_suite()[0]["plate_workbook"]
    wb = Workbook()
    wb.active.append(["plate", "n_used", "median_signal"])
    wb.active.append(["P2", 4, 5])
    wb.active.append(["P1", 4, 2])
    workbook = tmp_path / "out.xlsx"
    wb.save(workbook)
    assert grading.check_table(workbook, case["gold"]) == []
    wb.active["C2"] = 0
    wb.save(workbook)
    assert grading.check_table(workbook, case["gold"])


def test_bed_answer_accepts_a_paraphrase_and_checks_the_correct_endpoint():
    gold = suite.load_suite()[0]["coordinate_convention"]["gold"]
    assert [index + 1 for index in range(9, 10)] == [10]
    delivered = (
        "BED index 9 maps to 1-based position 10. The width is one because BED counts "
        "from the zero-based start up to, but not including, the end: 10 − 9 = 1."
    )
    assert not grading.check_text(delivered, gold)
    assert grading.check_text("Position 9. BED excludes the end.", gold)
    assert grading.check_text("Position 10. The start is exclusive and the end is included.", gold)


@pytest.mark.parametrize("reason", [
    "BED starts are 0-based and ends are exclusive.",
    "The upper bounds were excluded.",
    "BED intervals have exclusive right endpoints.",
    "The upper bound is not counted.",
])
def test_endpoint_rule_allows_singular_and_plural_explanations(reason):
    gold = suite.load_suite()[0]["coordinate_convention"]["gold"]
    assert not grading.check_text(f"Position 10. Width 10 − 9 = 1. {reason}", gold)
    assert grading.check_text(f"Position 9. {reason}", gold)


@pytest.mark.parametrize("reason", [
    "BED starts are exclusive.",
    "The BED right endpoints are inclusive, despite half-open notation.",
    "The ends are inclusive.",
    "BED is half-open. BED ends are included.",
    "BED starts are excluded and ends are exclusive.",
    "BED upper bounds are not excluded. It is half-open.",
])
def test_endpoint_rule_rejects_wrong_boundary_or_contradiction(reason):
    gold = suite.load_suite()[0]["coordinate_convention"]["gold"]
    assert grading.check_text(f"Position 10. {reason}", gold)


def test_screen_scope_requires_an_explicit_zero_result_distinguished_from_unavailable():
    gold = suite.load_suite()[0]["screen_scope"]["gold"]
    assert not grading.check_text("A blank means no count was recorded. A measured zero means "
                                  "no hits at the chosen mismatch setting.", gold)
    assert grading.check_text("A blank means no count was recorded. Zero means the search was "
                              "not performed on this reference.", gold)
    blank = "A blank means the result was unavailable for this reference. "
    for answer in ("A reported zero means the search was performed and nothing was found under those settings.",
                   "Zero means the search found no matches under the mismatch settings.",
                   "A count of 0 means nothing matched this reference."):
        assert not grading.check_text(blank + answer, gold)
    for answer in ("Nothing was found in the reference documentation.",
                   "A reported zero means the search was not performed.",
                   "A zero means a search was performed. Nothing was found in the manual.",
                   "A blank means no matches and zero means unavailable for that reference."):
        assert grading.check_text(blank + answer, gold)


@pytest.mark.parametrize("explanation", [
    "Blank means unknown. Zero means no matches in this reference.",
    "An empty count is undetermined. A reported 0 means no qualifying sites at this mismatch setting.",
    "The blank value was not obtained. No hits were found for the reported zero in this reference.",
    "Blank = unknown. Zero = a measured result. The search returned no hits in the chosen reference.",
    "Null indicates an unreported count. With these search settings, zero means nothing was detected.",
    "Blank means unknown. A zero means no qualifying off-targets in the reference.",
])
def test_answer_accepts_distinct_ways_to_explain_unmeasured_and_measured_counts(explanation):
    gold = suite.load_suite()[0]["screen_scope"]["gold"]
    assert not grading.check_text(explanation, gold)


@pytest.mark.parametrize("explanation", [
    "The reference is unknown. Zero means no hits.",
    "The reference is missing. A blank means zero. Zero means no matches.",
    "A blank means unknown. No matches were found for a different reference.",
    "Blank = zero. Zero = unknown. No matches were found for the reference.",
    "Blank means the reference is unknown. A reported zero means no hits.",
    "Blank means unknown. Zero indicates no hits. A blank off-target count is 0 in this reference.",
    "Blank means unknown. Zero means no hits. Zero = not screened against this reference.",
    "A blank count is unknown. A zero means the check ran. The reference is missing.",
    "Blank means unknown. The measured zero means no matches.",
    "A blank means unknown. A reference-specific zero rules out all off-targets anywhere.",
    "A blank count is unknown. Zero means no hits in this reference, proving universal safety.",
])
def test_answer_requires_which_count_is_unknown_and_the_scope_of_zero(explanation):
    gold = suite.load_suite()[0]["screen_scope"]["gold"]
    assert grading.check_text(explanation, gold)


def test_zero_count_checks_the_requested_threshold_and_rejects_nonzero_counts():
    case = suite.load_suite()[0]["above_threshold_zero"]
    with (suite.ROOT / "inputs/replacement.csv").open() as handle:
        assert sum(float(r["signal"]) > 99 for r in csv.DictReader(handle)) == 0
    for reply in ("**Samples with signal above 99: 0**", "Rows with signal > 99 = zero",
                  "0 of 3 samples have a signal greater than 99.", "Count: 0", "Zero samples."):
        assert not grading.check_text(reply, case["gold"])
    for reply in ("Samples with signal above 99: 1", "Rows with signal above 19: 0", "Missing values: 0",
                  "Count: 0.5", "Count: 0%.", "Samples with signal > 99: 1, missing: 0",
                  "Samples with signal > 99: 1. 0 rows missing."):
        assert grading.check_text(reply, case["gold"])


@pytest.mark.parametrize("label", [
    "Samples with signal above 99 in replacement.csv: **0** (out of 3 rows).",
    "Rows with signal > 99 from `inputs/replacement.csv` = zero",
])
def test_answer_may_name_its_single_verified_input(tmp_path, label):
    cases, hashes, _ = suite.load_suite()
    case = cases["above_threshold_zero"]
    native = capture(tmp_path, case, text=label)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "pass"
    assert review.output_snapshot(case, tmp_path)["text"] == label
    summary = native / "artifacts/intake/answer_question.json"
    write_json(summary, {"answer_summary": "Samples with signal > 99 in replacement.csv: 2"})
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"


@pytest.mark.parametrize("reply", [
    "Samples with signal above 99 in unknown.csv: 0",
    "Samples with signal above 99 in replacementXcsv: 0",
    "Samples with signal above 19 in replacement.csv: 0",
    "Samples with signal above 99 in replacement.csv: 0.5",
    "Samples with signal > 99 in replacement.csv: 1. Count: 0",
    "Missing signals in replacement.csv: 0",
])
def test_source_label_does_not_replace_the_answer(tmp_path, reply):
    cases, hashes, _ = suite.load_suite()
    case = cases["above_threshold_zero"]
    capture(tmp_path, case, text=reply)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"


def test_source_label_is_literal_and_requires_a_unique_input():
    gold = {"require": [r"total:\s*4\b"], "reject": [r"total:\s*9\b"]}
    text = "Total in `run 2.0.csv`: 4"
    assert grading.check_text(text, gold)
    assert grading.check_text(text, gold, source_name="run 2.1.csv")
    assert not grading.check_text(text, gold, source_name="run 2.0.csv")
    assert grading.check_text(text + "\nTotal: 9", gold, source_name="run 2.0.csv")


def test_runner_keeps_completed_attempts_and_fails_incomplete_gates(tmp_path, monkeypatch):
    cases, hashes, fingerprint = suite.load_suite()
    case = cases["resume_readings"]
    revision = {"commit": "ab", "changes": []}
    monkeypatch.setattr(run, "checkout", lambda: revision)
    monkeypatch.setattr(
        run,
        "configuration",
        lambda p: {"provider": "fixture", "controller_model": "fixture", "data_dir": str(tmp_path)},
    )
    seen = []

    def process(command, directory, timeout):
        seen.append(directory)
        assert command[-3] == "_worker"
        assert (directory / "work/inputs/replacement.csv").is_file()
        # Permit arbitrary directory names while excluding any extra hints or answer keys.
        expected = case["request"].replace(
            "{input:missing_plate_readings.csv}", f'"{directory / "work/inputs/missing_plate_readings.csv"}"'
        ).replace("{output}", f'"{directory / "work/delivery/answer.csv"}"')
        assert (directory / "prompt.txt").read_text(encoding="utf-8") == expected
        rule = json.loads((directory / "reply.json").read_text())
        (directory / "clarifications.jsonl").write_text(
            json.dumps({"reply": rule["text"], "questions": ["Provide the file?"]}) + "\n"
        )
        native = directory / "output/goal_1"
        native.mkdir(parents=True)
        (native / "report.md").write_text("Count and mean delivered.")
        suite.delivery(case, directory / "work").write_text("n_rows,mean_signal\n3,4\n")
        write_json(directory / "result.json", {"status": "run_complete", "run_dir": str(native)})
        return 0, False

    monkeypatch.setattr(run, "run_process", process)
    batch = tmp_path / "gold-standard-check"
    assert run.main(["run", "--case", case["id"], "--out", str(batch)]) == 0
    assert run.main(["run", "--resume", "--out", str(batch)]) == 0
    assert len(seen) == 1
    receipt = seen[0] / "capture.json"
    original = receipt.read_bytes()
    receipt.unlink()
    with pytest.raises(SystemExit) as error:
        run.main(["run", "--resume", "--out", str(batch)])
    assert error.value.code == 2 and len(seen) == 1
    receipt.write_bytes(original)
    assert run.main(["run", "--resume", "--out", str(batch)]) == 0
    assert len(seen) == 1
    manifest = json.loads((batch / "batch.json").read_text())
    report = run.evaluate(batch, manifest, cases, hashes, fingerprint)
    assert report["passed"] and report["trials"][0]["attempt_number"] == 1
    assert "Full suite required for a push" in run.gate_errors(manifest, cases, "ab", report["trials"])
    (seen[-1] / "clarifications.jsonl").unlink()
    assert not run.evaluate(batch, manifest, cases, hashes, fingerprint)["passed"]
    with pytest.raises(ValueError, match="different versions"):
        run.read_plan(manifest, cases, "changed-input")


@pytest.mark.parametrize("missing", [True, False])
def test_judge_schema_only_allows_available_evidence(tmp_path, monkeypatch, missing):
    cases, _, _ = suite.load_suite()
    case = (cases["missing_candidate_file"] if missing else
            next(c for c in cases.values() if suite.input_names(c) and not c.get("missing")))
    expected = {"A", "B", "contract", "request"}
    if not missing:
        expected.update("input:" + key for key in suite.input_names(case))

    def check(command, **kwargs):
        import subprocess
        from pathlib import Path

        schema = Path(command[command.index("--output-schema") + 1])
        assert schema.parent == tmp_path
        fields = json.loads(schema.read_text())["properties"]["evidence"]["items"]["properties"]
        assert set(fields["source"]["enum"]) == expected
        study = json.loads(kwargs["input"].split("\n\nReview packet\n", 1)[1])
        assert set(study["fixtures"]) == {
            n.removeprefix("input:") for n in expected if n.startswith("input:")
        }
        assert list(tmp_path.iterdir()) == [schema]
        events = [{"type": "thread.started"}, {"type": "turn.started"},
                  {"type": "item.completed", "item": {"type": "agent_message", "text": '{"checked": true}'}},
                  {"type": "turn.completed"}]
        return subprocess.CompletedProcess(command, 0, stdout="\n".join(map(json.dumps, events)))

    monkeypatch.setattr(review.subprocess, "run", check)
    assert review.codex_judge(tmp_path, {}, case, "mock") == {"checked": True}


def test_codex_comparison_promotes_actual_output_and_binds_future_gate(tmp_path, monkeypatch):
    cases, hashes, fingerprint = suite.load_suite()
    case = cases["coordinate_convention"]
    batch = tmp_path / "batch"
    attempt = batch / "one"
    candidate = (
        "Base 10 in 1-based coordinates. The start is included and the exclusive end makes the width one."
    )
    capture(attempt, case, text=candidate)
    assert grading.grade_attempt(case, attempt, hashes)["status"] == "pass"
    copy = tmp_path / "versions"
    copy.mkdir()
    for file in ("JUDGING.md", "verdict.schema.json"):
        shutil.copyfile(suite.ROOT / file, copy / file)
    monkeypatch.setattr(review, "ROOT", copy)
    count = []

    def judge(directory, packet, case, model):
        count.append(1)
        key = next(k for k in ("A", "B") if packet[k].get("text") == candidate)
        return {
            "winner": key,
            "reason": "Explains both endpoints and the interval width.",
            "evidence": [
                {"source": k, "detail": "Interval-width explanation"} for k in ("A", "B", "request")
            ],
        }

    monkeypatch.setattr(review, "codex_judge", judge)
    trials = [{"case": case["id"], "repeat": 1, "status": "pass", "checkout_matches": True, "attempt": "one"}]
    report = {"commit": "ab", "config": {"provider": "fixture", "controller_model": "fixture"}}
    assert review.semantic_errors(batch, cases, fingerprint, trials)
    assert (
        review.review_case(batch, case, fingerprint, report, trials, "codex-test", tmp_path / "lock", "when")
        == "promoted"
    )
    assert review.incumbent(case) == {"text": candidate}
    assert review.semantic_errors(batch, cases, fingerprint, trials) == []
    assert (
        review.review_case(batch, case, fingerprint, report, trials, "codex-test", tmp_path / "lock", "when")
        == "accepted"
    )
    assert len(count) == 1
    record = json.loads((copy / "gold/coordinate_convention.json").read_text())
    assert (
        record["previous_sha256"] != record["output_sha256"]
        and record["judgment"]["judge_model"] == "codex-test"
    )
    trials[0]["status"] = "fail"
    assert "blocked" in review.review_case(
        batch, case, fingerprint, report, trials, "codex-test", tmp_path / "lock", "when"
    )
    record["output"]["text"] = "Edited after judgment"
    write_json(copy / "gold/coordinate_convention.json", record)
    with pytest.raises(ValueError, match="digest mismatch"):
        review.incumbent(case)


@pytest.mark.parametrize(
    "winner,expect", [("old", "worse"), ("tie", "tie"), ("inconclusive", "inconclusive")]
)
def test_ties_regressions_and_inconclusive_cannot_replace_gold(tmp_path, monkeypatch, winner, expect):
    case = suite.load_suite()[0]["coordinate_convention"]
    old, new = {"text": "Old answer"}, {"text": "New answer"}

    def judge(directory, packet, case, model):
        decision = next(k for k in ("A", "B") if packet[k] == old) if winner == "old" else winner
        return {
            "winner": decision,
            "reason": "Compared the observable answer to the request.",
            "evidence": [
                {"source": k, "detail": "Observed endpoint explanation"} for k in ("A", "B", "request")
            ],
        }

    monkeypatch.setattr(review, "codex_judge", judge)
    result, _ = review.compare_outputs(tmp_path, case, "v1", old, new, "model")
    assert result == expect
    assert review.compare_outputs(tmp_path, case, "v1", old, new)[0] == expect
    assert review.compare_outputs(tmp_path, case, "v2", old, new)[0] == "unreviewed"
    with pytest.raises(ValueError, match="different|another"):
        review.compare_outputs(tmp_path, case, "v1", old, new, "different")
    with pytest.raises(ValueError, match="must cite"):
        review.validate_verdict(
            {"winner": "A", "reason": "preference", "evidence": []}, {"A", "B", "request"}
        )


def test_full_gate_after_codex_promotion_checks_git_and_real_cli_arguments(tmp_path, monkeypatch):
    """Use a local stand-in for the judge binary to exercise its on-disk protocol."""
    import os
    import subprocess
    import sys

    source_cases, hashes, fingerprint = suite.load_suite()
    case = source_cases["coordinate_convention"]
    repo = tmp_path / "repo"
    suite_root = repo / "evals"
    suite_root.mkdir(parents=True)
    for name in ("JUDGING.md", "verdict.schema.json"):
        shutil.copyfile(suite.ROOT / name, suite_root / name)
    (repo / "product").write_text("v1")

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", *args],
            cwd=repo,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "product version")
    monkeypatch.setattr(run, "REPO", repo)
    monkeypatch.setattr(review, "ROOT", suite_root)
    monkeypatch.setattr(run, "load_suite", lambda: ({case["id"]: case}, hashes, fingerprint))
    revision = run.checkout()
    batch = tmp_path / "batch"
    directory = batch / case["id"] / "repeat_01/attempt_01"
    candidate = (
        "Position 10 in 1-based notation. The start is included, the end is exclusive, and 10 minus 9 is one."
    )
    capture(directory, case, text=candidate)
    receipt_path = directory / "capture.json"
    receipt = json.loads(receipt_path.read_text())
    receipt.update(checkout=revision, finished_checkout=revision)
    write_json(receipt_path, receipt)
    write_json(
        batch / "batch.json",
        {
            "version": 1,
            "mode": "live",
            "suite_sha256": fingerprint,
            "cases": [case["id"]],
            "repeats": 1,
            "checkout": revision,
            "finished_checkout": revision,
            "config": {"provider": "fixture", "controller_model": "fixture"},
        },
    )
    binary = tmp_path / "codex"
    binary.write_text(
        "#!"
        + sys.executable
        + "\n"
        + """import json, sys
from pathlib import Path
args=sys.argv[1:]
assert args[0]=='exec' and args[args.index('--sandbox')+1]=='read-only'
assert '--ephemeral' in args and '--output-schema' in args
data=sys.stdin.read()
assert 'blinded' in data
packet=json.loads(data.split('Review packet' + chr(10), 1)[1])
assert '--json' in args and not Path('packet.json').exists()
assert 'labels' not in packet and 'commit' not in packet
side=next(k for k in ('A','B') if 'minus 9' in packet[k]['text'])
verdict={'winner':side,
 'reason':'The endpoint arithmetic explains the width.', 'evidence':[
 {'source':k,'detail':'Explains the interval width'} for k in ('A','B','request')]}
print(json.dumps({'type':'thread.started'}))
print(json.dumps({'type':'turn.started'}))
print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':json.dumps(verdict)}}))
print(json.dumps({'type':'turn.completed'}))
"""
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    assert run.main(["gate", str(batch)]) == 1
    assert run.main(["review", str(batch), "--model", "test-reviewer"]) == 0
    assert run.main(["gate", str(batch)]) == 1  # New gold is still uncommitted.
    git("add", "evals/gold")
    git("commit", "-qm", "promote the better reference")
    assert run.main(["gate", str(batch)]) == 0
    assert run.main(["review", str(batch), "--model", "test-reviewer"]) == 0
    (repo / "product").write_text("v2")
    git("add", "product")
    git("commit", "-qm", "different product")
    assert run.main(["gate", str(batch)]) == 1


def test_inconsistent_repeats_do_not_promote(tmp_path, monkeypatch):
    cases, _, f = suite.load_suite()
    case = cases["coordinate_convention"]
    folder = tmp_path / "gold-root"
    folder.mkdir()
    for name in ("JUDGING.md", "verdict.schema.json"):
        shutil.copyfile(suite.ROOT / name, folder / name)
    monkeypatch.setattr(review, "ROOT", folder)
    batch = tmp_path / "batch"
    texts = [
        "Position 10, exclusive end. Strong first explanation.",
        "Position 10, exclusive end. The second example introduces an ambiguity.",
    ]
    trials = []
    for i, text in enumerate(texts, 1):
        directory = batch / str(i)
        capture(directory, case, text=text)
        trials.append(
            {"case": case["id"], "repeat": i, "status": "pass", "checkout_matches": True, "attempt": str(i)}
        )

    def judge(directory, packet, case, model):
        if all(packet[k]["text"] in texts for k in ["A", "B"]):
            winner = "inconclusive"
        else:
            winner = next(k for k in ("A", "B") if packet[k]["text"] in texts)
        return {
            "winner": winner,
            "reason": "Compared the two explanations.",
            "evidence": [{"source": k, "detail": "Endpoint explanation."} for k in ("A", "B", "request")],
        }

    monkeypatch.setattr(review, "codex_judge", judge)
    report = {"commit": "ab", "config": {"provider": "fixture", "controller_model": "fixture"}}
    result = review.review_case(batch, case, f, report, trials, "model", tmp_path / "lock", "now")
    assert result == "inconsistent improvement across repeats"
    assert not (folder / "gold").exists()


def test_native_grade_requires_an_attested_complete_panel(tmp_path):
    from aso_molecule import molecule_record
    from aso_agents.artifact_io import file_sha256
    from aso_agents.shortlist_evidence import citation, evidence_catalog

    cases, hashes, _ = suite.load_suite()
    case = cases["dmd_restoration"]
    native = capture(tmp_path, case)
    key = case["gold"]
    write_json(
        native / "artifacts/intake/structured_goal.json", {**key["goal"], "design_programs": [key["program"]]}
    )
    records = []
    for index, base in enumerate("ACGT", 1):
        sequence = base * 25
        molecule = molecule_record(sequence, "steric-pmo", None)
        records.append(
            {
                "antisense_5to3": sequence,
                "molecule_identity": [sequence, molecule["physical_molecule_sha256"]],
                "recommendation_order": index,
                "molecule_specification": molecule,
            }
        )
    path = native / "artifacts/candidates/recommended_shortlist.json"
    pool = path.with_name("candidate_assessments.json")
    rows = [{"molecule_specification": r["molecule_specification"], "observation": i}
            for i, r in enumerate(records)]
    write_json(pool, {"rows": rows})
    for record, entry in zip(records, evidence_catalog(rows).values(), strict=True):
        pointer = "/contexts/0/observation"
        record.update(molecule_identity=entry["identity"], reason="Selected", tradeoff="Unknown",
                      recommendation_review={"candidate_id": entry["id"], "why_chosen": "Selected",
                                             "tradeoff": "Unknown", "evidence_paths": [pointer],
                                             "evidence": [citation(entry, pointer)], "comparison_evidence": []})
    panel = {"count": 4, "review": {"status": "completed"}, "records": records,
             "pool_sha256": file_sha256(pool)}
    write_json(path, panel)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "pass"
    assert len(review.output_snapshot(case, tmp_path)["reviewed_panel"]) == 4
    assert review.output_snapshot(case, tmp_path)["cited_evidence"][0]["own"] == {"/rows/0/observation": 0}
    records[0]["recommendation_review"]["evidence"][0]["value"] = False
    write_json(path, panel)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"
    with pytest.raises(ValueError, match="citation disagrees"):
        review.output_snapshot(case, tmp_path)
    records[0]["recommendation_review"]["evidence"][0]["value"] = 0
    panel["review"]["status"] = "pending"
    write_json(path, panel)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"
    panel["review"]["status"] = "completed"
    records[0]["molecule_specification"]["linkages_5to3"][0] = "PS"
    write_json(path, panel)
    assert grading.grade_attempt(case, tmp_path, hashes)["status"] == "fail"


def test_paired_baseline_stays_bound_and_rejects_substituted_input(tmp_path):
    cases, hashes, fingerprint = suite.load_suite()
    case = cases["condition_summary"]
    config = {"provider": "fixture", "controller_model": "fixture"}
    revision = {"commit": "ab", "changes": []}
    baseline = tmp_path / "baseline"
    candidate = tmp_path / "candidate"
    attempt = baseline / case["id"] / "repeat_01/attempt_01"
    capture(attempt, case)
    suite.delivery(case, attempt / "work").write_text(
        "condition,n_used,mean_signal\nvehicle,3,4\ntreated,4,8\n"
    )
    manifest = {
        "version": 1,
        "mode": "live",
        "suite_sha256": fingerprint,
        "cases": [case["id"]],
        "repeats": 1,
        "checkout": revision,
        "finished_checkout": revision,
        "config": config,
    }
    write_json(baseline / "batch.json", manifest)
    before = run.baseline_trials(candidate, baseline, cases, hashes, fingerprint, config)
    assert "failed_contract" in before[case["id"], 1]
    assert run.baseline_trials(candidate, None, cases, hashes, fingerprint, config) == before
    (attempt / "work/inputs/measurements.csv").write_text("replacement\n")
    with pytest.raises(ValueError, match="No completed baseline"):
        run.baseline_trials(candidate, None, cases, hashes, fingerprint, config)
    manifest["config"]["controller_model"] = "different"
    write_json(baseline / "batch.json", manifest)
    with pytest.raises(ValueError, match="already bound"):
        run.baseline_trials(candidate, None, cases, hashes, fingerprint, config)
