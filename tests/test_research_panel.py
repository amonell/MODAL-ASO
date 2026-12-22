"""Synthetic one-locus tests. No real targets, external services or generated programs."""
import csv
from copy import deepcopy
import json
from pathlib import Path
import subprocess

from pyfaidx import Fasta
import pytest

from agents import function_tool
from aso_agents import cli, llm_provider
from aso_agents.artifact_io import file_sha256
from aso_agents.provider_recovery import interrupt
from aso_agents.research_agent import run_research_panel
from aso_agents.research_panel import check_panel
from aso_agents.research_reference import open_reference


REQUEST = "Select two 4-base entries. Use chemistry X. Show your reasoning."
CATALOG = {"TEST.2": {"chrom": "chrZ", "gene": "TEST", "strand": "+", "exons": [[1, 4], [9, 12]]}}
SEQUENCE = "AGATTGTATACT"


def entry(rank, sequence, blocks):
    return {"rank": rank, "antisense_5to3": sequence, "transcript_id": "TEST.2", "chrom": "chrZ",
            "target_strand": "+", "allele": "reference",
            "blocks": [{"start1": a, "end1": b} for a, b in blocks],
            "site": "Synthetic interval", "rationale": "A test only.", "preservation": "Unknown."}


def proposal():
    return {"length_quote": "4", "count_quote": "two", "chemistry": "chemistry X",
            "entries": [entry(1, "ATCT", [(1, 4)]), entry(2, "TAAT", [(3, 4), (9, 10)])],
            "decision": "Test rank.", "limitations": "No measurements."}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("ASO_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fake")
    fasta = tmp_path / "reference.fa"
    fasta.write_text(">chrZ\n" + SEQUENCE + "\n")
    with Fasta(str(fasta)):
        pass
    catalog = tmp_path / "catalog.json"
    catalog.write_text(json.dumps(CATALOG))
    return dict(transcripts=catalog, fasta=fasta, annotation="example1", assembly="TestBuild")


def call(name, args, number):
    return {"type": "function_call", "name": name, "call_id": str(number), "arguments": json.dumps(args)}


def script(monkeypatch, *messages):
    seen = []

    def response(payload, config):
        seen.append(payload)
        item = messages[len(seen) - 1]
        if isinstance(item, str):
            interrupt(item, "Interrupted.")
        return {"output": item, "status": "completed", "id": f"response-{len(seen)}"}

    monkeypatch.setattr(llm_provider, "create_response", response)
    return seen


def submit(draft, number):
    return [call("submit_research_panel", draft, number)]


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("signal", ["host", "process", "result", "json", "status", "json_exit"])
def test_timed_out_calculation_yields_no_evidence_and_cannot_be_repeated(
        provider, signal, monkeypatch, inputs, tmp_path):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    invoked = []

    @function_tool
    def calculate(code):
        invoked.append(code)
        if code == "short":
            return "ok"
        if signal == "host":
            interrupt("analysis_timeout", "private text")
        if signal == "process":
            raise subprocess.TimeoutExpired("private text", 10, output=b"partial")
        failed = {"error": "analysis_timeout", "details": "private text"}
        if signal == "json_exit":
            return json.dumps(failed) + "\n[exit 0]"
        if signal == "status":
            return {"status": "timed_out", "stdout": "private text"}
        return json.dumps(failed) if signal == "json" else failed

    seen = script(monkeypatch, [call("calculate", {"code": "slow"}, 1)],
                  [call("calculate", {"code": "slow"}, 2)], submit(proposal(), 3),
                  [call("calculate", {"code": "short"}, 4)], submit(proposal(), 5))
    result = run_research_panel(REQUEST, tools=[calculate], output_dir=tmp_path / "audit", **inputs)
    assert result["status"] == "completed" and invoked == ["slow", "short"]
    assert "private text" not in json.dumps(seen)
    assert "analysis_timeout" in seen[1]["input"][-1]["output"]
    assert "not run" in seen[2]["input"][-1]["output"]
    assert "inspect" in seen[3]["input"][-1]["output"]
    assert [c["returned"] for c in result["tool_calls"]] == [False, False, True]
    assert [c.get("reason") for c in result["tool_calls"]] == [
        "analysis_timeout", "previous_timeout", None]
    assert json.loads((tmp_path / "audit/result.json").read_text()) == result


def test_second_timeout_across_tools_stops_even_inside_one_batch(monkeypatch, inputs, tmp_path):
    invoked = []

    @function_tool
    def one(code):
        invoked.append(code)
        interrupt("analysis_timeout", "first")

    @function_tool
    def two(code):
        invoked.append(code)
        raise subprocess.TimeoutExpired("second", 5)

    seen = script(monkeypatch, [call("one", {"code": "A"}, 1), call("two", {"code": "B"}, 2),
                                call("one", {"code": "C"}, 3)])
    result = run_research_panel(REQUEST, tools=[one, two], output_dir=tmp_path / "audit", **inputs)
    assert result["status"] == "interrupted" and result["reason"] == "analysis_timeout"
    assert invoked == ["A", "B"] and len(seen) == 1
    assert [r["reason"] for r in result["tool_calls"]] == ["analysis_timeout"] * 2
    assert not (tmp_path / "audit/delivery").exists()


@pytest.mark.parametrize("reason,batch", [("transport", False), ("run_time_limit", False),
                                           ("analysis_timeout", True)])
def test_other_stops_are_immediate_in_a_calculation(reason, batch, monkeypatch, inputs, tmp_path):
    @function_tool
    def calculate(code):
        interrupt(reason, "Paused", pause_batch=batch)

    seen = script(monkeypatch, [call("calculate", {"code": "A"}, 1)])
    result = run_research_panel(REQUEST, tools=[calculate], output_dir=tmp_path / "audit", **inputs)
    assert result["status"] == "interrupted" and result["reason"] == reason and len(seen) == 1
    assert not result["tool_calls"]


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_root_search_does_not_count_as_a_successful_inspection(provider, monkeypatch, inputs, tmp_path):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    invoked = []

    @function_tool
    def calculate(code):
        invoked.append(code)
        return "OK"

    bad = "import glob\nglob.glob('/**/data', recursive=True)"
    seen = script(monkeypatch, [call("calculate", {"code": bad}, 1)], submit(proposal(), 2),
                  [call("calculate", {"code": "1+1"}, 3)], submit(proposal(), 4))
    result = run_research_panel(REQUEST, tools=[calculate], output_dir=tmp_path / "audit", **inputs)
    assert result["status"] == "completed" and invoked == ["1+1"]
    assert "unbounded_directory_search" in seen[1]["input"][-1]["output"]
    assert "inspect" in seen[2]["input"][-1]["output"]
    assert [c["returned"] for c in result["tool_calls"]] == [False, True]


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("edits", [False, True])
def test_advisory_check_allows_unchanged_answers_and_records_missing_evidence(
        provider, edits, monkeypatch, inputs, tmp_path):
    from aso_agents.research_evidence import observe_predictions

    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")

    @function_tool
    def analyze():
        observe_predictions([], {"error": "No values returned."})
        return {"metadata": "Read the synthetic reference."}

    revised = proposal()
    if edits:
        revised["limitations"] = "Several sites unmeasured."
    seen = script(monkeypatch, [call("analyze", {}, 1)], submit(proposal(), 2), submit(revised, 3))
    dest = tmp_path / "check"
    result = run_research_panel(REQUEST, tools=[analyze], output_dir=dest, **inputs)
    assert result["status"] == "completed" and result["submissions"] == 2
    note = json.loads((dest / "proposal-001.json").read_text())["lead_review"]
    assert note["calls_with_site_values"] == []
    assert [row["rank"] for row in note["rank_comparison"]["entries"]] == [1, 2]
    assert all(row["scored_site_records"] == 0 for row in note["rank_comparison"]["entries"])
    assert "split" in note["rank_comparison"]["entries"][1]["coverage"]
    assert "compare" in seen[2]["input"][-1]["output"].lower()
    assert all(v["recorded"] == 0 for v in note["boundaries"])
    assert "check_evidence" in seen[2]["input"][-1]["output"]
    assert json.loads((dest / "proposal-002.json").read_text())["proposal"] == revised
    assert revised["limitations"] in Path(result["report"]).read_text()


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
def test_correct_after_check_preserves_failed_draft_and_uses_registered_tools(
        inputs, monkeypatch, tmp_path, provider):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    invoked = []

    @function_tool
    def inspect_locus():
        invoked.append(True)
        return {"length": len(SEQUENCE)}

    wrong = proposal()
    wrong["entries"][1]["antisense_5to3"] = "TTTT"
    seen = script(monkeypatch, [call("inspect_locus", {}, 1)], submit(wrong, 2), submit(proposal(), 3))
    dest = tmp_path / "research"
    result = run_research_panel(REQUEST, tools=[inspect_locus], output_dir=dest, **inputs)
    assert result["status"] == "completed" and result["checks"] == "physical_reference_only"
    assert invoked == [True] and result["model_requests"] == len(seen) == 3
    assert [t["name"] for t in seen[0]["tools"]] == ["inspect_locus", "submit_research_panel"]
    assert seen[0]["input"][1]["content"][0]["text"] == REQUEST
    assert "disagrees" in seen[2]["input"][-1]["output"]
    assert json.loads((dest / "proposal-001.json").read_text())["proposal"] == wrong
    second = json.loads((dest / "proposal-002.json").read_text())
    assert second["sha256"] == result["proposal_sha256"]
    copied = json.loads((dest / "delivery/delivery.json").read_text())
    for field in ("table", "report", "evidence", "measurements"):
        assert not Path(copied[field]).is_absolute()
        assert file_sha256(dest / "delivery" / copied[field]) == result[field + "_sha256"]
    assert second["checks"][1]["coordinate_basis"] == "annotated_junction"
    assert file_sha256(result["report"]) == result["report_sha256"]
    assert file_sha256(result["table"]) == result["table_sha256"]
    a, b = list(csv.DictReader(Path(result["table"]).open()))
    assert a["start_1based_inclusive"] == "1" and b["start_1based_inclusive"] == ""
    assert json.loads(b["physical_binding_intervals_bed0"]) == [["chrZ", 2, 4], ["chrZ", 8, 10]]
    assert "No measurements." in Path(result["report"]).read_text()
    with pytest.raises(FileExistsError):
        run_research_panel(REQUEST, tools=[inspect_locus], output_dir=dest, **inputs)
    assert len(seen) == 3


def test_negative_strand_uses_genomic_block_order(inputs):
    cat = deepcopy(CATALOG)
    cat["TEST.2"]["strand"] = "-"
    inputs["transcripts"].write_text(json.dumps(cat))
    draft = proposal()
    for row, sequence in zip(draft["entries"], ["AGAT", "ATTA"]):
        row.update(target_strand="-", antisense_5to3=sequence)
    with open_reference(**inputs) as (reference, _):
        assert not check_panel(REQUEST, reference, draft)[0]
        draft["entries"][1]["blocks"].reverse()
        assert "ascending genomic order" in check_panel(REQUEST, reference, draft)[0][0]


@pytest.mark.parametrize("value, reason", [
    ({"rank": True}, "integer"), ({"rank": 2}, "integer"), ({"transcript_id": "TEST"}, "accession"),
    ({"target_strand": "-"}, "strand"), ({"chrom": "Z"}, "Chromosome"),
    ({"allele": "supplied_alternate"}, "alternate"), ({"antisense_5to3": "A"}, "length"),
    ({"blocks": [{"start1": 1, "end1": 3}, {"start1": 9, "end1": 9}]}, "split"),
    ({"blocks": [{"start1": 0, "end1": 3}]}, "minimum"),
    ({"blocks": [{"start1": 1.0, "end1": 4}]}, "endpoints"),
    ({"blocks": [{"start1": 1, "end1": 2}, {"start1": 1, "end1": 2}]}, "non-overlapping"),
    ({"antisense_5to3": "TAAU"}, "duplicates"),
    ({"antisense_5to3": "NNNN"}, "canonical"),
    ({"preservation": " "}, "pattern"),
    ({"unknown": "unexpected"}, "additionalProperties")
])
def test_unverified_entry_is_never_publishable(inputs, value, reason):
    draft = proposal()
    draft["entries"][0].update(value)
    with open_reference(**inputs) as (reference, _):
        errors, proofs = check_panel(REQUEST, reference, draft)
    assert reason in str(errors) and not proofs


@pytest.mark.parametrize("field,value", [("count_quote", "2"), ("length_quote", "four"),
                                         ("chemistry", "chemistry Y"), ("entries", [])])
def test_unquoted_requirements_or_empty_panel(inputs, field, value):
    draft = {**proposal(), field: value}
    with open_reference(**inputs) as (reference, _):
        assert check_panel(REQUEST, reference, draft)[0]


def test_literal_but_unrelated_numbers_are_rejected(inputs):
    request = "Select two distinct 4-base candidates. Use chemistry X. Limit to 1 row per site on chromosome 7."
    with open_reference(**inputs) as (reference, _):
        draft = proposal()
        draft["count_quote"] = "1"
        draft["entries"] = draft["entries"][:1]
        assert "panel size" in str(check_panel(request, reference, draft)[0])
        draft["length_quote"] = "7"
        assert "unit" in str(check_panel(request, reference, draft)[0])


@pytest.mark.parametrize("clause", ["ASOs (X, Y)", "oligonucleotides (X, Y)", "chemistry: X, Y"])
def test_complete_chemistry_in_explicit_clause(inputs, clause):
    request = f"Select two 4-base entries for the test. Use {clause}."
    with open_reference(**inputs) as (reference, _):
        for incomplete in ["X", "Y", "the", "ASOs", "4", "est"]:
            errors, _ = check_panel(request, reference, dict(proposal(), chemistry=incomplete))
            assert "chemistry" in str(errors)
        assert not check_panel(request, reference, dict(proposal(), chemistry="X, Y"))[0]


def test_intron_offsets_come_from_catalog(inputs, tmp_path, monkeypatch):
    draft = proposal()
    draft["entries"][0] = entry(1, "TACA", [(5, 8)])
    wrong = deepcopy(draft)
    wrong["entries"][0]["site"] = "Intron 1, 0–4 nt after the exon"
    script(monkeypatch, [call("inspect_transcripts", {}, 1)], submit(wrong, 2), submit(draft, 3))
    dest = tmp_path / "intronic"
    result = run_research_panel(REQUEST, output_dir=dest, **inputs)
    assert result["status"] == "completed"
    assert "without a base range" in (dest / "proposal-001.json").read_text()
    assert "Bases 1–4 of the intron after exon 1" in Path(result["report"]).read_text()
    a, b = list(csv.DictReader(Path(result["table"]).open()))
    assert a["last_exonic_base_1based"] == a["intron_last_1based"] == "4"
    assert a["intron_first_1based"] == "1"
    assert not b["intron_first_1based"]


def test_clarification_alone_cannot_substitute_for_tool_use(monkeypatch, inputs, tmp_path):
    @function_tool
    def clarify():
        return "Proceed."

    seen = script(monkeypatch, [call("clarify", {}, 1)], submit(proposal(), 2),
                  [{"type": "message", "content": [{"type": "output_text", "text": "No source."}]}])
    result = run_research_panel(REQUEST, **inputs, clarification_tool=clarify, output_dir=tmp_path / "checked")
    assert result["status"] == "unresolved"
    assert "inspect" in seen[-1]["input"][-1]["output"]


def test_variant_file_with_a_second_unsupported_record_is_rejected(inputs, tmp_path):
    path = vcf(tmp_path)
    with path.open("a") as f:
        f.write("chrZ\t4\t.\tT\tTAA\t.\tPASS\t.\n")
    with pytest.raises(ValueError), open_reference(**inputs, vcf=path):
        pytest.fail("Second record was ignored")


def vcf(tmp_path, build="TestBuild", ref="G"):
    path = tmp_path / "input.vcf"
    path.write_text(f"##fileformat=VCFv4.2\n##reference={build}\n"
                    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                    f"chrZ\t2\t.\t{ref}\tC\t.\tPASS\t.\n")
    return path


def test_variant_must_be_declared_and_covered(inputs, tmp_path):
    with open_reference(**inputs, vcf=vcf(tmp_path)) as (reference, sources):
        assert sources["vcf_sha256"] == file_sha256(tmp_path / "input.vcf")
        draft = proposal()
        draft["entries"][0].update(allele="supplied_alternate", antisense_5to3="ATGT")
        errors, proof = check_panel(REQUEST, reference, draft)
        assert not errors and proof[0]["overlaps_supplied_substitution"]
        draft["entries"][0]["allele"] = "reference"
        draft["entries"][1]["allele"] = "supplied_alternate"
        assert len(check_panel(REQUEST, reference, draft)[0]) == 2
    for path in ({"build": "other"}, {"ref": "A"}):
        with pytest.raises(ValueError), open_reference(**inputs, vcf=vcf(tmp_path, **path)):
            pytest.fail("Unverified reference")


def test_repeat_rejection_and_transport_do_not_create_reports(tmp_path, monkeypatch, inputs):
    wrong = proposal()
    wrong["entries"][0]["target_strand"] = "-"
    script(monkeypatch, [call("inspect_transcripts", {}, 1)], submit(wrong, 2), submit(wrong, 3))
    dest = tmp_path / "first"
    result = run_research_panel(REQUEST, **inputs, output_dir=dest)
    assert result["status"] == "unresolved" and result["submissions"] == 2
    assert not (dest / "delivery").exists()
    script(monkeypatch, [call("inspect_reference", {"start1": 1, "end1": 5}, 1)], "transport")
    result = run_research_panel(REQUEST, **inputs, output_dir=tmp_path / "second")
    assert result["status"] == "interrupted" and result["reason"] == "transport"
    assert not (tmp_path / "second/delivery").exists()


def test_cli_local_tools_and_no_success_from_free_text(tmp_path, monkeypatch, inputs, capsys):
    args = [v for k, v in inputs.items() for v in ("--" + k, str(v))]
    seen = script(monkeypatch, [call("inspect_transcripts", {"transcript_ids": "TEST.2"}, 1)],
                  [call("inspect_reference", {"start1": 1, "end1": 10}, 2)], submit(proposal(), 3))
    assert cli.main(["research", *args, "--output-dir", str(tmp_path / "local"), REQUEST]) == 0
    parameters = next(t["parameters"] for t in seen[0]["tools"] if t["name"] == "inspect_reference")
    assert {p["type"] for p in parameters["properties"].values()} == {"integer"}
    assert SEQUENCE[:10] in seen[2]["input"][-1]["output"]
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    script(monkeypatch, [{"type": "message", "content": [{"type": "output_text", "text": "Done"}]}])
    assert cli.main(["research", *args, "--output-dir", str(tmp_path / "free"), REQUEST]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "unresolved"


@pytest.fixture
def installed(tmp_path, inputs, monkeypatch):
    from types import SimpleNamespace
    import importlib
    from aso_agents import species_config
    transcript_chooser_agent = importlib.import_module("aso_agents.transcript_chooser_agent")
    path = tmp_path / "synthetic.gtf"
    attrs = 'gene_id "GENE.1"; gene_name "TEST";'
    tx = attrs + ' transcript_id "TEST.2";'
    path.write_text(
        f'chrZ\texample\tgene\t1\t12\t.\t+\t.\t{attrs}\n'
        f'chrZ\texample\ttranscript\t1\t12\t.\t+\t.\t{tx}\n'
        f'chrZ\texample\texon\t1\t4\t.\t+\t.\t{tx}\n'
        f'chrZ\texample\texon\t9\t12\t.\t+\t.\t{tx}\n')
    cfg = SimpleNamespace(gtf_path=path, ensembl_species="example", ensembl_assembly="TestBuild",
                          ucsc_build="test", genome_fasta=inputs["fasta"])
    for module in (species_config, transcript_chooser_agent):
        monkeypatch.setattr(module, "get_species_config", lambda _: cfg)
    return path


def test_cli_reads_and_preserves_exact_installed_annotation(tmp_path, installed, monkeypatch, capsys):
    dest = tmp_path / "record"
    script(monkeypatch, [call("inspect_transcripts", {}, 1)], submit(proposal(), 2))
    assert cli.main(["research", "--gene", "test", "--species", "human", "--output-dir", str(dest), REQUEST]) == 0
    catalog = dest / "transcripts.json"
    assert json.loads(catalog.read_text()) == CATALOG
    request = json.loads((dest / "request.json").read_text())
    assert request["sources"]["catalog_sha256"] == file_sha256(catalog)
    result = json.loads(capsys.readouterr().out)
    info = dest / "delivery" / result["evidence"]
    assert file_sha256(info) == result["evidence_sha256"]
    saved = json.loads(info.read_text())
    assert saved["reference"]["annotation"] == installed.name
    assert saved["binding_blocks"][1]["mature_transcripts_with_exact_blocks"] == ["TEST.2"]
    assert saved["splice_predictions"]["runs"] == []


@pytest.mark.parametrize("problem", ["unknown", "unversioned", "ambiguous"])
def test_incomplete_installed_reference_is_checked_before_provider(tmp_path, installed, monkeypatch, problem):
    if problem == "ambiguous":
        installed.write_text(installed.read_text() + installed.read_text().replace("GENE.1", "OTHER.1"))
    if problem == "unversioned":
        installed.write_text(installed.read_text().replace("TEST.2", "TEST"))
    seen = script(monkeypatch)
    dest = tmp_path / "missing"
    assert cli.main(["research", "--gene", "UNKNOWN" if problem == "unknown" else "TEST", "--species", "mouse",
                     "--output-dir", str(dest), REQUEST]) == 1
    assert not seen and not dest.exists()


@pytest.mark.parametrize("source", [["--gene", "Test"], ["--gene", "Test", "--species", "human", "--fasta", "x"],
                                    ["--transcripts", "x"], ["--transcripts", "x", "--gene", "Test"]])
def test_incompatible_reference_arguments_stop_locally(tmp_path, source):
    with pytest.raises(SystemExit) as err:
        cli.main(["research", *source, "--output-dir", str(tmp_path / "unused"), REQUEST])
    assert err.value.code == 2


def test_never_publish_from_parallel_batch_or_without_inspection(inputs, monkeypatch, tmp_path):
    seen = script(monkeypatch, submit(proposal(), 1),
                  [call("inspect_transcripts", {}, 2), *submit(proposal(), 3)],
                  [{"type": "message", "content": [{"type": "output_text", "text": "Saved."}]}])
    result = run_research_panel(REQUEST, **inputs, output_dir=tmp_path / "report")
    assert "inspect" in seen[1]["input"][-1]["output"]
    assert "requires_single_call" in seen[2]["input"][-1]["output"]
    assert result["submissions"] == 1
    assert result["status"] == "unresolved"
    assert not (tmp_path / "report/delivery").exists()


def test_single_resubmission_after_parallel_call_is_delivered(inputs, monkeypatch, tmp_path):
    seen = script(monkeypatch, [*submit(proposal(), 1), call("inspect_transcripts", {}, 2)],
                  submit(proposal(), 3))
    result = run_research_panel(REQUEST, **inputs, output_dir=tmp_path / "report")
    assert "requires_single_call" in seen[1]["input"][-2]["output"]
    assert result["status"] == "completed" and result["submissions"] == 1


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("failure", [
    '{"status": 200, "bytes": ""}',
    {"status": "pending", "job_id": "example"},
    '{"status": "202 Accepted", "body": "Pending"}',
    {"stderr": "diagnostic message"}, {"returncode": 0, "pid": 12},
    {"warning": "no data"}, '{"exit_code":0,"warnings":["empty"]}',
    {"progress": 1, "job_id": "123"}, {"status": 200, "elapsed_ms": 401},
    {"headers": {"Content-Length": "0"}},
    {"status": "404 Not Found", "body": "unknown"},
    {"returncode": 0, "stdout": "  "},
    "partial results\n[exit 1]",
    "stopped\n[exit -9]\n",
    '{"status": 404, "body": "missing"}',
    '{"error": "unavailable"}',
    {"exit_code": 2, "stdout": "partial"},
    {"returncode": 0, "stdout": '{"error":"failed"}\n'},
    {"exit_code": "0", "stdout": '{"status":"pending","id":"job"}'},
    json.dumps({"exit_code": 0, "stdout": '{"ok":false,"data":"partial"}'}),
    {"returncode": 0, "stdout": '{"warning":"still computing"}'},
    {"returncode": 0, "stdout": "null\n"},
    {"returncode": 0, "stdout": "{'status': 'failed'}\nDetails: {}"},
    '{"status":"pending","count":1}\nPartial results',
    {"status": "Failed", "reason": "unavailable"},
])
def test_failed_tool_alone_does_not_count_as_an_inspection(
        provider, failure, monkeypatch, inputs, tmp_path):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")

    @function_tool
    def inspect_data():
        return failure

    seen = script(monkeypatch, [call("inspect_data", {}, 1)], submit(proposal(), 2),
                  [{"type": "message", "content": [{"type": "output_text", "text": "Missing data."}]}])
    folder = tmp_path / "report"
    result = run_research_panel(REQUEST, tools=[inspect_data], **inputs, output_dir=folder)
    assert result["status"] == "unresolved"
    assert result["tool_calls"][0]["returned"] is False
    assert "inspect" in seen[-1]["input"][-1]["output"]
    assert not (folder / "delivery").exists()


@pytest.mark.parametrize("provider", ["openrouter", "anthropic"])
@pytest.mark.parametrize("output", [
    '{"status":200,"body":"data"}',
    "{'count': 0, 'note': None}\n\nReport\nRemaining: {}\n[exit 0]",
])
def test_one_successful_result_after_failed_tool_allows_resubmission(
        provider, output, monkeypatch, inputs, tmp_path):
    monkeypatch.setenv("ASO_LLM_PROVIDER", provider)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake")
    responses = iter(['{"status":503,"body":"unavailable"}', output])

    @function_tool
    def inspect_data():
        return next(responses)

    seen = script(monkeypatch, [call("inspect_data", {}, 1)], submit(proposal(), 2),
                  [call("inspect_data", {}, 3)], submit(proposal(), 4))
    result = run_research_panel(REQUEST, tools=[inspect_data], **inputs, output_dir=tmp_path / "report")
    assert result["status"] == "completed" and result["submissions"] == 2
    assert [c["returned"] for c in result["tool_calls"]] == [False, True]
    assert "inspect" in seen[2]["input"][-1]["output"]
    assert "unavailable" in seen[1]["input"][-1]["output"]


def test_unrecognized_transcript_is_not_an_inspection(inputs, monkeypatch, tmp_path):
    seen = script(monkeypatch, [call("inspect_transcripts", {"transcript_ids": "missing"}, 1)],
                  submit(proposal(), 2),
                  [{"type": "message", "content": [{"type": "output_text", "text": "Blocked."}]}])
    result = run_research_panel(REQUEST, **inputs, output_dir=tmp_path / "report")
    assert "Unknown transcript" in seen[1]["input"][-1]["output"]
    assert "inspect" in seen[2]["input"][-1]["output"]
    assert result["status"] == "unresolved"


@pytest.mark.parametrize("parallel", [True, False])
@pytest.mark.parametrize("stable", [True, False])
def test_repeat_pause_requires_unchanged_arguments_and_results(inputs, monkeypatch, tmp_path, stable, parallel):
    calls = []

    @function_tool
    def inspect_progress():
        calls.append(1)
        return {"step": 1 if stable else len(calls)}

    requests = [call("inspect_progress", {}, i) for i in range(4)]
    script(monkeypatch, *([requests] if parallel else [[r] for r in requests]), submit(proposal(), 5))
    result = run_research_panel(REQUEST, **inputs, tools=[inspect_progress], output_dir=tmp_path / "report")
    assert len(result["tool_calls"]) == len(calls) == (3 if stable else 4)
    if not stable:
        assert result["status"] == "completed"
    else:
        assert result["status"] == "interrupted" and result["reason"] == "repeated_analysis"
        assert not (tmp_path / "report/delivery").exists()
