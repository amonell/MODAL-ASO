from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from aso_agents import transcript_rules as rules

from aso_agents.pipeline import checkpoints as pipeline_checkpoints
from aso_agents.pipeline import runtime as pipeline_runtime
from aso_agents.pipeline import stage as pipeline_stage
from aso_agents.pipeline import state as pipeline_state
from aso_agents.pipeline import tiling as pipeline_tiling


RULE = "canonical protein-coding transcript"
PLAN = {"filters": {"is_canonical": True, "biotype": "protein_coding"},
        "order_by": None, "unresolved_reason": None}
CANDIDATES = [
    {"id": "ENST00000000111", "versioned_id": "ENST00000000111.3", "is_canonical": True,
     "is_mane_select": False, "biotype": "protein_coding", "cdna_length": 1000, "length": 9000},
    {"id": "ENST00000000222", "is_canonical": False, "is_mane_select": True,
     "biotype": "protein_coding", "cdna_length": 2000, "length": 4000},
]


def runtime(monkeypatch, candidates=None, plan=None, strand=1):
    calls = []
    def interpret(agent, *, input, **kwargs):
        assert agent is rules._rule_agent
        calls.append(json.loads(input))
        return SimpleNamespace(final_output=json.dumps({"selection": PLAN if plan is None else plan,
            "objective_labels": ["EXAMPLE mRNA"], "rule_quote": RULE}))
    monkeypatch.setattr(rules.Runner, "_run_sync", interpret)
    from aso_agents.transcript_metadata import resolved_transcript_metadata
    return SimpleNamespace(
        list_transcripts=lambda **kwargs: {"transcripts": CANDIDATES if candidates is None else candidates},
        _fetch_transcript_structure=lambda tid: {"id": tid, "gene_id": "GENE1", "species": "human",
            "seq_region_name": "1", "strand": strand,
            "exons_tx": [{"start": 100, "end": 200, "index": 1}, {"start": 300, "end": 400, "index": 2}]},
        _source_identifier_matches=lambda structure, tid: structure["id"] == tid,
        normalize_species=lambda value: value,
        _normalize_ensembl_gene_id=lambda value: value,
        resolved_transcript_metadata=resolved_transcript_metadata,
        _extract_splice_sites=lambda structure: [],
        calls=calls,
    )


def goal():
    return {"gene_symbol": "EXAMPLE", "gene_id": "GENE1", "species": "human",
        "transcript_policy": "user_locked", "transcript_lock": {"kind": "verbal_rule", "value": RULE, "source": "user_request"},
        "splice_isoform_objectives": [{"isoform_label": "EXAMPLE mRNA", "desired_abundance": "decrease"},
                                      {"isoform_label": "alternative form", "desired_abundance": "increase"}],
        "design_programs": [{"program_id": "intron", "splice_event": {
            "event_type": "intron_retention", "intron_number": 1, "reference_transcript_id": RULE}},
            {"program_id": "translation", "region_constraints": [{"source_type": "transcript_feature",
                "feature_name": "start_codon", "reference_transcript_id": RULE}]}],
        "rationale": RULE, "cross_species_targets": {"mouse": {"transcript_id": RULE}}}


def test_wire_contract_keeps_negative_predicates_and_ignores_only_declared_nulls(monkeypatch):
    from jsonschema import Draft202012Validator

    fmt = rules._rule_agent.model_settings.extra_body["text"]["format"]
    assert fmt["name"] == "transcript_rule" and fmt["type"] == "json_schema" and fmt["strict"]
    validator = Draft202012Validator(fmt["schema"])
    filters = {key: None for key in rules._FILTER_TYPES}
    filters.update(is_canonical=True, is_mane_select=False, biotype="protein_coding")
    plan = {**PLAN, "filters": filters}
    decision = {"selection": plan, "objective_labels": ["EXAMPLE mRNA"], "rule_quote": RULE}
    validator.validate(decision)
    validator.validate({"selection": None, "objective_labels": [], "rule_quote": None})
    result = rules.resolve_transcript_rule(runtime(monkeypatch, plan=plan), goal(), {}, "Use the " + RULE)
    assert result["plan"]["filters"] == {**PLAN["filters"], "is_mane_select": False}
    assert result["selected_transcript_id"] == CANDIDATES[0]["id"]
    filters["unexpected"] = None
    assert not validator.is_valid(decision)
    with pytest.raises(ValueError, match="predicate_invalid"):
        rules.resolve_transcript_rule(runtime(monkeypatch, plan=plan), goal(), {}, "Use the " + RULE)


def test_null_predicates_do_not_pick_the_only_transcript_by_accident(monkeypatch):
    plan = {**PLAN, "filters": dict.fromkeys(rules._FILTER_TYPES)}
    rt = runtime(monkeypatch, candidates=CANDIDATES[:1], plan=plan)
    with pytest.raises(ValueError, match="no_predicates"):
        rules.resolve_transcript_rule(rt, goal(), {}, "Use the " + RULE)


def test_structured_reply_can_be_fenced_and_still_requires_evidence(monkeypatch):
    rt = runtime(monkeypatch)
    decision = {"selection": PLAN, "objective_labels": ["EXAMPLE mRNA"], "rule_quote": RULE}
    def respond(*args, **kwargs):
        return SimpleNamespace(final_output="```json\n" + json.dumps(decision) + "\n```")
    monkeypatch.setattr(rules.Runner, "_run_sync", respond)
    result = rules.resolve_transcript_rule(rt, goal(), goal(), "Use the " + RULE)
    assert result["selected_transcript_id"] == CANDIDATES[0]["id"]
    decision["rule_quote"] = "longest transcript"
    with pytest.raises(ValueError, match="quote_unverified"):
        rules.resolve_transcript_rule(rt, goal(), goal(), "Use the " + RULE)


@pytest.mark.parametrize("strand", [1, -1])
def test_rule_binds_reference_before_feature_and_intron_resolution(monkeypatch, strand):
    rt, source, final = runtime(monkeypatch, strand=strand), goal(), {}
    result = rules.resolve_transcript_rule(rt, source, final, "Use the " + RULE)
    assert result["selected_transcript_id"] == CANDIDATES[0]["id"]
    assert result["annotation"]["is_mane_select"] is False
    assert source["design_programs"][0]["splice_event"]["reference_transcript_id"] == source["transcript_id"]
    assert source["design_programs"][1]["region_constraints"][0]["reference_transcript_id"] == source["transcript_id"]
    assert source["rationale"] == RULE
    assert source["splice_isoform_objectives"][0]["transcript_id"] == source["transcript_id"]
    assert "transcript_id" not in source["splice_isoform_objectives"][1]
    assert source["cross_species_targets"]["mouse"]["transcript_id"] == RULE
    assert source["isoform_transcripts"][source["transcript_id"]]["strand"] == ("-" if strand == -1 else "+")
    assert final["transcript_rule_resolution"]["original_lock"]["value"] == RULE
    assert rules.resolve_transcript_rule(rt, source, final, "Use the " + RULE)["status"] == "not_required"
    assert len(rt.calls) == 1


def test_longest_uses_spliced_length_and_missing_length_prevents_ranking():
    plan = {"filters": {"biotype": "protein_coding"}, "order_by": "cdna_length", "unresolved_reason": None}
    assert rules.select_rule_match(plan, CANDIDATES)[0]["id"] == CANDIDATES[1]["id"]
    assert rules.select_rule_match(plan, [*CANDIDATES, {"id": "UNKNOWN", "biotype": "protein_coding"}]) == []


@pytest.mark.parametrize("candidates", [[], [CANDIDATES[1]], [CANDIDATES[0], {**CANDIDATES[0], "id": "OTHER"}]])
def test_unresolved_or_ambiguous_rule_leaves_goal_unchanged(monkeypatch, candidates):
    rt, source = runtime(monkeypatch, candidates=candidates), goal()
    before = deepcopy(source)
    result = rules.resolve_transcript_rule(rt, source, {}, "Use the " + RULE)
    assert result["status"] == "needs_clarification"
    assert source == before


def test_explicit_reference_bypasses_rule_interpretation(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    source["transcript_lock"] = {"kind": "reference_accession", "value": "NM_123456.8"}
    assert rules.resolve_transcript_rule(rt, source, {}, "") == {"status": "not_required"}
    assert rt.calls == []


def test_user_rule_also_resolves_when_intake_records_it_as_isoform_scope(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    source.pop("transcript_lock")
    source.update(transcript_policy="agent_choice", isoform_scope=RULE, isoform_scope_source="user_specified")
    result = rules.resolve_transcript_rule(rt, source, {}, "Use the " + RULE)
    assert result["status"] == "resolved"
    assert source["transcript_id"] == CANDIDATES[0]["id"]
    assert source["transcript_policy"] == "user_locked"


def test_multi_isoform_scope_is_not_narrowed_to_one_reference(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    source.pop("transcript_lock")
    source.update(isoform_scope="all protein-coding isoforms", isoform_scope_source="user_specified")
    before = deepcopy(source)
    monkeypatch.setattr(rules.Runner, "_run_sync", lambda *_a, **_k: SimpleNamespace(
        final_output=json.dumps({"selection": None, "objective_labels": [], "rule_quote": None})))
    assert rules.resolve_transcript_rule(rt, source, {}, "Target all protein-coding isoforms.")["status"] == "not_required"
    assert source == before


def test_original_request_recovers_rule_omitted_from_intake_lock_and_scope(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    source.pop("transcript_lock")
    source["transcript_policy"] = "agent_choice"
    assert rules.resolve_transcript_rule(rt, source, {}, "Use the " + RULE)["status"] == "resolved"
    assert source["splice_isoform_objectives"][0]["transcript_id"] == CANDIDATES[0]["id"]


def test_named_isoform_alias_without_rule_continues_to_its_existing_resolver(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    source.pop("transcript_lock")
    before = deepcopy(source)
    monkeypatch.setattr(rules.Runner, "_run_sync", lambda *_a, **_k: SimpleNamespace(
        final_output=json.dumps({"selection": None, "objective_labels": [], "rule_quote": None})))
    assert rules.resolve_transcript_rule(rt, source, {}, "Use the short form.")["status"] == "not_required"
    assert source == before


@pytest.mark.parametrize("plan", [
    {**PLAN, "filters": {}}, {**PLAN, "filters": {"is_canonical": "true"}},
    {**PLAN, "filters": {"invented_predicate": True}}, {**PLAN, "order_by": "length"},
    {**PLAN, "selected_transcript_id": "INVENTED"},
])
def test_unverified_model_predicates_are_software_errors(plan):
    with pytest.raises(ValueError):
        rules.select_rule_match(plan, CANDIDATES)


def test_failed_structure_is_atomic(monkeypatch):
    rt, source = runtime(monkeypatch), goal()
    before = deepcopy(source)
    rt._source_identifier_matches = lambda *_args: False
    with pytest.raises(ValueError, match="structure_unverified"):
        rules.resolve_transcript_rule(rt, source, {}, "Use the " + RULE)
    assert source == before


def test_public_resolution_binds_rule_before_resolving_features(monkeypatch, tmp_path):
    from aso_agents import pipeline_tools as pipeline
    rt, source = runtime(monkeypatch), goal()
    outcomes = source.pop("splice_isoform_objectives")
    rt._prepare_snapgene_objectives = lambda bound, *_a, **_k: bound.update(splice_isoform_objectives=deepcopy(outcomes)) or {}
    state = {"run_dir": str(tmp_path), "request": "Use the " + RULE, "stage_attempts": {}}
    final = {"structured_goal": source}
    payload = {"request": state["request"], "final_payload": final}
    seen = []
    def resolve(bound, *_args, **_kwargs):
        assert bound["transcript_rule_resolution"]["status"] == "resolved"
        assert bound["design_programs"][0]["splice_event"]["reference_transcript_id"] == CANDIDATES[0]["id"]
        seen.append(bound["transcript_id"])
        return {}
    rt._resolve_gene_id = lambda *_a, **_k: "GENE1"
    rt._resolve_isoform_transcripts = resolve
    monkeypatch.setattr(pipeline_stage, "_prepare_execution_stage", lambda **kwargs: {
        "status": "ok", "state": state, "run_dir": str(tmp_path)})
    monkeypatch.setattr(pipeline_tiling, "_load_goal_context_from_run_dir", lambda path: {
        "payload": payload, "final_payload": final, "structured_goal": source})
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: rt)
    monkeypatch.setattr(pipeline_state, "_save_state", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline_checkpoints, "_save_goal_payload", lambda *_a, **_k: None)
    monkeypatch.setattr(pipeline_checkpoints, "_maybe_rename_run_dir_with_gene", lambda **kwargs: (
        str(tmp_path), payload, source, final, False, kwargs["state_path"]))
    monkeypatch.setattr(pipeline_stage, "_promote_atomic_status", lambda **kwargs: kwargs)
    result = pipeline.tool_resolve_isoforms_and_sites(str(tmp_path / "run_state.json"))
    assert result["status"] == "resolution_ready"
    assert seen == [CANDIDATES[0]["id"]]


def test_gene_scoped_rule_with_an_unnamed_exon_objective(monkeypatch):
    source = goal()
    source["splice_isoform_objectives"] = [{"exon_labels":[7], "desired_effect":"inclusion"}]
    receipt = rules.resolve_transcript_rule(runtime(monkeypatch), source, {}, RULE)
    assert receipt["status"] == "resolved"
    assert receipt["objective_labels"] == []
    assert "isoform_label" not in source["splice_isoform_objectives"][0]


@pytest.mark.parametrize(("instruction", "explicit"), [
    ("Use the canonical protein-coding transcript and its exon numbering.", True),
    ("Use the canonical protein-coding transcript.", False),
    ("Do not use the canonical protein-coding transcript and its exon numbering.", False)])
def test_numbering_is_bound_only_from_the_users_positive_instruction(monkeypatch, instruction, explicit):
    from aso_agents.exon_nomenclature_context import exon_requests
    source=goal()
    source["splice_isoform_objectives"]=[{"exon_label":2},{"exon_label":3},
        {"exon_label":2,"reference_transcript_id":"OTHER"}]
    rules.resolve_transcript_rule(runtime(monkeypatch),source,{},"Skip exon 2. "+instruction)
    requests=[r for r in exon_requests(source) if r["request_path"].startswith("/splice_isoform_objectives")]
    assert requests[0]["explicit_exon_index"]==(2 if explicit else None)
    assert requests[1]["explicit_exon_index"] is None
    assert requests[2]["explicit_exon_index"] is None


def test_numbering_accepts_the_full_verbatim_sentence_as_the_rule(monkeypatch):
    instruction = "Use the canonical protein-coding transcript and its exon numbering."
    source = goal()
    source["transcript_lock"]["value"] = instruction
    receipt = rules.resolve_transcript_rule(runtime(monkeypatch), source, {},
        "Measure exon 2. " + instruction)
    assert receipt["numbering_instruction"] == {
        "quote": instruction[:-1], "transcript": CANDIDATES[0]["versioned_id"], "exons": [2]}
    assert rules.numbering_instruction(instruction, "Measure exon 2. Do not " + instruction.lower(), "X") is None


@pytest.mark.parametrize(("answer", "confirmed"), [
    ("Ordinal 3.", 3), ("Use exon 2 counted from the 5′ end.", 2),
    ("Do not use ordinal 2.", None), ("Use ordinal 2 on ENST00000000999.4.", None)])
def test_saved_rule_accepts_only_an_explicit_users_ordinal(monkeypatch, answer, confirmed):
    source = goal()
    text = "Measure exon 2. Use the canonical protein-coding transcript and its exon numbering."
    rt = runtime(monkeypatch)
    rules.resolve_transcript_rule(rt, source, {}, text)
    final = {}
    assert rules.resolve_transcript_rule(rt, source, final, text + "\n" + answer)['status'] == 'not_required'
    receipt = final['transcript_rule_resolution']['numbering_instruction']
    assert (receipt.get('ordinal_confirmation') or {}).get('ordinal') == confirmed
    assert receipt['exons'] == [2] and len(rt.calls) == 1


def versioned_runtime(monkeypatch):
    rt = runtime(monkeypatch)
    fetch = rt._fetch_transcript_structure
    rt._fetch_transcript_structure = lambda tid: {**fetch(tid), "version": 3, "versioned_id": tid + ".3"}
    return rt


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("group", ["design_programs", "evaluation_targets"])
def test_verbatim_numbering_rule_in_a_label_keeps_the_verified_reference(monkeypatch, group, resume):
    from aso_agents.exon_identity_clarification import require_resolved_exon_identities
    from aso_agents.exon_nomenclature_context import resolved_exon_requests

    rt = versioned_runtime(monkeypatch)
    source = goal()
    source["splice_isoform_objectives"] = [{"exon_label": 2}]
    source["exon_label"] = "2"
    source[group] = [{"exon_label": 2, "isoform_label": RULE}]
    final = {group: deepcopy(source[group])}
    text = "Skip exon 2. Use the " + RULE
    if resume:
        rules.resolve_transcript_rule(rt, source, final, text + ".")
        assert "exon_numbering_reference_transcript_id" not in source[group][0]
    text += " and its exon numbering."
    rules.resolve_transcript_rule(rt, source, final, text)
    require_resolved_exon_identities(source)
    assert len(rt.calls) == 1
    items = resolved_exon_requests(source)
    assert len(items) == 3
    assert {r["status"] for r in items} == {"explicit_transcript_ordinal"}
    assert {(r["resolved_transcript_ordinal"], r["start"], r["end"]) for r in items} == {(2, 300, 400)}
    for data in source, final:
        named, = data[group]
        assert named["isoform_label"] == RULE
        assert named["exon_numbering_reference_transcript_id"] == CANDIDATES[0]["versioned_id"]
        assert "transcript_id" not in named
    rules.resolve_transcript_rule(rt, source, final, text)
    assert len(rt.calls) == 1 and items == resolved_exon_requests(source)


@pytest.mark.parametrize("override", [
    {"isoform_label": "alternative form"}, {"isoform_label": RULE + " in other cells"},
    {"exon_label": 1}, {"exon_labels": [1, 2]}, {"exon_index": 1},
    {"reference_transcript_id": "ENST00000000111.2"}, {"transcript_id": "different"},
    {"exon_numbering_transcript_id": "different"}, {"reference_accession": "different"},
    {"objective_scope": "aggregate_class"}, {"aggregate_class": "one group"},
])
def test_numbering_rule_keeps_other_references_and_other_exons(monkeypatch, override):
    rt = versioned_runtime(monkeypatch)
    source = goal()
    other = {"exon_label": 2, "isoform_label": RULE, **override}
    source["design_programs"] = [deepcopy(other)]
    text = "Skip exon 2. Use the " + RULE + " and its exon numbering."
    rules.resolve_transcript_rule(rt, source, {}, text)
    assert source["design_programs"] == [other]


@pytest.mark.parametrize("name", [RULE, RULE.upper(), " " + RULE + " "])
def test_same_named_catalog_entry_does_not_become_an_alias(monkeypatch, name):
    rt = versioned_runtime(monkeypatch)
    source = goal()
    source["isoform_transcripts"] = {name: {"transcript_id": "alternative", "exons_tx": []}}
    source["evaluation_targets"] = [{"isoform_label": RULE, "exon_label": "2"}]
    rules.resolve_transcript_rule(rt, source, {}, "Skip exon 2. Use the " + RULE + " and its exon numbering.")
    assert source["evaluation_targets"] == [{"isoform_label": RULE, "exon_label": "2"}]


@pytest.mark.parametrize("failure", [None, "stale", "ambiguous", "misquote", "no_flag", "unverified", "expression"])
def test_rule_uses_a_product_name_only_with_matching_reference_evidence(monkeypatch, failure):
    from aso_agents import curated_exon_nomenclature
    from aso_agents.reference_provenance import design_reference_provenance, reference_markdown
    from aso_agents.transcript_chooser_agent import _source_identifier_matches

    name = "Example transcript variant Beta"
    filters = dict(PLAN["filters"], refseq_product_name=name if failure != "misquote" else "Other")
    if failure == "no_flag":
        filters.pop("is_canonical")
    plan = dict(PLAN, filters=filters, unresolved_reason="Missing expression evidence" if failure == "expression" else None)
    catalog = [dict(CANDIDATES[0], assembly_name="GRCh38"),
               dict(CANDIDATES[1], is_canonical=failure == "ambiguous")]
    rt = runtime(monkeypatch, candidates=catalog, plan=plan)
    fetch = rt._fetch_transcript_structure
    rt._fetch_transcript_structure = lambda tid: dict(fetch(tid), version=4 if failure == "stale" else 3)
    rt._source_identifier_matches = _source_identifier_matches

    def record(*, transcript_id, transcript_exons, context):
        assert len(transcript_exons) == 2
        assert context["assembly"] == "GRCh38" and context["gene_symbol"] == "EXAMPLE"
        assert transcript_id == catalog[0]["versioned_id"]
        return {"status": "unresolved" if failure == "unverified" else "verified",
                "source_transcript_id": transcript_id, "source_sha256": "c"*64,
                "source_url": "https://example.org/source", "reference_fingerprint": "d"*64,
                "refseq_product_annotation": {"accession": "NM_999999.1", "name": name}}
    monkeypatch.setattr(curated_exon_nomenclature, "fetch_curated_exon_nomenclature", record)
    source = goal()
    result = rules.resolve_transcript_rule(rt, source, {}, "Use the " + RULE)
    assert "refseq_product_name" not in catalog[0]
    if failure:
        assert result["status"] == "needs_clarification"
        assert "transcript_id" not in source
        return
    evidence = result["curated_product"]
    assert evidence == rt.calls[0]["curated_product"] and evidence["refseq_product_name"] == name
    assert evidence["expression_verified"] is False
    overview = reference_markdown(design_reference_provenance(source))
    assert all(part in overview for part in (name, evidence["reference"], "NM_999999.1",
                                            "cannot establish expression", "https://example.org/source"))


@pytest.mark.parametrize("stale_index", [None, 1])
@pytest.mark.parametrize("resume", [False, True])
def test_confirmed_ordinal_reaches_design_review_and_evaluation(monkeypatch, stale_index, resume):
    from aso_agents.splice_recommendations import resolve_routing_exon_objectives
    from aso_agents.safeguard_review import review_plan

    rt = versioned_runtime(monkeypatch)
    source = goal()
    objective = {"exon_label": 1, "desired_effect": "inclusion", "target_type": "exon"}
    if stale_index:
        objective["exon_index"] = stale_index
    source["design_programs"] = [dict(objective, program_id="one")]
    source["evaluation_targets"] = [dict(objective)]
    source["splice_isoform_objectives"][0].update(objective)
    source["splice_isoform_objectives"][1].update(objective, transcript_id="ENST00000000222")
    final = deepcopy(source)
    text = "Include exon 1. Use the canonical protein-coding transcript and its exon numbering."
    choice = "\nOrdinal 2 on ENST00000000111.3."
    if resume:
        rules.resolve_transcript_rule(rt, source, final, text)
        assert source["design_programs"][0].get("exon_index") == stale_index
    rules.resolve_transcript_rule(rt, source, final, text + choice)
    assert len(rt.calls) == 1
    for context in (source, final):
        for k in ("design_programs", "evaluation_targets", "splice_isoform_objectives"):
            assert context[k][0]["exon_label"] == 1
            assert context[k][0].get("exon_index") == 2
        assert context["splice_isoform_objectives"][1].get("exon_index") == stale_index
    route = resolve_routing_exon_objectives(source)[0]
    assert route["identity"]["resolved_transcript_ordinal"] == 2
    source["routing_job"] = deepcopy(source["design_programs"][0])
    ctx = review_plan(source, [])["context"]
    feature = ctx["exon_objectives"][0]["identity"]
    assert (feature["start"], feature["end"]) == (300, 400)
    assert ctx["job"]["exon_index"] == 2
    assert len(ctx["confirmed_exons"]) == 1
    from aso_agents.reference_provenance import design_reference_provenance, reference_markdown
    provenance = design_reference_provenance(source)
    assert provenance['confirmed_exons'] == ctx['confirmed_exons']
    line, = [line for line in reference_markdown(provenance).splitlines() if 'user confirmed' in line]
    assert 'ordinal 2 on ENST00000000111.3' in line and '1:300–400' in line


def test_stale_job_is_reconciled_on_a_copy(monkeypatch):
    from aso_agents import pipeline_tools
    source = goal()
    source["design_programs"] = [{"exon_label": 1, "desired_effect": "inclusion"}]
    text = "Include exon 1. Use the canonical protein-coding transcript and its exon numbering."
    rules.resolve_transcript_rule(versioned_runtime(monkeypatch), source, {}, text + "\nOrdinal 2.")
    job = {"exon_label": 1, "exon_index": 1, "desired_effect": "inclusion"}
    source["design_programs"][0]["exon_index"] = 1
    original = deepcopy(source)
    monkeypatch.setattr(pipeline_runtime, "_goal_runtime_module", lambda: SimpleNamespace())
    scoped = pipeline_tools._goal_for_routing_job(structured_goal=source, job=job)
    assert scoped["routing_job"]["exon_index"] == 2
    assert scoped["design_programs"][0]["exon_index"] == 2
    assert source == original and job["exon_index"] == 1


@pytest.mark.parametrize("conflicting_span", [False, True])
def test_ordinal_correction_stays_on_its_confirmed_physical_feature(monkeypatch, conflicting_span):
    rt = versioned_runtime(monkeypatch)
    source = goal()
    source["design_programs"] = [
        {"exon_label": 1, "reference_transcript_id": "ENST00000000111.2"},
        {"exon_label": 1, "reference_transcript_id": CANDIDATES[0]["versioned_id"]},
        {"exon_labels": [1, 2]},
        {"exon_label": 2},
    ]
    if conflicting_span:
        source["explicit_splice_targets"] = [{"exon_label": 1, "chrom": "1", "start": 100, "end": 200}]
    text = "Include exon 1. Use the canonical protein-coding transcript and its exon numbering."
    rules.resolve_transcript_rule(rt, source, {}, text + "\nOrdinal 2.")
    expected = None if conflicting_span else 2
    assert [row.get("exon_index") for row in source["design_programs"]] == [None, expected, None, None]
    if conflicting_span:
        assert "exon_index" not in source["explicit_splice_targets"][0]
