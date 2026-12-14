"""Assemble readable summaries of saved requests, tables and child reports."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .reporting_contracts import ISOFORM_SCORE_DEFINITION
from .run_layout import glob_run_paths as _glob_run_paths, resolve_run_path as _run_path
from .report_rows import (
    _optional_int,
    _summary_candidate_name,
    _summary_candidate_rank,
    _summary_candidate_sequence,
    _summary_candidate_table,
    _summary_detail_markdown,
    _summary_effect_size_label,
    _summary_fmt_float,
    _summary_genomic_span_text,
    _summary_offtarget_count,
    _summary_ranked_rows,
    _summary_rel_path,
    _summary_row_has_splice_score,
    _summary_row_skip_delta,
    _summary_row_skip_measurement,
    _summary_run_request,
    _summary_sanitize_paths,
    _summary_splice_delta,
    _summary_splice_lookup,
    _summary_splice_rows_from_payload,
    _summary_splice_site_label,
    _summary_splice_table,
    _summary_text,
    _summary_top_splice_rows,
    _summary_unique_text_items,
)


def _provided_aso_is_splice_request(payload: Dict[str, Any]) -> bool:
    if payload.get("splice_related_request"):
        return True
    targets = payload.get("evaluation_targets") if isinstance(payload.get("evaluation_targets"), list) else []
    for target in targets:
        if not isinstance(target, dict):
            continue
        blob = " ".join(
            _summary_text(target.get(key)).lower()
            for key in ("target_type", "desired_effect", "site_kind")
        )
        if any(token in blob for token in ("splic", "skip", "inclu", "acceptor", "donor")):
            return True
    return False


def _provided_aso_primary_target(payload: Dict[str, Any]) -> Dict[str, Any]:
    targets = [
        target
        for target in (payload.get("evaluation_targets") if isinstance(payload.get("evaluation_targets"), list) else [])
        if isinstance(target, dict)
    ]
    return targets[0] if targets else {}


def _provided_aso_exon_phrase(target: Dict[str, Any]) -> str:
    label = target.get("exon_label")
    if label in (None, "", [], {}):
        return "the requested exon"
    return f"exon {label}"


def _provided_aso_site_kind(row: Dict[str, Any], target: Dict[str, Any]) -> str:
    kind = _summary_text(target.get("site_kind")).lower()
    if kind:
        return kind
    label = _summary_splice_site_label(row).lower()
    if label.startswith("acceptor"):
        return "acceptor"
    if label.startswith("donor"):
        return "donor"
    return ""


def _provided_aso_site_phrase(row: Dict[str, Any], target: Dict[str, Any]) -> str:
    kind = _provided_aso_site_kind(row, target)
    label = _summary_splice_site_label(row)
    if kind == "acceptor":
        kind_text = "3' splice acceptor"
    elif kind == "donor":
        kind_text = "5' splice donor"
    else:
        kind_text = "splice site"
    if label:
        return f"{kind_text} (`{label}`)"
    return kind_text


def _provided_aso_orientation(row: Dict[str, Any]) -> Dict[str, Any]:
    value = row.get("orientation_interpretation")
    return value if isinstance(value, dict) else {}


def _provided_aso_splice_verdict(row: Dict[str, Any], target: Dict[str, Any]) -> str:
    desired = _summary_text(target.get("desired_effect")).lower()
    exon_phrase = _provided_aso_exon_phrase(target)
    skip_delta = _summary_row_skip_delta(row)
    size = _summary_effect_size_label(skip_delta)
    skip_intent = (not desired) or ("skip" in desired)
    if skip_delta is None:
        reason = _summary_text(
            _summary_splice_lookup(row, "splice_eval_skip_reason") or _summary_splice_lookup(row, "splice_eval_status")
        )
        extra = f" ({reason})" if reason else ""
        return f"Unscored: splice evaluation did not return a usable delta{extra}."
    if skip_intent:
        if skip_delta <= -0.2:
            return (
                f"Yes: it is predicted to decrease {exon_phrase} inclusion and increase skipping "
                f"({size} effect in this model)."
            )
        if skip_delta <= -0.05:
            return f"Only weakly: the model predicts a {size} decrease in {exon_phrase} inclusion."
        if skip_delta >= 0.2:
            return (
                f"No: the scored splice effect is not in the skipping direction for {exon_phrase} "
                f"({size} opposite-direction signal)."
            )
        return f"Little predicted effect on {exon_phrase} inclusion ({size})."
    if skip_delta >= 0.2:
        return f"Yes: it is predicted to increase {exon_phrase} inclusion ({size} effect in this model)."
    if skip_delta <= -0.2:
        return f"No: the model predicts decreased {exon_phrase} inclusion rather than increased inclusion."
    return f"Little predicted effect on {exon_phrase} inclusion ({size})."


def _provided_aso_splice_answer_paragraphs(
    row: Dict[str, Any],
    *,
    gene: str,
    transcript_id: str,
    target: Dict[str, Any],
) -> List[str]:
    sequence = _summary_candidate_sequence(row)
    mapping = _summary_text(row.get("mapping_status")).lower()
    if mapping and mapping != "mapped":
        return [
            f"The provided sequence `{sequence}` did not map to the requested {gene} context "
            f"(`{mapping}`), so this run cannot score a splice effect at {_provided_aso_exon_phrase(target)}."
        ]
    skip_delta = _summary_row_skip_delta(row)
    size = _summary_effect_size_label(skip_delta)
    inc_del = _summary_splice_delta(row, "delta_inclusion_deletion")
    inc_rep = _summary_splice_delta(row, "delta_inclusion_replacement")
    site_del = _summary_splice_delta(row, "delta_deletion")
    site_rep = _summary_splice_delta(row, "delta_replacement")
    transcript = _summary_text(transcript_id or row.get("transcript_id") or row.get("isoform_label"))
    span = _summary_genomic_span_text(row)
    chemistry = _summary_text(row.get("chemistry"))
    where_bits = [bit for bit in (f"transcript `{transcript}`" if transcript else "", span, _provided_aso_site_phrase(row, target)) if bit]
    score_bits = []
    if inc_del is not None:
        score_bits.append(f"`delta_inclusion_deletion` = {inc_del:.4f}")
    if inc_rep is not None:
        score_bits.append(f"`delta_inclusion_replacement` = {inc_rep:.4f}")
    if site_del is not None:
        score_bits.append(f"`delta_deletion` = {site_del:.4f}")
    if site_rep is not None:
        score_bits.append(f"`delta_replacement` = {site_rep:.4f}")
    first = f"{_provided_aso_splice_verdict(row, target)} `{sequence}` maps to {', '.join(where_bits) or gene}."
    if score_bits:
        first += f" Qualitative effect size: {size} ({'; '.join(score_bits)})."
    if chemistry:
        first += f" Chemistry assumed: {chemistry}."
    paragraphs = [first]
    kind = _provided_aso_site_kind(row, target)
    exon_phrase = _provided_aso_exon_phrase(target)
    if skip_delta is not None and skip_delta < 0:
        if kind == "acceptor":
            paragraphs.append(
                f"The mapped window overlaps the {exon_phrase} acceptor junction. A negative acceptor delta means "
                "the model predicts loss of 3' splice-site usage, which is the expected steric-blocking route to exon skipping."
            )
        elif kind == "donor":
            paragraphs.append(
                f"The mapped window overlaps the {exon_phrase} donor junction. A negative donor delta means "
                "the model predicts loss of 5' splice-site usage, which can increase skipping of that exon."
            )
    orientation = _provided_aso_orientation(row)
    role = _summary_text(orientation.get("provided_sequence_role") or row.get("provided_sequence_role"))
    antisense = _summary_text(
        orientation.get("synthesized_antisense_sequence") or row.get("reverse_complement_sequence")
    )
    if role == "target_site_sequence":
        oligo = f" `{antisense}`" if antisense else " the reverse complement of the provided string"
        paragraphs.append(
            "The provided string is the transcript-oriented target-site (sense) sequence, not the oligo to synthesize. "
            f"The antisense sequence to order is{oligo}."
        )
    elif role == "antisense_oligo_sequence":
        paragraphs.append("The provided string is interpreted as the antisense oligo sequence to synthesize.")
    off_count = _summary_offtarget_count(row)
    if off_count == 0:
        paragraphs.append("Exact other-gene off-targets in this run's 0-mismatch model: 0.")
    elif off_count is not None:
        paragraphs.append(f"Exact other-gene off-targets in this run's 0-mismatch model: {off_count}.")
    hits = row.get("mapping_hits") if isinstance(row.get("mapping_hits"), list) else []
    unique_spans = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        span_text = _summary_genomic_span_text({"genomic_span": hit.get("genomic_span")})
        if span_text and span_text not in unique_spans:
            unique_spans.append(span_text)
    if len(hits) > 1 and len(unique_spans) == 1:
        paragraphs.append(
            f"The sequence also matches {len(hits)} annotated isoforms, but they share the same genomic window ({unique_spans[0]}); this is not {len(hits)} distinct genomic target sites."
        )
    paragraphs.append(
        "These splice deltas are in-silico scores, not an experimental skipping measurement, and they do not by themselves prove a PTC or NMD outcome."
    )
    return paragraphs


def _provided_aso_knockdown_answer_paragraphs(
    provided_rows: List[Dict[str, Any]],
    *,
    gene: str,
    species: str,
    target_context: str,
    splice_rows: List[Dict[str, Any]],
) -> List[str]:
    mapped = sum(1 for row in provided_rows if _summary_text(row.get("mapping_status")).lower() == "mapped")
    zero_off = sum(1 for row in provided_rows if _summary_offtarget_count(row) == 0)
    location = gene
    if species:
        location += f" ({species})"
    paragraphs = [
        f"This run evaluated {len(provided_rows)} provided ASO(s) for {location}"
        f"{f' in {target_context}' if target_context else ''}."
        f" {mapped}/{len(provided_rows)} mapped; {zero_off}/{len(provided_rows)} had 0 exact other-gene off-targets."
    ]
    top_rows = _summary_ranked_rows(provided_rows, limit=1)
    if top_rows:
        top = top_rows[0]
        off_count = _summary_offtarget_count(top)
        rank = _summary_candidate_rank(top)
        paragraphs.append(
            f"The top-ranked sequence is `{_summary_candidate_sequence(top)}` (`{_summary_candidate_name(top) or 'candidate'}`): "
            f"`selection_rank` {rank if rank != 10**9 else 'NA'}, isoform uniqueness {_summary_fmt_float(top.get('isoform_uniqueness_score'))}, "
            f"exact other-gene off-targets {off_count if off_count is not None else 'NA'}."
        )
    splice_top = _summary_top_splice_rows(splice_rows, limit=1)
    if splice_top:
        row = splice_top[0]
        metric, skip_delta = _summary_row_skip_measurement(row)
        paragraphs.append(
            f"The strongest splice signal is `{_summary_candidate_name(row) or 'candidate'}` at "
            f"{_summary_splice_site_label(row) or 'the scored splice site'}: "
            f"{_summary_effect_size_label(skip_delta)} predicted perturbation"
            f"{f' (`{metric}` = {skip_delta:.4f})' if skip_delta is not None else ''}."
        )
    return paragraphs


def _provided_aso_next_steps(
    *,
    splice_request: bool,
    merged_rows: List[Dict[str, Any]],
    target: Dict[str, Any],
    target_context: str,
    followups: List[str],
) -> List[str]:
    steps: List[str] = []
    if splice_request and merged_rows:
        row = merged_rows[0]
        orientation = _provided_aso_orientation(row)
        role = _summary_text(orientation.get("provided_sequence_role") or row.get("provided_sequence_role"))
        antisense = _summary_text(
            orientation.get("synthesized_antisense_sequence") or row.get("reverse_complement_sequence")
        )
        if role == "target_site_sequence" and antisense:
            steps.append(f"Synthesize the antisense oligo `{antisense}` if the provided string was the target-site sequence.")
        elif role == "antisense_oligo_sequence":
            sequence = _summary_candidate_sequence(row)
            if sequence:
                steps.append(f"Use the provided antisense sequence `{sequence}` as the oligo to synthesize.")
        exon_phrase = _provided_aso_exon_phrase(target)
        system = f" in {target_context}" if target_context else ""
        steps.append(
            f"Measure {exon_phrase} inclusion vs skipping{system} (RT-PCR or targeted RNA-seq). Do not treat the model delta as a percent-skipped prediction."
        )
    else:
        steps.append("Open the provided-ASO scoring spreadsheet and start from low `selection_rank`, 0 exact other-gene off-targets, and high isoform-uniqueness score.")
        if _summary_top_splice_rows(merged_rows, limit=1):
            steps.append("If splice perturbation is also of interest, inspect the splice-scored table and exclude skipped rows.")
        steps.append("Cross-check the caveats before treating any sequence as experimentally ready.")
    seen = {step.lower() for step in steps}
    orientation_answered = any("antisense" in step.lower() and "synthesize" in step.lower() for step in steps)
    for item in followups:
        text = _summary_text(item)
        if not text or text.lower() in seen:
            continue
        lowered = text.lower()
        if orientation_answered and ("confirm whether" in lowered or "if it is the target-site" in lowered) and (
            "target-site" in lowered or "target site" in lowered or "reverse-complement" in lowered or "reverse complement" in lowered
        ):
            continue
        steps.append(text)
        seen.add(lowered)
        if len(steps) >= 8:
            break
    return steps


def _provided_aso_file_lines(
    *,
    payload: Dict[str, Any],
    response_basename: str,
    run_dir: str,
) -> List[str]:
    scoring = payload.get("provided_aso_scoring") if isinstance(payload.get("provided_aso_scoring"), dict) else {}
    lines = [
        f"- `{response_basename}.md`: this human-readable summary.",
        f"- `{response_basename}.xlsx`: spreadsheet version of the full provided-ASO evaluation table.",
        f"- `{response_basename}.json`: full evaluation payload.",
    ]
    scored_path = _summary_rel_path(scoring.get("scored_tiles_path"), run_dir)
    if scored_path:
        scored_xlsx = _summary_rel_path(str((Path(run_dir) / scored_path).with_suffix(".xlsx")), run_dir)
        if (Path(run_dir) / scored_xlsx).exists():
            lines.append(f"- `{scored_xlsx}`: spreadsheet version of the normal ranking/off-target/isoform table.")
        lines.append(f"- `{scored_path}`: normal ranking, exact off-target scoring, and isoform-conservation scoring.")
    for path in sorted(_glob_run_paths(run_dir, "v2_tasks/*/scored_tiles.json"))[:3]:
        xlsx_path = path.with_suffix(".xlsx")
        if xlsx_path.exists():
            lines.append(f"- `{_summary_rel_path(str(xlsx_path), run_dir)}`: spreadsheet version of splice-evaluation output.")
        lines.append(f"- `{_summary_rel_path(str(path), run_dir)}`: splice-evaluation output, including splice deltas and skip reasons.")
        constraint_path = path.with_name("scored_tiles.constraint_filtered.json")
        if constraint_path.exists():
            constraint_xlsx = constraint_path.with_suffix(".xlsx")
            if constraint_xlsx.exists():
                lines.append(f"- `{_summary_rel_path(str(constraint_xlsx), run_dir)}`: spreadsheet version of the constraint-filtered splice table.")
            lines.append(f"- `{_summary_rel_path(str(constraint_path), run_dir)}`: splice-scored table after constraint filtering.")
    return lines


def _summary_design_outcomes(response_payload: Dict[str, Any], run_dir: str) -> List[Dict[str, Any]]:
    deterministic = response_payload.get("deterministic_summary") if isinstance(response_payload.get("deterministic_summary"), dict) else {}
    raw_outcomes = deterministic.get("design_outcomes") if isinstance(deterministic.get("design_outcomes"), list) else []
    rows: List[Dict[str, Any]] = []
    for item in raw_outcomes:
        if not isinstance(item, dict):
            continue
        outcome = item.get("design_outcome") if isinstance(item.get("design_outcome"), dict) else {}
        child_dir_text = _summary_text(item.get("child_run_dir"))
        child_dir = Path(child_dir_text).expanduser() if child_dir_text else None
        best_path = ""
        if child_dir:
            for relative in (
                "artifacts/candidates/gapmer_scored_uniqueness.xlsx",
                "artifacts/candidates/gapmer_uniqueness_ranked.csv",
                "artifacts/candidates/gapmer_scored_uniqueness.json",
                "artifacts/candidates/generated_aso_set.json",
                "gapmer_tiling/gapmer_scored_uniqueness.xlsx",
                "gapmer_tiling/gapmer_uniqueness_ranked.csv",
                "gapmer_tiling/gapmer_scored_uniqueness.json",
                "report.md",
                "generated_aso_set.json",
            ):
                candidate = _run_path(child_dir, *Path(relative).parts)
                if candidate.exists():
                    best_path = _summary_rel_path(str(candidate), run_dir)
                    break
        artifacts = outcome.get("artifacts") if isinstance(outcome.get("artifacts"), dict) else {}
        if not best_path:
            best_path = _summary_rel_path(artifacts.get("generated_aso_set_json") or artifacts.get("generated_filter_trace_json") or child_dir_text, run_dir)
        evidence_details = outcome.get("evidence_details") if isinstance(outcome.get("evidence_details"), dict) else {}
        cross_species = evidence_details.get("cross_species") if isinstance(evidence_details.get("cross_species"), dict) else {}
        observations = evidence_details.get("conservation_observations")
        observations = observations if isinstance(observations, dict) else {}
        rows.append(
            {
                "gene": _summary_text(item.get("gene")),
                "label": _summary_text(item.get("label")),
                "status": _summary_text(outcome.get("outcome_status") or "unknown"),
                "candidate_count": outcome.get("candidate_count"),
                "unique_sequence_count": outcome.get("unique_sequence_count"),
                "no_candidate_reason": _summary_text(outcome.get("no_candidate_reason") or outcome.get("failure_reason")),
                "checked_candidate_count": cross_species.get("checked_candidate_count"),
                "passing_candidate_count": cross_species.get("passing_candidate_count"),
                "conservation_observations": observations,
                "requested_species": ", ".join(observations.get("requested_species") or cross_species.get("requested_species") or []),
                "best_path": best_path,
            }
        )
    return rows


def _summary_design_status_table(rows: List[Dict[str, Any]]) -> List[str]:
    if not rows:
        return []
    lines = [
        "| gene | outcome | retained | unique | species compared | conservation evidence | where to choose/review |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for row in rows:
        checked = _optional_int(row.get("checked_candidate_count"))
        passing = _optional_int(row.get("passing_candidate_count"))
        cross_text = "NA"
        observations = row.get("conservation_observations") or {}
        if observations.get("active"):
            cross_text = (f"{observations['exact']} exact; {observations['nonmatching']} nonmatching; "
                          f"{observations['unknown']} unknown")
        elif checked is not None and passing is not None:
            cross_text = f"{passing} exact / {checked} checked (recorded filter scope)"
        lines.append(
            f"| {row.get('gene') or 'target'} | `{row.get('status') or 'unknown'}` | "
            f"{_summary_text(row.get('candidate_count')) or '0'} | {_summary_text(row.get('unique_sequence_count')) or '0'} | "
            f"{row.get('requested_species') or 'not recorded'} | {cross_text} | `{row.get('best_path') or 'see child run'}` |"
        )
    if any((row.get("conservation_observations") or {}).get("active") for row in rows):
        lines.extend(["", "Conservation observations describe retained candidate rows within the recorded reference scope. Unknown or missing species evidence does not establish nonconservation. Optional conservation preserves otherwise eligible primary-species candidates; required conservation is an additional eligibility rule. Exact sequence matches do not establish cross-species biological activity."])
    return lines


def _summary_child_design_panels(response_payload: Dict[str, Any], run_dir: str) -> List[str]:
    """Include trusted selected-panel evidence in a requested parent report."""
    deterministic = response_payload.get("deterministic_summary")
    outcomes = deterministic.get("design_outcomes") if isinstance(deterministic, dict) else None
    if not isinstance(outcomes, list):
        return []
    run_root = Path(run_dir).resolve()
    lines: List[str] = []
    seen: Set[Path] = set()
    for item in outcomes:
        if not isinstance(item, dict):
            continue
        outcome = item.get("design_outcome")
        if not isinstance(outcome, dict) or outcome.get("outcome_status") != "completed_with_candidates":
            continue
        child_text = _summary_text(item.get("child_run_dir"))
        if not child_text:
            continue
        child = Path(child_text).resolve()
        if not child.is_relative_to(run_root):
            continue
        panel = child / "artifacts/candidates/design_panel.md"
        if panel in seen or not panel.is_file():
            continue
        seen.add(panel)
        from .report_presentation import read_markdown_fragment
        content = read_markdown_fragment(panel, run_dir).strip()
        if not content:
            continue
        if not lines:
            lines.extend(["## Selected physical candidate panels", "",
                          "The following candidate details come from the completed native child runs, including recorded reference positions and screening scope. Experimental effects remain unmeasured.", ""])
        label = _summary_text(item.get("label") or item.get("gene") or child.name)
        lines.extend([f"### {label}", "",
                      f"Full child panel: `{_summary_rel_path(str(panel), run_dir)}`.", ""])
        for line in content.splitlines():
            if line.startswith("# Candidate panel"):
                continue
            lines.append("#" + line if line.startswith("## ") else line)
        lines.append("")
    return lines


def _provided_aso_summary_markdown(
    *,
    payload: Dict[str, Any],
    response_basename: str,
    run_dir: str,
    response_payload: Optional[Dict[str, Any]] = None,
) -> str:
    rows = payload.get("provided_asos") if isinstance(payload.get("provided_asos"), list) else []
    provided_rows = [row for row in rows if isinstance(row, dict)]
    if not provided_rows:
        return ""
    response_payload = response_payload if isinstance(response_payload, dict) else {}
    context = payload.get("context_summary") if isinstance(payload.get("context_summary"), dict) else {}
    gene = _summary_text(context.get("gene_symbol") or context.get("gene_id") or "target")
    species = _summary_text(context.get("species"))
    target_context = _summary_text(context.get("target_context"))
    transcript_id = _summary_text(context.get("transcript_id") or context.get("isoform_label"))
    target = _provided_aso_primary_target(payload)
    splice_request = _provided_aso_is_splice_request(payload)
    splice_rows = _summary_splice_rows_from_payload(payload, run_dir)
    merged_rows = splice_rows
    request_text = _summary_run_request(run_dir)
    limitations = _summary_unique_text_items(
        [
            *(payload.get("limitations") if isinstance(payload.get("limitations"), list) else []),
            *(response_payload.get("limitations") if isinstance(response_payload.get("limitations"), list) else []),
        ],
        limit=12,
    )
    assumptions = _summary_unique_text_items(response_payload.get("assumptions"), limit=8)
    followups = _summary_unique_text_items(response_payload.get("suggested_followups"), limit=8)

    lines: List[str] = ["# Answer", ""]
    if splice_request:
        if len(merged_rows) == 1:
            lines.extend(_provided_aso_splice_answer_paragraphs(
                merged_rows[0],
                gene=gene,
                transcript_id=transcript_id,
                target=target,
            ))
        else:
            location = gene + (f" ({species})" if species else "")
            lines.append(
                f"This run evaluated {len(merged_rows)} provided ASO(s) for {location} as splice-switching sequences."
            )
            for row in merged_rows[:8]:
                name = _summary_candidate_name(row) or "provided ASO"
                verdict = _provided_aso_splice_verdict(row, target)
                lines.append(f"- `{name}` (`{_summary_candidate_sequence(row)}`): {verdict}")
            lines.extend(_provided_aso_splice_answer_paragraphs(
                merged_rows[0],
                gene=gene,
                transcript_id=transcript_id,
                target=target,
            )[1:])
        lines.append("")
    else:
        lines.extend(
            _provided_aso_knockdown_answer_paragraphs(
                provided_rows,
                gene=gene,
                species=species,
                target_context=target_context,
                splice_rows=merged_rows,
            )
        )
        lines.append("")

    next_steps = _provided_aso_next_steps(
        splice_request=splice_request,
        merged_rows=merged_rows,
        target=target,
        target_context=target_context,
        followups=followups,
    )
    if next_steps:
        lines.append("## What To Do Next")
        for item in next_steps:
            lines.append(f"- {item}")
        lines.append("")

    mapped = sum(1 for row in provided_rows if _summary_text(row.get("mapping_status")).lower() == "mapped")
    gene_wide = sum(1 for row in provided_rows if _summary_text(row.get("isoform_uniqueness_class")).lower() == "gene_wide")
    zero_off = sum(1 for row in provided_rows if _summary_offtarget_count(row) == 0)
    ranked = sum(1 for row in provided_rows if _summary_candidate_rank(row) != 10**9)
    splice_skipped = sum(1 for row in splice_rows if _summary_text(_summary_splice_lookup(row, "splice_eval_status")).startswith("skipped"))
    splice_scored = sum(1 for row in splice_rows if _summary_row_has_splice_score(row))
    lines.extend(
        [
            "## Evidence",
            f"- {len(provided_rows)} provided ASO(s) loaded.",
            f"- {mapped}/{len(provided_rows)} ASO(s) mapped to the target context.",
            f"- {ranked}/{len(provided_rows)} ASO(s) received `selection_rank`.",
            f"- {gene_wide}/{len(provided_rows)} ASO(s) were scored as `gene_wide` for isoform conservation.",
            f"- {zero_off}/{len(provided_rows)} ASO(s) had 0 off-target gene hits in this run's exact-match model.",
        ]
    )
    if splice_rows:
        lines.append(
            f"- Splice evaluation scored {splice_scored}/{len(splice_rows)} row(s) and skipped {splice_skipped}/{len(splice_rows)} row(s)."
        )
        unrecorded = sum(1 for row in splice_rows if not _summary_row_has_splice_score(row)
                         and not _summary_text(_summary_splice_lookup(row, "splice_eval_status")).startswith("skipped"))
        if unrecorded:
            lines.append(f"- {unrecorded}/{len(splice_rows)} row(s) have neither a usable splice delta nor a recorded skip status in this evaluation.")
    run_name = Path(run_dir).name
    if run_name:
        lines.append(f"- Output folder: `{run_name}`.")
    lines.append("")

    if not splice_request:
        top_rows = _summary_ranked_rows(provided_rows, limit=8)
        if top_rows:
            lines.append("## Top Normal-Ranking Candidates")
            lines.extend(_summary_candidate_table(top_rows))
            lines.append("")
    from .splice_method_report import filter_notes, prediction_method_notes
    lines.extend(filter_notes(splice_rows))
    lines.extend(prediction_method_notes(
        (number, row) for number, row in enumerate(splice_rows, 1) if _summary_row_has_splice_score(row)
    ))
    splice_top = _summary_top_splice_rows(merged_rows if splice_request else splice_rows, limit=6)
    if splice_top:
        lines.append("## Strongest Splice-Perturbation Candidates")
        lines.extend(_summary_splice_table(splice_top))
        lines.append("")

    if splice_request:
        lines.extend(
            [
                "## How To Read These Scores",
                "- Negative `delta_deletion` / `delta_replacement` at an acceptor means predicted loss of 3' splice-site usage.",
                "- `delta_inclusion_deletion` / `delta_inclusion_replacement` are exon-inclusion scores when available. Site-level deltas still count as a scored splice evaluation.",
                "- Exact off-target counts are 0-mismatch only. `isoform_uniqueness_*` is a knockdown coverage metric and is not the splice-decision score.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## How To Read The Rankings",
                "- `selection_rank`: lower is better. Start here for a general knockdown shortlist.",
                "- `isoform_uniqueness_class`: `gene_wide` means standard knockdown candidates were scored for pan-isoform coverage.",
                "- " + ISOFORM_SCORE_DEFINITION,
                "- `isoform_uniqueness_count` / `isoform_hit_count`: number of annotated target-gene isoforms containing the site. Higher is better for pan-isoform knockdown. This is not an off-target count.",
                "- `Times_mapped`: legacy alias for that same target-isoform hit count on gapmer cDNA tiles. Do not read it as other-gene off-targets.",
                "- `off_target_gene_count`: distinct off-target genes. `Off_target_exact_count` counts workflow-specific exact hits; inspect `off_target_exact_count_unit` and the source loci/gene lists. `repeat_hit_count_exact` counts alternate exact repeat loci. These units are not interchangeable.",
                "- Splice deltas are model scores, not direct proof of PTC/NMD.",
                "",
            ]
        )

    lines.append("## Main Files To Open")
    lines.extend(_provided_aso_file_lines(payload=payload, response_basename=response_basename, run_dir=run_dir))
    lines.append("")

    if request_text:
        lines.extend(["## Original Request", "", _summary_sanitize_paths(request_text, run_dir), ""])

    caveat_items = _summary_unique_text_items([*assumptions, *limitations], limit=12)
    explained_shared_window = any("share the same genomic window" in line for line in lines)
    if caveat_items:
        lines.append("## Caveats")
        for item in caveat_items:
            lowered = item.lower()
            if explained_shared_window and "mapping_hit_count" in lowered and "ambiguity" in lowered:
                continue
            lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _composite_summary_markdown(
    *,
    response_payload: Dict[str, Any],
    response_basename: str,
    run_dir: str,
    original_markdown: str,
) -> str:
    completed_tasks = response_payload.get("completed_tasks") if isinstance(response_payload.get("completed_tasks"), list) else []
    design_rows = _summary_design_outcomes(response_payload, run_dir)
    if not completed_tasks and response_basename != "composite_report":
        return ""
    lines: List[str] = ["# Run Output Summary", ""]
    answer = _summary_text(response_payload.get("answer_summary"))
    if answer:
        lines.append(answer)
        lines.append("")
    lines.extend(
        [
            "## Main Files To Open",
            "- `report.md`: this top-level summary.",
            f"- `{response_basename}.md`: task-specific markdown output.",
            f"- `{response_basename}.json`: machine-readable response payload.",
        ]
    )
    if design_rows:
        lines.append("- `child_runs/`: per-gene child run folders; each child contains its own ranked files and report.")
    lines.extend(["", "## General Result"])
    report_status = _summary_text(response_payload.get("report_status"))
    if report_status:
        lines.append(f"- Report status: `{report_status}`.")
    lines.append(f"- Completed task outputs included: {len(completed_tasks)}.")
    limitations = response_payload.get("limitations") if isinstance(response_payload.get("limitations"), list) else []
    if limitations:
        lines.append(f"- Limitations reported: {len(limitations)}.")
    if design_rows:
        with_candidates = sum(1 for row in design_rows if row.get("status") == "completed_with_candidates")
        no_candidates = sum(1 for row in design_rows if row.get("status") == "completed_no_candidates")
        total_candidates = sum(int(row.get("candidate_count") or 0) for row in design_rows)
        lines.append(f"- Design child runs summarized: {len(design_rows)}.")
        lines.append(f"- Runs with candidates: {with_candidates}; runs with no candidates: {no_candidates}; total retained candidate rows: {total_candidates}.")
    lines.append("")

    if design_rows:
        lines.extend(
            [
                "## Where Users Should Look To Choose ASOs",
                "- Use this parent report to decide which genes/runs succeeded and which need follow-up.",
                "- For each candidate-producing run, open the child run path below and inspect the recorded ranking, requested constraints, off-target evidence and species coverage.",
                "- Do not choose ASOs from a child run marked `completed_no_candidates`; use its reason to decide whether to rerun with changed constraints.",
                "",
                "## Design Run Status",
            ]
        )
        lines.extend(_summary_design_status_table(design_rows))
        lines.append("")
        lines.extend(_summary_child_design_panels(response_payload, run_dir))
        attention = [row for row in design_rows if row.get("status") != "completed_with_candidates"]
        if attention:
            lines.append("## Runs Needing Attention")
            for row in attention:
                reason = row.get("no_candidate_reason") or (
                    f"{row['candidate_count']} candidate row(s) were retained; inspect the reported evidence limitations."
                    if row.get("candidate_count") else "No retained candidate set was available.")
                lines.append(f"- {row.get('gene') or 'target'}: `{row.get('status')}`. {reason}")
            lines.append("")
    elif completed_tasks:
        lines.append("## Task Outcomes")
        lines.extend(["| task | type | where to look |", "|---|---|---|"])
        for task in completed_tasks[:20]:
            if not isinstance(task, dict):
                continue
            task_id = _summary_text(task.get("task_id") or task.get("label") or "task")
            task_type = _summary_text(task.get("task_type") or "unknown")
            artifacts = task.get("artifacts") if isinstance(task.get("artifacts"), dict) else {}
            best_path = (
                artifacts.get("response_md")
                or artifacts.get("markdown")
                or artifacts.get("json")
                or artifacts.get("response_json")
                or task.get("child_run_dir")
            )
            lines.append(f"| {task_id} | {task_type} | `{_summary_rel_path(best_path, run_dir) or 'see task artifacts'}` |")
        lines.append("")
    if limitations:
        lines.append("## Caveats")
        for item in limitations[:10]:
            lines.append(f"- {_summary_text(item)}")
        lines.append("")
    detail_markdown = _summary_detail_markdown(original_markdown)
    if detail_markdown:
        lines.append("## Detailed Response")
        lines.append(_summary_sanitize_paths(detail_markdown, run_dir))
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _chooser_focused_v2_markdown(
    *,
    run_dir: str,
    markdown_text: str,
    response_payload: Dict[str, Any],
    response_basename: str,
) -> str:
    evaluation_payload = response_payload.get("evaluation_summary") if isinstance(response_payload.get("evaluation_summary"), dict) else {}
    if isinstance(evaluation_payload.get("provided_asos"), list):
        return _provided_aso_summary_markdown(
            payload=evaluation_payload,
            response_basename=response_basename,
            run_dir=run_dir,
            response_payload=response_payload,
        )
    composite = _composite_summary_markdown(
        response_payload=response_payload,
        response_basename=response_basename,
        run_dir=run_dir,
        original_markdown=markdown_text,
    )
    return composite
