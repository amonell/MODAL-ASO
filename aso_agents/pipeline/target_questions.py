"""Resolve caller-supplied coordinates and prepare target clarifications."""

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    clarifications as clarification_rules, design_goals as goal_preparation, programs as program_rules,
    state as run_state,
)
from .runtime import _coerce_exon_label_int, _coerce_positive_int
from aso_agents.goal_contract import canonical_gapmer_programs_exclude_splicing
from aso_agents.species_config import normalize_species
from aso_agents.splicing_agent import OPENSPLICEAI_MODEL_PATH


def _extract_splice_coordinate_spans_from_text(text: str) -> List[Dict[str, Any]]:
    value = str(text or "")
    if not value.strip():
        return []
    spans: List[Dict[str, Any]] = []
    for match in re.finditer(
        r"\b(?:(?P<assembly>hg19|hg38|grch37|grch38)\s+)?"
        r"(?P<chrom>chr[0-9A-Za-z_.]+|[0-9]{1,2}|X|Y|MT|M)"
        r"\s*:\s*(?P<start>\d[\d,]*)\s*[-\u2013\u2014]\s*(?P<end>\d[\d,]*)",
        value,
        flags=re.IGNORECASE,
    ):
        start = _coerce_positive_int(str(match.group("start")).replace(",", ""))
        end = _coerce_positive_int(str(match.group("end")).replace(",", ""))
        chrom = str(match.group("chrom") or "").strip()
        if not chrom or start is None or end is None or start == end:
            continue
        if not chrom.lower().startswith("chr"):
            chrom = f"chr{chrom}"
        entry: Dict[str, Any] = {
            "chrom": chrom,
            "start": min(start, end),
            "end": max(start, end),
        }
        assembly = str(match.group("assembly") or "").strip()
        if assembly:
            entry["assembly"] = assembly
        spans.append(entry)
    return spans


def _strand_from_clarification_text(text: str) -> str:
    value = str(text or "")
    if not value.strip():
        return ""
    match = re.search(
        r"\bstrand\s*[:=]?\s*(?P<strand>[+-](?!\w)|(?:plus|minus|forward|reverse)\b)",
        value,
        flags=re.IGNORECASE,
    )
    if not match:
        match = re.search(r"\((?P<strand>[+-])\)", value)
    if not match:
        match = re.search(r"\b(?P<strand>plus|minus|forward|reverse)\s+strand\b", value, flags=re.IGNORECASE)
    if not match:
        return ""
    strand = str(match.group("strand") or "").strip().lower()
    if strand in {"+", "plus", "forward"}:
        return "+"
    if strand in {"-", "minus", "reverse"}:
        return "-"
    return ""


def _first_splice_objective_from_context(context: Any) -> Dict[str, Any]:
    if not isinstance(context, dict):
        return {}
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else context
    objectives = structured_goal.get("splice_isoform_objectives") if isinstance(structured_goal, dict) else None
    if isinstance(objectives, list):
        for objective in objectives:
            if isinstance(objective, dict):
                return objective
    return {}


def _load_structured_goal_for_clarification_preseed(state: Dict[str, Any]) -> Dict[str, Any]:
    from aso_agents import pipeline_tools as pipeline_api
    run_dir = str(state.get("run_dir") or "").strip()
    if run_dir:
        try:
            context = pipeline_api._load_goal_context_from_run_dir(run_dir)
        except Exception:
            context = {}
        structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
        if structured_goal:
            return structured_goal
    envelope = state.get("request_envelope")
    if isinstance(envelope, dict):
        default_context = envelope.get("default_context") if isinstance(envelope.get("default_context"), dict) else {}
        if default_context:
            return default_context
        for task in envelope.get("tasks") or []:
            if not isinstance(task, dict):
                continue
            task_context = task.get("context")
            if isinstance(task_context, dict):
                nested_goal = task_context.get("structured_goal")
                if isinstance(nested_goal, dict) and nested_goal:
                    return nested_goal
                if task_context:
                    return task_context
    return {}


def _clarification_preseed_transcript_id(
    state: Dict[str, Any],
    answers: List[Dict[str, str]],
    structured_goal: Dict[str, Any],
) -> str:
    from ..clarification_identity import explicit_transcript_choices
    # Questions contain assistant proposals. Exclusion/comparison mentions in
    # answers are evidence, not replacement instructions for a transcript lock.
    choices, unclear = explicit_transcript_choices([a for a in answers if isinstance(a, dict)])
    if choices:
        return choices[0] if len(choices) == 1 and all(
            value.upper() == choices[0].upper() for value in unclear
        ) else ""
    lock = structured_goal.get("transcript_lock") or {}
    if isinstance(lock, dict) and (lock.get("type") == "transcript_id" or lock.get("kind") in {"explicit_id", "reference_accession"}):
        candidate = str(lock.get("value") or "").strip()
        if program_rules._looks_like_direct_isoform_identifier(candidate):
            return candidate if all(value.upper() == candidate.upper() for value in unclear) else ""
    candidates = []
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict):
            continue
        for field in ("transcript_id", "target_transcript_id", "isoform_label"):
            candidate = str(objective.get(field) or "").strip()
            if program_rules._looks_like_direct_isoform_identifier(candidate):
                if candidate not in candidates:
                    candidates.append(candidate)
                break
    # Repeating the established ID does not create a new binding. A different
    # unclassified mention remains with semantic intake instead of being locked.
    return candidates[0] if len(candidates) == 1 and all(
        value.upper() == candidates[0].upper() for value in unclear
    ) else ""


def _clarification_preseed_isoform_label(transcript_id: str, structured_goal: Dict[str, Any]) -> str:
    if not transcript_id:
        return ""
    objective = _first_splice_objective_from_context(structured_goal)
    label = str(objective.get("isoform_label") or "").strip()
    if program_rules._looks_like_direct_isoform_identifier(label) and label.casefold() != transcript_id.casefold():
        return transcript_id
    if label:
        return label
    return str(transcript_id or "").strip()


def _clarification_requested_exon_label(text: str) -> str:
    labels = [
        match.group(1).strip()
        for match in re.finditer(r"\bexon\s+([0-9]+[A-Za-z][A-Za-z0-9_.-]*|[0-9]+)\b", str(text or ""), flags=re.IGNORECASE)
    ]
    for label in labels:
        if re.search(r"[A-Za-z]", label):
            return label
    return labels[0] if labels else ""


def _explicit_splice_target_preseed_from_clarifications(
    state: Dict[str, Any],
    answers: List[Dict[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(answers, list) or not answers:
        return {}
    combined_items = [
        str(item.get("answer") or "").strip()
        for item in answers
        if isinstance(item, dict)
    ]
    combined_text = " ".join(item for item in combined_items if item)
    spans = _extract_splice_coordinate_spans_from_text(combined_text)
    if not spans:
        return {}
    structured_goal = _load_structured_goal_for_clarification_preseed(state)
    authored_text = f"{_user_authored_request_text(state.get('request'))} {combined_text}"
    if not _explicit_splice_coordinate_intent(structured_goal, authored_text):
        return {}
    if _binding_interval_context_without_splice_intent(structured_goal, f"{state.get('request') or ''} {combined_text}"):
        return {}
    transcript_id = _clarification_preseed_transcript_id(state, answers, structured_goal)
    isoform_label = _clarification_preseed_isoform_label(transcript_id, structured_goal)
    strand = _strand_from_clarification_text(combined_text)
    # This preseed captures geometry only. The semantic intake sees the full
    # answer and owns any requested change to biological direction. Omitting a
    # direction here preserves the existing typed target during reconciliation.
    requested_exon = _clarification_requested_exon_label(combined_text)
    evidence_refs = list(
        dict.fromkeys(
            ref
            for item in answers
            for ref in clarification_rules._clarification_evidence_refs(item)
        )
    )

    explicit_targets: List[Dict[str, Any]] = []
    evaluation_targets: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int, int, str]] = set()
    for span in spans:
        chrom = str(span.get("chrom") or "").strip()
        start = _coerce_positive_int(span.get("start"))
        end = _coerce_positive_int(span.get("end"))
        if not chrom or start is None or end is None or start == end:
            continue
        key = (chrom, min(start, end), max(start, end), strand)
        if key in seen:
            continue
        seen.add(key)
        target: Dict[str, Any] = {
            "chrom": chrom,
            "start": min(start, end),
            "end": max(start, end),
            "source": "clarification_answers",
        }
        if strand in {"+", "-"}:
            target["strand"] = strand
            target["strand_source"] = "clarification_answers"
        if transcript_id:
            target["transcript_id"] = transcript_id
        if isoform_label:
            target["isoform_label"] = isoform_label
        if requested_exon:
            target["requested_exon_label"] = requested_exon
            target["label"] = f"exon {requested_exon}"
        if evidence_refs:
            target["evidence_refs"] = list(evidence_refs)
        explicit_targets.append(target)
        eval_target = {
            key_name: deepcopy(target[key_name])
            for key_name in (
                "chrom",
                "start",
                "end",
                "strand",
                "transcript_id",
                "isoform_label",
                "desired_delta",
                "evidence_refs",
            )
            if key_name in target
        }
        eval_target["target_type"] = "explicit_splice_target"
        evaluation_targets.append(eval_target)
    if not explicit_targets:
        return {}

    overlay: Dict[str, Any] = {
        "explicit_splice_targets": explicit_targets,
        "explicit_splice_targets_source": "clarification_answers",
        "evaluation_targets": evaluation_targets,
        "focus_exons_only": True,
    }
    if transcript_id:
        overlay["transcript_lock"] = {
            "type": "transcript_id",
            "value": transcript_id,
            "source": "clarification_answers",
        }
    return {
        "structured_goal_overlay": overlay,
        "evaluation_targets": evaluation_targets,
        "focus_exons_only": True,
    }


def _explicit_splice_coordinate_intent(structured_goal: Any, authored_text: Any) -> bool:
    """Coordinate extraction may enrich an established splice task, not create one.

    Steric chemistry, regulatory sites and coordinates alone do not specify
    splicing. Assistant questions are deliberately excluded from authored_text.
    Ambiguous cases stay with ordinary semantic intake and clarification.
    """
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    if canonical_gapmer_programs_exclude_splicing(goal):
        return False
    programs = [p for p in goal.get("design_programs") or [] if isinstance(p, dict)]
    intents = {str(p.get("intent") or "").strip().lower() for p in [goal, *programs]}
    if "splice_modulation" in intents:
        return True
    if intents & {"binding", "knockdown"}:
        return False
    if any(p.get("run_splice_eval") is True or p.get("run_splice_router") is True
           or goal_preparation._normalized_splice_effect(p.get("desired_effect")) for p in [goal, *programs]):
        return True
    if goal.get("splice_isoform_objectives") or goal.get("splice_objective"):
        return True
    text = str(authored_text or "")
    return bool(re.search(
        r"\b(?:splice[- ](?:switch(?:ing)?|modulat(?:ion|ing))|splicing\s+modulation"
        r"|exon\s+(?:skipping|inclusion|exclusion)"
        r"|(?:increas\w*|decreas\w*|promot\w*|suppress\w*|reduc\w*)"
        r"\s+exon\s+\S+\s+(?:inclusion|skipping|exclusion))\b",
        text, flags=re.IGNORECASE,
    ))


def _binding_interval_context_without_splice_intent(structured_goal: Any, text: Any) -> bool:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    intent = str(goal.get("intent") or "").strip().lower()
    programs = goal.get("design_programs") if isinstance(goal.get("design_programs"), list) else []
    program_binding = any(
        isinstance(program, dict) and str(program.get("intent") or "").strip().lower() == "binding"
        for program in programs
    )
    blob = str(text or "").lower()
    has_binding_language = (
        intent == "binding"
        or program_binding
        or any(token in blob for token in ("target-site", "target site", "binding", "eclip", "mir-", "mirna", "3' utr", "3utr", "utr3"))
    )
    has_splice_language = intent == "splice_modulation" or any(
        token in blob
        for token in ("splice", "splicing", "junction", "donor", "acceptor", "exon skipping", "exon inclusion")
    )
    return bool(has_binding_language and not has_splice_language)


def _merge_design_objective_preseed(existing: Any, addition: Any) -> Dict[str, Any]:
    if not isinstance(addition, dict) or not addition:
        return goal_preparation._normalized_design_objective_preseed(existing)
    merged = deepcopy(existing) if isinstance(existing, dict) else {}
    if not isinstance(merged, dict):
        merged = {}

    def _append_unique_list(container: Dict[str, Any], key: str, values: Any) -> None:
        incoming = values if isinstance(values, list) else [values] if isinstance(values, dict) else []
        if not incoming:
            return
        current = container.get(key)
        current_list = [item for item in current if isinstance(item, dict)] if isinstance(current, list) else []
        seen = {json.dumps(item, ensure_ascii=False, sort_keys=True, default=str) for item in current_list}
        for item in incoming:
            if not isinstance(item, dict):
                continue
            marker = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            if marker in seen:
                continue
            seen.add(marker)
            current_list.append(deepcopy(item))
        container[key] = current_list

    for key, value in addition.items():
        if key == "structured_goal_overlay" and isinstance(value, dict):
            overlay = merged.get("structured_goal_overlay")
            if not isinstance(overlay, dict):
                overlay = {}
            for overlay_key, overlay_value in value.items():
                if overlay_key == "explicit_splice_targets":
                    overlay[overlay_key] = goal_preparation._merge_explicit_splice_target_lists(overlay_value, overlay.get(overlay_key))
                elif overlay_key in {"evaluation_targets", "splice_isoform_objectives"}:
                    _append_unique_list(overlay, overlay_key, overlay_value)
                elif isinstance(overlay_value, dict) and isinstance(overlay.get(overlay_key), dict):
                    nested = deepcopy(overlay.get(overlay_key))
                    nested.update(deepcopy(overlay_value))
                    overlay[overlay_key] = nested
                else:
                    overlay[overlay_key] = deepcopy(overlay_value)
            merged["structured_goal_overlay"] = overlay
        elif key in {"evaluation_targets", "splice_isoform_objectives", "exon_targets"}:
            _append_unique_list(merged, key, value)
        else:
            merged[key] = deepcopy(value)
    return goal_preparation._normalized_design_objective_preseed(merged)


def _preseed_has_explicit_splice_span(preseed: Any) -> bool:
    normalized = goal_preparation._normalized_design_objective_preseed(preseed)
    overlay = normalized.get("structured_goal_overlay") if isinstance(normalized.get("structured_goal_overlay"), dict) else {}
    for field in ("explicit_splice_targets", "evaluation_targets"):
        raw = overlay.get(field) or normalized.get(field)
        items = raw if isinstance(raw, list) else [raw] if isinstance(raw, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            chrom = str(item.get("chrom") or "").strip()
            start = _coerce_positive_int(item.get("start"))
            end = _coerce_positive_int(item.get("end"))
            if chrom and start is not None and end is not None and start != end:
                return True
    return False


def _structured_goal_has_explicit_splice_span(structured_goal: Any) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    for field in ("explicit_splice_targets", "evaluation_targets"):
        raw = structured_goal.get(field)
        items = raw if isinstance(raw, list) else [raw] if isinstance(raw, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            chrom = str(item.get("chrom") or "").strip()
            start = _coerce_positive_int(item.get("start"))
            end = _coerce_positive_int(item.get("end"))
            if chrom and start is not None and end is not None and start != end:
                return True
    return False


def _nonstandard_splice_exon_labels_from_text(text: str) -> List[str]:
    labels: List[str] = []
    seen: Set[str] = set()
    for match in re.finditer(r"\bexon\s+([0-9]+[A-Za-z][A-Za-z0-9_.-]*)\b", str(text or ""), flags=re.IGNORECASE):
        label = match.group(1).strip()
        key = label.lower()
        if label and key not in seen:
            seen.add(key)
            labels.append(label)
    return labels


def _nonstandard_splice_exon_labels_from_goal(structured_goal: Any) -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    labels: List[str] = []
    seen: Set[str] = set()

    def _add(value: Any) -> None:
        values = value if isinstance(value, list) else [value]
        for item in values:
            text = str(item or "").strip()
            if not text or not re.search(r"\d", text) or not re.search(r"[A-Za-z]", text):
                continue
            embedded = _nonstandard_splice_exon_labels_from_text(text)
            if embedded:
                for label in embedded:
                    key = label.lower()
                    if key not in seen:
                        seen.add(key)
                        labels.append(label)
                continue
            if not re.fullmatch(r"[A-Za-z]*\d+[A-Za-z][A-Za-z0-9_.-]*", text, flags=re.IGNORECASE):
                continue
            if re.fullmatch(r"(?:exon\s*)?\d+", text, flags=re.IGNORECASE):
                continue
            key = text.lower()
            if key not in seen:
                seen.add(key)
                labels.append(text)

    for field in ("exon_label", "exon_labels"):
        _add(structured_goal.get(field))
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if isinstance(objective, dict):
            for field in ("exon_label", "exon_labels"):
                _add(objective.get(field))
    for program in structured_goal.get("design_programs") or []:
        if isinstance(program, dict):
            for field in ("exon_label", "exon_labels"):
                _add(program.get(field))
    return labels


def _user_authored_request_text(raw_text: Any) -> str:
    text = str(raw_text or "")
    if not text.strip():
        return ""
    original_match = re.search(
        r"Original user request:\s*(?P<request>.*?)(?:\n\s*\nScoped design task:|\n\s*\nTask-local structured goal:|\n\s*\nRun only this one design request\.|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if original_match:
        return str(original_match.group("request") or "").strip()
    # A child design prompt is composed by the workflow. Its task JSON and
    # upstream result summaries can contain inferred reference coordinates,
    # but those fields are not user-authored target declarations. When the
    # original request was intentionally omitted to isolate a sibling task,
    # only separately recorded clarification answers are trusted as user text.
    if (
        text.startswith("Create a scoped ASO design run for exactly one task from a larger user request.")
        and "\nScoped design task:\n" in text
    ):
        return ""
    return text.strip()


def _embedded_parent_clarification_text(raw_text: Any) -> str:
    text = str(raw_text or "")
    if not text.strip():
        return ""
    match = re.search(
        r"Parent-level clarification history \(authoritative inherited inputs\):\s*"
        r"(?P<history>.*?)(?:\nApply every relevant answer|\n\s*\nRun only this one design request\.|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return str(match.group("history") or "").strip() if match else ""


def _clarification_answers_only_text(rendered_history: Any) -> str:
    text = str(rendered_history or "")
    if not text.strip():
        return ""
    answers: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^(?:A|Answer)\s*[:.)-]\s*(?P<answer>.+)$", stripped, flags=re.IGNORECASE)
        if match:
            answers.append(str(match.group("answer") or "").strip())
    return " ".join(answer for answer in answers if answer)


def _request_text_with_clarification_history(
    state: Dict[str, Any],
    *,
    user_authored_only: bool = False,
    include_questions: bool = True,
) -> str:
    raw_request = str(state.get("request") or "")
    parts = [_user_authored_request_text(raw_request) if user_authored_only else raw_request]
    embedded_history = _embedded_parent_clarification_text(raw_request)
    if embedded_history:
        parts.append(embedded_history if include_questions else _clarification_answers_only_text(embedded_history))
    for item in clarification_rules._clarification_qa_history(state):
        if include_questions:
            parts.append(item["question"])
        parts.append(item["answer"])
    return " ".join(part for part in parts if part)


def _request_coordinate_preseed_if_available(
    state: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> Dict[str, Any]:
    if _structured_goal_has_explicit_splice_span(structured_goal) or _preseed_has_explicit_splice_span(state.get("design_objective_preseed")):
        return {}
    context_text = _request_text_with_clarification_history(
        state, user_authored_only=True, include_questions=False,
    )
    if (
        goal_preparation._structured_goal_is_binding_interval_context(structured_goal, context_text)
        or _binding_interval_context_without_splice_intent(structured_goal, context_text)
    ):
        return {}
    if not _extract_splice_coordinate_spans_from_text(context_text):
        return {}
    probe_state = dict(state)
    if structured_goal:
        probe_state["request_envelope"] = {"default_context": deepcopy(structured_goal)}
    return _explicit_splice_target_preseed_from_clarifications(
        probe_state,
        [{"question": "Original request and clarification history", "answer": context_text}],
    )


def _request_text_defines_distinct_target_sites(text: Any) -> bool:
    request_text = str(text or "").lower()
    if not request_text.strip():
        return False
    if re.search(r"\bchr(?:[0-9xy]+|m)[:]\d+[-:]\d+", request_text, flags=re.IGNORECASE):
        return True
    if any(token in request_text for token in ("iss-n1", "issn1", "motif", "seed window", "eclip", "rbp", "mir-", "mirna")):
        return True
    site_tokens = [
        token
        for token in ("acceptor", "donor", "3' splice", "5' splice", "junction", "intron", "exon body", "splice-site", "splice site")
        if token in request_text
    ]
    return len(site_tokens) >= 2


def _structured_goal_defines_distinct_target_sites(structured_goal: Any) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    for field in ("explicit_splice_targets", "evaluation_targets", "target_features"):
        value = structured_goal.get(field)
        if isinstance(value, list) and value:
            return True
        if isinstance(value, dict) and value:
            return True
    programs = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []
    for program in programs:
        if not isinstance(program, dict):
            continue
        for field in ("candidate_sites", "routing_candidate_sites", "anchor_sites", "target_features"):
            value = program.get(field)
            if isinstance(value, list) and len([item for item in value if str(item).strip()]) >= 2:
                return True
    constraints = structured_goal.get("region_constraints")
    constraint_items = constraints if isinstance(constraints, list) else [constraints] if isinstance(constraints, dict) else []
    concrete_count = 0
    for constraint in constraint_items:
        if not isinstance(constraint, dict):
            continue
        source_type = str(constraint.get("source_type") or constraint.get("type") or "").strip().lower()
        has_interval = any(
            constraint.get(key) not in (None, "", [], {})
            for key in ("chrom", "start", "end", "bed_intervals", "intervals_bed0_half_open", "genomic_intervals")
        )
        has_motif = any(
            constraint.get(key) not in (None, "", [], {})
            for key in ("motif", "motif_name", "site_name", "rbp", "mirna", "feature_name")
        )
        if has_interval or has_motif or source_type in {"acceptor", "donor", "splice_site", "motif", "regulatory_motif"}:
            concrete_count += 1
    return concrete_count >= 1


def _per_site_targeting_clarification_questions(state: Dict[str, Any], structured_goal: Dict[str, Any]) -> List[str]:
    raw_request = str(state.get("request") or "")
    if not re.search(r"\bper[-\s]?site\b", raw_request, flags=re.IGNORECASE):
        return []
    request_text = _request_text_with_clarification_history(
        state,
        user_authored_only=True,
        include_questions=False,
    )
    if _request_text_defines_distinct_target_sites(request_text):
        return []
    if _structured_goal_defines_distinct_target_sites(structured_goal):
        return []
    return [
        "What should count as distinct target sites for the requested per-site ASO count? Name the sites or site classes, such as acceptor junction, donor junction, intronic silencer/enhancer motif, exon body, or explicit genomic intervals.",
        "For each site, what targeting window should be used? For example, specify a fixed window around each splice junction, exact motif coordinates plus padding, exon-only tiling, or exon plus adjacent intronic flanks.",
        "Are ASOs allowed to bind intronic pre-mRNA sequence, or should candidates be restricted to exonic sequence only?",
    ]


def _apply_candidate_count_from_request_text_to_goal(
    state: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> bool:
    from aso_agents import pipeline_tools as pipeline_api
    if not isinstance(structured_goal, dict):
        return False
    audit = final_payload.get("request_obligation_audit")
    if isinstance(audit, dict) and audit.get("status") == "accepted":
        # The audit already applied the quoted counts to the canonical goal.
        # Rereading an earlier instruction can undo the user's correction.
        if any(isinstance(audit.get(key), dict)
               for key in ("candidate_count", "per_site_count")):
            return False
    if structured_goal.get("candidate_role_selection") is not None:
        # Ordered role quotas have already been compiled with their scope.
        # A legacy prose count matcher cannot reinterpret them as per-site or
        # global bounds; retain the independently audited typed count fields.
        return False
    request_text = _request_text_with_clarification_history(
        state,
        user_authored_only=True,
        include_questions=False,
    )
    count, scope, kind = pipeline_api._candidate_count_bound_from_text(request_text)
    if not count or not scope:
        return False

    changed = False

    def set_if_missing_or_different(mapping: Dict[str, Any], key: str, value: int) -> None:
        nonlocal changed
        if _coerce_positive_int(mapping.get(key)) == value:
            return
        mapping[key] = int(value)
        changed = True

    if scope == "per_site":
        if kind != "minimum":
            set_if_missing_or_different(structured_goal, "candidate_limit_per_site", count)
        if kind != "maximum":
            set_if_missing_or_different(structured_goal, "min_asos_per_site", count)
        programs = structured_goal.get("design_programs")
        if isinstance(programs, list):
            for program in programs:
                if not isinstance(program, dict):
                    continue
                if str(program.get("modality") or "").strip().lower() != "steric":
                    continue
                if (kind != "minimum" and _site_program_has_scope(program)
                        and _coerce_positive_int(program.get("candidate_limit")) != count):
                    program["candidate_limit"] = int(count)
                    changed = True
    elif scope == "global":
        if kind != "minimum":
            set_if_missing_or_different(structured_goal, "candidate_limit", count)
        if kind != "maximum":
            set_if_missing_or_different(structured_goal, "candidate_minimum", count)

    if changed:
        final_payload["structured_goal"] = structured_goal
        for key in ("candidate_limit", "candidate_minimum", "candidate_limit_per_site", "min_asos_per_site"):
            if key in structured_goal:
                final_payload[key] = deepcopy(structured_goal[key])
        if isinstance(structured_goal.get("design_programs"), list):
            final_payload["design_programs"] = deepcopy(structured_goal["design_programs"])
    return changed


def _first_standard_exon_label_from_text_or_goal(text: str, structured_goal: Dict[str, Any]) -> Optional[int]:
    for match in re.finditer(r"\bexon\s*([0-9]+)\b", text, flags=re.IGNORECASE):
        try:
            return int(match.group(1))
        except Exception:
            pass
    for value in (
        structured_goal.get("exon_label"),
        structured_goal.get("target_exon"),
        structured_goal.get("exon_number"),
    ):
        try:
            if value not in (None, "", [], {}):
                return int(str(value).strip().replace("exon", "").strip())
        except Exception:
            pass
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict):
            continue
        for key in ("exon_label", "target_exon", "exon_number"):
            parsed = _coerce_exon_label_int(objective.get(key))
            if parsed is not None:
                return parsed
    return None


def _exon_numbering_transcript_from_text_or_goal(text: str, structured_goal: Dict[str, Any]) -> str:
    match = re.search(
        r"\b(ENST\d+(?:\.\d+)?)\b[^.;]{0,80}\bexon\s+numbering\b",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        match = re.search(
            r"\buse\s+(?P<tx>ENST\d+(?:\.\d+)?)\b[^.;]{0,120}\bfor\s+exon\s+numbering\b",
            text,
            flags=re.IGNORECASE,
        )
    if match:
        return str(match.group("tx") if "tx" in match.groupdict() else match.group(1)).strip()
    for key in (
        "exon_numbering_reference_transcript_id",
        "exon_numbering_transcript_id",
        "reference_transcript_id",
        "transcript_id",
    ):
        value = str(structured_goal.get(key) or "").strip()
        if re.match(r"^ENST\d+(?:\.\d+)?$", value, flags=re.IGNORECASE):
            return value
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if not isinstance(objective, dict):
            continue
        if str(objective.get("conversion_role") or "").strip().lower() == "to":
            value = str(objective.get("transcript_id") or "").strip()
            if re.match(r"^ENST\d+(?:\.\d+)?$", value, flags=re.IGNORECASE):
                return value
    return ""


def _site_program_has_scope(program: Dict[str, Any]) -> bool:
    if not isinstance(program, dict):
        return False
    for key in (
        "region_constraints",
        "region_rows",
        "explicit_splice_targets",
        "candidate_sites",
        "routing_candidate_sites",
        "anchor_sites",
    ):
        value = program.get(key)
        if isinstance(value, list) and value:
            return True
        if isinstance(value, dict) and value:
            return True
    return False


def _splice_relative_program_spec(
    *,
    exon_label: int,
    transcript_id: str,
    site: str,
    rel_start: int,
    rel_end: int,
    label: str,
    candidate_limit: Optional[int],
    target_context: str,
    overlap_requirement: str = "full_containment",
    feature_name: str = "",
) -> Dict[str, Any]:
    from aso_agents import pipeline_tools as pipeline_api
    safe = pipeline_api._slugify_job_id(label, "steric_site").replace("steric_site_", "", 1)
    window: Dict[str, Any] = {
        "exon_label": int(exon_label),
        "anchor_site": site,
        "relative_start_nt": int(rel_start),
        "relative_end_nt": int(rel_end),
    }
    if transcript_id:
        window["reference_transcript_id"] = transcript_id
    if feature_name:
        window["feature_name"] = feature_name
    constraint = {
        "constraint_id": f"{safe}_relative_window",
        "label": label,
        "source_type": "splice_relative_window",
        "operator": "union",
        "aso_overlap_requirement": overlap_requirement,
        "splice_relative_window": window,
    }
    program: Dict[str, Any] = {
        "program_id": f"steric_{safe}",
        "label": label,
        "modality": "steric",
        "intent": "splice_modulation",
        "targeting_policy": "explicit_user_site_window",
        "focus_exons_only": False,
        "exon_label": int(exon_label),
        "site_kind": site,
        "region_constraints": [constraint],
    }
    if candidate_limit:
        program["candidate_limit"] = int(candidate_limit)
    if target_context:
        program["target_context"] = target_context
    return program


def _request_splice_relative_window_programs_from_text(
    text: Any,
    structured_goal: Dict[str, Any],
) -> List[Dict[str, Any]]:
    from aso_agents import pipeline_tools as pipeline_api
    request_text = str(text or "")
    if not request_text.strip() or not isinstance(structured_goal, dict):
        return []
    lowered = request_text.lower()
    if not any(token in lowered for token in ("acceptor", "donor", "splice", "intron", "exon")):
        return []
    exon_label = _first_standard_exon_label_from_text_or_goal(request_text, structured_goal)
    if exon_label is None:
        return []
    transcript_id = _exon_numbering_transcript_from_text_or_goal(request_text, structured_goal)
    candidate_limit = _coerce_positive_int(
        structured_goal.get("per_site_candidate_limit")
        or structured_goal.get("candidate_limit_per_site")
        or structured_goal.get("min_asos_per_site")
        or structured_goal.get("candidate_limit")
        or structured_goal.get("num_asos")
    )
    expression_settings = (
        structured_goal.get("off_target_expression")
        if isinstance(structured_goal.get("off_target_expression"), dict)
        else {}
    )
    target_context = str(
        structured_goal.get("target_context")
        or expression_settings.get("target_context")
        or ""
    ).strip()

    programs: List[Dict[str, Any]] = []
    acceptor_match = re.search(
        r"(?P<up>\d+)\s*(?:nt|bp)?\s+upstream(?:\s+in\s+intron)?(?:.*?)first\s+(?P<down>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon",
        request_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    acceptor_downstream_relative = False
    if not acceptor_match:
        acceptor_match = re.search(
            r"(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?acceptor(?:.*?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream\s+of\s+(?:the\s+)?acceptor",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        acceptor_downstream_relative = bool(acceptor_match)
    if not acceptor_match:
        acceptor_match = re.search(
            r"\bacceptor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if not acceptor_match:
        acceptor_match = re.search(
            r"\bacceptor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:start|acceptor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+(?:into|within|inside)\s+(?:the\s+)?(?:exon\b|exon\s+[0-9]+)",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    if "acceptor" in lowered and acceptor_match:
        up = int(acceptor_match.group("up"))
        down = int(acceptor_match.group("down"))
        programs.append(
            _splice_relative_program_spec(
                exon_label=exon_label,
                transcript_id=transcript_id,
                site="acceptor",
                rel_start=-up,
                rel_end=down if acceptor_downstream_relative else down - 1,
                label=f"exon{exon_label}_acceptor_window",
                candidate_limit=candidate_limit,
                target_context=target_context,
                overlap_requirement="full_containment",
            )
        )

    donor_match = re.search(
        r"last\s+(?P<up>\d+)\s*(?:nt|bp)?\s+(?:of\s+)?exon(?:.*?)"
        r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream(?:\s+into\s+intron|\s+in\s+intron)?",
        request_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    donor_upstream_relative = False
    if not donor_match:
        donor_match = re.search(
            r"(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?donor(?:.*?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream\s+of\s+(?:the\s+)?donor",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        donor_upstream_relative = bool(donor_match)
    donor_exon_end_relative = False
    if not donor_match:
        donor_match = re.search(
            r"\bdonor\b[^.;]{0,180}?\bfrom\s+(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)\bthrough\s+"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        donor_exon_end_relative = bool(donor_match)
    if not donor_match:
        donor_match = re.search(
            r"\bdonor\b[^.;]{0,180}?(?P<up>\d+)\s*(?:nt|bp)?\s+upstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?(?:end|donor)(?:[^.;]{0,120}?)"
            r"(?P<down>\d+)\s*(?:nt|bp)?\s+downstream",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        donor_exon_end_relative = bool(donor_match)
    if "donor" in lowered and donor_match:
        up = int(donor_match.group("up"))
        down = int(donor_match.group("down"))
        programs.append(
            _splice_relative_program_spec(
                exon_label=exon_label,
                transcript_id=transcript_id,
                site="donor",
                rel_start=-(up - 1) if donor_exon_end_relative else -up if donor_upstream_relative else -(up - 1),
                rel_end=down,
                label=f"exon{exon_label}_donor_window",
                candidate_limit=candidate_limit,
                target_context=target_context,
                overlap_requirement="full_containment",
            )
        )

    donor_plus = re.search(
        r"donor(?:[-\s]*proximal)?\s*\+?\s*(?P<start>\d+)\s*(?:\.{2,}|to|-)\s*\+?\s*(?P<end>\d+)",
        request_text,
        flags=re.IGNORECASE,
    )
    if not donor_plus:
        donor_plus = re.search(
            r"(?:iss[-\s]?n1|silencer|enhancer|motif)[^.;]{0,180}?(?:from\s+)?\+?(?P<start>\d+)\s*"
            r"(?:\.{2,}|to|-)\s*\+?(?P<end>\d+)\s*(?:nt|bp)?\s+downstream\s+of\s+(?:the\s+)?"
            r"(?:exon\s+[0-9]+(?:\s+\w+)?\s+)?donor",
            request_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    named_feature = ""
    feature_candidates: List[str] = []
    for pattern in (
        r"\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b[^.;]{0,100}\b(?:motif|silencer|enhancer)\b",
        r"\b(?:motif|silencer|enhancer)\b[^.;]{0,100}\b([A-Za-z][A-Za-z0-9]*-[A-Za-z0-9-]+)\b",
    ):
        for feature_match in re.finditer(pattern, request_text, flags=re.IGNORECASE):
            feature_candidates.append(str(feature_match.group(1) or "").strip())
    ignored_feature_names = {
        "per-site",
        "splice-site",
        "exon-only",
        "donor-proximal",
        "acceptor-proximal",
        "full-length",
    }
    feature_candidates = [
        item
        for item in feature_candidates
        if item and item.lower() not in ignored_feature_names
    ]
    if feature_candidates:
        feature_candidates.sort(
            key=lambda item: (
                not bool(re.search(r"\d", item)),
                item.lower(),
            )
        )
        named_feature = feature_candidates[0]
    elif any(token in lowered for token in ("motif", "silencer", "enhancer", "regulatory")):
        named_feature = "named_regulatory_site"
    if donor_plus and named_feature:
        start = int(donor_plus.group("start"))
        end = int(donor_plus.group("end"))
        programs.append(
            _splice_relative_program_spec(
                exon_label=exon_label,
                transcript_id=transcript_id,
                site="donor",
                rel_start=min(start, end),
                rel_end=max(start, end),
                label=f"exon{exon_label}_{pipeline_api._slugify_job_id(named_feature, 'feature').replace('feature_', '', 1)}_window",
                candidate_limit=candidate_limit,
                target_context=target_context,
                overlap_requirement="any_overlap",
                feature_name=named_feature,
            )
        )

    deduped: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for program in programs:
        constraint = (program.get("region_constraints") or [{}])[0]
        window = constraint.get("splice_relative_window") if isinstance(constraint, dict) else {}
        key = json.dumps(
            {
                "site": window.get("anchor_site"),
                "exon": window.get("exon_label"),
                "start": window.get("relative_start_nt"),
                "end": window.get("relative_end_nt"),
                "feature": window.get("feature_name"),
            },
            sort_keys=True,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(program)
    return deduped


def _apply_request_splice_relative_window_programs(
    state: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> bool:
    # A canonical, evidence-backed region is authoritative. The legacy prose
    # compatibility path must not create a second interpretation of its window,
    # rename its feature or change its containment rule after schema repair.
    programs = structured_goal.get("design_programs") or []
    if any(
        isinstance(constraint, dict) and (
            isinstance(constraint.get("splice_relative_window"), dict)
            or (constraint.get("source_type") == "explicit_rows" and constraint.get("rows"))
        )
        for program in programs if isinstance(program, dict)
        for constraint in program.get("region_constraints") or []
    ):
        return False
    request_text = _request_text_with_clarification_history(
        state,
        user_authored_only=True,
        include_questions=False,
    )
    derived_programs = _request_splice_relative_window_programs_from_text(request_text, structured_goal)
    if not derived_programs:
        return False
    existing = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []
    existing_steric = [program for program in existing if isinstance(program, dict) and program_rules._program_modality(program) == "steric"]
    scoped_steric = [program for program in existing_steric if _site_program_has_scope(program)]
    non_steric = [program for program in existing if not (isinstance(program, dict) and program_rules._program_modality(program) == "steric")]

    def _window_key(program: Dict[str, Any]) -> str:
        constraints = program.get("region_constraints") if isinstance(program.get("region_constraints"), list) else []
        for constraint in constraints:
            if not isinstance(constraint, dict):
                continue
            window = constraint.get("splice_relative_window") if isinstance(constraint.get("splice_relative_window"), dict) else {}
            if window:
                return json.dumps(
                    {
                        "site": window.get("anchor_site"),
                        "exon": window.get("exon_label"),
                        "start": window.get("relative_start_nt"),
                        "end": window.get("relative_end_nt"),
                        "feature": window.get("feature_name"),
                    },
                    sort_keys=True,
                )
        return ""

    window_scoped_steric = [program for program in scoped_steric if _window_key(program)]
    existing_keys = {_window_key(program) for program in window_scoped_steric}
    existing_keys.discard("")
    additions = [program for program in derived_programs if _window_key(program) not in existing_keys]
    if not additions and window_scoped_steric:
        return False
    if window_scoped_steric:
        updated = non_steric + window_scoped_steric + additions
    else:
        updated = non_steric + derived_programs
    if updated == existing:
        return False
    structured_goal["design_programs"] = updated
    final_payload["design_programs"] = deepcopy(updated)
    final_payload["structured_goal"] = structured_goal
    superseded_region_constraints = structured_goal.pop("region_constraints", None)
    superseded_motif_tiling = structured_goal.pop("motif_tiling", None)
    final_payload.pop("region_constraints", None)
    final_payload.pop("motif_tiling", None)
    if superseded_region_constraints not in (None, "", [], {}):
        structured_goal["superseded_per_site_region_constraints"] = deepcopy(superseded_region_constraints)
        final_payload["superseded_per_site_region_constraints"] = deepcopy(superseded_region_constraints)
    if superseded_motif_tiling not in (None, "", [], {}):
        structured_goal["superseded_per_site_motif_tiling"] = deepcopy(superseded_motif_tiling)
        final_payload["superseded_per_site_motif_tiling"] = deepcopy(superseded_motif_tiling)
    final_payload["structured_goal"] = structured_goal
    structured_goal["per_site_window_program_preseed"] = {
        "status": "applied",
        "program_count": len(derived_programs),
        "source": "request_and_clarification_history",
    }
    final_payload["per_site_window_program_preseed"] = deepcopy(structured_goal["per_site_window_program_preseed"])
    if any(
        isinstance((program.get("region_constraints") or [{}])[0], dict)
        and (
            ((program.get("region_constraints") or [{}])[0].get("splice_relative_window") or {}).get("relative_start_nt", 0) < 0
            or ((program.get("region_constraints") or [{}])[0].get("splice_relative_window") or {}).get("relative_end_nt", 0) > 0
        )
        for program in updated
        if isinstance(program, dict)
    ):
        structured_goal["allow_intronic_binding"] = True
        final_payload["allow_intronic_binding"] = True
    return True


def _nonstandard_splice_coordinate_clarification_payload(
    state: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return None
    intent = str(structured_goal.get("intent") or "").strip().lower()
    context_blob = json.dumps(structured_goal, ensure_ascii=False, default=str).lower()
    request_context = _request_text_with_clarification_history(state)
    if intent != "splice_modulation" and "splice" not in context_blob and "splice" not in request_context.lower():
        return None
    if (
        _structured_goal_has_explicit_splice_span(structured_goal)
        or _preseed_has_explicit_splice_span(state.get("design_objective_preseed"))
        or _extract_splice_coordinate_spans_from_text(request_context)
    ):
        return None
    labels = _nonstandard_splice_exon_labels_from_text(request_context)
    for label in _nonstandard_splice_exon_labels_from_goal(structured_goal):
        if label.lower() not in {item.lower() for item in labels}:
            labels.append(label)
    if not labels:
        return None
    label_text = ", ".join(labels[:4])
    return {
        "questions": [
            (
                f"Please provide exact genomic coordinates and strand for {label_text} "
                "(for example, hg38 chr:start-end, strand +/-), or confirm the standard transcript exon number to use."
            )
        ],
        "reason": "nonstandard_splice_exon_coordinates_missing",
        "clarification_kind": "goal_intake",
        "restart_stage": "intake",
        "context": (
            f"The request names non-standard exon label(s): {label_text}. "
            "These cannot be mapped safely from transcript exon numbers alone."
        ),
        "why_this_matters": "Using the numeric part alone can route ASOs to the wrong splice junctions.",
        "recommendation": "Provide the exact genomic span and strand for the non-standard exon or junction.",
    }


def _parse_reference_provisioning_decision(state: Dict[str, Any], preflight: Dict[str, Any]) -> Dict[str, Any]:
    from aso_agents.reference_decisions import provisioning_decision
    return provisioning_decision(state, preflight)


def _register_openspliceai_model(species_key: str, model_path: str) -> Dict[str, Any]:
    path = Path(model_path).expanduser()
    if not path.exists():
        return {"error": f"openspliceai_model_path_not_found:{path}"}
    registry_path = Path(OPENSPLICEAI_MODEL_PATH).parent / "model_registry.json"
    registry: Dict[str, Any] = {}
    if registry_path.exists():
        try:
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                registry = payload
        except Exception:
            registry = {}
    registry[normalize_species(species_key)] = {
        "model_path": str(path.resolve()),
        "source": "user_clarification",
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "registered", "species": normalize_species(species_key), "registry_path": str(registry_path)}


def _prepare_reference_download_request(
    state: Dict[str, Any],
    preflight: Dict[str, Any],
    decision: Dict[str, Any],
) -> Dict[str, Any]:
    species = [str(item) for item in (preflight.get("downloadable_species") or []) if str(item).strip()]
    download_dir = str(decision.get("download_dir") or "").strip()
    if not species:
        return {"error": "no_downloadable_species"}
    return {
        "status": "pending",
        "species": species,
        "download_dir": download_dir,
        "download_default_dirs": deepcopy(preflight.get("download_default_dirs") or {}),
        "answer": str(decision.get("answer") or "").strip(),
        "requested_at": run_state._timestamp(),
    }
