"""Prepare objective context and reconcile explicit targets."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    artifacts as file_inventory, stage as stage_control, state as run_state,
    task_graph as task_dependencies,
)
from .runtime import _coerce_bool, _coerce_exon_label_int, _coerce_standard_exon_constraint_label
from aso_agents.objective_roles import explicit_biological_role


def _normalize_eval_site_kind(value: Any) -> Optional[str]:
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text in {"splice", "splicing", "splice_site", "junction", "region", "exon", "intron"}:
        return None
    if "accept" in text or text in {"3ss", "three_prime_splice_site", "3_prime_splice_site"}:
        return "acceptor"
    if "don" in text or text in {"5ss", "five_prime_splice_site", "5_prime_splice_site"}:
        return "donor"
    return text


def _stringify_request_context(value: Any) -> Optional[str]:
    if value in (None, "", [], {}):
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    if isinstance(value, dict):
        bits: List[str] = []
        for key, raw in value.items():
            rendered = _stringify_request_context(raw)
            if not rendered:
                continue
            label = str(key or "").strip().replace("_", " ")
            bits.append(f"{label}: {rendered}" if label else rendered)
        if bits:
            return "; ".join(bits)
    if isinstance(value, list):
        bits = [rendered for rendered in (_stringify_request_context(item) for item in value) if rendered]
        if bits:
            return "; ".join(bits)
    text = str(value).strip()
    return text or None


def _transcript_entry_strand_char(transcript_entry: Dict[str, Any]) -> str:
    raw = transcript_entry.get("strand")
    if raw is None and isinstance(transcript_entry.get("metadata"), dict):
        raw = transcript_entry["metadata"].get("strand")
    text = str(raw or "").strip()
    return "-" if text in {"-", "-1"} else "+"


def _transcript_entry_exons(transcript_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    exons_tx = transcript_entry.get("exons_tx") if isinstance(transcript_entry.get("exons_tx"), list) else []

    def _sort_key(exon: Dict[str, Any]) -> Tuple[int, int]:
        try:
            return (int(exon.get("index")), 0)
        except Exception:
            pass
        try:
            start = int(exon.get("start"))
            end = int(exon.get("end"))
            return (min(start, end), 1)
        except Exception:
            return (10**12, 2)

    return [dict(exon) for exon in sorted((exon for exon in exons_tx if isinstance(exon, dict)), key=_sort_key)]


def _transcript_locus_descriptor(
    transcript_entry: Dict[str, Any],
    *,
    isoform_label: Optional[str] = None,
) -> Dict[str, Any]:
    if not isinstance(transcript_entry, dict):
        return {}
    exons = _transcript_entry_exons(transcript_entry)
    if not exons:
        return {}
    coords: List[int] = []
    chrom = str(
        transcript_entry.get("chrom")
        or transcript_entry.get("seq_region_name")
        or transcript_entry.get("metadata", {}).get("seq_region_name")
        or exons[0].get("seq_region_name")
        or ""
    ).strip()
    for exon in exons:
        try:
            coords.extend([int(exon.get("start")), int(exon.get("end"))])
        except Exception:
            continue
    if not coords or not chrom:
        return {}
    locus_start = min(coords)
    locus_end = max(coords)
    if locus_end < locus_start:
        locus_start, locus_end = locus_end, locus_start
    transcript_id = str(
        transcript_entry.get("transcript_id")
        or transcript_entry.get("id")
        or transcript_entry.get("metadata", {}).get("id")
        or isoform_label
        or ""
    ).strip()
    return {
        "isoform_label": str(isoform_label or transcript_id or "").strip() or None,
        "transcript_id": transcript_id or None,
        "chrom": chrom,
        "strand": _transcript_entry_strand_char(transcript_entry),
        "locus_start": int(locus_start),
        "locus_end": int(locus_end),
        "locus_length": int(locus_end - locus_start + 1),
        "exons": exons,
    }


def _normalize_evaluation_targets(value: Any) -> List[Dict[str, Any]]:
    items = value if isinstance(value, list) else [value] if isinstance(value, dict) else []
    normalized: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        target: Dict[str, Any] = {}
        for field in (
            "label",
            "gene_symbol",
            "transcript_id",
            "isoform_label",
            "desired_delta",
            "desired_effect",
            "desired_splice_effect",
            "target_type",
            "objective_type",
            "chrom",
            "strand",
            "coordinate_system",
            "exon_numbering_reference_transcript_id",
            "exon_numbering_transcript_id",
            "reference_transcript_id",
        ):
            text = str(item.get(field) or "").strip()
            if text:
                target[field] = text
        site_kind = _normalize_eval_site_kind(item.get("site_kind"))
        if site_kind:
            target["site_kind"] = site_kind
        raw_exon_label = item.get("exon_label")
        parsed_exon_label = _coerce_exon_label_int(raw_exon_label)
        if parsed_exon_label is not None:
            target["exon_label"] = parsed_exon_label
        elif isinstance(raw_exon_label, str) and raw_exon_label.strip():
            # Named features remain intact; a length or a custom label is not
            # an exon ordinal and must not be silently converted into one.
            target["exon_label"] = raw_exon_label.strip()
        for field in ("start", "end", "position", "exon_index"):
            raw = item.get(field)
            try:
                if raw is not None and str(raw).strip():
                    target[field] = int(raw)
            except Exception:
                continue
        window = item.get("splice_relative_window")
        if isinstance(window, dict):
            # This is a separate coordinate frame, not an absolute start/end pair.
            target["splice_relative_window"] = deepcopy(window)
        if target:
            normalized.append(target)
    return normalized


def _normalized_splice_effect(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if text in {
        "skip",
        "skipping",
        "skipped",
        "exclude",
        "excluded",
        "exclusion",
        "decrease_inclusion",
        "decrease_exon_inclusion",
        "reduce_inclusion",
        "reduce_exon_inclusion",
        "increase_skipping",
        "promote_skipping",
        "exon_skipping",
    }:
        return "skipping"
    if text in {
        "include",
        "included",
        "inclusion",
        "retain",
        "retained",
        "retention",
        "increase_inclusion",
        "increase_exon_inclusion",
        "promote_inclusion",
        "exon_inclusion",
    }:
        return "inclusion"
    return ""


def _merge_ordered_exon_target(
    ordered_targets: List[Dict[str, Any]],
    target_index: Dict[int, int],
    exon_label: Any,
    desired_effect: Any = None,
) -> None:
    exon_int = _coerce_exon_label_int(exon_label)
    if exon_int is None:
        return
    effect = _normalized_splice_effect(desired_effect)
    existing_idx = target_index.get(exon_int)
    if existing_idx is None:
        entry: Dict[str, Any] = {"exon_label": exon_int}
        if effect:
            entry["desired_effect"] = effect
        target_index[exon_int] = len(ordered_targets)
        ordered_targets.append(entry)
        return
    existing = ordered_targets[existing_idx]
    existing_effect = _normalized_splice_effect(existing.get("desired_effect"))
    if not existing_effect and effect:
        existing["desired_effect"] = effect
    elif existing_effect and effect and existing_effect != effect:
        existing.pop("desired_effect", None)


def _collect_structured_exon_targets(
    structured_goal: Any,
    task_context: Any = None,
) -> List[Dict[str, Any]]:
    ordered_targets: List[Dict[str, Any]] = []
    target_index: Dict[int, int] = {}

    def _region_constraint_exon_label(entry: Any) -> Optional[int]:
        if not isinstance(entry, dict):
            return None
        hint = str(
            entry.get("source_type")
            or entry.get("constraint_type")
            or entry.get("constraint_kind")
            or entry.get("type")
            or entry.get("kind")
            or ""
        ).strip().lower().replace("-", "_").replace(" ", "_")
        exon_hint = hint in {
            "exon",
            "exons",
            "target_exon",
            "target_exons",
            "transcript_exon",
            "exon_region",
            "exonic_region",
            "exon_constraint",
        }
        containers = [entry]
        for nested_key in ("region", "target_region", "region_definition", "target"):
            nested = entry.get(nested_key)
            if isinstance(nested, dict):
                containers.append(nested)
        for container in containers:
            for key in (
                "exon_label",
                "target_exon",
                "exon",
                "exon_number",
                "exon_index",
                "target_exon_label",
            ):
                exon_int = _coerce_standard_exon_constraint_label(container.get(key))
                if exon_int is not None and (exon_hint or key in {"exon_label", "target_exon", "target_exon_label"}):
                    return exon_int
        return None

    def _add_from_region_constraints(goal: Any, fallback_effect: Any = None) -> None:
        if not isinstance(goal, dict):
            return
        constraints = goal.get("region_constraints")
        if not isinstance(constraints, list):
            return
        for entry in constraints:
            if not isinstance(entry, dict):
                continue
            exon_label = _region_constraint_exon_label(entry)
            if exon_label is None:
                continue
            _merge_ordered_exon_target(
                ordered_targets,
                target_index,
                exon_label,
                entry.get("desired_effect")
                or entry.get("desired_splice_effect")
                or entry.get("objective_type")
                or fallback_effect,
            )

    def _add_from_goal(goal: Any) -> None:
        if not isinstance(goal, dict):
            return
        goal_effect = goal.get("desired_effect")
        for source in (goal.get("exon_labels"), goal.get("exon_label")):
            values = source if isinstance(source, list) else [source]
            for exon_label in values:
                _merge_ordered_exon_target(ordered_targets, target_index, exon_label, goal_effect)
        evaluation_targets = goal.get("evaluation_targets")
        eval_items = (
            evaluation_targets
            if isinstance(evaluation_targets, list)
            else [evaluation_targets]
            if isinstance(evaluation_targets, dict)
            else []
        )
        for target in eval_items:
            if not isinstance(target, dict):
                continue
            _merge_ordered_exon_target(
                ordered_targets,
                target_index,
                target.get("exon_label"),
                target.get("desired_splice_effect")
                or target.get("desired_effect")
                or target.get("desired_delta")
                or target.get("objective_type"),
            )
        objectives: List[Any] = []
        for objective_field in ("objectives", "splice_objectives", "splice_isoform_objectives"):
            field_value = goal.get(objective_field)
            if isinstance(field_value, list):
                objectives.extend(field_value)
            elif isinstance(field_value, dict):
                objectives.append(field_value)
        for objective in objectives:
            if isinstance(objective, dict):
                _merge_ordered_exon_target(
                    ordered_targets,
                    target_index,
                    objective.get("exon_label"),
                    objective.get("desired_splice_effect")
                    or objective.get("desired_effect")
                    or objective.get("desired_delta")
                    or objective.get("direction")
                    or objective.get("objective")
                    or objective.get("objective_kind")
                    or objective.get("objective_type")
                    or objective.get("type"),
                )
        _add_from_region_constraints(goal, goal_effect)
        design_programs = goal.get("design_programs")
        if isinstance(design_programs, list):
            for program in design_programs:
                if not isinstance(program, dict):
                    continue
                program_effect = program.get("desired_effect") or goal_effect
                for source in (program.get("exon_labels"), program.get("exon_label")):
                    values = source if isinstance(source, list) else [source]
                    for exon_label in values:
                        _merge_ordered_exon_target(ordered_targets, target_index, exon_label, program_effect)
                _add_from_region_constraints(program, program_effect)

    _add_from_goal(structured_goal)
    if isinstance(task_context, dict):
        _add_from_goal(task_context.get("structured_goal"))
        evaluation_targets = task_context.get("evaluation_targets")
        eval_items = (
            evaluation_targets
            if isinstance(evaluation_targets, list)
            else [evaluation_targets]
            if isinstance(evaluation_targets, dict)
            else []
        )
        for target in eval_items:
            if not isinstance(target, dict):
                continue
            _merge_ordered_exon_target(
                ordered_targets,
                target_index,
                target.get("exon_label"),
                target.get("desired_splice_effect")
                or target.get("desired_effect")
                or target.get("desired_delta")
                or target.get("objective_type"),
            )
    return ordered_targets


def _apply_structured_exon_targets_to_goal(
    goal: Dict[str, Any],
    exon_targets: Any,
    *,
    force_focus: bool = False,
) -> int:
    if not isinstance(goal, dict):
        return 0

    ordered_labels: List[int] = []
    seen_labels: Set[int] = set()

    def _append_label(value: Any) -> None:
        exon_int = _coerce_exon_label_int(value)
        if exon_int is None or exon_int in seen_labels:
            return
        seen_labels.add(exon_int)
        ordered_labels.append(exon_int)

    for source in (goal.get("exon_labels"), goal.get("exon_label")):
        values = source if isinstance(source, list) else [source]
        for value in values:
            _append_label(value)

    normalized_targets = _collect_structured_exon_targets({"evaluation_targets": exon_targets})
    added_exons = 0
    for target in normalized_targets:
        exon_int = _coerce_exon_label_int(target.get("exon_label"))
        if exon_int is None or exon_int in seen_labels:
            continue
        seen_labels.add(exon_int)
        ordered_labels.append(exon_int)
        added_exons += 1

    changes = 0
    if len(ordered_labels) > 1:
        current_labels = (
            [_coerce_exon_label_int(item) for item in (goal.get("exon_labels") or [])]
            if isinstance(goal.get("exon_labels"), list)
            else []
        )
        current_labels = [item for item in current_labels if item is not None]
        if current_labels != ordered_labels:
            goal["exon_labels"] = ordered_labels
            changes += 1

    first_exon = ordered_labels[0] if ordered_labels else None
    current_exon = _coerce_exon_label_int(goal.get("exon_label"))
    if first_exon is not None and current_exon is None:
        goal["exon_label"] = first_exon
        changes += 1

    if not str(goal.get("desired_effect") or "").strip():
        desired_effects = {
            str(target.get("desired_effect") or "").strip()
            for target in normalized_targets
            if str(target.get("desired_effect") or "").strip()
        }
        if len(desired_effects) == 1:
            goal["desired_effect"] = next(iter(desired_effects))
            changes += 1

    if force_focus and ordered_labels and _coerce_bool(goal.get("focus_exons_only")) is not True:
        goal["focus_exons_only"] = True
        changes += 1

    return changes if changes else added_exons


def _infer_isoform_objective_desired_abundance(objective: Dict[str, Any]) -> str:
    """Read validated direction fields; prose belongs to semantic intake.

    Labels, notes, coordinate answers and other free text cannot set biology.
    Exact enum values support legacy typed exon-effect fields without substring
    matching or regular expressions.
    """
    if not isinstance(objective, dict):
        return ""
    for key in ("desired_abundance", "desired_delta", "direction"):
        value = objective.get(key)
        if value in ("increase", "decrease"):
            return value
    effects = {"skipping": "decrease", "inclusion": "increase"}
    for key in ("desired_splice_effect", "desired_effect"):
        value = objective.get(key)
        if isinstance(value, str) and value in effects:
            return effects[value]
    return ""


def _normalize_splice_objective_scope_value(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "transcript": "specific_transcript",
        "specific": "specific_isoform",
        "specific_isoform_label": "specific_isoform",
        "isoform": "specific_isoform",
        "aggregate": "aggregate_class",
        "aggregate_isoforms": "aggregate_class",
        "aggregate_isoform_class": "aggregate_class",
        "group": "aggregate_class",
        "class": "aggregate_class",
        "default": "default_exon_context",
        "default_context": "default_exon_context",
        "default_transcript_context": "default_exon_context",
        "default_exon_splice_context": "default_exon_context",
        "exon_only": "default_exon_context",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {
        "specific_transcript",
        "specific_isoform",
        "aggregate_class",
        "default_exon_context",
    } else ""


def _normalized_design_objective_preseed(value: Any) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}

    def _has_structured_splice_program_signal(container: Any) -> bool:
        if not isinstance(container, dict):
            return False
        if str(container.get("intent") or "").strip().lower() == "splice_modulation":
            return True
        programs = (
            container.get("design_programs")
            if isinstance(container.get("design_programs"), list)
            else []
        )
        return any(
            isinstance(program, dict)
            and (
                str(program.get("intent") or "").strip().lower()
                == "splice_modulation"
                or (
                    isinstance(program.get("objectives"), list)
                    and bool(program.get("objectives"))
                )
                or program.get("desired_effect") not in (None, "", [], {})
                or _coerce_bool(program.get("run_splice_router")) is True
                or _coerce_bool(program.get("run_splice_eval")) is True
            )
            for program in programs
        )

    def _normalize_isoform_objectives(raw: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        normalized_objectives: List[Dict[str, Any]] = []

        def _conversion_transcript_objectives(item: Dict[str, Any]) -> List[Dict[str, Any]]:
            isoform_definitions = item.get("isoform_definitions") if isinstance(item.get("isoform_definitions"), dict) else {}

            def _definition_transcript_id(*keys: str) -> str:
                for key in keys:
                    value = isoform_definitions.get(key)
                    if isinstance(value, dict):
                        text = str(value.get("transcript_id") or value.get("id") or value.get("ensembl_transcript_id") or "").strip()
                    else:
                        text = str(value or "").strip()
                    if text:
                        return text
                return ""

            def _directionality_transcript_id(direction: str) -> str:
                directionality = item.get("directionality") if isinstance(item.get("directionality"), dict) else {}
                value = directionality.get(direction)
                values = value if isinstance(value, list) else [value]
                for candidate in values:
                    text = str(candidate or "").strip()
                    if text:
                        return text
                return ""

            from_tx = str(
                item.get("from_transcript_id")
                or item.get("source_transcript_id")
                or item.get("starting_transcript_id")
                or item.get("transcript_id_decrease")
                or item.get("decrease_transcript_id")
                or item.get("transcript_to_decrease_id")
                or item.get("alternative_isoform_transcript_id")
                or item.get("skipped_isoform_transcript_id")
                or item.get("excluded_isoform_transcript_id")
                or _directionality_transcript_id("decrease")
                or isoform_definitions.get("skipping_isoform_transcript_id")
                or isoform_definitions.get("skipped_isoform_transcript_id")
                or isoform_definitions.get("exclusion_isoform_transcript_id")
                or isoform_definitions.get("alternative_isoform_transcript_id")
                or _definition_transcript_id(
                    "undesired_isoform",
                    "skipped_isoform",
                    "skipping_isoform",
                    "exclusion_isoform",
                    "alternative_isoform",
                )
                or ""
            ).strip()
            to_tx = str(
                item.get("to_transcript_id")
                or item.get("target_transcript_id")
                or item.get("destination_transcript_id")
                or item.get("desired_transcript_id")
                or item.get("transcript_id_increase")
                or item.get("increase_transcript_id")
                or item.get("transcript_to_increase_id")
                or item.get("reference_isoform_transcript_id")
                or item.get("full_length_isoform_transcript_id")
                or item.get("included_isoform_transcript_id")
                or _directionality_transcript_id("increase")
                or isoform_definitions.get("inclusion_isoform_transcript_id")
                or isoform_definitions.get("included_isoform_transcript_id")
                or isoform_definitions.get("full_length_isoform_transcript_id")
                or isoform_definitions.get("reference_isoform_transcript_id")
                or _definition_transcript_id(
                    "desired_isoform",
                    "included_isoform",
                    "inclusion_isoform",
                    "full_length_isoform",
                    "reference_isoform",
                )
                or ""
            ).strip()
            if not from_tx and not to_tx:
                return []

            def _label(*keys: str, fallback: str) -> str:
                for key in keys:
                    text = str(item.get(key) or "").strip()
                    if text:
                        return text
                return fallback

            shared_fields = {
                key: deepcopy(item[key])
                for key in (
                    "event",
                    "exon_label",
                    "exon_labels",
                    "exon_numbering_transcript_id",
                    "objective_scope",
                    "aggregate_class",
                    "desired_splice_effect",
                    "event_type",
                    "intended_effects",
                    "objective",
                    "objective_kind",
                    "objective_type",
                    "action",
                    "type",
                    "direction",
                    "transcripts_to_decrease_description",
                    "transcripts_to_increase_description",
                    "rationale",
                    "notes",
                )
                if item.get(key) not in (None, "", [], {})
            }
            conversion_pair = {
                "from_transcript_id": from_tx or None,
                "to_transcript_id": to_tx or None,
            }
            objectives: List[Dict[str, Any]] = []
            if from_tx:
                objectives.append(
                    {
                        **shared_fields,
                        "isoform_label": _label(
                            "from_isoform_label",
                            "source_isoform_label",
                            "starting_isoform_label",
                            fallback=from_tx,
                        ),
                        "transcript_id": from_tx,
                        "desired_abundance": "decrease",
                        "role": explicit_biological_role(item.get("from_role")),
                        "conversion_role": "from",
                        "conversion_pair": deepcopy(conversion_pair),
                    }
                )
            if to_tx and to_tx != from_tx:
                objectives.append(
                    {
                        **shared_fields,
                        "isoform_label": _label(
                            "to_isoform_label",
                            "target_isoform_label",
                            "destination_isoform_label",
                            "desired_isoform_label",
                            fallback=to_tx,
                        ),
                        "transcript_id": to_tx,
                        "desired_abundance": "increase",
                        "role": explicit_biological_role(item.get("to_role")),
                        "conversion_role": "to",
                        "conversion_pair": deepcopy(conversion_pair),
                    }
                )
            return objectives

        for item in raw:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("splice_event"), dict):
                # A typed intron event is not abundance of its reference
                # transcript. Its independent isoform goals have their own
                # explicit objective records.
                continue
            expanded_conversion = _conversion_transcript_objectives(item)
            if expanded_conversion and not (
                str(item.get("transcript_id") or "").strip()
                or str(item.get("isoform_label") or item.get("label") or "").strip()
            ):
                normalized_objectives.extend(expanded_conversion)
                continue
            objective = deepcopy(item)
            transcript_id = str(
                objective.get("transcript_id")
                or objective.get("target_transcript_id")
                or ""
            ).strip()
            isoform_label = str(objective.get("isoform_label") or objective.get("label") or "").strip()
            objective_scope = _normalize_splice_objective_scope_value(objective.get("objective_scope"))
            if objective_scope:
                objective["objective_scope"] = objective_scope
            aggregate_class = objective.get("aggregate_class")
            if isinstance(aggregate_class, dict) and aggregate_class:
                objective["objective_scope"] = "aggregate_class"
            source = objective.get("source")
            source_text = json.dumps(source, sort_keys=True, default=str) if isinstance(source, dict) else str(source or "")
            artifact_ref_task_id = str(
                objective.get("artifact_ref_task_id")
                or objective.get("artifact_task_id")
                or objective.get("artifact_task_ref")
                or objective.get("source_artifact_task")
                or objective.get("source_artifact_task_id")
                or ""
            ).strip()
            if isinstance(source, dict):
                artifact_ref_task_id = artifact_ref_task_id or str(
                    source.get("artifact_ref_task_id")
                    or source.get("artifact_task_id")
                    or source.get("artifact_task_ref")
                    or source.get("source_artifact_task")
                    or source.get("source_artifact_task_id")
                    or ""
                ).strip()
            if (
                not isoform_label
                and (
                    artifact_ref_task_id
                    or "snapgene" in source_text.lower()
                    or "genbank" in source_text.lower()
                    or "artifact" in source_text.lower()
                )
            ):
                isoform_label = "SnapGene/GenBank artifact isoform"
                objective["isoform_label"] = isoform_label
            if (not isoform_label and transcript_id
                    and objective.get("objective_scope") not in {"aggregate_class", "default_exon_context"}):
                isoform_label = transcript_id
                objective["isoform_label"] = isoform_label
            if transcript_id and not str(objective.get("transcript_id") or "").strip():
                objective["transcript_id"] = transcript_id
            direction = _infer_isoform_objective_desired_abundance(objective)
            if direction == "decrease":
                objective["desired_abundance"] = "decrease"
                objective.setdefault("role", "context")
            elif direction == "increase":
                objective["desired_abundance"] = "increase"
                objective.setdefault("role", "context")
            if not isoform_label and objective.get("objective_scope") not in {"aggregate_class", "default_exon_context"}:
                continue
            definition_source = str(objective.get("definition_source") or "").strip()
            if definition_source.lower().startswith("artifact:"):
                artifact_path = definition_source.split(":", 1)[1].strip()
                if artifact_path.lower().endswith((".dna", ".gb", ".gbk", ".genbank", ".snapgene")):
                    objective.setdefault("snapgene_path", artifact_path)
                    objective.setdefault("source", "snapgene")
            direct_artifact_path = str(
                objective.get("artifact_ref")
                or objective.get("artifact_ref_path")
                or objective.get("snapgene_path")
                or ""
            ).strip()
            if direct_artifact_path.lower().endswith((".dna", ".gb", ".gbk", ".genbank", ".snapgene")):
                objective["snapgene_path"] = direct_artifact_path
                objective["source"] = "snapgene"
            if isinstance(source, dict):
                artifact_path = str(source.get("artifact_ref") or source.get("path") or "").strip()
                if artifact_path.lower().endswith((".dna", ".gb", ".gbk", ".genbank", ".snapgene")):
                    objective.setdefault("snapgene_path", artifact_path)
                    objective["source"] = "snapgene"
            normalized_objectives.append(objective)
        return normalized_objectives

    def _objectives_from_evaluation_targets(raw: Any) -> List[Dict[str, Any]]:
        targets = _normalize_evaluation_targets(raw)
        objectives: List[Dict[str, Any]] = []
        for target in targets:
            if not isinstance(target, dict) or not target.get("isoform_label"):
                continue
            desired_delta = _infer_isoform_objective_desired_abundance(target)
            if desired_delta not in {"increase", "decrease"}:
                continue
            objective = {
                "isoform_label": target.get("isoform_label"),
                "desired_abundance": desired_delta,
                "role": explicit_biological_role(target.get("biological_role") or target.get("role")),
            }
            if target.get("transcript_id"):
                objective["transcript_id"] = target.get("transcript_id")
            if target.get("rationale"):
                objective["rationale"] = target.get("rationale")
            objectives.append(objective)
        return objectives

    def _objectives_from_isoform_modulation(raw: Any) -> List[Dict[str, Any]]:
        if isinstance(raw, list):
            return _normalize_isoform_objectives(raw)
        if not isinstance(raw, dict):
            return []
        raw_objectives: List[Dict[str, Any]] = []
        for key, item in raw.items():
            if not isinstance(item, dict):
                continue
            objective = deepcopy(item)
            if key in ("increase", "decrease") and not any(
                objective.get(field) for field in ("desired_abundance", "desired_delta", "direction")
            ):
                objective["direction"] = key
            raw_objectives.append(objective)
        return _normalize_isoform_objectives(raw_objectives)

    def _objectives_from_design_programs(raw: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        objectives: List[Dict[str, Any]] = []
        for program in raw:
            if not isinstance(program, dict):
                continue
            nested_objectives = _normalize_isoform_objectives(program.get("objectives"))
            if nested_objectives:
                objectives.extend(nested_objectives)
                continue
            if isinstance(program.get("splice_event"), dict):
                continue
            direction = _infer_isoform_objective_desired_abundance(program)
            if not direction:
                continue

            isoform_target = program.get("isoform_target") if isinstance(program.get("isoform_target"), dict) else {}
            isoform_label = str(
                program.get("isoform_label")
                or isoform_target.get("isoform_label")
                or isoform_target.get("label")
                or isoform_target.get("transcript_label")
                or ""
            ).strip()
            transcript_id = str(
                program.get("target_transcript_id")
                or program.get("transcript_id")
                or isoform_target.get("transcript_id")
                or isoform_target.get("id")
                or ""
            ).strip()
            source = program.get("target_isoform_source")
            if source in (None, "", [], {}) and isoform_target.get("source") not in (None, "", [], {}):
                source = isoform_target.get("source")
            artifact_path = ""
            if isinstance(source, dict):
                artifact_path = str(source.get("artifact_ref") or source.get("path") or "").strip()
                if not isoform_label and str(source.get("type") or "").strip().lower() == "artifact":
                    isoform_label = "SnapGene/GenBank artifact isoform"
            elif str(source or "").strip().lower() in {"artifact", "snapgene", "genbank"} and not isoform_label:
                isoform_label = "SnapGene/GenBank artifact isoform"
            if not artifact_path:
                artifact_path = str(
                    isoform_target.get("artifact_ref")
                    or isoform_target.get("artifact_ref_path")
                    or isoform_target.get("snapgene_path")
                    or isoform_target.get("path")
                    or ""
                ).strip()
            if not isoform_label and transcript_id:
                isoform_label = transcript_id
            if not isoform_label:
                continue

            objective = {
                "isoform_label": isoform_label,
                "desired_abundance": direction,
                "role": explicit_biological_role(program.get("biological_role") or program.get("role")),
            }
            if transcript_id:
                objective["transcript_id"] = transcript_id
            rationale = program.get("rationale") or program.get("objective")
            if isinstance(rationale, str) and rationale.strip():
                objective["rationale"] = rationale.strip()
            artifact_task_id = str(
                isoform_target.get("artifact_task_id")
                or isoform_target.get("artifact_ref_task_id")
                or isoform_target.get("source_artifact_task_id")
                or ""
            ).strip()
            if artifact_task_id:
                objective["artifact_task_id"] = artifact_task_id
            if artifact_path.lower().endswith((".dna", ".gb", ".gbk", ".genbank", ".snapgene")):
                objective["snapgene_path"] = artifact_path
                objective["source"] = "snapgene"
            elif str(source or "").strip().lower() in {"artifact", "snapgene", "genbank"}:
                objective["source"] = str(source or "").strip().lower()
            objectives.append(objective)
        return objectives

    if isinstance(value, list):
        objectives = _normalize_isoform_objectives(value)
        if not objectives:
            objectives = _objectives_from_evaluation_targets(value)
        if not objectives:
            objectives = _objectives_from_design_programs(value)
        if objectives:
            normalized["splice_isoform_objectives"] = deepcopy(objectives)
        return normalized
    if not isinstance(value, dict):
        return normalized

    objectives = _normalize_isoform_objectives(value.get("splice_isoform_objectives"))
    if not objectives:
        objectives = _normalize_isoform_objectives(value.get("isoform_objectives"))
    if not objectives:
        objectives = _normalize_isoform_objectives(value.get("isoform_modulation_objectives"))
    if not objectives:
        objectives = _normalize_isoform_objectives(value.get("isoform_targets"))
    if not objectives:
        objectives = _objectives_from_isoform_modulation(value.get("isoform_modulation"))
    if not objectives:
        objectives = _normalize_isoform_objectives(value.get("prioritized_objectives"))
    if not objectives:
        objectives = _normalize_isoform_objectives(value.get("objectives"))
    if not objectives and _has_structured_splice_program_signal(value):
        objectives = _objectives_from_evaluation_targets(value.get("evaluation_targets"))
    if not objectives and _has_structured_splice_program_signal(value):
        objectives = _objectives_from_design_programs(value.get("design_programs"))
    if objectives:
        normalized["splice_isoform_objectives"] = deepcopy(objectives)

    exon_targets = _collect_structured_exon_targets({"evaluation_targets": value.get("exon_targets")})
    if not exon_targets:
        exon_targets = _collect_structured_exon_targets({"evaluation_targets": value.get("evaluation_targets")})
    if exon_targets:
        normalized["exon_targets"] = deepcopy(exon_targets)

    evaluation_targets = _normalize_evaluation_targets(value.get("evaluation_targets"))
    if evaluation_targets:
        normalized["evaluation_targets"] = deepcopy(evaluation_targets)

    if _coerce_bool(value.get("focus_exons_only")) is True:
        normalized["focus_exons_only"] = True

    overlay: Dict[str, Any] = {}
    structured_goal_overlay = value.get("structured_goal_overlay")
    if isinstance(structured_goal_overlay, dict):
        overlay = {
            str(key): deepcopy(field_value)
            for key, field_value in structured_goal_overlay.items()
            if str(key).strip() and field_value not in (None, "")
        }

    for field in (
        "constraints",
        "num_mismatches",
        "parameter_constraints",
        "sequence_filters",
        "sequence_constraints",
        "design_constraints",
        "filter_constraints",
        "offtarget_constraints",
        "off_target_constraints",
        "offtarget_filtering",
        "off_target_filtering",
        "region_constraints",
        "gc_min",
        "gc_max",
        "homopolymer_max_run",
        "homopolymers",
        "homopolymer_limits",
    ):
        if field not in overlay and value.get(field) not in (None, "", [], {}):
            overlay[field] = deepcopy(value.get(field))

    task_target_context = str(overlay.get("target_context") or "").strip()
    if task_target_context:
        expression_settings = overlay.get("off_target_expression")
        if not isinstance(expression_settings, dict):
            expression_settings = {}
        expression_settings.setdefault("target_context", task_target_context)
        overlay["off_target_expression"] = expression_settings
    if overlay:
        normalized["structured_goal_overlay"] = overlay

    return normalized


def _structured_goal_is_binding_interval_context(structured_goal: Any, context_text: str = "") -> bool:
    if not isinstance(structured_goal, dict):
        return False
    intent = str(structured_goal.get("intent") or "").strip().lower()
    programs = structured_goal.get("design_programs") if isinstance(structured_goal.get("design_programs"), list) else []
    program_binding = any(
        isinstance(program, dict) and str(program.get("intent") or "").strip().lower() == "binding"
        for program in programs
    )
    constraints = structured_goal.get("region_constraints")
    constraint_items = constraints if isinstance(constraints, list) else []
    has_explicit_intervals = False
    for constraint in constraint_items:
        if not isinstance(constraint, dict):
            continue
        source = str(constraint.get("source") or constraint.get("source_type") or "").strip().lower().replace("-", "_").replace(" ", "_")
        if source in {
            "user_provided_bed_intervals",
            "user_provided_intervals",
            "explicit_bed_intervals",
            "explicit_intervals",
            "bed_intervals",
        }:
            has_explicit_intervals = True
        if isinstance(constraint.get("bed_intervals"), list) or isinstance(constraint.get("intervals_bed0_half_open"), list):
            has_explicit_intervals = True
    if not has_explicit_intervals:
        return False
    blob = f"{json.dumps(structured_goal, ensure_ascii=False, default=str)} {context_text}".lower()
    has_binding_language = any(
        token in blob
        for token in ("target-site", "target site", "binding", "eclip", "mir-", "mirna", "3' utr", "3 utr", "utr3")
    )
    has_splice_language = any(
        token in blob
        for token in ("splice", "splicing", "junction", "donor", "acceptor", "exon skipping")
    )
    return bool((intent == "binding" or program_binding or has_binding_language) and not has_splice_language)


def _prepare_design_objective_preseed(
    structured_goal: Any,
    task_context: Any,
) -> Optional[Dict[str, Any]]:
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    context = task_context if isinstance(task_context, dict) else {}
    binding_interval_context = _structured_goal_is_binding_interval_context(
        {**deepcopy(goal), **{key: deepcopy(value) for key, value in context.items() if key not in {"structured_goal"}}}
    )
    normalized_goal_objectives = (
        []
        if binding_interval_context
        else _normalized_design_objective_preseed(goal).get("splice_isoform_objectives")
    )
    objectives = normalized_goal_objectives if isinstance(normalized_goal_objectives, list) else []
    snapgene_path = str(goal.get("snapgene_path") or "").strip()
    if not snapgene_path:
        for ref in file_inventory._resolve_artifact_ref_paths({"artifact_refs": context.get("artifact_refs")}):
            if str(ref).strip().lower().endswith((".dna", ".gb", ".gbk", ".genbank")):
                snapgene_path = str(ref).strip()
                break
    declared_intents = {
        str(item.get("intent") or "").strip().lower()
        for item in [goal, *(p for p in goal.get("design_programs") or [] if isinstance(p, dict))]
        if str(item.get("intent") or "").strip()
    }
    # A transcript used to locate a knockdown or binding target does not
    # become an isoform-abundance splice objective merely because the intended
    # downstream effect has a direction. Preserve explicit splice objectives
    # above, but do not synthesize one from these typed non-splicing intents.
    non_splicing_intent = bool(declared_intents) and declared_intents <= {"knockdown", "binding"}
    if not objectives and not binding_interval_context and not non_splicing_intent:
        directions = {
            direction for record in [goal, context, *(goal.get("design_programs") or [])]
            if (direction := _infer_isoform_objective_desired_abundance(record))
        }
        direction = next(iter(directions)) if len(directions) == 1 else ""
        context_transcript = str(context.get("transcript_id") or goal.get("transcript_id") or "").strip()
        context_label = str(context.get("isoform_label") or goal.get("isoform_label") or "").strip()
        if direction and context_transcript:
            objectives = [
                {
                    "isoform_label": context_label or context_transcript,
                    "transcript_id": context_transcript,
                    "desired_abundance": direction,
                    "role": explicit_biological_role(goal.get("biological_role")),
                }
            ]
        elif direction and snapgene_path:
            objectives = [
                {
                    "isoform_label": context_label or "SnapGene/GenBank artifact isoform",
                    "desired_abundance": direction,
                    "role": explicit_biological_role(goal.get("biological_role")),
                    "snapgene_path": snapgene_path,
                    "source": "snapgene",
                }
            ]

    prepared: List[Dict[str, Any]] = []
    for objective in objectives:
        if not isinstance(objective, dict):
            continue
        obj = deepcopy(objective)
        label = str(obj.get("isoform_label") or "").strip().lower()
        if (
            snapgene_path
            and any(token in label for token in ("snapgene", "genbank", "artifact"))
            and not str(obj.get("snapgene_path") or "").strip()
        ):
            obj["snapgene_path"] = snapgene_path
            obj["source"] = "snapgene"
        explicit_direction = str(obj.get("desired_abundance") or obj.get("desired_delta") or "").strip().lower()
        if explicit_direction in {"increase", "decrease"}:
            obj["desired_abundance"] = explicit_direction
        if not _isoform_objective_key(obj):
            continue
        prepared.append(obj)

    payload: Dict[str, Any] = {}
    if prepared:
        payload["splice_isoform_objectives"] = prepared

    exon_targets = _collect_structured_exon_targets(goal, context)
    if exon_targets and not binding_interval_context:
        payload["exon_targets"] = deepcopy(exon_targets)
        payload["focus_exons_only"] = True

    evaluation_targets = _normalize_evaluation_targets(
        context.get("evaluation_targets") or goal.get("evaluation_targets")
    )
    if evaluation_targets and not binding_interval_context:
        payload["evaluation_targets"] = deepcopy(evaluation_targets)

    structured_goal_overlay: Dict[str, Any] = deepcopy(goal)
    for field in (
        "num_mismatches",
        "gene_symbol",
        "gene_id",
        "species",
        "target_context",
        "chemistry",
        "platform",
        "intent",
        "target_region",
        "target_scope",
        "run_splice_eval",
        "run_splice_router",
        "aso_overlap_requirement",
        "rbp_binding",
        "rbp_region_operator",
        "mirna_binding",
        "motif_tiling",
        "binding_site_tiling",
        "target_features",
        "region_constraints",
        "constraints",
        "parameter_constraints",
        "sequence_filters",
        "sequence_constraints",
        "design_constraints",
        "filter_constraints",
        "offtarget_constraints",
        "off_target_constraints",
        "offtarget_filtering",
        "off_target_filtering",
    ):
        field_value = context.get(field)
        if field_value not in (None, "", [], {}) and structured_goal_overlay.get(field) in (None, "", [], {}):
            structured_goal_overlay[field] = deepcopy(field_value)
    task_target_context = str(context.get("target_context") or "").strip()
    if task_target_context:
        expression_settings = structured_goal_overlay.get("off_target_expression")
        if not isinstance(expression_settings, dict):
            expression_settings = {}
        expression_settings.setdefault("target_context", task_target_context)
        structured_goal_overlay["off_target_expression"] = expression_settings
    if prepared:
        intent_text = str(structured_goal_overlay.get("intent") or "").strip().lower()
        context_text = json.dumps(structured_goal_overlay, ensure_ascii=False).lower()
        if intent_text in {"", "binding"} and ("splice" in context_text or "isoform" in context_text):
            structured_goal_overlay["intent"] = "splice_modulation"
    if structured_goal_overlay:
        payload["structured_goal_overlay"] = structured_goal_overlay

    return payload or None


def _isoform_objective_key(objective: Dict[str, Any]) -> str:
    label = str(objective.get("isoform_label") or "").strip().lower()
    transcript = str(objective.get("transcript_id") or "").strip().lower()
    if transcript or label:
        return transcript or label
    scope = _normalize_splice_objective_scope_value(objective.get("objective_scope"))
    if scope == "aggregate_class" or isinstance(objective.get("aggregate_class"), dict):
        return "aggregate:" + json.dumps(
            {
                "aggregate_class": objective.get("aggregate_class") if isinstance(objective.get("aggregate_class"), dict) else {},
                "desired_abundance": str(objective.get("desired_abundance") or objective.get("desired_delta") or "").strip().lower(),
                "role": str(objective.get("role") or "").strip().lower(),
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    if scope == "default_exon_context":
        return "default_exon_context:" + json.dumps(
            {
                "exon_label": objective.get("exon_label"),
                "exon_labels": objective.get("exon_labels"),
                "desired_abundance": str(objective.get("desired_abundance") or objective.get("desired_delta") or "").strip().lower(),
                "desired_effect": str(objective.get("desired_effect") or objective.get("direction") or "").strip().lower(),
            },
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
    return ""


def _merge_preseeded_isoform_objectives(
    structured_goal: Dict[str, Any],
    preseed: Any,
) -> int:
    normalized_preseed = _normalized_design_objective_preseed(preseed)
    preseed_objectives = [
        obj
        for obj in (normalized_preseed.get("splice_isoform_objectives") or [])
        if isinstance(obj, dict) and _isoform_objective_key(obj)
    ]
    if not preseed_objectives:
        return 0
    parsed = structured_goal.get("splice_isoform_objectives")
    parsed_list = [obj for obj in parsed if isinstance(obj, dict)] if isinstance(parsed, list) else []
    original_count = len(parsed_list)
    parsed_list = [obj for obj in parsed_list if _isoform_objective_key(obj)]
    filtered_placeholders = len(parsed_list) != original_count
    existing_keys = {_isoform_objective_key(obj) for obj in parsed_list}
    added = 0
    for objective in preseed_objectives:
        key = _isoform_objective_key(objective)
        if key and key not in existing_keys:
            parsed_list.append(deepcopy(objective))
            existing_keys.add(key)
            added += 1
    if added or filtered_placeholders:
        structured_goal["splice_isoform_objectives"] = parsed_list
    return added + int(filtered_placeholders)


def _merge_preseeded_exon_targets(
    structured_goal: Dict[str, Any],
    preseed: Any,
) -> int:
    normalized_preseed = _normalized_design_objective_preseed(preseed)
    changes = 0
    exon_targets = normalized_preseed.get("exon_targets")
    if exon_targets:
        changes += _apply_structured_exon_targets_to_goal(
            structured_goal,
            exon_targets,
            force_focus=bool(normalized_preseed.get("focus_exons_only")),
        )
    evaluation_targets = normalized_preseed.get("evaluation_targets")
    if evaluation_targets:
        existing_targets = (
            [item for item in structured_goal.get("evaluation_targets") if isinstance(item, dict)]
            if isinstance(structured_goal.get("evaluation_targets"), list)
            else []
        )
        merged_targets: List[Dict[str, Any]] = []
        seen_target_keys: Set[str] = set()
        for item in existing_targets + [item for item in evaluation_targets if isinstance(item, dict)]:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
            if key in seen_target_keys:
                continue
            seen_target_keys.add(key)
            merged_targets.append(deepcopy(item))
        if merged_targets != existing_targets:
            structured_goal["evaluation_targets"] = merged_targets
            changes += 1
    return changes


def _explicit_target_interval_identity(target: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(target, dict):
        return None
    start = target.get("start")
    end = target.get("end")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    try:
        start_value = int(start)
        end_value = int(end)
    except (TypeError, ValueError):
        return None
    if start_value == end_value:
        return None
    return min(start_value, end_value), max(start_value, end_value)


def _explicit_target_transcript_identities(target: Any) -> Set[str]:
    if not isinstance(target, dict):
        return set()
    from ..explicit_target_identity import target_references
    return target_references(target)


def _explicit_targets_share_structural_identity(left: Any, right: Any) -> bool:
    """Match source and parsed targets by typed identity, never display text."""

    from aso_agents import pipeline_tools as pipeline_api
    left_interval = _explicit_target_interval_identity(left)
    right_interval = _explicit_target_interval_identity(right)
    if left_interval is None or left_interval != right_interval:
        return False

    left_chromosomes = {alias.casefold() for alias in pipeline_api._chrom_aliases(left.get("chrom"))}
    right_chromosomes = {alias.casefold() for alias in pipeline_api._chrom_aliases(right.get("chrom"))}
    if left_chromosomes and right_chromosomes and not left_chromosomes.intersection(right_chromosomes):
        return False

    left_strand = str(left.get("strand") or "").strip()
    right_strand = str(right.get("strand") or "").strip()
    if left_strand in {"+", "-"} and right_strand in {"+", "-"} and left_strand != right_strand:
        return False

    left_transcripts = _explicit_target_transcript_identities(left)
    right_transcripts = _explicit_target_transcript_identities(right)
    from ..explicit_target_identity import compatible_references
    if left_transcripts and right_transcripts and not all(
        any(compatible_references(left_id, right_id) for right_id in right_transcripts)
        for left_id in left_transcripts
    ):
        return False
    return True


def _merge_structurally_identical_explicit_target(
    source_target: Dict[str, Any],
    parsed_target: Dict[str, Any],
) -> Dict[str, Any]:
    """Retain source provenance while preserving richer parsed target fields."""

    from ..explicit_target_identity import apply_clarified_target, inferred_target
    if source_target.get("source") == "clarification_answers" and inferred_target(parsed_target):
        # Preserve the existing same-strand merge's descriptive detail, but a
        # missing clarification strand must not inherit a parsed guess.
        clarified = apply_clarified_target(source_target, parsed_target)
        for key in ("label", "exon_label", "notes"):
            if parsed_target.get(key) not in (None, "", [], {}):
                clarified[key] = deepcopy(parsed_target[key])
        return clarified

    merged = deepcopy(parsed_target)
    for key, value in source_target.items():
        if key == "evidence_refs":
            merged_refs = task_dependencies._normalize_text_list(
                [
                    *task_dependencies._normalize_text_list(value),
                    *task_dependencies._normalize_text_list(merged.get(key)),
                ]
            )
            if merged_refs:
                merged[key] = merged_refs
            continue
        if merged.get(key) in (None, "", [], {}):
            merged[key] = deepcopy(value)
    return merged


def _merge_explicit_splice_target_lists(
    source_targets: Any,
    parsed_targets: Any,
) -> List[Dict[str, Any]]:
    source_items = (
        [item for item in source_targets if isinstance(item, dict)]
        if isinstance(source_targets, list)
        else []
    )
    parsed_items = (
        [item for item in parsed_targets if isinstance(item, dict)]
        if isinstance(parsed_targets, list)
        else []
    )
    merged_targets: List[Dict[str, Any]] = []
    consumed_source_indexes: Set[int] = set()
    for parsed_target in parsed_items:
        matching_index = next(
            (
                index
                for index, source_target in enumerate(source_items)
                if index not in consumed_source_indexes
                and _explicit_targets_share_structural_identity(source_target, parsed_target)
            ),
            None,
        )
        if matching_index is None:
            merged_targets.append(deepcopy(parsed_target))
            continue
        consumed_source_indexes.add(matching_index)
        merged_targets.append(
            _merge_structurally_identical_explicit_target(
                source_items[matching_index],
                parsed_target,
            )
        )
    merged_targets.extend(
        deepcopy(source_target)
        for index, source_target in enumerate(source_items)
        if index not in consumed_source_indexes
    )
    from ..explicit_target_identity import reconcile_clarified_targets
    return reconcile_clarified_targets(merged_targets)


def _merge_preseeded_structured_goal_overlay(
    structured_goal: Dict[str, Any],
    preseed: Any,
) -> int:
    normalized_preseed = _normalized_design_objective_preseed(preseed)
    overlay = normalized_preseed.get("structured_goal_overlay")
    if not isinstance(overlay, dict) or not overlay:
        return 0
    def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        merged = deepcopy(base)
        for key, value in override.items():
            if key == "explicit_splice_targets" and isinstance(value, list):
                merged[key] = _merge_explicit_splice_target_lists(merged.get(key), value)
            elif isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = _merge(merged[key], value)
            else:
                merged[key] = deepcopy(value)
        return merged

    merged_goal = _merge(overlay, structured_goal)
    changed_fields = sum(1 for key, value in merged_goal.items() if structured_goal.get(key) != value)
    if set(structured_goal) != set(merged_goal):
        changed_fields += len(set(merged_goal) - set(structured_goal))
    if changed_fields:
        structured_goal.clear()
        structured_goal.update(merged_goal)
    return changed_fields


def _restore_design_objective_preseed_to_payload(
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
    preseed: Any,
) -> int:
    if not isinstance(structured_goal, dict) or not isinstance(final_payload, dict):
        return 0
    if not isinstance(preseed, dict) or not preseed:
        return 0
    changes = 0
    changes += _merge_preseeded_structured_goal_overlay(structured_goal, preseed)
    changes += _merge_preseeded_isoform_objectives(structured_goal, preseed)
    changes += _merge_preseeded_exon_targets(structured_goal, preseed)
    if changes:
        final_payload["structured_goal"] = structured_goal
        for field in ("splice_isoform_objectives", "evaluation_targets", "exon_targets", "focus_exons_only"):
            if field in structured_goal:
                final_payload[field] = deepcopy(structured_goal[field])
    return changes


def _reference_goal_context_for_request(candidate_run_dirs: List[str]) -> Dict[str, Any]:
    for candidate in candidate_run_dirs:
        candidate_path = Path(candidate)
        goal_path = run_state._run_path(candidate_path, "goal_intake.json")
        if not goal_path.exists():
            continue
        try:
            context = stage_control._goal_payload_context(str(candidate_path))
        except Exception:
            continue
        structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
        final_payload = context.get("final_payload") if isinstance(context.get("final_payload"), dict) else {}
        if structured_goal and any(
            str(structured_goal.get(field) or "").strip()
            for field in ("gene_symbol", "gene_id", "species", "intent", "target_context")
        ):
            return {
                "run_dir": str(candidate_path),
                "structured_goal": deepcopy(structured_goal),
                "final_payload": deepcopy(final_payload),
            }
    return {}


def _generated_trace_contexts(candidate_run_dirs):
    """Keep every actual dependency's trace under its recorded run identity."""
    from aso_agents import pipeline_tools as pipeline_api
    contexts = []
    for candidate in dict.fromkeys(candidate_run_dirs):
        collected = pipeline_api._collect_generated_stage_sets(candidate)
        if not any(collected.get('sources', {}).values()):
            continue
        reference = _reference_goal_context_for_request([candidate])
        goal = reference.get('structured_goal') or {}
        contexts.append({'run_dir': candidate, **collected,
            'reference_identity': {key: goal.get(key) for key in ('species', 'gene_symbol', 'gene_id')}})
    return contexts
