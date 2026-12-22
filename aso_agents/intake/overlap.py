"""Normalize region requirements and request missing constraints."""

import json
import os
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import constraints as constraint_rules, programs as program_rules, strategy as strategy_rules
from .normalization import _coerce_positive_int


def _normalize_motif_target_level(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"pre_mrna", "pre-mrna", "premrna", "genomic", "splice_region", "splice-region"}:
        return "pre_mrna"
    if text in {"mature_mrna", "mature-mrna", "mature mrna", "mrna", "cdna", "spliced_transcript", "spliced-transcript"}:
        return "mature_mrna"
    return None


def _normalize_aso_overlap_requirement(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return None
    if text in {
        "any_overlap",
        "any_overlap_counts",
        "partial_overlap",
        "partial_overlap_counts",
        "partial",
        "overlap",
        "overlap_counts",
        "any",
    }:
        return "any_overlap"
    if text in {"full_containment", "full", "contained", "containment", "within", "fully_within", "full_within"}:
        return "full_containment"
    if text in {"contains_feature", "covers_feature", "feature_containment"}:
        return "contains_feature"
    return None


def _infer_aso_overlap_requirement_from_request_text(text: Any) -> Optional[str]:
    request_text = str(text or "")
    if not request_text.strip():
        return None
    normalized = re.sub(r"[^a-z0-9]+", " ", request_text.lower()).strip()
    full_containment_denied = bool(
        re.search(r"\bdo\s+not\s+require\s+full\s+containment\b", normalized)
        or re.search(r"\bnot\s+require\s+(?:the\s+)?full\s+(?:aso|oligo|candidate)", normalized)
    )
    if (
        re.search(r"\bany\s+overlap\s+counts\b", normalized)
        or re.search(r"\b(?:accept|allow|permit|use)\s+any\s+overlap\b", normalized)
        or re.search(r"\bwith\s+any\s+overlap\b", normalized)
        or re.search(r"\bany\s+overlap\s+with\s+(?:each|any|the)\s+(?:site|sites|interval|intervals|region|regions)\b", normalized)
        or re.search(r"\bpartial\s+overlap\s+counts\b", normalized)
        or re.search(r"\bpartial\s+overlap\b", normalized)
        or re.search(r"\beven\s+1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized)
        or re.search(r"\b1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized)
    ):
        return "any_overlap"
    if not full_containment_denied and (
        re.search(r"\bfull\s+containment\b", normalized)
        or re.search(r"\bfully\s+(?:contained|within)\b", normalized)
        or re.search(r"\bmust\s+(?:lie|fall|be)\s+(?:entirely|fully)\s+within\b", normalized)
    ):
        return "full_containment"
    return None


def _infer_minimum_overlap_bp_from_request_text(text: Any) -> Optional[int]:
    request_text = str(text or "")
    if not request_text.strip():
        return None
    normalized = re.sub(r"[^a-z0-9_]+", " ", request_text.lower()).strip()
    if re.search(r"\bminimum_overlap_bp\b.{0,40}\b1\b", request_text, flags=re.IGNORECASE | re.DOTALL):
        return 1
    if re.search(r"\bmin(?:imum)?\s+overlap(?:\s+bp)?\b.{0,40}\b1\b", normalized):
        return 1
    if re.search(r"\beven\s+1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized):
        return 1
    if re.search(r"\b1\s+(?:nt|bp|base|nucleotide)\s+overlap\s+is\s+sufficient\b", normalized):
        return 1
    return None


def _apply_region_overlap_hints_from_request_text(
    structured_goal: Optional[Dict[str, Any]],
    request_text: Any,
) -> bool:
    if not isinstance(structured_goal, dict):
        return False
    overlap_requirement = _infer_aso_overlap_requirement_from_request_text(request_text)
    min_overlap_bp = _infer_minimum_overlap_bp_from_request_text(request_text)
    if not overlap_requirement and min_overlap_bp is None:
        return False
    changed = False

    def _apply_to_container(container: Dict[str, Any]) -> None:
        nonlocal changed
        if overlap_requirement and not _normalize_aso_overlap_requirement(container.get("aso_overlap_requirement")):
            container["aso_overlap_requirement"] = overlap_requirement
            changed = True
        if min_overlap_bp is not None and _coerce_positive_int(container.get("minimum_overlap_bp")) is None:
            container["minimum_overlap_bp"] = min_overlap_bp
            changed = True
        for nested_key in ("rbp_binding", "mirna_binding", "motif_tiling"):
            nested = container.get(nested_key)
            if not isinstance(nested, dict):
                continue
            if overlap_requirement and not _normalize_aso_overlap_requirement(nested.get("aso_overlap_requirement")):
                nested["aso_overlap_requirement"] = overlap_requirement
                changed = True
            if min_overlap_bp is not None and _coerce_positive_int(nested.get("minimum_overlap_bp")) is None:
                nested["minimum_overlap_bp"] = min_overlap_bp
                changed = True

    constraints = structured_goal.get("region_constraints")
    if isinstance(constraints, list) and constraints:
        _apply_to_container(structured_goal)
        for entry in constraints:
            if isinstance(entry, dict):
                _apply_to_container(entry)
    for program in program_rules._iter_design_programs(structured_goal):
        program_constraints = program.get("region_constraints")
        if isinstance(program_constraints, list) and program_constraints:
            _apply_to_container(program)
            for entry in program_constraints:
                if isinstance(entry, dict):
                    _apply_to_container(entry)
    return changed


def _apply_translation_start_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    if intake_out.get("status") == "ready":
        structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
        if isinstance(structured_goal, dict) and strategy_rules._translation_start_needs_isoform(structured_goal):
            return {
                "status": "need_clarification",
                "questions": [
                    "Translation-start blocking requires a specific transcript/isoform (e.g., ENST... or MANE/canonical). Which transcript should we use?"
                ],
            }
    return intake_out


def _apply_motif_target_level_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    from . import motifs as motif_rules
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out

    motif_request = motif_rules._extract_motif_tiling_request(structured_goal)
    if not motif_request:
        return intake_out

    target_level = _normalize_motif_target_level(motif_request.get("target_level"))
    if not target_level:
        return {"status": "need_clarification", "questions": [program_rules.MOTIF_TARGET_LEVEL_QUESTION]}

    motif_cfg = structured_goal.get("motif_tiling")
    if not isinstance(motif_cfg, dict):
        motif_cfg = {}
    motif_cfg = dict(motif_cfg)
    motif_cfg["motifs"] = motif_request.get("motifs") or motif_cfg.get("motifs")
    if motif_request.get("motifs_input"):
        motif_cfg["motifs_input"] = motif_request.get("motifs_input")
    if motif_request.get("motif_input_alphabet"):
        motif_cfg["motif_input_alphabet"] = motif_request.get("motif_input_alphabet")
    if motif_request.get("aso_overlap_requirement"):
        motif_cfg["aso_overlap_requirement"] = motif_request.get("aso_overlap_requirement")
    motif_cfg["target_level"] = target_level
    if motif_request.get("operator"):
        motif_cfg["operator"] = motif_request.get("operator")
    if motif_request.get("strand_mode"):
        motif_cfg["strand_mode"] = motif_request.get("strand_mode")
    if motif_request.get("max_hits") is not None:
        motif_cfg["max_hits"] = motif_request.get("max_hits")
    structured_goal["motif_tiling"] = motif_cfg
    return intake_out


def _raw_motif_tiling_request(structured_goal: Dict[str, Any]) -> Any:
    if not isinstance(structured_goal, dict):
        return None
    raw_constraints = structured_goal.get("constraints")
    constraints = raw_constraints if isinstance(raw_constraints, dict) else {}
    return (
        structured_goal.get("motif_tiling")
        or constraints.get("motif_tiling")
        or constraints.get("motif_targeting")
        or constraints.get("motifs")
        or constraints.get("motif")
    )


def _motif_tiling_request_is_broad_region_tiling(raw_request: Any, structured_goal: Dict[str, Any]) -> bool:
    if not isinstance(raw_request, dict):
        return False
    motif_keys = ("motifs", "patterns", "sequences", "motif", "motif_name", "motifs_input")
    if any(raw_request.get(key) not in (None, "", [], {}) for key in motif_keys):
        return False
    strategy = str(
        raw_request.get("strategy")
        or raw_request.get("mode")
        or raw_request.get("tiling_strategy")
        or ""
    ).strip().lower()
    if strategy and "til" not in strategy:
        return False
    region = strategy_rules._normalize_target_region(
        raw_request.get("region")
        or raw_request.get("target_region")
        or structured_goal.get("target_region")
    )
    return region in {"utr3", "utr5", "utrs", "translation_start", "cds"}


def _motif_constraint_request_unresolved(constraint: Dict[str, Any]) -> bool:
    from . import motifs as motif_rules
    if not isinstance(constraint, dict):
        return False
    motif_request = constraint.get("motif_tiling")
    if not isinstance(motif_request, dict) and constraint.get("motifs") is None:
        return False
    if isinstance(motif_request, dict) and _motif_tiling_request_is_broad_region_tiling(motif_request, {}):
        return False
    probe: Dict[str, Any] = {
        "motif_tiling": deepcopy(motif_request) if isinstance(motif_request, dict) else {"motifs": deepcopy(constraint.get("motifs"))},
    }
    target_level = (
        (motif_request or {}).get("target_level")
        if isinstance(motif_request, dict)
        else constraint.get("target_level")
    )
    if target_level is not None:
        probe["motif_target_level"] = target_level
    overlap_requirement = (
        (motif_request or {}).get("aso_overlap_requirement")
        if isinstance(motif_request, dict)
        else constraint.get("aso_overlap_requirement")
    )
    if overlap_requirement is not None:
        probe["aso_overlap_requirement"] = overlap_requirement
    return motif_rules._extract_motif_tiling_request(probe) is None


def _region_constraint_entry_requests_localization(entry: Dict[str, Any]) -> bool:
    if not isinstance(entry, dict):
        return False

    concrete_keys = {
        "motif_tiling",
        "motifs",
        "rbp_binding",
        "rbp",
        "mirna_binding",
        "miRNA_binding",
        "mirnas",
        "miRNAs",
        "mirna_family_or_id",
        "miRNA_family_or_id",
        "splice_relative_window",
        "rows",
        "bed_rows",
        "genomic_rows",
        "cdna_rows",
        "intervals",
        "genomic_intervals",
        "chr",
        "chrom",
        "chromosome",
        "start",
        "end",
        "pos",
        "position",
        "coordinate",
        "coordinates",
        "exon_label",
        "target_exon",
        "exon_number",
        "exon_index",
        "bed",
        "bed_path",
        "bed_file",
    }
    if any(key in entry for key in concrete_keys):
        return True

    hint = str(
        entry.get("source_type")
        or entry.get("constraint_type")
        or entry.get("type")
        or entry.get("kind")
        or ""
    ).strip().lower()
    if not hint or hint in {"region_constraints", "region_constraint", "preference", "targeting_preference", "note"}:
        return False
    explicit_tokens = (
        "motif",
        "mirna",
        "rbp",
        "coordinate",
        "bed",
        "explicit",
        "exon",
        "site",
        "element",
        "branch",
        "polypyrimidine",
    )
    return any(token in hint for token in explicit_tokens)


def _site_constraint_coordinates_required(structured_goal: Dict[str, Any]) -> bool:
    from . import motifs as motif_rules, region_rows as row_geometry
    if not isinstance(structured_goal, dict):
        return False
    raw_motif_request = _raw_motif_tiling_request(structured_goal)
    if raw_motif_request and motif_rules._extract_motif_tiling_request(structured_goal) is None:
        if (
            not _motif_tiling_request_is_broad_region_tiling(raw_motif_request, structured_goal)
            and not row_geometry._named_motif_splice_relative_constraints(structured_goal)
        ):
            return True

    raw_constraints = structured_goal.get("region_constraints")
    if isinstance(raw_constraints, list) and raw_constraints:
        normalized_constraints = constraint_rules._normalize_region_constraints(raw_constraints, context=structured_goal)
        for entry in raw_constraints:
            if (
                isinstance(entry, dict)
                and _region_constraint_entry_requests_localization(entry)
                and not constraint_rules._normalize_region_constraints([entry], context=structured_goal)
            ):
                return True
        if any(_motif_constraint_request_unresolved(entry) for entry in normalized_constraints):
            return True

    for program in program_rules._iter_design_programs(structured_goal):
        raw_program_constraints = program.get("region_constraints")
        if not isinstance(raw_program_constraints, list) or not raw_program_constraints:
            continue
        normalized_program_constraints = constraint_rules._normalize_region_constraints(raw_program_constraints, context=program)
        for entry in raw_program_constraints:
            if (
                isinstance(entry, dict)
                and _region_constraint_entry_requests_localization(entry)
                and not constraint_rules._normalize_region_constraints([entry], context=program)
            ):
                return True
        if any(_motif_constraint_request_unresolved(entry) for entry in normalized_program_constraints):
            return True
    return False


def _apply_site_coordinate_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out
    if _site_constraint_coordinates_required(structured_goal):
        return {"status": "need_clarification", "questions": [program_rules.SITE_COORDINATES_REQUIRED_QUESTION]}
    return intake_out


def _has_explicit_splice_coordinate_span(structured_goal: Dict[str, Any]) -> bool:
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


def _collect_nonstandard_splice_exon_labels(structured_goal: Dict[str, Any]) -> List[str]:
    if not isinstance(structured_goal, dict):
        return []
    labels: List[str] = []
    seen: Set[str] = set()

    def _add(value: Any) -> None:
        values = value if isinstance(value, list) else [value]
        for item in values:
            text = str(item or "").strip()
            if not text:
                continue
            embedded = [
                match.group(1).strip()
                for match in re.finditer(r"\bexon\s+([0-9]+[A-Za-z][A-Za-z0-9_.-]*)\b", text, flags=re.IGNORECASE)
            ]
            if embedded:
                for label in embedded:
                    key = label.lower()
                    if key not in seen:
                        seen.add(key)
                        labels.append(label)
                continue
            if not re.search(r"\d", text) or not re.search(r"[A-Za-z]", text):
                continue
            if not re.fullmatch(r"[A-Za-z]*\d+[A-Za-z][A-Za-z0-9_.-]*", text, flags=re.IGNORECASE):
                continue
            if not re.fullmatch(r"(?:exon\s*)?\d+", text, flags=re.IGNORECASE):
                key = text.lower()
                if key not in seen:
                    seen.add(key)
                    labels.append(text)

    for field in ("exon_label", "exon_labels"):
        _add(structured_goal.get(field))
    for objective in structured_goal.get("splice_isoform_objectives") or []:
        if isinstance(objective, dict):
            for field in ("exon_label", "exon_labels", "target_exon", "target_exons"):
                _add(objective.get(field))
    for program in program_rules._iter_design_programs(structured_goal):
        for field in ("exon_label", "exon_labels", "target_exon", "target_exons"):
            _add(program.get(field))

    return labels


def _apply_nonstandard_splice_exon_coordinate_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out
    intent = str(structured_goal.get("intent") or "").strip().lower()
    context_text = json.dumps(structured_goal, ensure_ascii=False, default=str).lower()
    if intent != "splice_modulation" and "splice" not in context_text:
        return intake_out
    if _has_explicit_splice_coordinate_span(structured_goal):
        return intake_out
    labels = _collect_nonstandard_splice_exon_labels(structured_goal)
    if not labels:
        return intake_out
    label_text = ", ".join(labels[:4])
    return {
        "status": "need_clarification",
        "kind": "goal_intake",
        "clarification_kind": "goal_intake",
        "restart_stage": "intake",
        "reason": "nonstandard_splice_exon_coordinates_missing",
        "context": (
            f"The request names non-standard exon label(s): {label_text}. "
            "These labels cannot be mapped safely from transcript exon numbers alone."
        ),
        "questions": [
            (
                f"Please provide exact genomic coordinates and strand for {label_text} "
                "(for example, hg38 chr:start-end, strand +/-), or confirm the standard transcript exon number to use."
            )
        ],
    }


def _scope_requirement(constraints: List[Dict[str, Any]]) -> Tuple[Set[str], bool]:
    requirements: Set[str] = set()
    missing_requirement = False
    for constraint in constraints:
        if not isinstance(constraint, dict):
            continue
        overlap_requirement = _normalize_aso_overlap_requirement(
            constraint.get("aso_overlap_requirement")
        )
        if not overlap_requirement:
            missing_requirement = True
            continue
        requirements.add(overlap_requirement)
    return requirements, missing_requirement


def _apply_requirement(container: Dict[str, Any], overlap_requirement: str) -> None:
    container["aso_overlap_requirement"] = overlap_requirement
    if isinstance(container.get("rbp_binding"), dict):
        container["rbp_binding"] = dict(container["rbp_binding"])
        container["rbp_binding"]["aso_overlap_requirement"] = overlap_requirement
    if isinstance(container.get("motif_tiling"), dict):
        container["motif_tiling"] = dict(container["motif_tiling"])
        container["motif_tiling"]["aso_overlap_requirement"] = overlap_requirement
    if isinstance(container.get("mirna_binding"), dict):
        container["mirna_binding"] = dict(container["mirna_binding"])
        container["mirna_binding"]["aso_overlap_requirement"] = overlap_requirement


def _apply_region_overlap_requirement_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    from . import region_rows as row_geometry
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out

    constraint_rules._normalize_region_constraints_in_goal(structured_goal)
    scope_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = [
        (structured_goal, row_geometry._goal_region_constraints(structured_goal))
    ]
    for program in program_rules._iter_design_programs(structured_goal):
        constraints = row_geometry._program_region_constraints(program)
        if constraints:
            scope_items.append((program, constraints))
    if not any(constraints for _container, constraints in scope_items):
        return intake_out

    for container, constraints in scope_items:
        if not constraints:
            continue
        requirements, missing_requirement = _scope_requirement(constraints)
        if missing_requirement:
            return {"status": "need_clarification", "questions": [program_rules.CONSTRAINT_OVERLAP_REQUIREMENT_QUESTION]}
        if len(requirements) > 1:
            # Different explicit predicates are a complete policy, not an
            # ambiguity. Keep each rule rather than invent a shared default.
            continue
        overlap_requirement = next(iter(requirements), None)
        if overlap_requirement:
            _apply_requirement(container, overlap_requirement)
    return intake_out


def _apply_intake_guards(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    guarded = _apply_translation_start_guard(intake_out)
    guarded = _apply_motif_target_level_guard(guarded)
    guarded = _apply_site_coordinate_guard(guarded)
    guarded = _apply_nonstandard_splice_exon_coordinate_guard(guarded)
    guarded = _apply_region_overlap_requirement_guard(guarded)
    return guarded


def _enforce_motif_target_level_requirement(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
) -> None:
    from . import motifs as motif_rules
    if not isinstance(structured_goal, dict):
        return
    motif_request = motif_rules._extract_motif_tiling_request(structured_goal)
    if not motif_request:
        return

    target_level = _normalize_motif_target_level(motif_request.get("target_level"))
    if not target_level:
        raise SystemExit(
            "Motif tiling requires motif_tiling.target_level set to 'pre_mrna' or 'mature_mrna'."
        )

    motif_cfg = structured_goal.get("motif_tiling")
    if not isinstance(motif_cfg, dict):
        motif_cfg = {}
    motif_cfg = dict(motif_cfg)
    motif_cfg["motifs"] = motif_request.get("motifs") or motif_cfg.get("motifs")
    if motif_request.get("motifs_input"):
        motif_cfg["motifs_input"] = motif_request.get("motifs_input")
    if motif_request.get("motif_input_alphabet"):
        motif_cfg["motif_input_alphabet"] = motif_request.get("motif_input_alphabet")
    if motif_request.get("aso_overlap_requirement"):
        motif_cfg["aso_overlap_requirement"] = motif_request.get("aso_overlap_requirement")
    motif_cfg["target_level"] = target_level
    if motif_request.get("operator"):
        motif_cfg["operator"] = motif_request.get("operator")
    if motif_request.get("strand_mode"):
        motif_cfg["strand_mode"] = motif_request.get("strand_mode")
    if motif_request.get("max_hits") is not None:
        motif_cfg["max_hits"] = motif_request.get("max_hits")

    structured_goal["motif_tiling"] = motif_cfg
    if isinstance(final_payload, dict):
        final_payload["motif_tiling"] = motif_cfg


def _enforce_region_constraint_overlap_requirement(
    structured_goal: Dict[str, Any],
    final_payload: Optional[Dict[str, Any]] = None,
    request_text: Any = "",
) -> None:
    from . import region_rows as row_geometry
    if not isinstance(structured_goal, dict):
        return
    _apply_region_overlap_hints_from_request_text(structured_goal, request_text)
    constraint_rules._normalize_region_constraints_in_goal(structured_goal)
    scope_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = [
        (structured_goal, row_geometry._goal_region_constraints(structured_goal))
    ]
    for program in program_rules._iter_design_programs(structured_goal):
        constraints = row_geometry._program_region_constraints(program)
        if constraints:
            scope_items.append((program, constraints))
    if not any(constraints for _container, constraints in scope_items):
        return

    top_level_requirement = ""
    for container, constraints in scope_items:
        if not constraints:
            continue
        requirements, missing_requirement = _scope_requirement(constraints)
        if missing_requirement:
            raise ValueError(
                "Region-constrained ASO design requires aso_overlap_requirement set to 'any_overlap', 'full_containment', or 'contains_feature'."
            )
        if len(requirements) > 1:
            # Execution evaluates each ordered constraint with its own rule.
            # A containing window, covered core and partial-overlap exclusion
            # can coexist; none is a valid replacement for the others or a
            # common default to copy into unrelated binding sources.
            continue
        overlap_requirement = next(iter(requirements), None)
        if not overlap_requirement:
            continue
        _apply_requirement(container, overlap_requirement)
        if container is structured_goal:
            top_level_requirement = overlap_requirement
    if top_level_requirement and isinstance(final_payload, dict):
        final_payload["aso_overlap_requirement"] = top_level_requirement


def _merge_overlap_intervals(
    intervals: List[Tuple[str, int, int]], *, coordinate_space: str = "genomic",
) -> List[Tuple[str, int, int]]:
    from . import features as feature_rules
    grouped: Dict[str, List[Tuple[int, int]]] = {}
    for chrom_raw, start_raw, end_raw in intervals:
        chrom = str(chrom_raw or "").strip() if coordinate_space == "cdna" else feature_rules._normalize_overlap_chromosome(chrom_raw)
        if not chrom:
            continue
        try:
            start0 = int(start_raw)
            end0 = int(end_raw)
        except Exception:
            continue
        if end0 <= start0:
            continue
        grouped.setdefault(chrom, []).append((start0, end0))

    merged: List[Tuple[str, int, int]] = []
    for chrom, spans in grouped.items():
        spans.sort(key=lambda item: (item[0], item[1]))
        current_start, current_end = spans[0]
        for start0, end0 in spans[1:]:
            if start0 <= current_end:
                current_end = max(current_end, end0)
                continue
            merged.append((chrom, current_start, current_end))
            current_start, current_end = start0, end0
        merged.append((chrom, current_start, current_end))
    merged.sort(key=lambda item: (item[0], item[1], item[2]))
    return merged


def _overlap_interval_total_bp(intervals: List[Tuple[str, int, int]]) -> int:
    total = 0
    for _chrom, start0, end0 in intervals:
        if end0 > start0:
            total += end0 - start0
    return total


def _overlap_interval_bp(
    left_intervals: List[Tuple[str, int, int]],
    right_intervals: List[Tuple[str, int, int]],
) -> int:
    left_by_chrom: Dict[str, List[Tuple[int, int]]] = {}
    right_by_chrom: Dict[str, List[Tuple[int, int]]] = {}
    for chrom, start0, end0 in left_intervals:
        left_by_chrom.setdefault(chrom, []).append((start0, end0))
    for chrom, start0, end0 in right_intervals:
        right_by_chrom.setdefault(chrom, []).append((start0, end0))

    overlap_bp = 0
    for chrom in set(left_by_chrom.keys()) & set(right_by_chrom.keys()):
        left_spans = sorted(left_by_chrom.get(chrom) or [])
        right_spans = sorted(right_by_chrom.get(chrom) or [])
        left_idx = 0
        right_idx = 0
        while left_idx < len(left_spans) and right_idx < len(right_spans):
            left_start, left_end = left_spans[left_idx]
            right_start, right_end = right_spans[right_idx]
            overlap_start = max(left_start, right_start)
            overlap_end = min(left_end, right_end)
            if overlap_end > overlap_start:
                overlap_bp += overlap_end - overlap_start
            if left_end <= right_end:
                left_idx += 1
            else:
                right_idx += 1
    return overlap_bp


def _constraint_feature_name(constraint: Dict[str, Any], row_label: Any) -> str:
    source_type = str(constraint.get("source_type") or "").strip()
    label = str(constraint.get("label") or "").strip()
    row_text = str(row_label or "").strip()
    if source_type == "rbp_binding":
        request = constraint.get("rbp_binding") if isinstance(constraint.get("rbp_binding"), dict) else {}
        summary = (
            constraint.get("materialization_summary")
            if isinstance(constraint.get("materialization_summary"), dict)
            else {}
        )
        rbp_name = str(request.get("rbp") or summary.get("rbp") or "").strip()
        if row_text and rbp_name and row_text.lower().startswith(f"rbp_{rbp_name.lower()}_"):
            row_text = ""
        if rbp_name and row_text and row_text.lower() != rbp_name.lower():
            return f"{rbp_name}:{row_text}"
        return rbp_name or label or row_text or "rbp_binding"

    if source_type == "motif_tiling":
        request = constraint.get("motif_tiling") if isinstance(constraint.get("motif_tiling"), dict) else {}
        motifs = request.get("motifs_input") or request.get("motifs") or []
        if row_text.lower().startswith("motif_"):
            motif_label = row_text[len("motif_") :].strip()
            if motif_label:
                return motif_label
        if len(motifs) == 1:
            motif_text = str(motifs[0] or "").strip()
            if motif_text:
                return motif_text
        if row_text:
            return row_text
        if motifs:
            motif_text = ";".join(str(item).strip() for item in motifs if str(item).strip())
            if motif_text:
                return motif_text
        return label or "motif"

    if source_type == "mirna_binding":
        request = constraint.get("mirna_binding") if isinstance(constraint.get("mirna_binding"), dict) else {}
        summary = (
            constraint.get("materialization_summary")
            if isinstance(constraint.get("materialization_summary"), dict)
            else {}
        )
        mirnas = request.get("mirnas") if isinstance(request.get("mirnas"), list) else []
        families = summary.get("resolved_families") if isinstance(summary.get("resolved_families"), list) else []
        if row_text.lower().startswith("targetscan_"):
            row_text = row_text[len("targetscan_") :].strip()
        if len(families) == 1:
            return str(families[0])
        if len(mirnas) == 1:
            return str(mirnas[0])
        if row_text:
            return row_text
        if families:
            return ";".join(str(item).strip() for item in families if str(item).strip())
        if mirnas:
            return ";".join(str(item).strip() for item in mirnas if str(item).strip())
        return label or "miRNA_binding"

    if source_type == "exon":
        exon_label = constraint.get("exon_label")
        if row_text:
            return row_text
        if exon_label not in (None, "", [], {}):
            return f"exon_{exon_label}"
        return label or "exon_region"

    if source_type == "splice_relative_window":
        request = constraint.get("splice_relative_window") if isinstance(constraint.get("splice_relative_window"), dict) else {}
        feature_name = str(request.get("feature_name") or "").strip()
        if row_text:
            return row_text
        if feature_name:
            return feature_name
        site = constraint_rules._normalize_splice_anchor_site(request.get("anchor_site"))
        exon_label = request.get("exon_label") or constraint.get("exon_label")
        if site and exon_label not in (None, "", [], {}):
            return f"{site}_exon_{exon_label}_relative_window"
        return label or "splice_relative_window"

    if source_type == "explicit_rows":
        return row_text or label or "target_interval"

    return label or row_text or source_type or "target_feature"


def _target_feature_interval_index(
    structured_goal: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> Dict[str, List[Tuple[str, int, int]]]:
    from . import features as feature_rules
    output_space_norm = constraint_rules._normalize_region_coordinate_space(output_space) or "genomic"
    features: Dict[str, List[Tuple[str, int, int]]] = {}
    for constraint in feature_rules._iter_target_feature_constraints(structured_goal):
        source_type = str(constraint.get("source_type") or "").strip()
        if source_type not in {"rbp_binding", "motif_tiling", "mirna_binding", "exon", "explicit_rows", "splice_relative_window", "transcript_feature"}:
            continue
        if output_space_norm == "cdna":
            if source_type == "motif_tiling":
                rows = constraint_rules._normalize_region_rows(
                    constraint.get("materialized_cdna_rows") or constraint.get("materialized_rows")
                )
            elif source_type == "mirna_binding":
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type in {"exon", "transcript_feature"}:
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type == "splice_relative_window":
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
            elif source_type == "explicit_rows":
                source_space = constraint_rules._normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
                rows = (
                    constraint_rules._normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
                    if source_space == "cdna"
                    else constraint_rules._normalize_region_rows(constraint.get("materialized_cdna_rows"))
                )
            else:
                rows = []
        else:
            if source_type == "transcript_feature":
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_genomic_rows"))
            elif source_type == "explicit_rows":
                source_space = constraint_rules._normalize_region_coordinate_space(constraint.get("coordinate_space")) or "genomic"
                rows = (
                    constraint_rules._normalize_region_rows(constraint.get("materialized_rows") if "materialized_rows" in constraint else constraint.get("rows"))
                    if source_space == "genomic"
                    else []
                )
            elif source_type == "splice_relative_window":
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
            else:
                rows = constraint_rules._normalize_region_rows(constraint.get("materialized_rows"))
        if not rows:
            continue
        for row in rows:
            if not isinstance(row, list) or len(row) < 3:
                continue
            try:
                start0 = int(row[1])
                end0 = int(row[2])
            except Exception:
                continue
            if end0 <= start0:
                continue
            chrom = str(row[0] or "").strip() if output_space_norm == "cdna" else feature_rules._normalize_overlap_chromosome(row[0])
            if not chrom:
                continue
            feature_name = _constraint_feature_name(constraint, row[3] if len(row) > 3 else None)
            features.setdefault(feature_name, []).append((chrom, start0, end0))
    return {
        feature_name: _merge_overlap_intervals(intervals, coordinate_space=output_space_norm)
        for feature_name, intervals in features.items()
        if intervals
    }


def _tile_row_overlap_intervals(
    row: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> List[Tuple[str, int, int]]:
    from . import features as feature_rules
    intervals: List[Tuple[str, int, int]] = []
    seen: Set[Tuple[str, int, int]] = set()
    output_space_norm = constraint_rules._normalize_region_coordinate_space(output_space) or "genomic"

    def _append_interval(chrom_value: Any, start_value: Any, end_value: Any, *, one_based: bool = True) -> None:
        chrom = str(chrom_value or "").strip() if output_space_norm == "cdna" else feature_rules._normalize_overlap_chromosome(chrom_value)
        if not chrom or start_value is None or end_value is None:
            return
        try:
            start_bp = int(start_value)
            end_bp = int(end_value)
        except Exception:
            return
        start0 = max(0, start_bp - int(one_based))
        end0 = int(end_bp)
        if end0 <= start0:
            return
        key = (chrom, start0, end0)
        if key in seen:
            return
        seen.add(key)
        intervals.append(key)

    if output_space_norm == "genomic":
        segments_raw = row.get("Genomic_segments")
        if isinstance(segments_raw, str) and segments_raw.strip():
            try:
                segments = json.loads(segments_raw)
            except Exception:
                segments = []
            if isinstance(segments, list):
                for segment in segments:
                    if not isinstance(segment, dict):
                        continue
                    _append_interval(segment.get("chrom"), segment.get("start"), segment.get("end"))
        _append_interval(row.get("Genomic_chrom"), row.get("Genomic_start"), row.get("Genomic_end"))
        _append_interval(row.get("Genomic_chrom_2"), row.get("Genomic_start_2"), row.get("Genomic_end_2"))
        if not intervals:
            _append_interval(
                row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom"),
                row.get("Start") if row.get("Start") is not None else row.get("start"),
                row.get("End") if row.get("End") is not None else row.get("end"),
                one_based=(row.get("coordinate_system") == "1based_inclusive" or row.get("source") in {"gapmer_cdna", "junction_gapmer"}),
            )
    else:
        _append_interval(
            row.get("Chrom") if row.get("Chrom") is not None else row.get("chrom"),
            row.get("Start") if row.get("Start") is not None else row.get("start"),
            row.get("End") if row.get("End") is not None else row.get("end"),
            one_based=(row.get("coordinate_system") == "1based_inclusive" or row.get("source") in {"gapmer_cdna", "junction_gapmer"}),
        )

    return _merge_overlap_intervals(intervals, coordinate_space=output_space_norm)


def _annotate_tiles_target_feature_overlaps(
    tiles_json_path: str,
    structured_goal: Dict[str, Any],
    *,
    output_space: str = "genomic",
) -> Optional[Dict[str, Any]]:
    if not tiles_json_path or not os.path.exists(tiles_json_path):
        return None
    if not isinstance(structured_goal, dict):
        return {"applied": False, "reason": "structured_goal_missing"}

    feature_index = _target_feature_interval_index(structured_goal, output_space=output_space)
    if not feature_index:
        return {
            "applied": False,
            "reason": "target_feature_constraints_missing",
            "output_space": constraint_rules._normalize_region_coordinate_space(output_space) or output_space,
        }

    try:
        with open(tiles_json_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except Exception as exc:
        return {"applied": False, "error": f"tiles_json_load_failed: {exc}"}

    rows = payload.get("rows") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        return {"applied": False, "reason": "tiles_json_empty"}

    annotated_rows = 0
    overlapping_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_intervals = _tile_row_overlap_intervals(row, output_space=output_space)
        row_span_bp = _overlap_interval_total_bp(row_intervals)
        best_overlap_bp = 0
        best_features: List[str] = []
        if row_span_bp > 0:
            for feature_name, feature_intervals in feature_index.items():
                overlap_bp = _overlap_interval_bp(row_intervals, feature_intervals)
                if overlap_bp <= 0:
                    continue
                if overlap_bp > best_overlap_bp:
                    best_overlap_bp = overlap_bp
                    best_features = [feature_name]
                elif overlap_bp == best_overlap_bp and feature_name not in best_features:
                    best_features.append(feature_name)
        overlap_percent = (
            round((best_overlap_bp / float(row_span_bp)) * 100.0, 2)
            if row_span_bp > 0 and best_overlap_bp > 0
            else 0.0
        )
        row["Overlap_feature"] = "; ".join(sorted(best_features))
        row["Overlap_percent"] = overlap_percent
        from aso_agents.binding_region_reports import memberships
        row["binding_site_membership"] = memberships(row, structured_goal, _tile_row_overlap_intervals)
        row["target_region_label"] = "; ".join(str(item.get("label") or item.get("constraint_id")) for item in row["binding_site_membership"])
        row["region_label_scope"] = "Physical binding memberships apply their own overlap rules; a splice-response route labels the scored junction instead."
        annotated_rows += 1
        if best_overlap_bp > 0:
            overlapping_rows += 1

    schema = payload.get("schema") if isinstance(payload.get("schema"), dict) else {}
    columns = schema.get("columns") if isinstance(schema.get("columns"), dict) else {}
    columns["Overlap_feature"] = "string"
    columns["Overlap_percent"] = "number"
    schema["columns"] = columns
    payload["schema"] = schema
    payload["rows"] = rows

    try:
        with open(tiles_json_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        return {"applied": False, "error": f"tiles_json_write_failed: {exc}"}

    return {
        "applied": True,
        "path": tiles_json_path,
        "output_space": constraint_rules._normalize_region_coordinate_space(output_space) or output_space,
        "feature_count": len(feature_index),
        "annotated_rows": annotated_rows,
        "overlapping_rows": overlapping_rows,
    }


def _constraints_can_seed_without_base(constraint_entries: List[Dict[str, Any]]) -> bool:
    """Allow explicit or materialized binding regions to define a search space.

    This is used only when no base interval exists; an existing base remains a
    hard bound in _apply_region_constraints_to_rows.
    """
    usable = False
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        source_type = str(constraint.get("source_type") or "").strip()
        summary = constraint.get("materialization_summary") if isinstance(constraint.get("materialization_summary"), dict) else {}
        source = str(constraint.get("source") or summary.get("source") or "").strip().lower()
        if source_type in {"explicit_rows", "splice_relative_window"} or source == "user_provided_intervals":
            usable = True
            continue
        if source_type in {"rbp_binding", "mirna_binding", "transcript_feature"} and constraint.get("materialized_rows"):
            usable = True
            continue
        return False
    return usable


def _apply_region_constraints_to_rows(
    structured_goal: Dict[str, Any],
    base_rows: List[List[Any]],
    *,
    output_space: str,
    program: Optional[Dict[str, Any]] = None,
    expand_for_tile_overlap: bool = True,
) -> Tuple[List[List[Any]], Dict[str, Any]]:
    from . import construction as region_builder, features as feature_rules, region_rows as row_geometry
    from aso_agents.region_overlap import normalize_constraint_operator
    normalized_base = constraint_rules._normalize_region_rows(base_rows)
    constraint_entries = feature_rules._constraint_entries_for_scope(structured_goal, program=program)
    # A parsed explicit-row constraint without a single supplied or
    # materialized interval has no physical interval to intersect. When an
    # independent typed target region has already produced base rows, retain
    # those rows rather than treating the empty placeholder as an empty BED.
    # Other empty constraints still fail closed, and actual explicit intervals
    # remain authoritative.
    typed_region = strategy_rules._normalize_target_region(
        (program or {}).get("target_region") if isinstance(program, dict) else None
    ) or strategy_rules._normalize_target_region(structured_goal.get("target_region"))
    ignored_empty_explicit = 0
    if typed_region and normalized_base:
        retained_entries = []
        for entry in constraint_entries:
            if (isinstance(entry, dict)
                    and entry.get("source_type") == "explicit_rows"
                    and normalize_constraint_operator(entry.get("operator")) != "exclude"
                    and entry.get("rows") in (None, [])
                    and entry.get("intervals_bed0_half_open") in (None, [])
                    and entry.get("materialized_rows") in (None, [])
                    and entry.get("materialized_cdna_rows") in (None, [])):
                ignored_empty_explicit += 1
            else:
                retained_entries.append(entry)
        constraint_entries = retained_entries
    if not constraint_entries:
        return normalized_base, {"constraint_count": 0, "applied_constraints": [],
                                 "ignored_empty_explicit_constraints": ignored_empty_explicit}
    first_constraint = next((entry for entry in constraint_entries if isinstance(entry, dict)), {})
    if not normalized_base and normalize_constraint_operator(first_constraint.get("operator")) == "exclude":
        return [], {
            "error": "region_constraints_missing_base_for_leading_exclusion",
            "constraint_count": len(constraint_entries),
            "explanation": "An initial exclusion needs a resolved base region; its excluded interval cannot define the search domain.",
        }

    iso_label_primary, isoform_transcripts = feature_rules._select_constraint_primary_isoform(structured_goal)
    scope_overlap_requirement = feature_rules._constraint_scope_overlap_requirement(constraint_entries) or "any_overlap"
    current_rows: Optional[List[List[Any]]] = None
    filter_rows_current: Optional[List[List[Any]]] = None
    goal_for_constraints = structured_goal
    if isinstance(program, dict):
        try:
            goal_for_constraints = region_builder._design_program_goal_copy(structured_goal, program)
        except Exception:
            goal_for_constraints = structured_goal
    if not isinstance(goal_for_constraints, dict):
        goal_for_constraints = structured_goal
    tile_len = constraint_rules._derive_tile_length_from_goal(goal_for_constraints, goal_for_constraints.get("chemistry"))
    applied_constraints: List[Dict[str, Any]] = []
    tile_constraint_filters: List[Dict[str, Any]] = []
    for constraint in constraint_entries:
        if not isinstance(constraint, dict):
            continue
        operator = normalize_constraint_operator(constraint.get("operator")) or "union"
        overlap_requirement = _normalize_aso_overlap_requirement(
            constraint.get("aso_overlap_requirement")
        ) or scope_overlap_requirement
        source_rows = feature_rules._constraint_rows_in_output_space(
            structured_goal=structured_goal,
            constraint=constraint,
            output_space=output_space,
            base_rows=normalized_base,
            isoform_transcripts=isoform_transcripts,
            iso_label_primary=iso_label_primary,
        )
        if operator == "exclude" and not source_rows:
            return [], {
                "error": "region_exclusion_unresolved",
                "constraint_count": len(constraint_entries),
                "constraint_id": constraint.get("constraint_id"),
                "explanation": "The exclusion has no resolved intervals in the output coordinate space; it cannot be treated as an empty forbidden region.",
            }
        combine_rows = source_rows
        if (
            expand_for_tile_overlap
            and source_rows
            and overlap_requirement in {"any_overlap", "contains_feature"}
        ):
            combine_rows = row_geometry._expand_bed_rows_for_tile_overlap(source_rows, tile_len)
        if operator == "exclude":
            # Exclusion is a predicate on an entire ASO, including its minimum
            # overlap. Subtracting feature bases here could discard ASOs that
            # legally overlap fewer than that minimum. A leading exclusion
            # searches the independent base; later exclusions retain the
            # preceding candidate domain and are applied after tiling.
            if current_rows is None:
                current_rows = constraint_rules._dedupe_region_rows(normalized_base)
                filter_rows_current = constraint_rules._dedupe_region_rows(normalized_base)
                applied_operator = "seed_base_for_exclusion"
            else:
                applied_operator = "exclude_at_candidate_filter"
        elif current_rows is None:
            current_rows = constraint_rules._dedupe_region_rows(combine_rows)
            applied_operator = "seed"
        else:
            current_rows = row_geometry._combine_bed_rows(current_rows, combine_rows, operator)
            current_rows = constraint_rules._dedupe_region_rows(current_rows)
            applied_operator = operator
        if operator == "exclude":
            pass
        elif filter_rows_current is None:
            filter_rows_current = constraint_rules._dedupe_region_rows(source_rows)
        else:
            filter_rows_current = row_geometry._combine_bed_rows(filter_rows_current, source_rows, operator)
            filter_rows_current = constraint_rules._dedupe_region_rows(filter_rows_current)
        applied_constraints.append(
            {
                "constraint_id": constraint.get("constraint_id"),
                "label": constraint.get("label"),
                "source_type": constraint.get("source_type"),
                "operator": operator,
                "applied_operator": applied_operator,
                "aso_overlap_requirement": overlap_requirement,
                "source_row_count": len(source_rows),
                "candidate_row_count": len(current_rows or []),
            }
        )
        tile_constraint_filters.append({
            "rows": source_rows, "operator": operator,
            "aso_overlap_requirement": overlap_requirement,
            "minimum_overlap_bp": constraint.get("minimum_overlap_bp") or 1,
        })

    candidate_rows = constraint_rules._dedupe_region_rows(current_rows or [])
    filter_rows = constraint_rules._dedupe_region_rows(filter_rows_current or [])
    has_exclusion = any(rule["operator"] == "exclude" for rule in tile_constraint_filters)
    if has_exclusion:
        # The coarse gate must not require an ASO to match the excluded site.
        # Exact Boolean eligibility remains in tile_constraint_filters.
        filter_rows = candidate_rows
    if not normalized_base and _constraints_can_seed_without_base(constraint_entries):
        constrained_rows = candidate_rows
        tile_filter_rows = filter_rows
    else:
        constrained_rows = (
            constraint_rules._dedupe_region_rows(row_geometry._intersect_bed_rows(normalized_base, candidate_rows))
            if candidate_rows
            else []
        )
        tile_filter_rows = (
            constraint_rules._dedupe_region_rows(row_geometry._intersect_bed_rows(normalized_base, filter_rows))
            if filter_rows
            else []
        )
    return constrained_rows, {
        "constraint_count": len(applied_constraints),
        "ignored_empty_explicit_constraints": ignored_empty_explicit,
        "applied_constraints": applied_constraints,
        "output_space": constraint_rules._normalize_region_coordinate_space(output_space) or output_space,
        "base_row_count": len(normalized_base),
        "candidate_row_count": len(candidate_rows),
        "constrained_row_count": len(constrained_rows),
        "tile_filter_rows": tile_filter_rows,
        "tile_overlap_requirement": "any_overlap" if has_exclusion else scope_overlap_requirement,
        "tile_constraint_filters": tile_constraint_filters,
    }
