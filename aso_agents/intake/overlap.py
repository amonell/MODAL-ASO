"""Normalize region requirements and request missing constraints."""

import json
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple

from . import programs as program_rules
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
    import run_goal_intake as intake_api
    if intake_out.get("status") == "ready":
        structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
        if isinstance(structured_goal, dict) and intake_api._translation_start_needs_isoform(structured_goal):
            return {
                "status": "need_clarification",
                "questions": [
                    "Translation-start blocking requires a specific transcript/isoform (e.g., ENST... or MANE/canonical). Which transcript should we use?"
                ],
            }
    return intake_out


def _apply_motif_target_level_guard(intake_out: Dict[str, Any]) -> Dict[str, Any]:
    import run_goal_intake as intake_api
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out

    motif_request = intake_api._extract_motif_tiling_request(structured_goal)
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
    import run_goal_intake as intake_api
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
    region = intake_api._normalize_target_region(
        raw_request.get("region")
        or raw_request.get("target_region")
        or structured_goal.get("target_region")
    )
    return region in {"utr3", "utr5", "utrs", "translation_start", "cds"}


def _motif_constraint_request_unresolved(constraint: Dict[str, Any]) -> bool:
    import run_goal_intake as intake_api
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
    return intake_api._extract_motif_tiling_request(probe) is None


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
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return False
    raw_motif_request = _raw_motif_tiling_request(structured_goal)
    if raw_motif_request and intake_api._extract_motif_tiling_request(structured_goal) is None:
        if (
            not _motif_tiling_request_is_broad_region_tiling(raw_motif_request, structured_goal)
            and not intake_api._named_motif_splice_relative_constraints(structured_goal)
        ):
            return True

    raw_constraints = structured_goal.get("region_constraints")
    if isinstance(raw_constraints, list) and raw_constraints:
        normalized_constraints = intake_api._normalize_region_constraints(raw_constraints, context=structured_goal)
        for entry in raw_constraints:
            if (
                isinstance(entry, dict)
                and _region_constraint_entry_requests_localization(entry)
                and not intake_api._normalize_region_constraints([entry], context=structured_goal)
            ):
                return True
        if any(_motif_constraint_request_unresolved(entry) for entry in normalized_constraints):
            return True

    for program in program_rules._iter_design_programs(structured_goal):
        raw_program_constraints = program.get("region_constraints")
        if not isinstance(raw_program_constraints, list) or not raw_program_constraints:
            continue
        normalized_program_constraints = intake_api._normalize_region_constraints(raw_program_constraints, context=program)
        for entry in raw_program_constraints:
            if (
                isinstance(entry, dict)
                and _region_constraint_entry_requests_localization(entry)
                and not intake_api._normalize_region_constraints([entry], context=program)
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
    import run_goal_intake as intake_api
    if intake_out.get("status") != "ready":
        return intake_out
    structured_goal = intake_out.get("structured_goal") if isinstance(intake_out, dict) else None
    if not isinstance(structured_goal, dict):
        return intake_out

    intake_api._normalize_region_constraints_in_goal(structured_goal)
    scope_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = [
        (structured_goal, intake_api._goal_region_constraints(structured_goal))
    ]
    for program in program_rules._iter_design_programs(structured_goal):
        constraints = intake_api._program_region_constraints(program)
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
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return
    motif_request = intake_api._extract_motif_tiling_request(structured_goal)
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
    import run_goal_intake as intake_api
    if not isinstance(structured_goal, dict):
        return
    _apply_region_overlap_hints_from_request_text(structured_goal, request_text)
    intake_api._normalize_region_constraints_in_goal(structured_goal)
    scope_items: List[Tuple[Dict[str, Any], List[Dict[str, Any]]]] = [
        (structured_goal, intake_api._goal_region_constraints(structured_goal))
    ]
    for program in program_rules._iter_design_programs(structured_goal):
        constraints = intake_api._program_region_constraints(program)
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
