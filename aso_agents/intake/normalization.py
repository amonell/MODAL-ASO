"""Normalize scalar values and goal fields before validating constraints."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .terminal import _render_clarification_history


def _build_completion_prompt(
    user_request: str,
    qa_history: List[Dict[str, str]],
    open_questions: List[str],
) -> str:
    history_text = _render_clarification_history(qa_history)
    question_lines = [f"- {question}" for question in open_questions if str(question).strip()]
    questions_text = "\n".join(question_lines) if question_lines else "(none)"
    return (
        "Finalize goal intake using the answered clarification history below.\n\n"
        f"Original request: {user_request}\n"
        f"Clarification history:\n{history_text}\n\n"
        f"Remaining open points:\n{questions_text}\n\n"
        "Return JSON with fields: status='ready' and structured_goal.\n"
        "Do not ask more clarification questions.\n"
        "Use reasonable downstream-compatible assumptions for any remaining ambiguity.\n"
        "If transcript selection remains open, leave transcript_policy='agent_choice' and transcript_lock absent.\n"
        "If the request mixes multiple requested steric/gapmer sets, preserve them in structured_goal.design_programs.\n"
    )


def _parse_agent_json(payload: Any) -> Dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if isinstance(payload, str):
        try:
            return json.loads(payload)
        except Exception as exc:  # pragma: no cover - defensive parsing
            raise RuntimeError(f"Goal intake agent did not return JSON: {payload}") from exc
    raise RuntimeError(f"Unexpected goal intake payload type: {type(payload)}")


_GOAL_SCHEMA_ALIAS_REPLACEMENTS: Dict[str, str] = {
    "gc_content_constraint": "constraints.gc_content",
    "gc_content_fraction": "constraints.gc_content",
    "gc_fraction": "constraints.gc_content",
    "gc_content_range": "constraints.gc_content",
    "gc_range": "constraints.gc_content",
    "gc_bounds": "constraints.gc_content",
    "gcFraction": "constraints.gc_content",
    "gcFractionBounds": "constraints.gc_content",
    "min_exclusive": "constraints.gc_content.min with min_inclusive=false",
    "max_exclusive": "constraints.gc_content.max with max_inclusive=false",
    "min_fraction_exclusive": "constraints.gc_content.min with min_inclusive=false",
    "max_fraction_exclusive": "constraints.gc_content.max with max_inclusive=false",
    "gc_fraction_min_exclusive": "constraints.gc_content.min with min_inclusive=false",
    "gc_fraction_max_exclusive": "constraints.gc_content.max with max_inclusive=false",
    "gc_min_fraction_exclusive": "constraints.gc_content.min with min_inclusive=false",
    "gc_max_fraction_exclusive": "constraints.gc_content.max with max_inclusive=false",
    "gc_content_min": "constraints.gc_content.min",
    "gc_content_max": "constraints.gc_content.max",
    "gc_min_fraction": "constraints.gc_content.min",
    "gc_max_fraction": "constraints.gc_content.max",
    "gc_minimum": "constraints.gc_content.min",
    "gc_maximum": "constraints.gc_content.max",
    "sequence_filters": "structured_goal.constraints using canonical nested keys",
    "sequence_constraints": "structured_goal.constraints using canonical nested keys",
    "candidate_filters": "structured_goal.constraints using canonical nested keys",
    "design_constraints": "structured_goal.constraints using canonical nested keys",
    "filter_constraints": "structured_goal.constraints using canonical nested keys",
    "times_mapped_max": "constraints.max_binding_sites",
    "max_offtarget_mappings": "constraints.max_binding_sites",
    "max_off_target_mappings": "constraints.max_binding_sites",
    "max_offtarget_mapping": "constraints.max_binding_sites",
    "max_off_target_mapping": "constraints.max_binding_sites",
    "max_offtarget_sites": "constraints.max_binding_sites",
    "max_off_target_sites": "constraints.max_binding_sites",
    "max_offtargets": "constraints.max_binding_sites",
    "max_off_targets": "constraints.max_binding_sites",
    "max_total_mappings": "constraints.max_binding_sites",
    "max_total_mapping": "constraints.max_binding_sites",
    "max_mappings": "constraints.max_binding_sites",
    "max_mapping": "constraints.max_binding_sites",
    "total_mappings_max": "constraints.max_binding_sites",
    "offtarget_constraints": "constraints.max_binding_sites",
    "off_target_constraints": "constraints.max_binding_sites",
    "offtarget_filtering": "constraints.max_binding_sites",
    "off_target_filtering": "constraints.max_binding_sites",
    "offtargets": "constraints.max_binding_sites",
    "off_targets": "constraints.max_binding_sites",
    "allow_homopolymers": "constraints.allow_homopolymer_runs",
    "allow_homopolymer": "constraints.allow_homopolymer_runs",
    "allow_all_homopolymers": "constraints.allow_homopolymer_runs",
    "homopolymer_limit": "constraints.homopolymers.max_run",
    "max_homopolymer_run": "constraints.homopolymers.max_run",
    "max_homopolymer": "constraints.homopolymers.max_run",
    "max_c_run": "constraints.homopolymers.per_base_max.C",
    "max_g_run": "constraints.homopolymers.per_base_max.G",
    "max_a_run": "constraints.homopolymers.per_base_max.A",
    "max_t_run": "constraints.homopolymers.per_base_max.T",
    "disallowed_homopolymer_runs": "constraints.homopolymers.per_base_max and/or avoid_sequences",
    "homopolymer_runs": "constraints.homopolymers.per_base_max and/or avoid_sequences",
    "homopolymer_exclusions": "constraints.homopolymers.per_base_max and/or avoid_sequences",
    "binding_site_constraints": "aso_overlap_requirement and minimum_overlap_bp",
    "overlap_requirement": "aso_overlap_requirement",
    "tile_overlap_requirement": "aso_overlap_requirement",
    "overlap_rule": "aso_overlap_requirement",
    "min_overlap_bp": "minimum_overlap_bp",
    "min_overlap": "minimum_overlap_bp",
    "minimum_overlap": "minimum_overlap_bp",
}
_CANONICAL_SPLICE_OBJECTIVE_SCOPES: Set[str] = {
    "specific_transcript",
    "specific_isoform",
    "aggregate_class",
    "default_exon_context",
}
_SPLICE_OBJECTIVE_SCOPE_ALIASES: Dict[str, str] = {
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
_CANONICAL_AGGREGATE_BASES: Set[str] = {
    "exon_presence",
    "role",
    "residual_other_isoforms",
}
_AGGREGATE_BASIS_ALIASES: Dict[str, str] = {
    "exon": "exon_presence",
    "exon_state": "exon_presence",
    "exon_inclusion": "exon_presence",
    "exon_exclusion": "exon_presence",
    "exon_presence_class": "exon_presence",
    "isoform_role": "role",
    "remaining": "residual_other_isoforms",
    "residual": "residual_other_isoforms",
    "other": "residual_other_isoforms",
    "other_isoforms": "residual_other_isoforms",
}
_AGGREGATE_PRESENCE_ALIASES: Dict[str, str] = {
    "include": "included",
    "includes": "included",
    "including": "included",
    "included": "included",
    "present": "included",
    "presence": "included",
    "retain": "included",
    "retained": "included",
    "exclude": "excluded",
    "excludes": "excluded",
    "excluding": "excluded",
    "excluded": "excluded",
    "absent": "excluded",
    "absence": "excluded",
    "skipped": "excluded",
    "missing": "excluded",
}
_SPLICE_OBJECTIVE_AGGREGATE_ALIAS_KEYS: Dict[str, str] = {
    "target_class": "objective_scope='aggregate_class' with aggregate_class",
    "isoform_class": "objective_scope='aggregate_class' with aggregate_class",
    "transcript_class": "objective_scope='aggregate_class' with aggregate_class",
    "aggregate_label": "isoform_label plus objective_scope='aggregate_class' with aggregate_class",
    "aggregate_basis": "aggregate_class.basis",
    "aggregate_presence": "aggregate_class.presence",
    "exon_presence": "aggregate_class.presence",
    "isoform_group": "objective_scope='aggregate_class' with aggregate_class",
    "transcript_group": "objective_scope='aggregate_class' with aggregate_class",
}
_SPLICE_OBJECTIVE_TRANSCRIPT_FIELDS: Tuple[str, ...] = (
    "transcript_id",
    "target_transcript_id",
    "ensembl_transcript_id",
    "transcript",
    "reference_accession",
)


def _normalize_splice_objective_scope(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return ""
    text = _SPLICE_OBJECTIVE_SCOPE_ALIASES.get(text, text)
    return text if text in _CANONICAL_SPLICE_OBJECTIVE_SCOPES else ""


def _normalize_aggregate_basis(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return ""
    text = _AGGREGATE_BASIS_ALIASES.get(text, text)
    return text if text in _CANONICAL_AGGREGATE_BASES else ""


def _normalize_aggregate_presence(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return ""
    text = _AGGREGATE_PRESENCE_ALIASES.get(text, text)
    return text if text in {"included", "excluded"} else ""


def _normalize_splice_aggregate_class(
    value: Any,
    objective: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    source = value if isinstance(value, dict) else {}
    objective = objective if isinstance(objective, dict) else {}
    basis = _normalize_aggregate_basis(source.get("basis") or objective.get("aggregate_basis"))
    if not basis and source:
        basis = _normalize_aggregate_basis(source.get("type") or source.get("kind") or source.get("class"))
    if not basis:
        return {}

    normalized: Dict[str, Any] = {"basis": basis}
    if basis == "exon_presence":
        exon_values = []
        for raw in (
            source.get("exon_label"),
            source.get("exon_labels"),
            objective.get("exon_label"),
            objective.get("exon_labels"),
        ):
            from aso_agents.feature_identity import exon_number
            for value in raw if isinstance(raw, list) else [raw]:
                number = exon_number(value)
                label = number if number is not None else value.strip() if isinstance(value, str) else None
                if label and label not in exon_values:
                    exon_values.append(label)
        explicit_index = source.get('exon_index', objective.get('exon_index'))
        if type(explicit_index) is int and explicit_index > 0:
            normalized['exon_index'] = explicit_index
        if not exon_values and 'exon_index' not in normalized:
            return {}
        if exon_values:
            normalized["exon_label"] = exon_values[0]
        if len(exon_values) > 1:
            normalized["exon_labels"] = exon_values
        presence = _normalize_aggregate_presence(
            source.get("presence")
            or source.get("exon_presence")
            or objective.get("aggregate_presence")
            or objective.get("exon_presence")
        )
        if not presence:
            return {}
        normalized["presence"] = presence
    elif basis == "role":
        role = str(source.get("role") or objective.get("role") or "").strip().lower()
        if role not in {"beneficial", "pathogenic", "context"}:
            return {}
        normalized["role"] = role
    elif basis == "residual_other_isoforms":
        pass

    label = str(source.get("label") or "").strip()
    if label:
        normalized["label"] = label
    return normalized


def _splice_aggregate_class_key(objective: Dict[str, Any], isoform_label: Any = None) -> str:
    label = str(isoform_label or objective.get("isoform_label") or objective.get("label") or "").strip()
    if label:
        return label
    aggregate_class = _normalize_splice_aggregate_class(objective.get("aggregate_class"), objective)
    basis = str(aggregate_class.get("basis") or "aggregate_class").strip() or "aggregate_class"
    parts = ["aggregate", basis]
    if basis == "exon_presence":
        exon_label = aggregate_class.get("exon_label")
        if exon_label:
            parts.append(f"exon_{exon_label}")
        if aggregate_class.get("presence"):
            parts.append(str(aggregate_class["presence"]))
    elif basis == "role" and aggregate_class.get("role"):
        parts.append(str(aggregate_class["role"]))
    elif basis == "residual_other_isoforms":
        parts.append("residual")
    return ":".join(parts)


def _iter_splice_isoform_objective_records(payload: Any) -> List[Tuple[str, Dict[str, Any]]]:
    records: List[Tuple[str, Dict[str, Any]]] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            raw_objectives = value.get("splice_isoform_objectives")
            if isinstance(raw_objectives, list):
                for idx, objective in enumerate(raw_objectives):
                    if isinstance(objective, dict):
                        records.append((f"{path}.splice_isoform_objectives[{idx}]", objective))
            for key, child in value.items():
                child_path = f"{path}.{key}" if path else str(key)
                _walk(child, child_path)
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                _walk(item, f"{path}[{idx}]")

    _walk(payload, "$")
    return records


def _splice_objective_has_transcript_or_artifact_reference(objective: Dict[str, Any]) -> bool:
    for field in _SPLICE_OBJECTIVE_TRANSCRIPT_FIELDS + ("snapgene_path", "artifact_ref", "artifact_ref_path"):
        if str(objective.get(field) or "").strip():
            return True
    return False


def _find_splice_objective_schema_violations(payload: Any, *, limit: int = 80) -> List[Dict[str, str]]:
    violations: List[Dict[str, str]] = []
    for path, objective in _iter_splice_isoform_objective_records(payload):
        if len(violations) >= limit:
            break
        raw_scope = objective.get("objective_scope")
        scope = _normalize_splice_objective_scope(raw_scope)
        if raw_scope not in (None, "") and not scope:
            violations.append(
                {
                    "path": f"{path}.objective_scope",
                    "key": "objective_scope",
                    "replacement": (
                        "one of specific_transcript, specific_isoform, aggregate_class, "
                        "default_exon_context"
                    ),
                    "category": "splice_isoform_objective",
                }
            )
            if len(violations) >= limit:
                break

        for key in _SPLICE_OBJECTIVE_AGGREGATE_ALIAS_KEYS:
            if key in objective:
                violations.append(
                    {
                        "path": f"{path}.{key}",
                        "key": key,
                        "replacement": _SPLICE_OBJECTIVE_AGGREGATE_ALIAS_KEYS[key],
                        "category": "splice_isoform_objective",
                    }
                )
                if len(violations) >= limit:
                    break
        if len(violations) >= limit:
            break

        aggregate_raw = objective.get("aggregate_class")
        aggregate_norm = _normalize_splice_aggregate_class(aggregate_raw, objective)
        if aggregate_raw not in (None, "", [], {}) and scope != "aggregate_class":
            violations.append(
                {
                    "path": f"{path}.objective_scope",
                    "key": "objective_scope",
                    "replacement": "set objective_scope='aggregate_class' when aggregate_class is present",
                    "category": "splice_isoform_objective",
                }
            )
        elif scope == "aggregate_class" and not aggregate_norm:
            violations.append(
                {
                    "path": f"{path}.aggregate_class",
                    "key": "aggregate_class",
                    "replacement": (
                        "canonical aggregate_class, e.g. {basis:'exon_presence', exon_label:int|str, "
                        "presence:'included'|'excluded'}, {basis:'role', role:'beneficial'|'pathogenic'|'context'}, "
                        "or {basis:'residual_other_isoforms'}"
                    ),
                    "category": "splice_isoform_objective",
                }
            )
        elif (
            raw_scope in (None, "")
            and not _splice_objective_has_transcript_or_artifact_reference(objective)
        ):
            violations.append(
                {
                    "path": f"{path}.objective_scope",
                    "key": "objective_scope",
                    "replacement": (
                        "add objective_scope so the item is classified as specific_isoform, aggregate_class, "
                        "or default_exon_context without relying on labels/rationale text"
                    ),
                    "category": "splice_isoform_objective",
                }
            )
    return violations


def _coerce_positive_int(value: Any) -> Optional[int]:
    """Best-effort conversion of mixed inputs (e.g., '15 nt') into a positive integer."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            num = int(round(float(value)))
        except Exception:
            return None
        return num if num > 0 else None
    text = str(value).strip()
    if not text:
        return None
    digits: List[str] = []
    for ch in text:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if not digits:
        return None
    candidate = int("".join(digits))
    return candidate if candidate > 0 else None


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _normalize_strand(value: Any) -> Optional[str]:
    if value in {"+", "-"}:
        return value
    if value == 1:
        return "+"
    if value == -1:
        return "-"
    return None


def _parse_site_label(label: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    if not label:
        return None, None
    match = re.match(r"(?P<kind>[A-Za-z_]+)@(?P<pos>\d+)", label)
    if match:
        return match.group("kind"), int(match.group("pos"))
    match = re.match(r"(?P<kind>[A-Za-z_]+)(?P<pos>\d+)", label)
    if match:
        return match.group("kind"), int(match.group("pos"))
    return None, None


def _load_json_path(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _normalize_safeguards(safeguards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for guard in safeguards or []:
        if not isinstance(guard, dict):
            continue
        label = guard.get("label")
        if not label or label in seen:
            continue
        if guard.get("max_increase") is not None:
            direction = "increase"
        elif guard.get("max_decrease") is not None:
            direction = "decrease"
        else:
            direction = "neutral"
        normalized.append(
            {
                "label": label,
                "direction": direction,
                "max_abs_delta": guard.get("max_abs_delta"),
                "max_increase": guard.get("max_increase"),
                "max_decrease": guard.get("max_decrease"),
                "note": guard.get("note"),
            }
        )
        seen.add(label)
    return normalized
