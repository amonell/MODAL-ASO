"""Values shared by the request parser, execution pipeline and report builder."""

from typing import Any, Dict, List, Optional


def normalize_design_program_site_kind(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "3ss": "acceptor",
        "acceptor_site": "acceptor",
        "splice_acceptor": "acceptor",
        "5ss": "donor",
        "donor_site": "donor",
        "splice_donor": "donor",
        "splice_site": "both",
        "junction": "both",
        "both_sites": "both",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"acceptor", "donor", "both"} else ""


def normalize_design_program_site_context(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "site": "site_window",
        "window": "site_window",
        "splice_site": "site_window",
        "splice_window": "site_window",
        "junction_window": "site_window",
        "upstream_intronic": "upstream_intron",
        "intronic_upstream": "upstream_intron",
        "upstream_intron_window": "upstream_intron",
        "downstream_intronic": "downstream_intron",
        "intronic_downstream": "downstream_intron",
        "downstream_intron_window": "downstream_intron",
        "exonic": "exon_body",
        "exonic_side": "exon_body",
        "exon": "exon_body",
        "exon_window": "exon_body",
    }
    normalized = aliases.get(text, text)
    return normalized if normalized in {"site_window", "upstream_intron", "downstream_intron", "exon_body"} else ""


def has_splice_objective_signal(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    splice_objective = payload.get("splice_objective")
    if isinstance(splice_objective, dict) and any(value not in (None, "", [], {}) for value in splice_objective.values()):
        return True
    for key in (
        "splice_isoform_objectives",
        "splice_site_plan",
        "site_direction_hints",
        "explicit_splice_targets",
    ):
        value = payload.get(key)
        if isinstance(value, list) and value:
            return True
    return False


def normalize_isoform_transcript_confirmation_items(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, dict):
        items = list(raw.values())
    elif isinstance(raw, list):
        items = raw
    else:
        return []

    normalized: List[Dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        isoform_label = str(entry.get("isoform_label") or "").strip()
        if not isoform_label:
            continue
        item: Dict[str, Any] = {"isoform_label": isoform_label}
        for field in (
            "decision",
            "transcript_id",
            "suggested_transcript_id",
            "lookup_source",
            "versioned_id",
            "feature",
            "selection_reason",
            "method",
            "confidence",
            "rationale",
            "evidence_summary",
            "display_name",
            "description",
            "note",
            "raw_answer",
            "delegation_quote",
            "error",
        ):
            value = entry.get(field)
            if value is None:
                continue
            text = str(value).strip()
            if text:
                item[field] = text
        for field in ("is_default", "equal_matches"):
            if entry.get(field) is True:
                item[field] = True
        evidence_refs = entry.get("evidence_refs")
        if isinstance(evidence_refs, list):
            refs = list(
                dict.fromkeys(
                    str(value).strip()
                    for value in evidence_refs
                    if str(value).strip()
                )
            )
            if refs:
                item["evidence_refs"] = refs
        normalized.append(item)
    return normalized


def register_pipeline_alert(
    structured_goal: Optional[Dict[str, Any]],
    final_payload: Optional[Dict[str, Any]],
    message: str,
) -> None:
    if not message:
        return
    if isinstance(structured_goal, dict):
        alerts = structured_goal.setdefault("pipeline_alerts", [])
        if message not in alerts:
            alerts.append(message)
    if isinstance(final_payload, dict):
        alerts = final_payload.setdefault("pipeline_alerts", [])
        if message not in alerts:
            alerts.append(message)


def parse_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None
