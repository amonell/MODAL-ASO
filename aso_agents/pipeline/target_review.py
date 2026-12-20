"""Validate resolution findings against the supplied reference records."""

import json
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from . import model_calls, planning_agents
from .review_agents import (
    resolved_target_consistency_adjudication_agent, resolved_target_consistency_agent,
    resolved_target_consistency_verification_agent, TARGET_FEATURE_MAPPING_QUESTION,
)


def _resolved_target_consistency_schema(record_count: int) -> Dict[str, Any]:
    bounded_count = max(0, int(record_count))
    index_schema: Dict[str, Any] = {"type": "integer"}
    if bounded_count:
        index_schema.update({"minimum": 0, "maximum": bounded_count - 1})
    return {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["consistent", "needs_clarification"],
            },
            "record_findings": planning_agents._resolved_target_record_findings_schema(
                bounded_count,
                statuses=["satisfied", "contradicted", "not_verifiable"],
            ),
            "contradiction_record_indexes": {
                "type": "array",
                "maxItems": bounded_count,
                "uniqueItems": True,
                "items": index_schema,
            },
            "question": {"type": ["string", "null"]},
            "reason": {"type": ["string", "null"]},
        },
        "required": [
            "status",
            "record_findings",
            "contradiction_record_indexes",
            "question",
            "reason",
        ],
        "additionalProperties": False,
    }


_RELATIONAL_TARGET_REQUIREMENT_KINDS = frozenset(
    {
        "spatial_exclusion",
        "substitution_exclusion",
        "nomenclature_distinction",
        "alternate_feature_exclusion",
    }
)


def _resolved_target_required_capabilities(requirement_kind: str) -> Set[str]:
    if requirement_kind == "reference_identity_lock":
        return {"exact_reference_identity"}
    if requirement_kind == "annotated_junction_relation":
        return {"annotated_junction_geometry"}
    if requirement_kind == "explicit_window_definition":
        return {"explicit_window_geometry"}
    if requirement_kind in _RELATIONAL_TARGET_REQUIREMENT_KINDS or requirement_kind == "positive_mapping":
        return {"explicit_positive_mapping", "authoritative_relation_mapping"}
    if requirement_kind == "isoform_distinction":
        return {
            "explicit_positive_mapping",
            "authoritative_relation_mapping",
            "isoform_route_relation",
        }
    return set()


def _resolved_target_finding_capability_errors(
    findings: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    *,
    positive_status: str,
) -> List[str]:
    """Reject positive relational claims unsupported by typed resolution evidence."""

    if not records:
        return []
    records_by_index = {
        record.get("record_index"): record
        for record in records
        if isinstance(record, dict)
        and isinstance(record.get("record_index"), int)
        and not isinstance(record.get("record_index"), bool)
    }
    errors: List[str] = []
    for finding in findings:
        if not isinstance(finding, dict):
            continue
        if str(finding.get("status") or "").strip().lower() != positive_status:
            continue
        requirement_kind = str(
            finding.get("requirement_kind") or ""
        ).strip().lower()
        allowed = _resolved_target_required_capabilities(requirement_kind)
        if not allowed:
            continue
        record_index = finding.get("record_index")
        record = records_by_index.get(record_index)
        resolved = (
            record.get("resolved_target")
            if isinstance(record, dict)
            and isinstance(record.get("resolved_target"), dict)
            else {}
        )
        capabilities = {
            str(value).strip().lower()
            for value in resolved.get("evidence_capabilities") or []
            if str(value).strip()
        }
        if not capabilities.intersection(allowed):
            if requirement_kind == "reference_identity_lock":
                errors.append(
                    f"positive reference-identity finding for record {record_index} "
                    "lacks exact source-verified transcript/exon/anchor evidence"
                )
                continue
            errors.append(
                "positive relational finding for record "
                f"{record_index} lacks a relation-capable evidence source"
            )
    return errors


def _recover_resolved_target_consistency_clarification(
    candidate: Dict[str, Any],
    records: List[Dict[str, Any]],
    schema: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Recover clarification bookkeeping or unsupported positive relational claims."""

    findings = candidate.get("record_findings")
    findings = findings if isinstance(findings, list) else []
    if candidate.get("status") == "needs_clarification":
        # Findings are authoritative; this list is their redundant index summary.
        # Do not alter a finding, verdict, question or reason. Complete coverage,
        # valid indexes and every other scientific/structural guard still apply.
        recovered = deepcopy(candidate)
        recovered["contradiction_record_indexes"] = sorted({
            finding["record_index"] for finding in findings
            if isinstance(finding, dict) and isinstance(finding.get("record_index"), int)
            and not isinstance(finding["record_index"], bool)
            and finding.get("status") in {"contradicted", "not_verifiable"}
        })
        if not _resolved_target_consistency_contract_errors(
            recovered, record_count=len(records), schema=schema, records=records,
        ):
            return recovered
    capability_errors = _resolved_target_finding_capability_errors(
        findings,
        records,
        positive_status="satisfied",
    )
    contract_errors = _resolved_target_consistency_contract_errors(
        candidate,
        record_count=len(records),
        schema=schema,
        records=records,
    )
    if not capability_errors or contract_errors != capability_errors:
        return None

    records_by_index = {
        record.get("record_index"): record
        for record in records
        if isinstance(record, dict)
        and isinstance(record.get("record_index"), int)
        and not isinstance(record.get("record_index"), bool)
    }
    affected_indexes: List[int] = []
    recovered_findings: List[Dict[str, Any]] = []
    for finding in findings:
        recovered_finding = deepcopy(finding)
        record_index = recovered_finding.get("record_index")
        requirement_kind = str(
            recovered_finding.get("requirement_kind") or ""
        ).strip().lower()
        record = records_by_index.get(record_index)
        resolved = (
            record.get("resolved_target")
            if isinstance(record, dict)
            and isinstance(record.get("resolved_target"), dict)
            else {}
        )
        capabilities = {
            str(value).strip().lower()
            for value in resolved.get("evidence_capabilities") or []
            if str(value).strip()
        }
        allowed = _resolved_target_required_capabilities(requirement_kind)
        unsupported = (
            str(recovered_finding.get("status") or "").strip().lower()
            == "satisfied"
            and bool(allowed)
            and not capabilities.intersection(allowed)
        )
        if unsupported and isinstance(record_index, int) and not isinstance(record_index, bool):
            recovered_finding["status"] = "not_verifiable"
            recovered_finding["evidence_assessment"] = (
                "The resolved target lacks typed evidence capable of verifying "
                "this feature-identity relation."
            )
            affected_indexes.append(record_index)
        recovered_findings.append(recovered_finding)
    affected_indexes = sorted(set(affected_indexes))
    if not affected_indexes:
        return None
    recovered = {
        "status": "needs_clarification",
        "record_findings": recovered_findings,
        "contradiction_record_indexes": affected_indexes,
        "question": TARGET_FEATURE_MAPPING_QUESTION,
        "reason": (
            "The resolved target lacks typed evidence capable of verifying one or "
            "more requested feature-identity relations."
        ),
    }
    if _resolved_target_consistency_contract_errors(
        recovered,
        record_count=len(records),
        schema=schema,
        records=records,
    ):
        return None
    return recovered


def _record_findings(payload, record_count, errors, stage):
    """Check complete, unique record coverage for both review stages."""
    findings = payload.get("record_findings")
    findings = findings if isinstance(findings, list) else []
    finding_indexes = [
        item.get("record_index")
        for item in findings
        if isinstance(item, dict)
    ]
    expected_indexes = list(range(max(0, int(record_count))))
    if sorted(finding_indexes) != expected_indexes:
        errors.append(f"{stage} must return exactly one finding for every supplied record")
    return findings


def _resolved_target_consistency_contract_errors(
    payload: Dict[str, Any],
    *,
    record_count: int,
    schema: Dict[str, Any],
    records: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    errors = model_calls._json_schema_validation_errors(payload, schema)
    if errors:
        return errors
    status = str(payload.get("status") or "").strip().lower()
    findings = _record_findings(payload, record_count, errors, "review")
    non_satisfied_indexes = sorted(
        int(item.get("record_index"))
        for item in findings
        if isinstance(item, dict)
        and isinstance(item.get("record_index"), int)
        and not isinstance(item.get("record_index"), bool)
        and str(item.get("status") or "").strip().lower() != "satisfied"
    )
    errors.extend(
        _resolved_target_finding_capability_errors(
            findings,
            records or [],
            positive_status="satisfied",
        )
    )
    indexes = payload.get("contradiction_record_indexes")
    indexes = indexes if isinstance(indexes, list) else []
    question = str(payload.get("question") or "").strip()
    reason = str(payload.get("reason") or "").strip()
    if status == "consistent":
        if indexes or question or reason:
            errors.append(
                "consistent review must return no record indexes, question, or reason"
            )
        if non_satisfied_indexes:
            errors.append("consistent review requires every record finding to be satisfied")
    elif status == "needs_clarification":
        if not indexes:
            errors.append(
                "needs_clarification review must select at least one materialization record"
            )
        if not question:
            errors.append("needs_clarification review must return one question")
        if not reason:
            errors.append("needs_clarification review must return one reason")
        if sorted(indexes) != non_satisfied_indexes:
            errors.append(
                "needs_clarification record indexes must match non-satisfied findings"
            )
    if any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or index >= max(0, int(record_count))
        for index in indexes
    ):
        errors.append("review selected a materialization record index outside the supplied set")
    return errors


async def _run_resolved_target_consistency_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    records = (
        payload.get("materialization_records")
        if isinstance(payload.get("materialization_records"), list)
        else []
    )
    schema = _resolved_target_consistency_schema(len(records))
    agent = planning_agents._agent_with_strict_output_schema(
        resolved_target_consistency_agent,
        schema_name="aso_resolved_target_consistency_review",
        schema=schema,
    )
    return await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="resolved_target_consistency_agent",
        contract_validator=lambda result: _resolved_target_consistency_contract_errors(
            result,
            record_count=len(records),
            schema=schema,
            records=records,
        ),
        invalid_output_recovery=lambda candidate, _errors: (
            _recover_resolved_target_consistency_clarification(
                candidate,
                records,
                schema,
            )
        ),
    )


def _resolved_target_consistency_verification_schema(
    record_count: int,
) -> Dict[str, Any]:
    bounded_count = max(0, int(record_count))
    index_schema: Dict[str, Any] = {"type": "integer"}
    if bounded_count:
        index_schema.update({"minimum": 0, "maximum": bounded_count - 1})
    return {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["verified_consistent", "not_verified"],
            },
            "record_findings": planning_agents._resolved_target_record_findings_schema(
                bounded_count,
                statuses=["verified", "not_verified"],
            ),
            "affected_record_indexes": {
                "type": "array",
                "maxItems": bounded_count,
                "uniqueItems": True,
                "items": index_schema,
            },
            "reason": {"type": "string", "minLength": 1},
        },
        "required": [
            "status",
            "record_findings",
            "affected_record_indexes",
            "reason",
        ],
        "additionalProperties": False,
    }


def _resolved_target_consistency_verification_contract_errors(
    payload: Dict[str, Any],
    *,
    record_count: int,
    schema: Dict[str, Any],
    records: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    errors = model_calls._json_schema_validation_errors(payload, schema)
    if errors:
        return errors
    status = str(payload.get("status") or "").strip().lower()
    findings = _record_findings(payload, record_count, errors, "verification")
    not_verified_indexes = sorted(
        int(item.get("record_index"))
        for item in findings
        if isinstance(item, dict)
        and isinstance(item.get("record_index"), int)
        and not isinstance(item.get("record_index"), bool)
        and str(item.get("status") or "").strip().lower() == "not_verified"
    )
    errors.extend(
        _resolved_target_finding_capability_errors(
            findings,
            records or [],
            positive_status="verified",
        )
    )
    indexes = payload.get("affected_record_indexes")
    indexes = indexes if isinstance(indexes, list) else []
    reason = str(payload.get("reason") or "").strip()
    if status == "verified_consistent":
        if indexes:
            errors.append("verified_consistent must return no record indexes")
        if not_verified_indexes:
            errors.append(
                "verified_consistent requires every record finding to be verified"
            )
    elif status == "not_verified":
        if not indexes:
            errors.append("not_verified must select at least one materialization record")
        if sorted(indexes) != not_verified_indexes:
            errors.append(
                "not_verified record indexes must match not-verified findings"
            )
    if not reason:
        errors.append("verification must return one reason")
    if any(
        not isinstance(index, int)
        or isinstance(index, bool)
        or index < 0
        or index >= max(0, int(record_count))
        for index in indexes
    ):
        errors.append(
            "verification selected a materialization record index outside the supplied set"
        )
    return errors


async def _run_resolved_target_consistency_verification_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    review_input = (
        payload.get("review_input")
        if isinstance(payload.get("review_input"), dict)
        else {}
    )
    records = (
        review_input.get("materialization_records")
        if isinstance(review_input.get("materialization_records"), list)
        else []
    )
    schema = _resolved_target_consistency_verification_schema(len(records))
    agent = planning_agents._agent_with_strict_output_schema(
        resolved_target_consistency_verification_agent,
        schema_name="aso_resolved_target_consistency_verification",
        schema=schema,
    )
    return await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="resolved_target_consistency_verification_agent",
        contract_validator=(
            lambda result: _resolved_target_consistency_verification_contract_errors(
                result,
                record_count=len(records),
                schema=schema,
                records=records,
            )
        ),
    )


async def _run_resolved_target_consistency_adjudication_agent_once(
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    review_input = (
        payload.get("review_input")
        if isinstance(payload.get("review_input"), dict)
        else {}
    )
    records = (
        review_input.get("materialization_records")
        if isinstance(review_input.get("materialization_records"), list)
        else []
    )
    schema = _resolved_target_consistency_schema(len(records))
    agent = planning_agents._agent_with_strict_output_schema(
        resolved_target_consistency_adjudication_agent,
        schema_name="aso_resolved_target_consistency_adjudication",
        schema=schema,
    )
    return await model_calls._run_schema_validated_agent_once(
        agent=agent,
        prompt=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        schema=schema,
        error_prefix="resolved_target_consistency_adjudication_agent",
        contract_validator=lambda result: _resolved_target_consistency_contract_errors(
            result,
            record_count=len(records),
            schema=schema,
            records=records,
        ),
    )
