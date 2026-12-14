"""Bind the two sides of a native comparison to the observations they actually cite."""
from aso_agents.artifact_io import file_sha256, json_sha256
from aso_agents.evaluation_response_audit import pointer_value
from aso_agents.shortlist_evidence import citation, evidence_catalog
from aso_agents.shortlist_facts import has_fact_marker
from consistency_sandbox.compare_runs import read_object


def _resolve(pool, catalog, ref):
    # Resolve both coordinate systems. A real observation in another record
    # or a value copied into the explanation alone cannot support this claim.
    entry = catalog[ref["candidate_id"]]
    fresh = citation(entry, ref["path"])
    if json_sha256(fresh) != json_sha256(ref):
        raise ValueError("Saved citation disagrees with the assessed molecule or field")
    path = fresh["source_pointer"]
    value = pointer_value(pool, path)
    if json_sha256(value) != json_sha256(fresh["value"]):
        raise ValueError("Citation disagrees with its original source row")
    return path, value, json_sha256(entry["identity"])


def _check_text(record, *fields):
    for field in fields:
        value = record.get(field)
        if isinstance(value, str) and has_fact_marker(value):
            raise ValueError(f"Unresolved fact marker in {field}")


def _member(pool, catalog, row):
    review = row["recommendation_review"]
    _check_text(row, "reason", "tradeoff", "panel_role")
    _check_text(review, "why_chosen", "tradeoff", "panel_role")
    owner = review["candidate_id"]
    member = json_sha256(row["molecule_identity"])
    if (member != json_sha256(catalog[owner]["identity"])
            or row["reason"] != review["why_chosen"] or row["tradeoff"] != review["tradeoff"]):
        raise ValueError("Explanation does not match the recommended molecule")
    evidence = review["evidence"]
    if not evidence or review["evidence_paths"] != [r["path"] for r in evidence]:
        raise ValueError("Recommendation is missing its declared citations")
    own, compared = {}, {}
    for ref in evidence:
        path, value, source = _resolve(pool, catalog, ref)
        if source != member:
            raise ValueError("Supporting citation belongs to a different molecule")
        own[path] = value
    for ref in review["comparison_evidence"]:
        path, value, source = _resolve(pool, catalog, ref)
        compared.setdefault(source, {})[path] = value
    return {"order": row["recommendation_order"], "member_sha256": member,
            "own": own, "compared_by_member_sha256": compared}


def verified_sources(path, panel):
    """Keep only the cited facts. No model-written values or local filenames."""
    if file_sha256(path) != panel.get("pool_sha256"):
        raise ValueError("Assessed pool digest differs from the reviewed shortlist")
    pool = read_object(path)
    try:
        review = panel.get("review") or {}
        _check_text(review, "summary", "size_reason")
        for item in (review.get("recommendations") or {}).values():
            _check_text(item, "why_chosen", "tradeoff", "panel_role")
        catalog = evidence_catalog(pool["rows"])
        evidence = [_member(pool, catalog, row) for row in panel["records"]]
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("Incomplete or invalid native panel evidence") from exc
    if file_sha256(path) != panel["pool_sha256"]:
        raise ValueError("Assessed pool changed during evidence review")
    return evidence


def with_reference_sources(root, output):
    """Preserve old winning output digests when loading separately verified facts."""
    if "reviewed_panel" not in output or "cited_evidence" in output:
        return output
    digest = json_sha256(output)
    path = root / "panel_sources" / (digest + ".json")
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("The older panel needs its original verified source record before comparison")
    record = read_object(path)
    evidence = record["cited_evidence"]
    if (record["output_sha256"] != digest or record["evidence_sha256"] != json_sha256(evidence)
            or [(e["order"], e["member_sha256"]) for e in evidence] !=
               [(r["order"], r["member_sha256"]) for r in output["reviewed_panel"]]):
        raise ValueError("Reference evidence is inconsistent with the saved panel")
    return {**output, "cited_evidence": evidence}
