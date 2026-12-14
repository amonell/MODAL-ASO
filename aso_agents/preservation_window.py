"""Diagnose disjoint prediction windows without weakening transcript preservation."""
from collections import defaultdict
from pathlib import Path
import re

from .artifact_io import write_json
from .runtime_warnings import emit_warning
from .splice_safeguards import physical_site
from .route_checks import checked_counts


def disjoint_windows(references, required, evaluation_sites, radius):
    """Find a pair of required sites that cannot share any ASO midpoint.

    Only compare sites with a single attested physical identity shared by the
    prediction input and the reference. No conflict is not evidence of coverage.
    """
    if type(radius) is not int or radius < 0 or len(required) < 2:
        return None
    measured = defaultdict(set)
    for entry in evaluation_sites:
        if not isinstance(entry, dict):
            continue
        name = entry.get("canonical_label")
        if not isinstance(name, str) or name not in required:
            continue
        # A record without a declared kind can be evaluated at either end.
        # Such a record cannot prove a conflict at one named coordinate.
        kind = entry.get("site_kind")
        point = entry.get(kind) if kind in ("acceptor", "donor") else None
        identity = physical_site({**point, "site": kind}) if isinstance(point, dict) else None
        measured[name].add(identity)
    by_reference = defaultdict(list)
    for name in sorted(required):
        locations = measured.get(name, set())
        if len(locations) != 1 or None in locations:
            continue
        (identity,) = locations
        chrom, strand, kind, position = identity
        evidence = references.get(name)
        if (
            name != f"{kind}@{position}"
            or not isinstance(evidence, list)
            or {physical_site(site) if isinstance(site, dict) else None for site in evidence}
            != {identity}
        ):
            continue
        by_reference[chrom, strand].append((position, name))
    for (chrom, strand), sites in sorted(by_reference.items()):
        left, first = min(sites)
        right, last = max(sites)
        if right - left <= 2 * radius:
            continue
        return {
            "status": "no_shared_prediction_window",
            "backend": "splicetransformer",
            "chromosome": chrom,
            "strand": strand,
            "radius_bp": radius,
            "span_bp": right - left,
            "required_sites": sorted(required),
            "witnesses": [first, last],
            "message": (
                f"Two required preservation sites are {right-left:,} bases apart. "
                f"MODAL-ASO checks sites within {radius:,} bases of each ASO midpoint with SpliceTransformer. "
                "No ASO can have predictions at both sites under this plan. "
                "The software will retain the requested protections and report missing predictions."
            ),
        }
    return None


def plan_conflicts(goal, jobs, *, scope_job, effective_plan, runtime):
    """Use the same job-specific routing plan as selection, before tiling begins."""
    if not jobs or not any(
        isinstance(target, dict) and target.get("action") == "preserve"
        for section in [goal, *(goal.get("design_programs") or [])]
        if isinstance(section, dict)
        for target in section.get("preservation_targets") or []
    ):
        return []
    from .splicing_agent import resolve_splice_eval_backend, SPLICE_EVAL_NEARBY_SITE_RADIUS_BP

    if resolve_splice_eval_backend(goal.get("species")).get("backend") != "splicetransformer":
        return []
    sites = runtime._build_splice_sites_for_eval(goal, None, window_bp=10)
    conflicts = []
    for index, job in enumerate(jobs, 1):
        local = scope_job(structured_goal=goal, job=job)
        plan = effective_plan(local)
        if not plan:
            continue
        refs, required = runtime._routing_preservation_context(local, plan)
        conflict = disjoint_windows(refs, required, sites, SPLICE_EVAL_NEARBY_SITE_RADIUS_BP)
        if conflict:
            conflicts.append({"job_id": job.get("job_id"), "job_number": index, **conflict})
    return conflicts


def record_warnings(run_dir, conflicts):
    """A warning about the current plan is never a prediction or an instruction to drop a site."""
    path = Path(run_dir) / "artifacts/design/preservation_windows.json"
    if not conflicts and not path.exists():
        return
    write_json(path, {"stage": "before_tiling", "conflicts": conflicts})
    for item in conflicts:
        emit_warning(
            f"Splice job {item['job_number']}. " + item["message"], category="Preservation checks"
        )


def _route_confirms_missing(route, required, witnesses):
    """The completed selection must independently show the missing required checks."""
    if type(route.get("count")) is not int or route["count"] != 0:
        return False
    counts = checked_counts(route)
    if not counts or not counts["primary_pass"]:
        return False
    passed = counts["primary_pass"]
    if counts["missing_only"] + counts["both"] != passed:
        return False
    guards = route.get("safeguards_applied")
    if not isinstance(guards, list) or any(not isinstance(g, dict) for g in guards):
        return False
    actual = [g.get("label") for g in guards if g.get("required") is True]
    if not all(isinstance(name, str) for name in actual) or sorted(actual) != required:
        return False
    missing = counts.get("required_sites_missing")
    return (
        isinstance(missing, dict)
        and all(key in required and type(n) is int and 0 < n <= passed for key, n in missing.items())
        and sum(missing.get(key, 0) for key in witnesses) >= passed
    )


def confirmed_window_messages(record, summary):
    """Derive text from the current job and verified counts. Never repeat saved prose."""
    if not isinstance(record, dict) or record.get("stage") != "before_tiling":
        return []
    entries = record.get("conflicts")
    goals = summary.get("goals") if isinstance(summary, dict) else None
    if not isinstance(entries, list) or not entries or not isinstance(goals, list):
        return []
    from .splicing_agent import SPLICE_EVAL_NEARBY_SITE_RADIUS_BP

    messages = []
    for item in entries:
        if not isinstance(item, dict) or item.get("status") != "no_shared_prediction_window":
            continue
        job, number = item.get("job_id"), item.get("job_number")
        if not isinstance(job, str) or not job.strip() or type(number) is not int or number < 1:
            continue
        radius, span = item.get("radius_bp"), item.get("span_bp")
        if (
            item.get("backend") != "splicetransformer"
            or type(radius) is not int
            or radius != SPLICE_EVAL_NEARBY_SITE_RADIUS_BP
            or type(span) is not int
            or span <= 2 * radius
        ):
            continue
        required, witnesses = item.get("required_sites"), item.get("witnesses")
        if (
            not isinstance(required, list)
            or not isinstance(witnesses, list)
            or len(witnesses) != 2
            or not all(
                isinstance(name, str)
                and re.fullmatch(r"(acceptor|donor)@[1-9][0-9]{0,11}", name)
                and name in required
                for name in witnesses
            )
        ):
            continue
        left, right = (int(name.split("@")[1]) for name in witnesses)
        if right - left != span:
            continue
        if any(
            isinstance(g, dict)
            and g.get("job_id") == job
            and _route_confirms_missing(g, required, witnesses)
            for g in goals
        ):
            messages.append(
                f"In splice job {number}, two sites that had to be preserved were {span:,} bases apart. "
                f"MODAL-ASO requested SpliceTransformer predictions within {radius:,} bases of each ASO midpoint. "
                "No ASO could cover both checks. The missing predictions leave the effect on the protected transcript unknown."
            )
    return messages
