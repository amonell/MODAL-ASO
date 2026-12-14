"""Check default search centers against the existing preservation rule.

No changes to explicit regions, the measurement plan or the reference catalog.
A distant protected junction is still protected and its response remains unknown.
"""
import re

from .preservation import partition_primary_routes, protected_junctions
from .preservation_context import preservation_reference_context
from .splice_reference_scope import measurement_site_exon_membership
from .splice_safeguards import physical_site


# A user or controller supplied scope takes precedence over default exploration.
_FIXED = (
    "target_region",
    "region_constraints",
    "explicit_splice_targets",
    "region_rows",
    "anchor_sites",
    "anchor_site_records",
    "candidate_sites",
    "routing_candidate_sites",
    "target_site",
    "site",
    "position",
    "start",
    "end",
    "aso_overlap_requirement",
    "splice_event",
    "rbp_binding",
    "motif_tiling",
    "exon_labels",
    "exon_label",
    "focus_exons_only",
    "execution_policy",
    "flanks",
    "region_bed",
    "steric_bed",
    "safeguards",
    "safeguard_candidates",
    "required_sites",
    "safeguards_json",
    "guard_policy",
    "splice_strategy_analysis",
    "steric_site_candidates",
    "routing_local_splice_site_plan",
    "routing_job",
    "preservation_sites",
    "splice_site_constraints",
    "monitoring_sites",
    "max_abs_delta",
    "max_increase",
    "max_decrease",
    "required",
    "locked",
    "safeguard",
    "site_label",
    "canonical_label",
    "guard_policy_source",
    "guard_tolerance",
)


def _fixed(record):
    return any(record.get(k) not in (None, "", [], {}) for k in _FIXED)


def _default_request(goal, program):
    if not isinstance(program, dict) or program.get("targeting_policy") != "default_exploratory":
        return False
    if (
        program.get("target_type") != "isoform"
        or program.get("intent") != "splice_modulation"
        or program.get("desired_delta") != "decrease"
        or not isinstance(program.get("isoform_label"), str)
        or program.get("run_splice_eval") is not True
        or program.get("run_splice_router") is not True
    ):
        return False
    programs = goal.get("design_programs")
    if not isinstance(programs, list) or len(programs) != 1 or programs[0] != program:
        return False
    for record in (goal, program):
        if _fixed(record):
            return False
        targets = record.get("evaluation_targets") or []
        if not isinstance(targets, list) or any(not isinstance(t, dict) or _fixed(t) for t in targets):
            return False
        for name in ("constraints", "parameter_constraints"):
            limits = record.get(name) or {}
            if not isinstance(limits, dict) or any(
                key not in {"homopolymers", "allele_specific", "chemistry", "length"} for key in limits
            ):
                return False
    return True


def _verified_sites(goal, program, anchors, catalog, references, runtime, direction_for):
    """Require the original plan, the reference and the actual prediction input to agree."""
    from .gapmer_selectivity import resolve_catalog_label

    label = resolve_catalog_label(program["isoform_label"], catalog, catalog)
    transcript = program.get("transcript_id")
    if not label or (transcript and resolve_catalog_label(transcript, catalog, catalog) != label):
        return None
    planned = goal.get("splice_site_plan")
    if not isinstance(planned, list) or any(not isinstance(row, dict) for row in planned):
        return None
    requested = {}
    by_label = {}
    for row in planned:
        if row.get("site") in ("donor", "acceptor") and type(row.get("position")) is int:
            by_label.setdefault((row["site"], row["position"]), []).append(row)
    for entry in anchors:
        point = physical_site(entry)
        if point is None or entry.get("delta_direction") != "decrease":
            return None
        _, _, kind, position = point
        name = f"{kind}@{position}"
        if name in requested or entry.get("label") != name:
            return None
        matches = by_label.get((kind, position), [])
        if len(matches) != 1:
            return None
        row = matches[0]
        if (
            physical_site(row) != point
            or row.get("delta_direction") != "decrease"
            or any(row.get(k) and row[k] != name for k in ("label", "canonical_label", "site_label"))
            or direction_for(row, {"routing_job": program}) != "decrease"
            or any(
                row.get(k) is not None
                for k in (
                    "decision_direction",
                    "required",
                    "locked",
                    "monitoring_purpose",
                    "safeguard",
                    "requested",
                    "explicit",
                    "user_selected",
                    "guard_policy_source",
                    "max_abs_delta",
                    "max_decrease",
                    "max_increase",
                )
            )
        ):
            return None
        members = measurement_site_exon_membership(row, catalog)
        if label not in members:
            return None
        if name in references and {physical_site(r) for r in references[name]} != {point}:
            return None
        requested[name] = point
    if len({point[:2] for point in requested.values()}) != 1:
        return None
    resolved = {name: set() for name in requested}
    for site in runtime._build_splice_sites_for_eval(goal, None, window_bp=10):
        name = site.get("canonical_label")
        if name not in resolved:
            continue
        kind = site.get("site_kind")
        ref = site.get(kind) if kind in ("acceptor", "donor") else None
        resolved[name].add(physical_site({**ref, "site": kind}) if isinstance(ref, dict) else None)
    return requested if all(resolved[k] == {pos} for k, pos in requested.items()) else None


def review_centers(goal, program, anchors, *, runtime, direction_for):
    """Return an audit only for already prohibited centers without a joint prediction window."""
    if len(anchors) < 2 or not _default_request(goal, program):
        return None
    targets = goal.get("preservation_targets")
    if (
        not isinstance(targets, list)
        or not targets
        or program.get("preservation_targets")
        or any(
            not isinstance(t, dict)
            or t.get("action") != "preserve"
            or t.get("preservation_target_type") not in ("isoform", "transcript")
            or _fixed(t)
            for t in targets
        )
    ):
        return None
    from .splicing_agent import resolve_splice_eval_backend, SPLICE_EVAL_NEARBY_SITE_RADIUS_BP

    backend = resolve_splice_eval_backend(goal.get("species")).get("backend")
    radius = SPLICE_EVAL_NEARBY_SITE_RADIUS_BP
    if backend != "splicetransformer" or type(radius) is not int or radius < 0:
        return None
    catalog = {**(goal.get("all_transcripts_full") or {}), **(goal.get("isoform_transcripts") or {})}
    context = preservation_reference_context(goal, catalog)
    if len(context) != len(targets) or any(t["resolution_status"] != "resolved" for t in context):
        return None
    refs = protected_junctions(goal)
    if not refs:
        return None
    points = _verified_sites(goal, program, anchors, catalog, refs, runtime, direction_for)
    if not points:
        return None
    eligible, blocked = partition_primary_routes(
        anchors,
        refs,
        label_for=lambda row: row["label"],
        direction_for=lambda row: row["delta_direction"],
    )
    if not eligible or not blocked:
        return None
    active = [row["label"] for row in eligible]
    excluded = []
    kept = []
    for row in blocked:
        name = row["label"]
        # Even a single potential joint measurement keeps the original center.
        distance = min(abs(points[name][-1] - points[other][-1]) for other in active)
        (kept if distance <= 2 * radius else excluded).append(name)
    if not excluded:
        return None
    return dict(
        backend=backend,
        radius_bp=radius,
        eligible=active,
        kept_protected=kept,
        excluded_centers=excluded,
        coverage="unmeasured_at_distant_sites",
    )


def coverage_note(goal):
    """Render a numeric warning only for the current, attached exploration plan."""
    if not isinstance(goal, dict):
        return []
    plan = goal.get("steric_exploration_plan")
    programs = goal.get("design_programs")
    if (
        not isinstance(plan, dict)
        or plan.get("status") != "derived"
        or not isinstance(plan.get("derivations"), list)
        or len(plan["derivations"]) != 1
        or not isinstance(programs, list)
        or len(programs) != 1
    ):
        return []
    detail = plan["derivations"][0]
    program = programs[0]
    if not isinstance(detail, dict) or not isinstance(program, dict):
        return []
    audit = detail.get("anchor_review")
    if (
        not isinstance(audit, dict)
        or program.get("targeting_policy") != "exploratory_derived"
        or detail.get("anchor_source") != "directional_splice_sites"
        or audit.get("coverage") != "unmeasured_at_distant_sites"
        or audit.get("backend") != "splicetransformer"
        or type(audit.get("radius_bp")) is not int
        or audit["radius_bp"] < 0
    ):
        return []
    from .splicing_agent import SPLICE_EVAL_NEARBY_SITE_RADIUS_BP, resolve_splice_eval_backend

    groups = [audit.get(k) for k in ("eligible", "kept_protected", "excluded_centers")]
    if any(not isinstance(group, list) for group in groups):
        return []
    active, kept, excluded = groups
    all_names = active + kept + excluded
    if (
        not active
        or not excluded
        or audit["radius_bp"] != SPLICE_EVAL_NEARBY_SITE_RADIUS_BP
        or resolve_splice_eval_backend(goal.get("species")).get("backend") != audit["backend"]
        or any(
            not isinstance(s, str) or not re.fullmatch(r"(?:donor|acceptor)@[1-9][0-9]{0,12}", s)
            for s in all_names
        )
        or len(set(all_names)) != len(all_names)
    ):
        return []
    names = detail.get("anchor_site_labels")
    if (
        not isinstance(names, list)
        or names != program.get("anchor_sites")
        or not all(isinstance(s, str) for s in names)
        or len(names) != len(active + kept)
        or set(names) != set(active + kept)
    ):
        return []
    references = protected_junctions(goal)
    if not set(kept + excluded).issubset(references) or any(n in references for n in active):
        return []

    def pos(s):
        return int(s.split("@")[1])

    for name in kept + excluded:
        distant = all(abs(pos(name) - pos(other)) > 2 * audit["radius_bp"] for other in active)
        if distant != (name in excluded):
            return []
    count = len(excluded)
    sites = "one protected site" if count == 1 else f"{count} protected sites"
    return [
        f"MODAL-ASO excluded {sites} from the automatic search for intervention sites. "
        "Direct suppression would conflict with the request to preserve an RNA product. "
        "The excluded sites lie outside every prediction window that could include an eligible site. "
        "Their responses are unmeasured. Preservation of the full RNA products remains unknown."
    ]
