"""Separate a planner's preferred junction from a user-imposed binding restriction."""
from hashlib import sha256

from .evaluation_feature_identity import transcript_matches
from .splice_safeguards import physical_site, target_exon_pairs


def quoted_delegation(value, request, history):
    """Require the independent auditor's complete instruction, with no later answers.

    A fragment such as "choose a site" can lose a preceding negation or a
    following restriction. If the quote is incomplete, leave the plan alone.
    """
    if history or not isinstance(value, str) or not isinstance(request, str):
        return None
    quote = value.strip()
    if not quote or request.count(quote) != 1:
        return None
    before, _, after = request.partition(quote)
    stops = ".?!。？！\n"
    if before.rstrip(" \t\r") and before.rstrip(" \t\r")[-1] not in stops:
        return None
    if after.strip() and quote[-1] not in stops and after.lstrip(" \t\r")[0] not in stops:
        return None
    return {
        "quote": quote,
        "quote_start": len(before),
        "quote_end": len(before) + len(quote),
        "request_sha256": sha256(request.encode()).hexdigest(),
    }


def saved_delegation(payload, programs):
    """Bind permission to the original single-program request on resume."""
    if not isinstance(programs, list) or len(programs) != 1:
        return None
    audit = payload.get("final_payload", {}).get("request_obligation_audit")
    if not isinstance(audit, dict) or audit.get("status") != "accepted":
        return None
    evidence = audit.get("delegated_site_choice")
    if not isinstance(evidence, dict):
        return None
    if evidence == quoted_delegation(
        evidence.get("quote"), payload.get("request"), payload.get("qa_history")
    ):
        return dict(evidence)
    return None


_LOCATION_FIELDS = (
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
    "execution_policy",
)


def verified_alternatives(goal, program, entries, preferred):
    """Allow only the two independently planned, unique sides of one physical exon.

    Limit comparison to the existing transcript and direction. Never generate a
    new endpoint or turn a measurement, risk, or preservation site into an option.
    """
    if preferred not in ("acceptor", "donor") or not isinstance(program, dict):
        return None
    if (
        program.get("targeting_policy") != "default_exploratory"
        or program.get("intent") != "splice_modulation"
        or program.get("modality") != "steric"
        or program.get("site_kind") != preferred
        or program.get("target_type") not in (None, "exon", "transcript", "splice_" + preferred)
        or program.get("site_context") not in (None, "site_window")
        or goal.get("site_kind")
        or goal.get("site_context")
        or any(
            source.get(field) not in (None, "", [], {})
            for source in (goal, program)
            for field in _LOCATION_FIELDS
        )
        or any(
            source.get(key) not in (None, "", "default_exploratory")
            for source in (goal, program)
            for key in ("targeting_policy", "steric_targeting_policy")
        )
    ):
        return None
    reference = program.get("transcript_id")
    if (
        not isinstance(reference, str)
        or not reference
        or not isinstance(goal.get("isoform_transcripts"), dict)
    ):
        return None
    sides = [site for site in entries if site.get("delta_direction") in ("increase", "decrease")]
    if (
        len(sides) != 2
        or not all(physical_site(s) for s in sides)
        or {s.get("site") for s in sides} != {"donor", "acceptor"}
    ):
        return None
    for side in sides:
        if (
            side.get("uniqueness") != "unique"
            or side.get("covers_all_isoforms") is not False
            or not isinstance(side.get("exon_indices"), dict)
            or len(side["exon_indices"]) != 1
            or any(
                side.get(key)
                for key in (
                    "monitoring_purpose",
                    "shared_with_beneficial",
                    "conflict_between_objectives",
                    "required",
                    "preserved_isoforms",
                    "explicit_target_route_binding",
                )
            )
            or any(
                side.get(key) is not None for key in ("max_abs_delta", "max_increase", "max_decrease")
            )
        ):
            return None
    pairs = target_exon_pairs({**goal, "routing_job": program}, sides)
    left, right = map(physical_site, sides)
    if (
        left not in pairs
        or right not in pairs
        or pairs[left]["partner_key"] != right
        or pairs[right]["partner_key"] != left
    ):
        return None
    info = pairs[left]["references"][0]
    if (
        pairs[right]["references"] != [{**info, "partner_key": left}]
        or not transcript_matches(reference, info["reference_transcript_id"])
        or program.get("isoform_label") not in (None, info["isoform_label"])
        or any(
            source.get(field) not in (None, info["exon_index"])
            for source in (goal, program)
            for field in ("exon_index", "exon_ordinal", "exon_label")
        )
    ):
        return None
    return sides, {
        "initial_site_kind": preferred,
        "reference_transcript_id": info["reference_transcript_id"],
        "exon_index": info["exon_index"],
        "desired_effect": pairs[left]["desired_effect"],
        "acceptor_position": info["acceptor_position"],
        "donor_position": info["donor_position"],
    }
