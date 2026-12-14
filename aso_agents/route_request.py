"""Keep the original request separate from a proposed site and its predicted response."""
from copy import deepcopy
from pathlib import Path
import re

from .shortlist_evidence import review_request
from .route_measurements import measurements


def saved_request(run_dir, context):
    """Use the same intake source as shortlist review. Child prompts can contain sibling tasks."""
    text = review_request(run_dir, context)
    if Path(run_dir).parent.name == "child_runs":
        return {
            "user_request": None,
            "scoped_task": text or None,
            "request_source": "child_task" if text else "unavailable",
        }
    if text:
        return {"user_request": text, "request_source": "saved_request"}
    return {}


def ranker_context(goal, job):
    """Keep the physical scope of a plan without inferring who chose it."""
    saved = goal.get("_ranking_request")
    if isinstance(saved, dict) and saved.get("request_source") in ("child_task", "unavailable"):
        source = {
            "user_request": None,
            "scoped_task": saved.get("scoped_task"),
            "request_source": saved["request_source"],
        }
    elif (
        isinstance(saved, dict)
        and saved.get("request_source") == "saved_request"
        and isinstance(saved.get("user_request"), str)
        and saved["user_request"].strip()
    ):
        source = {"user_request": saved["user_request"].strip(), "request_source": "saved_request"}
    else:
        text = next(
            (
                value.strip()
                for field in ("user_request", "request", "request_text")
                if isinstance((value := goal.get(field)), str) and value.strip()
            ),
            None,
        )
        source = {"user_request": text, "request_source": "structured_goal" if text else "unavailable"}
    scoped = deepcopy(job)
    for field in ("targeting_policy", "steric_targeting_policy"):
        if scoped.get(field) == "explicit_user_region":
            scoped[field] = "fixed_region"
    return {**source, "job": scoped}


# A site may come from program planning, reference resolution or the researcher.
# Keep a model's unsupported attribution in the raw trace only. Asking for an
# outcome or a direction of change says nothing about who chose a binding site.
_ATTRIBUTION = re.compile(
    r"\b(?:user|researcher|requester|you)(?:['’]s)?[ -]+(?:specified|nominated|defined|chosen|requested|selected|picked|provided|supplied|asked|preferred|designated|wants?)\b"
    r"|\b(?:requested|specified|chosen|selected|nominated|supplied|provided)\s+by\s+(?:the\s+)?(?:user|researcher|requester|you)\b"
    r"|\b(?:requested|user[- ]specified|user[- ]defined|your)\b(?![- ]direction\b)[^.!?;]{0,48}\b(?:sites?|donors?|acceptors?|junctions?|windows?|intervals?|regions?|coordinates?|positions?|anchors?|footprints?)\b",
    re.IGNORECASE,
)


def response_evidence(entry, rationale):
    """When the source of a site is unclear, show the measured support instead."""
    if not _ATTRIBUTION.search(rationale):
        return rationale
    values = measurements(entry)
    count = values.get("measurement_count")
    supporting = values.get("observed_directional_support")
    if type(count) is int and type(supporting) is int and count > 0 and 0 <= supporting <= count:
        return (
            f"At this site, {supporting:,} of {count:,} recorded predictions supported the planned "
            "direction of change. The table shows the strongest changes in both directions."
        )
    return "The analysis evaluated this site as part of the splice plan. The source of the site choice is unverified."


def response_summary(summary):
    if _ATTRIBUTION.search(summary):
        return "This summary covers the splice sites in the analysis plan. See the individual predictions for evidence."
    return summary
