"""Export the saved splice windows without choosing among alternative predictions."""

from .splice_prediction_records import SITE_METRICS


def _pair_scope(site):
    if not any(name in site["scores"] for name in ("delta_inclusion_deletion", "delta_inclusion_replacement")):
        return "no pair score"
    annotations = site.get("annotation") or {}
    a, d = (annotations.get(role) or {} for role in ("acceptor", "donor"))
    if "transcript end" in (a.get("match"), d.get("match")):
        return "includes transcript end"
    if (not a.get("transcript_id") or a["transcript_id"] != d.get("transcript_id")
            or not all(edge.get("exon") and edge.get("match") in {"exon edge", "adjacent intronic base"}
                       for edge in (a, d))):
        return "unresolved"
    return "same exon" if a["exon"] == d["exon"] else "different exons"


def end_pairs(trace):
    """A transcript end is not an internal splice junction, even with a pair score."""
    count = 0
    examples = []
    for item in trace["observations"]:
        for index, site in enumerate(item["sites"], 1):
            if _pair_scope(site) != "includes transcript end":
                continue
            count += 1
            if len(examples) < 3:
                annotation = site["annotation"]
                ends = [k for k in ("acceptor", "donor")
                        if (annotation.get(k) or {}).get("match") == "transcript end"]
                examples.append({"call": item["call"], "row": item["row"], "site": index,
                                 "transcript": annotation[ends[0]]["transcript_id"], "terminal": ends})
    return {"count": count, "examples": examples} if count else None


def summary(trace):
    counts = [0, 0]
    for item in trace["observations"]:
        for site in item["sites"]:
            counts[int(bool(site["scores"]))] += 1
    return {"scored_site_records": counts[1], "unscored_site_records": counts[0],
            "pairs_at_transcript_ends": (end_pairs(trace) or {}).get("count", 0)}


def _window(site, kind):
    point = site.get(kind)
    annotation = (site.get("annotation") or {}).get(kind) or {}
    pos = point if isinstance(point, dict) else {}
    return {kind + "_center1": pos.get("position"), kind + "_window_bp": pos.get("window_bp"),
            kind + "_exon": annotation.get("exon"), kind + "_match": annotation.get("match")}


def measurement_rows(entries, evidence):
    """One row per site, or a row explaining why an input or rank has no sites."""
    callers = {v["call"]: v for v in evidence["runs"]}
    for entry, trace in zip(entries, evidence["ranked"], strict=True):
        for item in trace["observations"] or [{}]:
            run = callers.get(item.get("call"), {})
            method = run.get("method", {})
            first, second = method.get("labels", (None, None))
            left, right = item.get("evaluation_span") or (None, None)
            for i, site in enumerate(item.get("sites") or [{}], 1):
                scores = site.get("scores", {})
                yield {
                    "rank": trace["rank"], "binding_transcript": entry["transcript_id"],
                    "chrom": entry["chrom"], "target_strand": entry["target_strand"],
                    "call": item.get("call"), "input_row": item.get("row"),
                    "site_index": i if site else None, "label": site.get("label"),
                    "prediction_transcript": run.get("transcript"), "reference": run.get("reference"),
                    "input_strand": item.get("input_strand"), "prediction_strand": item.get("prediction_strand"),
                    "span_start1": left, "span_end1": right, "predictor": method.get("predictor"),
                    "settings": method.get("settings"), "first_simulation": first, "second_simulation": second,
                    **_window(site, "acceptor"), **_window(site, "donor"),
                    "pair_scope": _pair_scope(site) if site else None,
                    "site_status": site.get("status"), "reason": item.get("reason") or trace.get("reason"),
                    **{name: scores.get(name) for name in SITE_METRICS},
                }
