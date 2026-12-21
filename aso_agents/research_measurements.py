"""Export the saved splice windows without choosing among alternative predictions."""

from collections import Counter

from .splice_prediction_records import SITE_METRICS


def _centers(site):
    annotations = site.get("annotation") or {}
    a, d = (annotations.get(role) or {} for role in ("acceptor", "donor"))
    if "transcript end" in (a.get("match"), d.get("match")):
        return "includes transcript end"
    left, right = (site.get(k) for k in ("acceptor", "donor"))
    if (isinstance(left, dict) and isinstance(right, dict) and type(left.get("position")) is int
            and type(right.get("position")) is int and left["position"] == right["position"]):
        return "shared center"
    if (not a.get("transcript_id") or a["transcript_id"] != d.get("transcript_id")
            or not all(edge.get("exon") and edge.get("match") in {"exon edge", "adjacent intronic base"}
                       for edge in (a, d))):
        return "unresolved"
    return "same exon" if a["exon"] == d["exon"] else "different exons"


def _pair_scope(site):
    if not any(name in site["scores"] for name in ("delta_inclusion_deletion", "delta_inclusion_replacement")):
        return "no pair score"
    return _centers(site)


def _pair_note(site, scope):
    if scope != "same exon":
        return {"includes transcript end": "includes a transcript end",
                "shared center": "shared center", "different exons": "different exons",
                "unresolved": "no verified exon pair"}[scope]
    edge = site["annotation"]["acceptor"]
    near = any(item["match"] == "adjacent intronic base" for item in site["annotation"].values())
    name = f"{edge['transcript_id']} exon {edge['exon']}"
    if near:
        name += " (includes an intronic center)"
    if not site["scores"]:
        return name
    if _pair_scope(site) == "no pair score":
        return name + ", individual values only"
    values = [site["scores"].get(f"delta_inclusion_{suffix}") for suffix in ("deletion", "replacement")]
    changes = " / ".join("—" if v is None else f"{v:+.4g}" if v else "0" for v in values)
    return f"{name}, predicted pair change {changes}"


def _different_input_rows(trace):
    """Count input rows once, irrespective of how many sites the call returned."""
    return sum((item.get("input_sequence_check") or "").startswith("different ")
               for item in trace["observations"])


def input_warning(trace):
    count = _different_input_rows(trace)
    if not count:
        return ""
    n = len(trace["observations"])
    noun = "row" if n == 1 else "rows"
    return (f"The sequence text differs from the ranked entry in {count} of {n} linked input {noun}. "
            "Check which strand the field describes and which genome the predictor used.")


def prediction_coverage(trace, runs):
    """Include the input warning when the coverage is read on its own."""
    return " ".join(filter(None, (input_warning(trace), prediction_detail(trace, runs))))


def prediction_detail(trace, runs):
    """Keep source order. Never select a subset of results by sign or size."""
    observations = trace["observations"]
    if not observations:
        return "No linked splice prediction because " + trace["reason"] + "."
    count = sum(len(item["sites"]) for item in observations)
    missing = sum(not site["scores"] for item in observations for site in item["sites"])
    if count > 6 or len(observations) > 4:
        scopes = Counter(_centers(site) for item in observations for site in item["sites"])
        detail = ", ".join(f"{label} ({n})" for label, n in sorted(scopes.items()))
        return (f"{count} site records, {missing} without values. "
                + (f"Window centers grouped by annotation. {detail}. " if detail else "")
                + "See every observation in splice_measurements.csv.")
    lines = []
    for item in observations:
        call = item["call"]
        run = runs[call]
        points = []
        for i, site in enumerate(item["sites"], 1):
            label = _pair_note(site, _centers(site))
            if not site["scores"]:
                label += (", outside the evaluation window" if site["status"] == "outside_evaluated_window"
                          else ", no recorded values")
            points.append(f"Site {i}, {label}.")
        span = item.get("evaluation_span")
        bounds = f"span {span[0]}–{span[1]}" if span else "span unconfirmed"
        lines.append(f"Call {call}, row {item['row']}, {run['reference']}, {bounds}. "
                     + (" ".join(points) or "No site values recorded."))
    return " ".join(lines)


def rank_comparison(evidence):
    """Show the reviewer the same information for all ranks in a small panel."""
    ranked = evidence["ranked"]
    runs = {run["call"]: run for run in evidence["runs"]}
    if len(ranked) > 8:
        return {"ranks": len(ranked), "entries": [], "reason": "Inspect all ranks in the original tool results."}
    entries = []
    for t in ranked:
        entry = {"rank": t["rank"], "binding_allele": t["allele"], **summary(t),
                 "coverage": prediction_coverage(t, runs)}
        if differences := _different_input_rows(t):
            entry["different_input_rows"] = differences
        entries.append(entry)
    used = sorted({item["call"] for t in ranked for item in t["observations"]})
    if len(used) > 8 or sum(len(entry["coverage"]) for entry in entries) > 3600:
        for entry in entries:
            entry.pop("coverage")
        return {"ranks": len(entries), "entries": entries, "reason": "Counts only. Inspect the individual records."}
    return {"ranks": len(entries), "entries": entries,
            "simulation_order": {str(k): runs[k]["method"]["labels"] for k in used},
            "scope": "The binding allele describes the submitted sequence. It does not verify the genome "
                     "used for prediction. Compare values only after checking the original records."}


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
                    "input_sequence_check": item.get("input_sequence_check", "unverified") if item else None,
                }
