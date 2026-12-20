"""Collect actual in-process prediction records for the current research run.

A tool may abbreviate its response to the language model. The observer sees
the original results without reading the model's files, running a second
prediction or relying on the model to reproduce any values.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
import os

from .artifact_io import json_sha256
from .research_context import boundary_context
from .splice_coverage import align_results, measured_site
from .splice_inputs import tile_coordinates
from .splice_method_report import explorer_method
from .splice_prediction_records import SITE_METRICS, explicitly_unscored, numeric_prediction


_current = ContextVar("research_splice_observations", default=None)


@contextmanager
def capture_predictions(fasta):
    """Only evaluations performed in this context participate in the report."""
    observations = []
    token = _current.set((os.fspath(fasta), observations))
    try:
        yield observations
    finally:
        _current.reset(token)


def observe_predictions(tiles, result, *, prediction_strand=None):
    """Record the model's actual orientation and preserve the original object.

    SpliceTransformer computes on the transcript strand passed here by the
    predictor. OpenSpliceAI orients each input using the individual BED row.
    """
    sink = _current.get()
    if sink is None:
        return result
    fasta, observations = sink
    run = {"call": len(observations) + 1, "tiles_digest": json_sha256(tiles),
           "result_digest": json_sha256(result), "transcript": result.get("transcript_id"),
           "method": explorer_method(result), "rows": {}}
    # An alternate FASTA supplied to the tool is not necessarily the requested
    # allele. Never infer its identity from its name or open an untrusted path.
    run["reference"] = ("supplied genome" if result.get("ref_fasta") == fasta else
                        "other genome (unverified)" if result.get("ref_fasta") else "unspecified genome")
    observations.append(run)
    if result.get("error"):
        run["status"] = "tool error"
        return result
    try:
        results = align_results(tiles, result.get("results") or [])
    except ValueError:
        run["status"] = "ambiguous row indices"
        return result
    run["status"] = "returned"
    run["skipped"] = result.get("skipped_count")
    for index, (tile, row) in enumerate(zip(tiles, results, strict=True), 1):
        if not isinstance(tile, dict):
            continue
        submitted = _interval(tile)
        if submitted is None:
            continue
        strand = submitted[-1] if prediction_strand is None else prediction_strand
        if strand not in ("+", "-"):
            continue
        key = (*submitted[:3], strand)
        receipt = {"row": index, "input_strand": submitted[-1], "prediction_strand": strand}
        missing = explicitly_unscored(row.get("splice_eval_status"))
        if not missing and _interval(row) != submitted:
            run["rows"].setdefault(key, []).append({**receipt, "reason": "interval mismatch", "sites": []})
            continue
        if not missing:
            receipt["evaluation_span"] = _evaluation_span(row, key)
        sites = [_site(site, missing, key) for site in row.get("splice_site_deltas") or []
                 if isinstance(site, dict)]
        reason = row.get("splice_eval_skip_reason") or (None if sites else "no site results")
        run["rows"].setdefault(key, []).append({**receipt, "reason": reason, "sites": sites})
    return result


def _interval(row):
    try:
        chrom, start, end, strand = tile_coordinates(row)
    except ValueError:
        return None
    return chrom, start + 1, end, strand


def _evaluation_span(row, key):
    """Read the actual output bounds for both perturbations, never an inferred flank."""
    evidence = row.get("cryptic_splice_evidence")
    if not isinstance(evidence, dict):
        return None
    spans = []
    for name in ("deletion", "replacement"):
        data = evidence.get(name)
        scope = data.get("scope") if isinstance(data, dict) else None
        if not isinstance(scope, dict):
            return None
        left, right = scope.get("start_1based"), scope.get("end_1based")
        if (type(left) is not int or type(right) is not int or not 1 <= left <= key[1] <= key[2] <= right
                or scope.get("chrom") != key[0] or scope.get("strand") != key[-1]):
            return None
        spans.append([left, right])
    return spans[0] if spans[0] == spans[1] else None


def _site(site, missing, key):
    scores = {}
    points = {k: deepcopy(site.get(k)) for k in ("acceptor", "donor")}
    conflict = any(isinstance(point, dict) and (
        point.get("strand", key[-1]) != key[-1] or point.get("chrom", key[0]) != key[0])
        for point in points.values())
    if not missing and not conflict and measured_site(site):
        scores = {key: site[key] for key in SITE_METRICS if numeric_prediction(site.get(key))}
    status = "row skipped" if missing else "site coordinates disagree" if conflict else site.get("evaluation_status")
    return {**points, "status": status,
            "label": site.get("label"), "scores": scores}


def trace_intervals(entries, observations, *, reference=None):
    """Link by exact footprint and strand. This is a span perturbation only."""
    runs = [{k: v for k, v in call.items() if k != "rows"} for call in observations]
    traces = []
    for entry in entries:
        trace = {"rank": entry["rank"], "allele": entry["allele"], "observations": []}
        traces.append(trace)
        blocks = entry["blocks"]
        if len(blocks) != 1:
            trace["reason"] = "a split binding site has no single genomic footprint"
            continue
        key = entry["chrom"], blocks[0]["start1"], blocks[0]["end1"], entry["target_strand"]
        other = (*key[:3], "+" if key[-1] == "-" else "-")
        for run in observations:
            if run["rows"].get(other):
                trace.setdefault("opposite_strand_calls", []).append(run["call"])
            for item in run["rows"].get(key, []):
                match = {"call": run["call"], **deepcopy(item)}
                if reference is not None:
                    for site in match["sites"]:
                        site["annotation"] = {
                            kind: boundary_context(reference, run["transcript"], site[kind], kind)
                            for kind in ("acceptor", "donor")}
                trace["observations"].append(match)
        if not trace["observations"]:
            trace["reason"] = ("only the opposite strand was submitted for prediction"
                               if trace.get("opposite_strand_calls") else
                               "no matching prediction record for this interval and strand")
    return {"runs": runs, "ranked": traces}


def _change(site, kind):
    values = [site["scores"].get(f"delta_{kind}_{suffix}") for suffix in ("deletion", "replacement")]
    return " / ".join("—" if v is None else f"{v:+.4g}" if v else "0" for v in values)


def _window(site, kind):
    point = site[kind]
    if not isinstance(point, dict) or type(point.get("position")) is not int:
        return "—"
    name = str(point["position"])
    if type(point.get("window_bp")) is int:
        name += f" ±{point['window_bp']}"
    return name


def _position(site, kind):
    name = _window(site, kind)
    if name == "—":
        return name
    check = site.get("annotation", {}).get(kind)
    if check and check.get("exon"):
        name += f" (exon {check['exon']}, {check['match']})"
    return name


def coverage_report(evidence):
    """Count ranks, never the number of windows returned for one rank."""
    ranked = evidence["ranked"]
    n = sum(any(site["scores"] for item in entry["observations"] for site in item["sites"])
            for entry in ranked)
    if not evidence["runs"]:
        return "No splice predictions were recorded by this workflow."
    return (f"Recorded splice predictions cover {n} of {len(ranked)} ranked intervals. "
            "The tables below show which sites were evaluated.")


def _edge_values(items, transcript, kind, edge):
    """Yield actual site-specific values for this edge and transcript only."""
    for item in items:
        for site in item["sites"]:
            annotation = (site.get("annotation") or {}).get(kind) or {}
            if (annotation.get("match") not in {"exon edge", "adjacent intronic base"}
                    or annotation.get("transcript_id") != transcript
                    or annotation.get("base1") != edge["base1"] or annotation.get("exon") != edge["exon"]):
                continue
            # A numeric value on the other edge or on the pair is insufficient.
            if not any(f"delta_{kind}_{method}" in site["scores"] for method in ("deletion", "replacement")):
                continue
            yield item, site, annotation["match"]


def _edge_calls(records):
    recorded = {}
    for item, _, match in records:
        recorded.setdefault(item["call"], set()).add(match)
    direct = [str(k) for k, v in recorded.items() if "exon edge" in v]
    adjacent = [str(k) for k, v in recorded.items() if "adjacent intronic base" in v]
    observations = []
    if direct:
        observations.append("at the edge in " + ("call " if len(direct) == 1 else "calls ") + ", ".join(direct))
    if adjacent:
        observations.append("one base into the intron in " + ("call " if len(adjacent) == 1 else "calls ")
                            + ", ".join(adjacent))
    return " and ".join(observations) or "no site-specific value recorded"


def _edge_changes(records, kind, runs):
    """Summarize every observation of an edge or point to the full table."""
    if len(records) > 4:
        return f" All {len(records)} {kind} records are in the prediction table."
    changes = []
    for item, site, _ in records:
        call = item["call"]
        changes.append(f"    * Call {call}, row {item['row']}, {runs[call]['reference']}. "
                       f"Predicted {kind} changes at {_window(site, kind)} bp were {_change(site, kind)}.")
    return "\n" + "\n".join(changes) if changes else ""


def _lead_edges(lead):
    for transcript, sides in lead["junction_edges"].items():
        flanks = lead["flanking_edges"].get(transcript)
        for kind, side in sides.items():
            for edge in [flanks[kind]] if flanks else side["nearest"]:
                yield transcript, kind, {**edge, "distance_bp": edge.get("distance_bp", side["distance_bp"])}


def lead_review(lead, evidence):
    """Return a bounded pre-submission audit, without additional evaluations."""
    entry = evidence["ranked"][0]
    items = entry["observations"]
    runs = {r["call"]: r for r in evidence["runs"]}
    edges = []
    for transcript, kind, edge in _lead_edges(lead):
        samples = []
        recorded = 0
        for item, site, match in _edge_values(items, transcript, kind, edge):
            recorded += 1
            if len(samples) >= 2:
                continue
            run = runs[item["call"]]
            samples.append({"call": item["call"], "center": match, "window": site[kind].get("window_bp"),
                            "reference": run["reference"], "span": item.get("evaluation_span"),
                            "simulations": run["method"]["labels"], "changes": _change(site, kind)})
        edges.append({"transcript": transcript, "boundary": kind, **edge,
                      "recorded": recorded, "examples": samples})
    return {"boundaries": edges[:16], "additional_boundaries": max(0, len(edges) - 16),
            "calls_with_site_values": sorted({item["call"] for item in items
                                             if any(site["scores"] for site in item["sites"])})[:16],
            "unmatched": entry.get("reason")}


def lead_junction_report(coverage, evidence):
    """Separate potential direct overlap from the coverage of a prediction."""
    lead = next((x for x in coverage if x["rank"] == 1), None)
    if lead is None:
        return ""
    items = next((x["observations"] for x in evidence["ranked"] if x["rank"] == 1), [])
    lines = ["## What did we check for the first choice?", ""]
    runs = {r["call"]: r for r in evidence["runs"]}
    by_transcript = {name: [] for name in lead["junction_edges"]}
    for transcript, kind, edge in _lead_edges(lead):
        distance = edge["distance_bp"]
        where = "covers" if not distance else f"is {distance:,} bp from"
        text = f"The binding site {where} the exon {edge['exon']} {kind}"
        records = list(_edge_values(items, transcript, kind, edge)) if runs else []
        if runs:
            text += f" ({_edge_calls(records)})"
        by_transcript[transcript].append(text + "." + _edge_changes(records, kind, runs))
    for transcript, details in by_transcript.items():
        if any("\n" in detail for detail in details):
            lines.append(f"* {transcript}.")
            lines.extend(f"  * {detail}" for detail in details)
        else:
            lines.append(f"* {transcript}. " + (" ".join(details) or "This transcript has no annotated splice junctions."))
    lines.append("")
    if evidence["runs"]:
        lines.append("Call numbers and input rows refer to the preceding prediction table. "
                     "Each pair of changes follows the simulation order shown for that call. "
                     "A dash means no recorded value. Zero is a numerical result. "
                     "Only a donor or acceptor change recorded on that transcript counts here. "
                     "A missing change value leaves that boundary untested in this comparison.")
        lines.append("")
    lines.append("For a site within an intron, these distances use the two ends of that intron. "
                 "For other sites they use the nearest internal donor and acceptor. "
                 "They do not establish whether normal splicing or RNA abundance is preserved.")
    return "\n".join(lines) + "\n\n"


def _strand_notes(matches):
    """Group only equal orientation pairs. Preserve exact row numbers in the table."""
    groups = {}
    for item in matches:
        original, strand = item["input_strand"], item["prediction_strand"]
        if original != strand:
            groups.setdefault((original, strand), set()).add(item["row"])
    labels = {"+": "plus (+)", "-": "minus (-)"}
    notes = []
    for (original, strand), rows in sorted(groups.items()):
        ids = ", ".join(str(i) for i in sorted(rows))
        start = f"Input row {ids} lists" if len(rows) == 1 else f"Input rows {ids} list"
        notes.append(f" {start} the {labels[original]} strand. The predictor used the {labels[strand]} "
                     "strand, matching the ranked target RNA.")
    return "".join(notes)


def prediction_report(evidence):
    lines = ["## Recorded splice predictions", ""]
    if not evidence["runs"]:
        return "\n".join([*lines, "No in-process splice predictions were recorded. Any calculations "
                          "performed separately need their own source files.", "", ""])
    lines.extend([
        "The table matches each ranked interval to the strand used for prediction. "
        "A match cannot establish the allele used, the amount of an RNA product or preservation "
        "of other junctions. Each pair of changes follows the simulation order for that call. "
        "A dash means no recorded value. Zero is a numerical result.",
        "",
        "Acceptor and donor columns give the original window centers and radii in bases. "
        "Exon numbers refer to the transcript used for that call. A transcript end is not a "
        "splice junction. An adjacent intronic base is one base outside the annotated exon. "
        "A center without an exon number has no verified boundary match.",
        "",
        "Span gives the first and last genomic positions of the evaluated region. "
        "Requesting additional sites can change that region and the predictions at a shared site. "
        "Compare scores only after checking the transcript, reference, span and site windows.",
        "",
    ])
    used = {}
    for row in evidence["ranked"]:
        for item in row["observations"]:
            used.setdefault(item["call"], []).append(item)
    for run in evidence["runs"]:
        if run["call"] not in used:
            continue
        method = run["method"]
        a, b = method["labels"]
        settings = method["settings"]
        note = _strand_notes(used[run["call"]])
        lines.append(f"* Call {run['call']} · {method['predictor'] or 'Unknown predictor'} · "
                     f"{run['transcript'] or 'unspecified transcript'} · {run['reference']}. "
                     f"{a} / {b}." + (f" {settings}." if settings else "") + note)
    lines.extend(["", "| Rank | Call | Row | Span | Acceptor | Donor | Δ acceptor | Δ donor | Δ pair | Status |",
                  "|---:|---:|---:|---|---|---|---|---|---|---|"])
    for row in evidence["ranked"]:
        rank = row["rank"]
        if not row["observations"]:
            reason = ("prediction records exist only for the opposite strand"
                      if row.get("opposite_strand_calls") else row["reason"])
            lines.append(f"| {rank} | — | — | — | — | — | — | — | — | {reason} |")
        for item in row["observations"]:
            call = item["call"]
            span = item.get("evaluation_span")
            bounds = f"{span[0]}–{span[1]}" if span else "—"
            if not item["sites"]:
                reason = item["reason"] if item["reason"] in {"interval mismatch", "no site results"} else "no site scores"
                lines.append(f"| {rank} | {call} | {item['row']} | {bounds} | — | — | — | — | — | {reason} |")
            for site in item["sites"]:
                reason = "scored" if site["scores"] else {
                    "outside_evaluated_window": "outside window",
                    "site coordinates disagree": "site coordinates disagree",
                }.get(site["status"], "unscored")
                lines.append(f"| {rank} | {call} | {item['row']} | {bounds} | {_position(site, 'acceptor')} | {_position(site, 'donor')} "
                             f"| {_change(site, 'acceptor')} | {_change(site, 'donor')} "
                             f"| {_change(site, 'inclusion')} | {reason} |")
    return "\n".join([*lines, "", "Positions are one-based. The [evidence file](evidence.json) "
                      "retains exact scores, site windows, row indices and skip reasons.", "", ""])
