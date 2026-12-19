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


def observe_predictions(tiles, result):
    """Attach an in-memory receipt and return the original object unchanged."""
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
        key = _interval(tile)
        if key is None:
            continue
        missing = explicitly_unscored(row.get("splice_eval_status"))
        if not missing and _interval(row) != key:
            run["rows"].setdefault(key, []).append({"row": index, "reason": "interval mismatch", "sites": []})
            continue
        sites = [_site(site, missing) for site in row.get("splice_site_deltas") or []
                 if isinstance(site, dict)]
        reason = row.get("splice_eval_skip_reason") or (None if sites else "no site results")
        run["rows"].setdefault(key, []).append({"row": index, "reason": reason, "sites": sites})
    return result


def _interval(row):
    try:
        chrom, start, end, strand = tile_coordinates(row)
    except ValueError:
        return None
    return chrom, start + 1, end, strand


def _site(site, missing):
    scores = {}
    if not missing and measured_site(site):
        scores = {key: site[key] for key in SITE_METRICS if numeric_prediction(site.get(key))}
    points = {k: deepcopy(site.get(k)) for k in ("acceptor", "donor")}
    return {**points, "status": "row skipped" if missing else site.get("evaluation_status"),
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
        for run in observations:
            for item in run["rows"].get(key, []):
                match = {"call": run["call"], **deepcopy(item)}
                if reference is not None:
                    for site in match["sites"]:
                        site["annotation"] = {
                            kind: boundary_context(reference, run["transcript"], site[kind], kind)
                            for kind in ("acceptor", "donor")}
                trace["observations"].append(match)
        if not trace["observations"]:
            trace["reason"] = "no matching prediction record for this interval and strand"
    return {"runs": runs, "ranked": traces}


def _change(site, kind):
    values = [site["scores"].get(f"delta_{kind}_{suffix}") for suffix in ("deletion", "replacement")]
    return " / ".join("—" if v is None else f"{v:+.4g}" if v else "0" for v in values)


def _position(site, kind):
    point = site[kind]
    if not isinstance(point, dict) or type(point.get("position")) is not int:
        return "—"
    name = str(point["position"])
    if type(point.get("window_bp")) is int:
        name += f" ±{point['window_bp']}"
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


def prediction_report(evidence):
    lines = ["## Recorded splice predictions", ""]
    if not evidence["runs"]:
        return "\n".join([*lines, "No in-process splice predictions were recorded. Any calculations "
                          "performed separately need their own source files.", "", ""])
    lines.extend([
        "The table matches each ranked interval and strand to the original predictions. "
        "A match cannot establish the allele used, the amount of an RNA product or preservation "
        "of other junctions. Each pair of changes follows the simulation order for that call. "
        "A dash means no recorded value. Zero is a numerical result.",
        "",
        "Acceptor and donor columns give the original window centers and radii in bases. "
        "Exon numbers refer to the transcript used for that call. A transcript end is not a "
        "splice junction. An adjacent intronic base is one base outside the annotated exon. "
        "A center without an exon number has no verified boundary match.",
        "",
    ])
    used = {item["call"] for row in evidence["ranked"] for item in row["observations"]}
    for run in evidence["runs"]:
        if run["call"] not in used:
            continue
        method = run["method"]
        a, b = method["labels"]
        settings = method["settings"]
        lines.append(f"* Call {run['call']} · {method['predictor'] or 'Unknown predictor'} · "
                     f"{run['transcript'] or 'unspecified transcript'} · {run['reference']}. "
                     f"{a} / {b}." + (f" {settings}." if settings else ""))
    lines.extend(["", "| Rank | Call | Acceptor | Donor | Δ acceptor | Δ donor | Δ pair | Status |",
                  "|---:|---:|---:|---:|---|---|---|---|"])
    for row in evidence["ranked"]:
        rank = row["rank"]
        if not row["observations"]:
            lines.append(f"| {rank} | — | — | — | — | — | — | {row['reason']} |")
        for item in row["observations"]:
            call = item["call"]
            if not item["sites"]:
                reason = item["reason"] if item["reason"] in {"interval mismatch", "no site results"} else "no site scores"
                lines.append(f"| {rank} | {call} | — | — | — | — | — | {reason} |")
            for site in item["sites"]:
                reason = "scored" if site["scores"] else (
                    "outside window" if site["status"] == "outside_evaluated_window" else "unscored")
                lines.append(f"| {rank} | {call} | {_position(site, 'acceptor')} | {_position(site, 'donor')} "
                             f"| {_change(site, 'acceptor')} | {_change(site, 'donor')} "
                             f"| {_change(site, 'inclusion')} | {reason} |")
    return "\n".join([*lines, "", "Positions are one-based. The [evidence file](evidence.json) "
                      "retains exact scores, site windows, row indices and skip reasons.", "", ""])
