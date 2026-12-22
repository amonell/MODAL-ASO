"""Collect actual in-process prediction records for the current research run.

A tool may abbreviate its response to the language model. The observer sees
the original results without reading the model's files, running a second
prediction or relying on the model to reproduce any values.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from decimal import Decimal
import os
import re

from .artifact_io import json_sha256
from .research_context import boundary_context, exon_overlap_summary
from .research_measurements import end_pairs, rank_comparison
from .splice_coverage import align_results, measured_site
from .splice_inputs import input_sequence_field, tile_coordinates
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
        try:
            text, role = input_sequence_field(tile, submitted[2] - submitted[1] + 1)
        except ValueError:
            # A skipped or historical row may lack a usable sequence field.
            pass
        else:
            receipt["input_text"] = (role, json_sha256(text))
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


def _input_check(field, ranked):
    """Compare literal fields without treating a text match as a reference check."""
    if not field or not isinstance(ranked, str) or not ranked.strip():
        return "unverified"
    role, digest = field
    if role == "target":
        return "target field only"
    if role not in {"antisense", "unspecified"}:
        return "unverified"
    same = digest == json_sha256(ranked.strip().upper().replace("U", "T"))
    kind = "antisense text" if role == "antisense" else "text, role unspecified"
    return ("same " if same else "different ") + kind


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
                match["input_sequence_check"] = _input_check(
                    match.pop("input_text", None), entry.get("antisense_5to3"))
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


def boundary_coverage(lead, trace):
    """Count each edge per transcript, even if it has several windows or calls."""
    total = partial = separate = 0
    missing = []
    for transcript, kind, edge in _lead_edges(lead):
        total += 1
        metrics = {f"delta_{kind}_{k}" for k in ("deletion", "replacement")}
        seen = set()
        for _, site, _ in _edge_values(trace["observations"], transcript, kind, edge):
            if metrics <= site["scores"].keys():
                break
            seen.update(metrics.intersection(site["scores"]))
        else:
            if not seen:
                missing.append(f"{transcript} exon {edge['exon']} {kind}")
            elif seen == metrics:
                separate += 1
            else:
                partial += 1
    if not total:
        return ""
    notes = [f"The first choice has a site-specific prediction at {total - len(missing)} of {total} "
             "nearby splice boundaries, counted separately per transcript. "
             "The window can be centered on the exon edge or one base into the intron."]
    if len(missing) > 4:
        notes.append("See the missing values in the boundary list below.")
    elif missing:
        notes.append("No site-specific value was recorded for " + ", ".join(missing) + ".")
    if partial:
        noun = "boundary" if partial == 1 else "boundaries"
        notes.append(f"Only one simulation supplied a value at {partial} {noun}.")
    if separate:
        noun = "boundary" if separate == 1 else "boundaries"
        notes.append(f"At {separate} {noun} the two simulations never appear in the same record.")
    return " ".join(notes)


def _opposite_channels(coverage, observations):
    """Find measurements centered exactly on the wrong kind of annotated edge.

    A run may deliberately inspect a hypothetical site at that position.
    Retain the results in their original channels, never exchange them.
    """
    edges = {(name, kind, edge["base1"]): edge["exon"]
             for name, kind, edge in _lead_edges(coverage)}
    for item in observations:
        for index, site in enumerate(item["sites"], 1):
            annotations = site.get("annotation", {})
            for channel, other in (("acceptor", "donor"), ("donor", "acceptor")):
                annotation = annotations.get(channel) or {}
                if annotation.get("match") != "other":
                    continue
                tx = annotation["transcript_id"]
                position = site[channel]["position"]
                exon = edges.get((tx, other, position))
                if exon is None:
                    continue
                # A shared center can explicitly request one channel. The
                # existing boundary check already takes only that channel.
                if (site.get(other) or {}).get("position") == position:
                    continue
                fields = (f"delta_{channel}_deletion", f"delta_{channel}_replacement")
                values = [site["scores"][field] for field in fields if field in site["scores"]]
                if values:
                    yield {"call": item["call"], "row": item["row"], "site": index,
                           "transcript": tx, "position": position, "exon": exon,
                           "recorded_as": channel, "annotated_as": other}, values


def boundary_role_check(coverage, observations):
    """Keep the count and a few pointers, regardless of how many sites were scored."""
    examples = []
    count = 0
    for issue, _ in _opposite_channels(coverage, observations):
        count += 1
        if len(examples) < 4:
            examples.append(issue)
    if count:
        return {"count": count, "examples": examples,
                "guidance": "These values describe the opposite channel. They cannot show a change "
                            "at the annotated boundary. Keep unmeasured outcomes explicit."}


def boundary_note(check):
    if not check:
        return ""
    lines = []
    for item in check["examples"]:
        channel = "an acceptor" if item["recorded_as"] == "acceptor" else "a donor"
        lines.append(f"Call {item['call']}, row {item['row']}, site {item['site']}. "
                     f"Base {item['position']} was recorded as {channel} at the annotated "
                     f"exon {item['exon']} {item['annotated_as']} of {item['transcript']}.")
    remaining = check["count"] - len(lines)
    if remaining:
        lines.append(f"The prediction table has {remaining} more observations with this discrepancy.")
    return " ".join([*lines, check["guidance"]])


_DECIMAL = re.compile(r"(?<![\w.+-])[+-]?(?:(?:\d{1,5}\.\d{1,18}|\.\d{1,18})(?:e[+-]?\d{1,3})?"
                      r"|\d{1,5}e[+-]?\d{1,3})(?!\w|\.\d)(?!\s*(?:%|[km]?bp?\b|nt\b|fold\b))", re.I)
_SITE_LANGUAGE = re.compile(r"\b(?:acceptors?|donors?|junctions?|splice[- ]sites?|"
                            r"site[- ]windows?|deltas?)\b|[Δδ]|[35]['’′]\s*(?:ss|splice)", re.I)


def boundary_claim_issues(entries, coverage, evidence):
    """Keep a rounded wrong-channel value out of a preservation claim.

    Compare at the stated precision. Do not infer what a number means if
    a recorded change on an appropriate edge could also account for it.
    """
    errors = []
    for entry, row, predictions in zip(entries, coverage, evidence["ranked"], strict=True):
        observations = predictions["observations"]
        wrong = {Decimal(str(v)) for _, values in _opposite_channels(row, observations) for v in values}
        if not wrong:
            continue
        recorded = {Decimal(str(value)) for tx, kind, edge in _lead_edges(row)
                    for _, site, _ in _edge_values(observations, tx, kind, edge)
                    for field, value in site["scores"].items() if field.startswith(f"delta_{kind}_")}
        text = entry["preservation"].replace("−", "-")
        for match in _DECIMAL.finditer(text):
            if not _SITE_LANGUAGE.search(text[max(0, match.start()-120):match.end()+120]):
                continue
            number = match.group()
            stated = Decimal(number)
            if not stated:
                continue
            half = Decimal(5).scaleb(stated.as_tuple().exponent - 1)
            if (any(abs(v - stated) <= half for v in wrong)
                    and not any(abs(v - stated) <= half for v in recorded)):
                errors.append(f"Rank {row['rank']}. The preservation value {number} matches a score "
                              "for the opposite splice-site type at a checked boundary. No recorded "
                              "boundary change of the expected type matches that number. Check the "
                              "source, report any gap and omit unsupported numerical claims.")
                break
    return errors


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
    role_check = boundary_role_check(lead, items)
    terminal = end_pairs(entry)
    return {**({"boundary_role_check": role_check} if role_check else {}),
            **({"pairs_at_transcript_ends": terminal} if terminal else {}),
            "exon_overlap": exon_overlap_summary(lead), "rank_comparison": rank_comparison(evidence),
            "boundaries": edges[:16], "additional_boundaries": max(0, len(edges) - 16),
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
    warning = boundary_note(boundary_role_check(lead, items))
    if warning:
        lines.extend([warning, ""])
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
