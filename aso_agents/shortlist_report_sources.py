"""Attach reproducible checks to a delivered shortlist, independently of model prose."""
from collections import Counter, defaultdict
import json
import math
import re

from .candidate_export_evidence import candidate_context_key
from .candidate_presentation import molecule_key
from .shortlist_evidence import citation, digest, evidence_catalog, molecule_id
from .shortlist_facts import _exact_match_sources, _genomic_counts, saved_weighted_score
from .splice_method_report import explorer_method
from .splice_recommendations import finite_number, objective_prediction_evidence, prediction_evidence


def _number(value):
    # A small nonzero prediction must not round to a displayed zero.
    return format(value, ".4g" if 0 < abs(value) < .0001 else ".4f")


def _paired_changes(row, root, labels=None):
    """Reconcile both estimates with the same transcript, boundaries and window."""
    pairs = row.get("exon_objective_evidence")
    if not isinstance(pairs, list):
        return
    source = row.get("source_annotations") or {}
    if "splice_site_deltas" in row:
        if "splice_site_deltas" in source and row["splice_site_deltas"] != source["splice_site_deltas"]:
            return
        source = row
    for i, pair in enumerate(pairs):
        if not isinstance(pair, dict) or pair.get("status") != "recorded_pair_predictions":
            continue
        effect = pair.get("desired_effect")
        ref = pair.get("reference_transcript_id")
        ordinal = pair.get("exon_index")
        if (effect not in ("inclusion", "skipping") or not isinstance(ref, str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", ref)
                or type(ordinal) is not int or ordinal < 1 or not pair.get("objective_id")
                or not pair.get("chrom") or pair.get("strand") not in ("+", "-")
                or any(type(pair.get(field)) is not int or pair[field] < 1
                       for field in ("acceptor_position", "donor_position"))):
            continue
        direction = "increase" if effect == "inclusion" else "decrease"
        fresh = objective_prediction_evidence(source, dict(pair, status="resolved", direction=direction))
        # Python equality alone considers False and 0.0 interchangeable.
        if fresh != pair or any(not math.isfinite(measurement["prediction"]["directional_mean"])
                                for measurement in fresh["measurements"]
                                if measurement["prediction"]["directional_mean"] is not None):
            continue
        if digest(fresh) != digest(pair):
            continue
        base = root + f"exon_objective_evidence/{i}/"
        for j, item in enumerate(fresh["measurements"]):
            prediction = item["prediction"]
            window = item["window_bp"]
            if type(window) is not int or window < 1 or prediction["observed_count"] != 2:
                continue
            path = base + f"measurements/{j}/"
            paths = [base + k for k in ("objective_id", "desired_effect", "reference_transcript_id",
                     "exon_index", "chrom", "strand", "acceptor_position", "donor_position", "status")]
            paths.extend(path + k for k in ("window_bp", "values", "source_site_indices",
                         "prediction/direction", "prediction/directional_mean", "prediction/state"))
            first, second = map(_number, item["values"])
            text = (f"For {ref} (exon ordinal {ordinal}, {window} bp window), the paired score "
                    f"toward {effect} was {_number(prediction['directional_mean'])}. ")
            if labels:
                paths.extend(root + "source_annotations/perturbation_model/" + k for k in ("first", "second"))
                left, right = _inline_labels(labels)
                text += f"The inclusion proxy changed by {first} after {left} and {second} after {right}."
            else:
                text += (f"The two changes in the inclusion proxy were {first} and {second}. "
                         "The simulation methods could not be verified.")
            if prediction["state"] == "discordant":
                text += " The simulations point in opposite directions."
            yield text, paths


def _inline_labels(labels):
    return (name if name.startswith("N ") else name.lower() for name in labels)


def _simulation_labels(original, selected):
    """Only name simulations when their saved order agrees across both records."""
    source = original.get("source_annotations") or {}
    operations = source.get("perturbation_model") if isinstance(source, dict) else None
    if not isinstance(operations, dict):
        return
    for row in (original, selected):
        recorded = row.get("source_annotations") or {}
        if (not isinstance(recorded, dict) or recorded.get("perturbation_model") != operations
                or row.get("perturbation_model", operations) != operations):
            return
        summary = recorded.get("splice_eval_summary")
        if isinstance(summary, dict) and summary.get("perturbation_model", operations) != operations:
            return
    method = explorer_method(source)
    first, second = method["operations"]
    if (first in ("span_deletion_with_output_zero_padding", "length_preserving_N_mask")
            and second == "same_length_repeat_replacement"):
        return method["labels"]


def _site_changes(row, root, labels):
    """Match the selected site to one of the measurements behind the verified exon pair."""
    effects = row.get("selected_effect_evidence")
    kind, position = row.get("selected_site_kind"), row.get("selected_site_position")
    if (kind not in ("donor", "acceptor") or type(position) is not int
            or not isinstance(effects, list) or len(effects) != 1 or not isinstance(effects[0], dict)):
        return
    objective, = row["exon_objective_evidence"]
    measurement, = objective["measurements"]
    label = f"{kind}@{position}"
    if (position != objective[kind + "_position"] or row.get("route_label") != label
            or row.get("site_label", label) != label or effects[0].get("label") != label):
        return
    source = row["source_annotations"]
    sites = source.get("splice_site_deltas")
    if not isinstance(sites, list):
        return
    matches = [j for j in measurement["source_site_indices"] if sites[j].get("canonical_label") == label]
    if len(matches) != 1:
        return
    index, = matches
    site = sites[index]
    direction = measurement["prediction"]["direction"]
    fields = [f"delta_{kind}_{suffix}" for suffix in ("deletion", "replacement")]
    values = [finite_number(site.get(k)) for k in fields]
    prediction = effects[0].get("prediction")
    expected = prediction_evidence(values, direction)
    if (site.get("site_kind") != kind or site.get("delta_direction") != direction or None in values
            or prediction != expected or digest(prediction) != digest(expected)):
        return
    first, second = _inline_labels(labels)
    paths = [root + k for k in ("selected_site_kind", "selected_site_position", "route_label",
             "selected_effect_evidence/0/label", "selected_effect_evidence/0/prediction/values",
             "selected_effect_evidence/0/prediction/direction")]
    paths.extend(root + f"source_annotations/splice_site_deltas/{index}/" + k for k in
                 ["canonical_label", "site_kind", "delta_direction", "evaluation_status", *fields])
    text = (f"At the selected {kind} (position {position}), the predicted site score changed by "
            f"{_number(values[0])} with {first} and {_number(values[1])} with {second}.")
    distance = abs(values[0] - values[1])
    if math.isfinite(distance):
        text += (f" Using the unrounded values, the absolute difference between the two predictions "
                 f"was {_number(distance)}.")
    return text, paths


def _scan_notes(row, root, labels):
    """Display recorded positive flags only within their verified, original scan."""
    from .report_explorer_data import coordinates

    src = row["source_annotations"]
    saved = row["candidate_assessment"].get("cryptic_splice_evidence")
    intervals = coordinates(row)
    if (not isinstance(saved, dict) or saved != src.get("cryptic_splice_evidence")
            or row.get("cryptic_splice_evidence", saved) != saved or len(intervals) != 1
            or not isinstance(saved.get("model"), str) or not saved["model"]
            or saved["model"].lower() != str(src.get("splice_eval_backend")).lower()
            or saved.get("first_perturbation") != src["perturbation_model"]["first"]):
        return
    segment, = intervals
    pair, = row["exon_objective_evidence"]
    interval = [segment["start"], segment["end"]]
    base = root + "candidate_assessment/cryptic_splice_evidence/"
    for name, label in zip(("deletion", "replacement"), labels, strict=True):
        scan = saved.get(name)
        if not isinstance(scan, dict) or scan.get("status") != "scanned_within_declared_scope":
            continue
        scope, sites = scan.get("scope"), scan.get("sites")
        if not isinstance(scope, dict) or not isinstance(sites, dict):
            continue
        left, right = scope.get("start_1based"), scope.get("end_1based")
        radius = scope.get("annotation_radius_nt")
        if (type(radius) is not int or radius < 0
                or type(left) is not int or type(right) is not int or not 1 <= left <= interval[0] <= interval[1] <= right
                or scope.get("chrom") != segment["chrom"] or scope.get("chrom") != pair["chrom"]
                or scope.get("strand") != pair["strand"] or row.get("strand", pair["strand"]) != pair["strand"]
                or scope.get("excluded_intervals_1based_inclusive") != [interval]):
            continue
        path = base + name + "/"
        available = right - left - (interval[1] - interval[0])
        parts, paths = [], []
        for kind in ("donor", "acceptor"):
            site = sites.get(kind)
            best = site.get("largest_gain") if isinstance(site, dict) else None
            if not isinstance(best, dict):
                continue
            pos = best.get("position_1based")
            distance = best.get("nearest_annotated_distance_nt")
            n, gained = site.get("scanned_position_count"), site.get("positive_gain_position_count")
            before, after, delta = (finite_number(best.get(k)) for k in ("reference_score", "perturbed_score", "delta"))
            if (type(pos) is not int or not left <= pos <= right or interval[0] <= pos <= interval[1]
                    or (distance is not None and (type(distance) is not int or distance <= radius))
                    or type(n) is not int or type(gained) is not int or not 0 < gained <= n <= available
                    or None in (before, after, delta) or delta <= 0 or delta != finite_number(site.get("max_delta"))
                    or not math.isclose(delta, after - before)):
                continue
            parts.append(f"{kind} {_number(delta)} at position {pos}")
            prefix = path + "sites/" + kind + "/"
            paths.extend(prefix + key for key in ("scanned_position_count", "positive_gain_position_count",
                         "max_delta", "largest_gain/position_1based", "largest_gain/reference_score",
                         "largest_gain/perturbed_score", "largest_gain/delta"))
            if distance is not None:
                paths.append(prefix + "largest_gain/nearest_annotated_distance_nt")
        if parts:
            paths.extend([base + "model", base + "first_perturbation", path + "status"])
            paths.extend(path + "scope/" + k for k in ("chrom", "strand", "start_1based", "end_1based",
                         "annotation_radius_nt", "excluded_intervals_1based_inclusive"))
            yield f"{label} (scan from {left} to {right}) gave " + " and ".join(parts) + ".", paths


def _screen(row, entry, root):
    """Avoid turning incomplete counts or unsupported search assumptions into zeros."""
    from .candidate_assessment import off_target_evidence

    screen = (row.get("candidate_assessment") or {}).get("off_target") or {}
    source = row.get("source_annotations") or {}
    if (type(screen.get("mismatch_budget")) is not int or screen != off_target_evidence(row)
            or any(str(k).lower().startswith("off_target_") and k in row and v != row[k]
                   for k, v in source.items())):
        return None
    prefix = root + "candidate_assessment/off_target/"
    scoped = _genomic_counts(entry, screen, prefix)
    if not scoped:
        return None
    text, paths = scoped
    paths = [prefix + "counts_by_mismatch", *paths]
    text = text[0].upper() + text[1:] + "."
    annotation = next(_exact_match_sources(entry, [paths[0]]), None)
    if annotation:
        names = entry["facts"][annotation]
        labels = names.split(",") if isinstance(names, str) else names
        names = ", ".join(n.strip() for n in labels)
        if len(names) <= 180 and re.fullmatch(r"[A-Za-z0-9_. ,+-]+", names):
            text += f" The exact-match annotation lists {names}."
            paths.append(annotation)
    return text, paths


def _missing_repeat_inventory(row, root):
    """Distinguish search counts from the separate record of repeated placements."""
    src = row.get("source_annotations") or {}
    detail = src.get("repeat_inventory_evidence")
    if (not isinstance(detail, dict) or detail.get("complete") is not False
            or detail.get("status") != "unavailable" or src.get("repeat_inventory_status") != "unavailable"
            or any(k in row and row[k] != src[k] for k in ("repeat_inventory_status", "repeat_inventory_evidence"))):
        return []
    return [root + "source_annotations/" + field for field in (
        "repeat_inventory_status", "repeat_inventory_evidence/status", "repeat_inventory_evidence/complete")]


def _comparable(row, root):
    """Return one fully checked objective, simulation protocol and genomic search."""
    pairs = row["exon_objective_evidence"]
    if len(pairs) != 1 or len(pairs[0]["measurements"]) != 1:
        return None
    objective, = pairs
    outcome, = objective["measurements"]
    src = row.get("source_annotations") or {}
    method = src.get("perturbation_model")
    model = src.get("splice_eval_model")
    sizes = [name for name in ("context_len", "flanking_size_bp") if isinstance(method, dict) and name in method]
    if (not isinstance(model, str) or not model.strip() or len(model) > 100 or model.startswith("/")
            or not isinstance(method, dict) or not all(isinstance(method.get(k), str) and method[k].strip()
                                                       for k in ("first", "second"))
            or not sizes or any(type(method[k]) is not int or method[k] < 1 for k in sizes)
            or any(row.get(k, src[k]) != src[k] for k in ("splice_eval_model", "perturbation_model"))):
        return None
    screen = row["candidate_assessment"]["off_target"]
    scope = {k: objective[k] for k in ("objective_id", "desired_effect", "reference_transcript_id",
             "exon_index", "chrom", "strand", "acceptor_position", "donor_position")}
    scope.update(model=model, method=method, job=row.get("job_id"), program=row.get("program_id"),
                 window=outcome["window_bp"], budget=screen["mismatch_budget"], refs=screen["references_by_species"])
    counts = tuple(int(v) for v in screen["counts_by_mismatch"][:scope["budget"] + 1])
    paths = [root + "source_annotations/" + k for k in (
        "splice_eval_model", "perturbation_model/first", "perturbation_model/second")]
    paths.extend(root + "source_annotations/perturbation_model/" + name for name in sizes)
    return (digest(scope), scope["desired_effect"], outcome["prediction"]["directional_mean"], counts), paths


def _extent(values, value, *, labels, render=str):
    low, high, frequencies = values
    if low == high:
        return f"{render(value)} (same across the panel)"
    if render(low) == render(high):
        return f"{render(value)} (same at this precision)"
    label = labels[0] if value == low else labels[1] if value == high else ""
    # Avoid an apparent rank difference caused solely by rounding.
    if label and any(v != value and render(v) == render(value) for v in frequencies):
        label = ""
    if label and frequencies[value] > 1:
        label = "tied for " + label
    qualifier = label + ", " if label else ""
    return f"{render(value)} ({qualifier}panel range {render(low)} to {render(high)})"


def _expression_score(entry, root, original, selected):
    """Only compare expression values with one recorded source and consistent aliases."""
    facts = entry["facts"]
    value, path = saved_weighted_score(
        facts, root, "Off_target_expression_weighted_risk", "expression_weighted_risk",
    )
    tissue_path = root + "candidate_assessment/off_target/expression_tissue"
    tissue = facts.get(tissue_path)
    if (not path or not isinstance(tissue, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_ ()+.,-]{0,119}", tissue)
            or tissue.strip().casefold() in {"none", "null", "unknown", "missing", "unavailable", "na",
                                           "unresolved", "not available", "unspecified", "not specified"}):
        return None, []
    paths = [path, tissue_path]
    datasets = set()
    for prefix, source in (("", original), ("source_annotations/", original["source_annotations"])):
        for key in ("Off_target_expression_tissue", "off_target_expression_tissue"):
            if source.get(key, tissue) != tissue:
                return None, []
        for key in ("Off_target_expression_details", "off_target_expression_details"):
            if not prefix and digest(source.get(key)) != digest(selected.get(key)):
                return None, []
            if key not in source:
                continue
            details = source[key]
            if not isinstance(details, list) or len(details) != 1 or not isinstance(details[0], dict):
                return None, []
            record, = details
            identifier = record.get("dataset_id")
            if (not isinstance(identifier, str) or not identifier.strip()
                    or record.get("tissue_label", tissue) != tissue):
                return None, []
            # The sample and source must agree. Match counts vary by panel member.
            context = {k: record[k] for k in ("dataset_id", "collection_id", "tissue_id",
                       "expression_source", "cells_loaded", "cells_sampled") if k in record}
            datasets.add(digest(context))
            paths.extend(root + prefix + key + "/0/" + k for k in context)
    if len(datasets) > 1 or any(p not in facts for p in paths):
        return None, []
    return (tissue, value, next(iter(datasets), None)), paths


def _compare_panel(result, comparisons):
    """Use every panel entry and every measured bin. Never infer missing values."""
    if len(comparisons) < 2 or len({row[0] for row in comparisons.values()}) != 1:
        return
    def extent(values):
        counts = Counter(values)
        return min(counts), max(counts), counts

    scores = extent(row[2] for row in comparisons.values())
    ranges = [extent(values) for values in zip(*(row[3] for row in comparisons.values()), strict=True)]
    weights = [row[4] for row in comparisons.values()]
    weighted = extent(weights) if all(value is not None for value in weights) else None
    expression = [row[5] for row in comparisons.values()]
    expression_range = None
    if all(expression) and len({(item[0], item[2]) for item in expression}) == 1:
        expression_range = extent(item[1] for item in expression)
    for owner, (_, effect, score, counts, weight, recorded) in comparisons.items():
        position = _extent(scores, score, labels=("lowest", "highest"), render=_number)
        labels = ("an exact match", "one mismatch", "two mismatches", "three mismatches")
        bins = []
        for label, measure, count in zip(labels, ranges, counts):
            if measure[0] == measure[1]:
                continue
            quantity = _extent(measure, count, labels=("fewest", "most"))
            bins.append(f"With {label}, the number of other genomic loci was {quantity}.")
        if weighted:
            value = _extent(weighted, weight, labels=("lowest", "highest"))
            bins.append(f"Weighted match score (combining counts of sequence matches) was {value}.")
        if expression_range:
            tissue, amount, _ = recorded
            value = _extent(expression_range, amount, labels=("lowest", "highest"), render=lambda v: format(v, ".6g"))
            bins.append(f"Expression-weighted score for matching RNAs in {tissue} was {value}.")
        text = " ".join([f"The paired score toward {effect} was {position}.", *bins])
        result[owner] = {**result[owner], "report_comparison": text}


def _attach(item, row, group, comparisons):
    """Use the selected context only. A second placement may have different measurements."""
    notes, sources, additional = [], [], []
    selected = candidate_context_key(row)
    matches = [i for i, (_, peer) in enumerate(group) if candidate_context_key(peer) == selected]
    pairs = row.get("exon_objective_evidence")
    expected = int(bool(pairs))
    if isinstance(pairs, list):
        expected = 0
        for pair in pairs:
            measures = pair.get("measurements") if isinstance(pair, dict) else None
            expected += max(1, len(measures)) if isinstance(measures, list) else 1
    original_paths = item["evidence_paths"]
    reported = 0
    if len(matches) == 1:
        context, = matches
        original = group[context][1]
        entry = evidence_catalog([peer for _, peer in group])[item["candidate_id"]]
        entry["row_indices"] = [index for index, _ in group]
        root = f"/contexts/{context}/"
        scoped = None
        if original.get("candidate_assessment") == row.get("candidate_assessment"):
            scoped = _screen(original, entry, root)
            if scoped:
                notes.append(scoped[0])
                sources.extend(scoped[1])
        labels = _simulation_labels(original, row)
        if original.get("exon_objective_evidence") == pairs:
            for note, paths in _paired_changes(original, root, labels):
                notes.append(note)
                sources.extend(paths)
                reported += 1
        if (reported == expected == 1 and scoped
                and original.get("source_annotations") == row.get("source_annotations")
                and all(original.get(k) == row.get(k) for k in ("job_id", "program_id"))):
            comparison = _comparable(original, root)
            if comparison:
                values, paths = comparison
                sources.extend(paths)
                scans = list(_scan_notes(original, root, labels)) if labels else []
                if scans:
                    notes.append("Outside the binding interval, the largest predicted score increases "
                                 "are review flags. " + " ".join(text for text, _ in scans)
                                 + " A predicted increase cannot establish that a new splice site is used.")
                    sources.extend(path for _, refs in scans for path in refs)
                weight, path = saved_weighted_score(entry["facts"], root, "Off_target_weighted_risk_score")
                if path:
                    sources.append(path)
                expression, paths = _expression_score(entry, root, original, row)
                sources.extend(paths)
                comparisons[item["candidate_id"]] = (*values, weight if path else None, expression)
                if (labels and original.get("selected_effect_evidence") == row.get("selected_effect_evidence")
                        and all(original.get(k) == row.get(k) for k in
                                ("selected_site_kind", "selected_site_position", "site_label", "route_label"))):
                    site = _site_changes(original, root, labels)
                    if site:
                        notes.insert(0, site[0])
                        sources.extend(site[1])
        missing = _missing_repeat_inventory(original, root)
        if missing and original.get("source_annotations") == row.get("source_annotations"):
            notes.append("The repeat inventory was unavailable. The risk from repeated sequences remains unresolved.")
            sources.extend(missing)
        additional = [citation(entry, p) for p in dict.fromkeys(sources) if p not in original_paths]
    if reported:
        notes.append("The paired score averages the two inclusion changes and reverses the sign for skipping. "
                     "Positive scores favor the requested change. These predictions do not measure activity in cells.")
    if reported < expected:
        notes.append("A verified paired exon prediction is unavailable for one or more objectives or windows.")
    if not notes:
        return item
    return {**item, "report_checks": notes, "report_evidence_paths": list(dict.fromkeys(sources)),
            "evidence_paths": [*original_paths, *(ref["path"] for ref in additional)],
            "evidence": [*item["evidence"], *additional]}


def _pool_score(row):
    """Verify a saved pair against its two source observations and the search scope."""
    if len(list(_paired_changes(row, "/contexts/0/"))) != 1:
        return None
    comparison = _comparable(row, "/contexts/0/")
    if not comparison:
        return None
    (scope, effect, score, _), _paths = comparison
    # Retain one small search record, even when the pool contains large inventories.
    from .shortlist_evidence import _leaves
    prefix = "/contexts/0/candidate_assessment/off_target"
    search = row["candidate_assessment"]["off_target"]
    if not _screen(row, {"facts": dict(_leaves(search, prefix))}, "/contexts/0/"):
        return None
    return scope, effect, score


# Bound the auxiliary citations in a portable report. A larger comparison
# stays in the full assessment file. Never present a partial list as complete.
_MAX_POOL_CITATION_BYTES = 128 * 1024
_ELIGIBLE = "candidate_assessment/selection_eligible"
_SCORE = "exon_objective_evidence/0/measurements/0/prediction/directional_mean"


def _pool_refs(row, owner, indices, score):
    """Cite two leaves of an unselected row without copying its entire inventory."""
    prefix = f"/contexts/{len(indices) - 1}/"
    entry = {"id": owner, "identity": molecule_key(row), "row_indices": indices,
             "facts": {prefix + _ELIGIBLE: row["candidate_assessment"]["selection_eligible"],
                       prefix + _SCORE: score}}
    return [citation(entry, prefix + key) for key in (_ELIGIBLE, _SCORE)]


def _range_counts(panel, others):
    low, high = min(panel), max(panel)
    return {"low": low, "high": high, "unselected": len(others),
            "above_low": sum(s > low for s in others), "above_high": sum(s > high for s in others)}


def _selected_scores(items):
    for item in items:
        ref, = (r for r in item["evidence"] if r["path"].endswith("/" + _SCORE))
        if ref["candidate_id"] != item["candidate_id"]:
            raise ValueError("The selected evidence belongs to another member")
        yield ref


def _pool_context(pool, selected, review, recommendations):
    ids = [molecule_id(row) for row in selected]
    ranked = review.get("ranked_ids")
    chosen = set(ids)
    if (review.get("status") != "completed" or len(ids) < 2 or review.get("selected_ids") != ids
            or len(chosen) != len(ids) or not isinstance(ranked, list) or len(ranked) <= len(ids)
            or type(review.get("eligible_molecule_count")) is not int
            or review["eligible_molecule_count"] != len(ranked)
            or not all(recommendations.get(k, {}).get("report_comparison") for k in ids)):
        return None
    # Different measurements or several eligible placements of the same
    # molecule make a single pool-wide comparison ambiguous. Do not sample.
    scores, indices, refs = {}, defaultdict(list), []
    remaining = _MAX_POOL_CITATION_BYTES - 2
    protocol = None
    members = dict(zip(ids, selected, strict=True))
    for i, row in enumerate(pool):
        owner = molecule_id(row)
        indices[owner].append(i)
        flag = (row.get("candidate_assessment") or {}).get("selection_eligible")
        if type(flag) is not bool:
            return None
        if not flag:
            continue
        if owner in scores or molecule_key(row)[0] == "unverified":
            return None
        if owner in members:
            member = members[owner]
            if (candidate_context_key(row) != candidate_context_key(member)
                    or any(digest(row.get(k)) != digest(member.get(k)) for k in
                           ("source_annotations", "exon_objective_evidence", "candidate_assessment"))):
                return None
        comparable = _pool_score(row)
        if not comparable:
            return None
        scope, effect, score = comparable
        if protocol is not None and scope != protocol:
            return None
        protocol = scope
        scores[owner] = float(_number(score))
        if owner not in members:
            for ref in _pool_refs(row, owner, indices[owner], score):
                remaining -= len(json.dumps(ref, ensure_ascii=False, separators=(",", ":")).encode()) + 1
                if remaining < 0:
                    return
                refs.append(ref)
    if len(ranked) != len(scores) or set(ranked) != scores.keys() or not chosen <= scores.keys():
        return None
    panel = [scores[k] for k in ids]
    others = [scores[k] for k in scores.keys() - chosen]
    data = {"effect": effect, "protocol_sha256": protocol, **_range_counts(panel, others)}
    selected_refs = list(_selected_scores(recommendations[k] for k in ids))
    data["sources_sha256"] = digest([data, ranked, selected_refs, refs])
    return data, refs


def pool_comparison(pool, selected, review, recommendations, *, with_sources=False):
    """Keep incomplete optional evidence from blocking an accepted list."""
    try:
        result = _pool_context(pool, selected, review, recommendations)
        return result if with_sources or not result else result[0]
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
        return None


def _score_rows(shortlist):
    """Rebuild the comparison from the same citations supplied with the shortlist."""
    data = shortlist["pool_comparison"]
    review = shortlist["review"]
    items = [r["recommendation_review"] for r in shortlist["records"]]
    ids = [item["candidate_id"] for item in items]
    ranked = review["ranked_ids"]
    if (review["status"] != "completed" or len(ids) < 2 or ids != review["selected_ids"]
            or len(set(ids)) != len(ids) or not isinstance(ranked, list)
            or not all(isinstance(k, str) and k for k in ranked) or len(set(ranked)) != len(ranked)
            or review["eligible_molecule_count"] != len(ranked)):
        return
    observed = {}
    rows = set()

    def record(ref):
        owner, index, score = ref["candidate_id"], ref["pool_row_index"], ref["value"]
        if (owner in observed or type(index) is not int or index < 0 or index in rows
                or type(score) not in (int, float) or not math.isfinite(score)
                or ref["source_pointer"] != f"/rows/{index}/{_SCORE}"):
            raise ValueError("Inconsistent comparison evidence")
        observed[owner] = (index, float(_number(score)))
        rows.add(index)

    selected_refs = list(_selected_scores(items))
    for ref in selected_refs:
        record(ref)
    first = items[0]
    start = first["pool_evidence_start"]
    if type(start) is not int or start < 0:
        return
    refs = first["comparison_evidence"][start:]
    summary = {k: v for k, v in data.items() if k != "sources_sha256"}
    if digest([summary, ranked, selected_refs, refs]) != data["sources_sha256"]:
        return
    for eligible, score in zip(refs[::2], refs[1::2], strict=True):
        index = score["pool_row_index"]
        if (eligible["candidate_id"] != score["candidate_id"] or eligible["value"] is not True
                or eligible["pool_row_index"] != index or eligible["source_pointer"] != f"/rows/{index}/{_ELIGIBLE}"):
            return
        record(score)
    if observed.keys() != set(ranked) or len(observed) <= len(items):
        return
    values = [v for i, v in observed.values()]
    counts = _range_counts(values[:len(items)], values[len(items):])
    if digest(counts) != digest({k: data[k] for k in counts}):
        return
    return list(observed.values())


def pool_comparison_view(shortlist):
    """Present counts and source rows together, only after reconciling all references."""
    data = shortlist.get("pool_comparison")
    if not isinstance(data, dict) or data.get("effect") not in ("inclusion", "skipping"):
        return "", ""
    try:
        rows = _score_rows(shortlist)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError):
        return "", ""
    if not rows:
        return "", ""

    def display(entries):
        return ", ".join(f"{i} = {_number(value)}" for i, value in entries)

    size = len(shortlist["records"])
    details = ("Each pair gives the row number in candidate_assessments.json and the paired score. "
               "Row numbers start at zero. Selected rows in panel order are " + display(rows[:size])
               + ". Other eligible rows are " + display(rows[size:]) + ".")
    effect, low, high = data["effect"], data["low"], data["high"]
    count, above, top = (data[k] for k in ("unselected", "above_low", "above_high"))
    span = (f"ranged from {_number(low)} to {_number(high)}" if low != high
            else f"were all {_number(low)}")
    label = "ASOs" if count != 1 else "ASO"
    return (f"Paired scores for {effect} in the selected panel {span}. "
            f"At the precision shown, {above:,} of {count:,} unselected eligible {label} scored above "
            f"the lowest selected score and {top:,} scored above the highest. "
            "This compares one prediction across the eligible pool. It cannot establish activity in cells."), details


def pool_comparison_text(shortlist):
    return pool_comparison_view(shortlist)[0]


def report_recommendations(pool, selected, review):
    """Leave the accepted review untouched. Materialize facts for selected molecules only."""
    reviewed = review.get("recommendations") or {}
    if review.get("status") != "completed" or not reviewed:
        return reviewed
    wanted = {molecule_key(row) for row in selected}
    groups = defaultdict(list)
    for index, row in enumerate(pool):
        key = molecule_key(row)
        if key in wanted:
            groups[key].append((index, row))
    result = dict(reviewed)
    comparisons = {}
    for row in selected:
        owner = molecule_id(row)
        item = reviewed.get(owner)
        if (item and item.get("candidate_id") == owner and item.get("evidence")
                and item.get("evidence_paths") == [ref.get("path") for ref in item["evidence"]]):
            result[owner] = _attach(item, row, groups[molecule_key(row)], comparisons)
    if len(comparisons) == len(selected):
        _compare_panel(result, comparisons)
    return result
