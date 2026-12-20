"""Attach reproducible checks to a delivered shortlist, independently of model prose."""
from collections import defaultdict
import math
import re

from .candidate_export_evidence import candidate_context_key
from .candidate_presentation import molecule_key
from .shortlist_evidence import citation, digest, evidence_catalog, molecule_id
from .shortlist_facts import _exact_match_sources, _genomic_counts
from .splice_recommendations import objective_prediction_evidence


def _number(value):
    # A small nonzero prediction must not round to a displayed zero.
    return format(value, ".4g" if 0 < abs(value) < .0001 else ".4f")


def _paired_changes(row, root):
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
            values = " and ".join(_number(v) for v in item["values"])
            text = (f"For {ref} (exon ordinal {ordinal}, {window} bp window), the paired score "
                    f"toward {effect} was {_number(prediction['directional_mean'])}. "
                    f"The two simulations gave changes of {values} in the inclusion proxy.")
            if prediction["state"] == "discordant":
                text += " The simulations point in opposite directions."
            yield text, paths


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


def _attach(item, row, group):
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
        if original.get("candidate_assessment") == row.get("candidate_assessment"):
            scoped = _screen(original, entry, root)
            if scoped:
                notes.append(scoped[0])
                sources.extend(scoped[1])
        if original.get("exon_objective_evidence") == pairs:
            for note, paths in _paired_changes(original, root):
                notes.append(note)
                sources.extend(paths)
                reported += 1
        additional = [citation(entry, p) for p in dict.fromkeys(sources) if p not in original_paths]
    if reported:
        notes.append("The score averages the two changes and reverses the sign for skipping. "
                     "Positive scores favor the requested change. These predictions do not measure activity in cells.")
    if reported < expected:
        notes.append("A verified paired exon prediction is unavailable for one or more objectives or windows.")
    if not notes:
        return item
    return {**item, "report_checks": notes, "report_evidence_paths": list(dict.fromkeys(sources)),
            "evidence_paths": [*original_paths, *(ref["path"] for ref in additional)],
            "evidence": [*item["evidence"], *additional]}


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
    for row in selected:
        owner = molecule_id(row)
        item = reviewed.get(owner)
        if (item and item.get("candidate_id") == owner and item.get("evidence")
                and item.get("evidence_paths") == [ref.get("path") for ref in item["evidence"]]):
            result[owner] = _attach(item, row, groups[molecule_key(row)])
    return result
