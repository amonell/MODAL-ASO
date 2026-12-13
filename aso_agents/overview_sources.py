"""Link the displayed fields in a recommendation to their exact, available source cells."""
import json
from .shortlist_evidence import _leaves, digest, fact_value
from .shortlist_facts import reference_error


# Only direct copies from _context_overview or export_context. Never infer
# provenance from equality, a similar name or a second candidate's measurement.
_DIRECT = {
    "unavailable_evidence": "candidate_assessment/unavailable_evidence",
    "native_prediction": "candidate_assessment/native_prediction",
    "motifs": "candidate_assessment/motifs",
    "evidence_status": "candidate_assessment/recommendation_status",
    "off_target": "candidate_assessment/off_target",
    "splice_safeguards": "candidate_assessment/splice_safeguards",
    "activity": "oligoai_evaluation",
    "modality": "source_modality",
    "exon_identity": "exon_identity_evidence",
}
_PRIMARY = {
    "primary_objective_site": "label",
    "primary_objective_direction": "prediction/direction",
    "primary_objective_delta_deletion": "prediction/values/0",
    "primary_objective_delta_replacement": "prediction/values/1",
    "primary_objective_directional_mean": "prediction/directional_mean",
}


def _copies(context, effect):
    for field, source in _DIRECT.items():
        if field in context:
            for suffix, value in _leaves(context[field]):
                yield field + suffix, source + suffix, value
    geometry = context.get("binding_and_objective") or {}
    if type(effect) is int and effect >= 0:
        for field, source in _PRIMARY.items():
            if field in geometry:
                yield "binding_and_objective/" + field, f"selected_effect_evidence/{effect}/" + source, geometry[
                    field
                ]


def _cell(packet, offsets, source, index, verified):
    """Resolve the same candidate in a complete or sparse citation column."""
    path = source
    while path and path not in offsets:
        path = path.rpartition("/")[0]
    handle, column = offsets.get(path, (None, {}))
    if not path or ("available_for" in column and index not in column["available_for"]):
        # Paging may omit a measurement from a comparison column while
        # displaying its exact copy in the overview. Cite the original
        # pointer. The column's short ID belongs to other candidates.
        if verified:
            try:
                return source, fact_value(verified, source)
            except KeyError:
                pass
        return None
    if "values_in_id_order" in column:
        values = column["values_in_id_order"]
        if len(values) != len(packet["ids"]):
            return None
        value = values[index]
    elif "shared" in column:
        value = column.get("overrides", {}).get(str(index), column["shared"])
    else:
        return None
    try:
        value = fact_value({"facts": {path: value}}, source)
    except KeyError:
        return None
    return handle + source[len(path) :], value


def _attested_pages(packet, key, entry, card):
    reviews = [
        review for review in packet.get("source_page_reviews", []) if review.get("candidate_id") == key
    ]
    if len(reviews) != 1:
        return False
    review = reviews[0]
    return (
        review.get("method") == "paged_source_evidence_selection"
        and type(review.get("source_pages_reviewed")) is int
        and review["source_pages_reviewed"] > 0
        and review.get("source_fact_count") == len(entry["facts"])
        and review.get("source_sha256") == digest(entry["facts"])
        and digest(card["contexts"]) == digest(entry["overview"])
    )


def overview_sources(packet, catalog):
    """Build links only for cells that the writer saw and that the original data confirm."""
    offsets = {
        path: (short, column) for column in packet["facts"] for short, path in column["paths"].items()
    }
    ids = {path: handle for path, (handle, _) in offsets.items()}
    links = {}
    for index, card in enumerate(packet.get("candidate_overviews", [])):
        key = card["id"]
        if key not in catalog or packet["ids"][index] != key:
            continue
        entry = catalog[key]
        verified = entry if _attested_pages(packet, key, entry, card) else None
        for position, context in enumerate(card["contexts"]):
            if context.get("context") != position:
                continue
            prefix = f"/contexts/{position}/"
            effect = entry.get("overview_effect_indices", {}).get(str(position))
            for name, original, shown in _copies(context, effect):
                alias, source = prefix + name, prefix + original
                if shown is None or alias in ids or isinstance(shown, dict):
                    continue
                # A real source always owns its path, even if it is null.
                try:
                    fact_value(entry, alias)
                except KeyError:
                    pass
                else:
                    continue
                cell = _cell(packet, offsets, source, index, verified)
                if not cell or reference_error(catalog, key, source, ids):
                    continue
                handle, value = cell
                if digest(value) == digest(shown) == digest(fact_value(entry, source)):
                    links.setdefault(key, {})[alias] = handle
    return links


def attach_overview_sources(packet, catalog, budget):
    """Send one directory per table. Omit the directory if it would displace evidence."""
    links = overview_sources(packet, catalog)
    grouped = {}
    for index, key in enumerate(packet["ids"]):
        for alias, source in links.get(key, {}).items():
            grouped.setdefault((alias, source), []).append(index)
    if not grouped:
        return {}
    guide = [
        {"overview": alias, "cite": source, "available_for": indices}
        for (alias, source), indices in grouped.items()
    ]
    if len(json.dumps({**packet, "overview_sources": guide}, separators=(",", ":"))) > budget:
        return {}
    packet["overview_sources"] = guide
    return links
