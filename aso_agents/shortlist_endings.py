"""Let the editor change only the disputed opening of a short report field."""

from copy import deepcopy

from .shortlist_facts import FIELD_LIMIT, phrase_space


INSTRUCTIONS = """
For each field listed in unchanged_endings, check the ending against the
evidence. The draft and every proposed correction kept those final sentences.
If supported, correct only the opening. In that field return an object with
"opening" (one or more complete sentences) and "keep_ending" (the supplied
ID for this candidate and field). Do not repeat the ending. We join the
opening, one space and the ending. Stay within opening_characters after
expanding fact handles. Shorten repeated details before dropping a limitation.
If the ending is unsupported, conflicts with a correction or leaves too
little room, return the complete corrected field as a string instead. Preserve
all supported qualifications in your own words. Return other fields as
strings. The shared ending is not evidence. Cite the original sources.
"""


def ending_options(payload):
    """Only offer an exact, contiguous ending that every text-only edit keeps."""
    if payload.get("repair_mode") != "evidence":
        return []
    ids = payload.get("repair_candidate_ids") or []
    fields = payload.get("repair_fields") or {}
    if not isinstance(fields, dict) or not isinstance(ids, list):
        return []
    shared = phrase_space(payload).get("shared_sentences", [])
    if not shared:
        return []
    prior = payload["previous_draft"]["recommendations"]
    options = []
    # A targeted retry may include fewer owners. Keep the earlier identifiers
    # so a copied choice can never resolve to another owner's ending.
    for number, row in enumerate(shared, 1):
        owner, field, ending = row["candidate_id"], row["field"], row["text"]
        if owner not in ids or not isinstance(fields.get(owner), list) or field not in fields[owner]:
            continue
        sources = [item.get(field) for item in prior
                   if isinstance(item, dict) and item.get("candidate_id") == owner]
        if len(sources) != 1:
            continue
        sources.extend(issue.get("replacement") for issue in payload["review_corrections"]
                       if isinstance(issue, dict) and issue.get("candidate_id") == owner
                       and issue.get("field") == field)
        if not all(isinstance(s, str) and s.rstrip().endswith(" " + ending)
                   and s.rstrip()[:-len(ending)].rstrip().endswith((".", "!", "?"))
                   for s in sources):
            continue
        options.append({"id": f"E{number}", "candidate_id": owner, "field": field,
                        "ending": ending, "opening_characters": row["other_characters_if_kept"]})
    return options


def editing_schema(schema, options):
    """Offer the partial form only on the wire. Keep the final schema unchanged."""
    if not options:
        return schema
    result = deepcopy(schema)
    fields = result["properties"]["recommendations"]["items"]["properties"]
    for field in sorted({row["field"] for row in options}):
        keys = [row["id"] for row in options if row["field"] == field]
        opening = {
            "type": "object", "additionalProperties": False,
            "properties": {
                "opening": {"type": "string", "minLength": 1, "maxLength": FIELD_LIMIT},
                "keep_ending": {"type": "string", "enum": keys},
            },
            "required": ["opening", "keep_ending"],
        }
        fields[field] = {"anyOf": [fields[field], opening]}
    return result


def apply_openings(response, options):
    """Expand explicit choices only. Invalid objects fail the original string schema."""
    if not options or not isinstance(response, dict) or not isinstance(response.get("recommendations"), list):
        return response
    result = response
    for index, row in enumerate(response["recommendations"]):
        if not isinstance(row, dict):
            continue
        for option in options:
            if row.get("candidate_id") != option["candidate_id"]:
                continue
            field = option["field"]
            edit = row.get(field)
            if not isinstance(edit, dict) or set(edit) != {"opening", "keep_ending"}:
                continue
            if edit["keep_ending"] != option["id"] or not isinstance(edit["opening"], str):
                continue
            opening = edit["opening"].strip()
            if not opening or len(edit["opening"]) > FIELD_LIMIT or option["ending"] in opening:
                continue
            if result is response:
                result = deepcopy(response)
            result["recommendations"][index][field] = opening + " " + option["ending"]
    return result
