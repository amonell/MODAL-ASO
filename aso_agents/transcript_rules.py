"""Resolve a typed transcript selection rule against annotated candidates."""

from aso_agents.structured_model_output import load_model_json
from aso_agents.model_defaults import DEFAULT_MODEL
from copy import deepcopy
import json
import re

from agents import Agent, ModelSettings, Runner


_BOOL_FIELDS = {"is_canonical", "is_mane_select", "is_mane_plus_clinical"}
_STRING_FIELDS = {"biotype", "display_name", "refseq_product_name"}
_ORDER_FIELDS = {"cdna_length", "coding_bp_length", "protein_length_aa"}
_FILTER_TYPES = {**{key: "boolean" for key in sorted(_BOOL_FIELDS)},
                 **{key: "string" for key in sorted(_STRING_FIELDS)}, "protein_length_aa": "integer"}


def _object(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _optional(spec):
    return {"anyOf": [spec, {"type": "null"}]}


# A short, closed object gives both transports a schema they can enforce. Null
# fields encode unused predicates. The caller still checks the verbatim quote,
# the named objectives and a unique match in the supplied reference annotation.
_RULE_SCHEMA = _object({
    "selection": _optional(_object({
        "filters": _object({key: _optional({"type": value}) for key, value in _FILTER_TYPES.items()}),
        "order_by": _optional({"type": "string", "enum": sorted(_ORDER_FIELDS)}),
        "unresolved_reason": _optional({"type": "string"}),
    })),
    "objective_labels": {"type": "array", "items": {"type": "string"}},
    "rule_quote": _optional({"type": "string"}),
})


_rule_agent = Agent(
    name="Transcript rule interpreter",
    instructions=(
        "Translate the user's transcript selection rule into annotation predicates. "
        "Use only the supplied rule and user evidence; do not add preferences. "
        "Return JSON {selection:{filters:{},order_by:null,unresolved_reason:null},objective_labels:[],rule_quote:string|null}. "
        "rule_quote must be one verbatim excerpt from user_evidence containing the selection rule. "
        "When rule is empty, check user_evidence for an explicitly requested annotation rule. "
        "If none is requested, or the request only names an isoform alias or accession, "
        "return selection=null, rule_quote=null and objective_labels=[]; another resolver handles those identities. "
        "selection has filters (an object), order_by (null or cdna_length, "
        "coding_bp_length, protein_length_aa), and unresolved_reason (null or a string). "
        "Set each unused filter to null. False explicitly requires a negative annotation. "
        "Filters may use is_canonical, is_mane_select, is_mane_plus_clinical (booleans), "
        "biotype, display_name, refseq_product_name (exact strings), or protein_length_aa (integer). "
        "A named canonical or MANE product can have a tissue-associated isoform name. "
        "If the user is naming a structural reference and the supplied curated_product annotation "
        "identifies that isoform, include the requested reference flag and copy refseq_product_name "
        "exactly, including its full description. Use the annotated product, exon count and coding "
        "length to distinguish a full product from a short form. Leave uncertain identities unresolved. "
        "A tissue-associated name supplies no expression evidence. A request to establish expression, "
        "dominance or abundance in a tissue needs independent evidence and must remain unresolved. "
        "Canonical means is_canonical=true; MANE Select means is_mane_select=true. "
        "Protein-coding means biotype=protein_coding. Longest transcript means "
        "order_by=cdna_length; longest coding sequence means coding_bp_length; "
        "longest protein means protein_length_aa. Ordering selects the greatest value. "
        "Do not use genomic span as transcript length. Never invent an accession. "
        "If the rule requires evidence outside these fields, has alternatives or "
        "cannot be represented exactly, set unresolved_reason and leave filters empty. "
        "For a scope that does not request one reference (for example all isoforms), "
        "return selection=null, rule_quote=null and objective_labels=[]. "
        "objective_labels contains only supplied objective labels whose reference is governed "
        "by this rule in the user's request. A gene-level mRNA objective uses the requested "
        "reference rule; a distinct isoform, preservation target or explicit accession retains "
        "its own identity. Do not bind a named alternative isoform to the primary rule. "
        "The caller will apply these predicates to all candidates and require a unique match."
    ),
    model=DEFAULT_MODEL,
    model_settings=ModelSettings(extra_body={"text": {"format": {
        "type": "json_schema", "name": "transcript_rule", "schema": _RULE_SCHEMA, "strict": True}}}),
)

_REFERENCE_FIELDS = {"transcript_id", "reference_transcript_id", "primary_transcript_id",
                     "reference_accession"}


def select_rule_match(plan, transcripts):
    """Apply only supported typed predicates; missing facts cannot win a ranking."""
    if not isinstance(plan, dict) or set(plan) != {"filters", "order_by", "unresolved_reason"}:
        raise ValueError("transcript_rule_response_invalid")
    filters, order = plan["filters"], plan["order_by"]
    if not isinstance(filters, dict) or order not in _ORDER_FIELDS | {None}:
        raise ValueError("transcript_rule_predicates_invalid")
    if plan["unresolved_reason"] is not None and not isinstance(plan["unresolved_reason"], str):
        raise ValueError("transcript_rule_reason_invalid")
    if plan["unresolved_reason"]:
        return []
    if not filters and order is None:
        raise ValueError("transcript_rule_has_no_predicates")
    for key, value in filters.items():
        valid = ((key in _BOOL_FIELDS and type(value) is bool)
                 or (key in _STRING_FIELDS and isinstance(value, str) and bool(value))
                 or (key == "protein_length_aa" and type(value) is int and value > 0))
        if not valid:
            raise ValueError("transcript_rule_predicate_invalid: " + key)
    matches = [row for row in transcripts if isinstance(row, dict) and row.get("id")
               and all(row.get(key) == value and row.get(key) is not None for key, value in filters.items())]
    if order and matches:
        if any(type(row.get(order)) is not int or row[order] <= 0 for row in matches):
            return []
        best = max(row[order] for row in matches)
        matches = [row for row in matches if row[order] == best]
    return matches


def _bind_references(value, rule, transcript_id):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _REFERENCE_FIELDS and item == rule:
                value[key] = transcript_id
            elif key == "transcript_ids" and isinstance(item, list):
                value[key] = [transcript_id if ref == rule else ref for ref in item]
            elif key not in {"transcript_lock", "isoform_transcripts", "cross_species_targets"}:
                _bind_references(item, rule, transcript_id)
    elif isinstance(value, list):
        for item in value:
            _bind_references(item, rule, transcript_id)


def numbering_instruction(rule, user_evidence, transcript):
    """Bind a quoted positive numbering instruction to the resolved transcript."""
    prefix = r"use\s+(?:the\s+)?"
    suffix = r"\s+and\s+its\s+(?:own\s+)?exon\s+numbering"
    full_rule = re.fullmatch(prefix + r"(.+?)" + suffix + r"[.!]?", rule.strip(), re.IGNORECASE)
    descriptor = full_rule.group(1) if full_rule else rule.strip()
    match = re.search(r"(?:^|(?<=[.!?\n]))\s*(" + prefix + re.escape(descriptor) + suffix
                      + r")(?=[.!?\n]|$)", user_evidence, re.IGNORECASE)
    if not match:
        return None
    # Only a human's explicit ordinal (including a clarification reply) can
    # confirm the physical exon. The compiled goal can fill in its own index.
    reply = re.compile(
        r"(?:^|(?<=[.!?\n]))\s*(?:(?:please\s+)?(?:use|choose|confirm|I mean)\s+(?:the\s+)?)?"
        r"(?:(?:ordinal|transcript[- ]order exon)\s+(?P<ordinal>[1-9]\d*)|"
        r"exon\s+(?P<counted>[1-9]\d*)\s+counted from the 5[′’']?\s*end)"
        r"(?:\s+(?:of|on)\s+(?P<reference>(?:ENST|NM_|NR_)\d+(?:\.\d+)?))?(?=[.!?\n]|$)",
        re.IGNORECASE)
    labels = sorted({int(value) for value in re.findall(
        r"\bexon\s+([1-9]\d*)\b(?![.\-]\d)", reply.sub(" ", user_evidence), re.IGNORECASE)})
    if not labels:
        return None
    result = {"quote": match.group(1), "transcript": transcript, "exons": labels}
    confirmations = {int(m['ordinal'] or m['counted']): m.group().strip() for m in reply.finditer(user_evidence)
                     if not m['reference'] or m['reference'].upper() in {transcript, transcript.partition('.')[0]}}
    if len(labels) == len(confirmations) == 1:
        ordinal, quote = next(iter(confirmations.items()))
        result["ordinal_confirmation"] = {"ordinal": ordinal, "quote": quote}
    return result


def _bind_numbering_labels(goal, container, rule, numbering):
    """An exact copy of a resolved user rule can identify the numbering reference.

    Keep the original isoform label and any separate target identity. Never
    turn an objective, a catalog name or a partial description into an alias.
    """
    label = rule.get("rule")
    lock = goal.get("transcript_lock") or {}
    if (not isinstance(label, str) or not label or not numbering.get("quote")
            or not isinstance(lock, dict) or lock.get("original_rule") != label
            or lock.get("value") != rule["selected_transcript_id"]):
        return
    if any(str(name).strip().casefold() == label.casefold() for data in (goal, container)
           for name in data.get("isoform_transcripts") or {}):
        return
    numbered = {str(n) for n in numbering.get("exons") or [] if type(n) is int and n > 0}
    explicit = _REFERENCE_FIELDS | {"exon_numbering_reference_transcript_id",
                                    "exon_numbering_transcript_id", "target_transcript_id", "transcript_ids"}
    for group in ("design_programs", "evaluation_targets"):
        for item in container.get(group) or []:
            if (not isinstance(item, dict) or item.get("isoform_label") != label
                    or item.get("aggregate_class") or item.get("objective_scope") == "aggregate_class"
                    or any(item.get(field) for field in explicit)):
                continue
            exon = item.get("requested_exon_label", item.get("exon_label"))
            if (item.get("exon_labels") or item.get("exon_index") is not None or str(exon) not in numbered):
                continue
            item["exon_numbering_reference_transcript_id"] = numbering["transcript"]


def bind_confirmed_exon_ordinals(goal, final_payload):
    """Apply a verified user's annotation position to typed targets before routing.

    The original name remains the requested label. The index used by design,
    evaluation and review must refer to the same physical exon as intake.
    """
    from .exon_nomenclature_context import resolved_exon_requests

    rule = goal.get("transcript_rule_resolution") or {}
    numbering = rule.get("numbering_instruction") or {}
    answer = numbering.get("ordinal_confirmation") or {}
    transcript = numbering.get("transcript")
    ordinal = answer.get("ordinal")
    selected = rule.get("selected_transcript_id")
    if (rule.get("status") != "resolved" or not selected or goal.get("transcript_id") != selected
            or not transcript or transcript != (rule.get("annotation") or {}).get("versioned_id")):
        return

    for container in (goal, final_payload):
        if not isinstance(container, dict) or container.get("transcript_id") not in (None, selected, transcript):
            continue
        _bind_numbering_labels(goal, container, rule, numbering)
        if (type(ordinal) is not int or ordinal < 1 or not answer.get("quote")
                or len(numbering.get("exons") or []) != 1):
            continue
        # The separate final envelope can have its own objective list but omit
        # the verified reference catalog. Never copy targets by array position.
        scope = {**container, "transcript_rule_resolution": rule,
                 "transcript_lock": goal.get("transcript_lock"),
                 "isoform_transcripts": goal.get("isoform_transcripts")}
        for feature in resolved_exon_requests(scope):
            if (feature.get("ordinal_confirmation_quote") != answer["quote"]
                    or feature.get("status") != "explicit_transcript_ordinal"
                    or feature.get("reference_transcript_id") != transcript
                    or feature.get("resolved_transcript_ordinal") != ordinal
                    or feature.get("explicit_exon_coordinates") is not None):
                continue
            node = container
            for part in feature["request_path"].strip("/").split("/"):
                if part:
                    node = node[int(part)] if isinstance(node, list) else node[part]
            if len(node.get("exon_labels") or []) > 1:
                continue
            if node.get("exon_index") != ordinal:
                node.pop("exon_identity_resolution", None)
                node["exon_index"] = ordinal


def _catalog(runtime, goal):
    listing = runtime.list_transcripts(symbol=goal.get("gene_symbol"),
        species=goal.get("species") or "human", gene_id=goal.get("gene_id"))
    if not isinstance(listing, dict) or listing.get("error"):
        raise ValueError("transcript_rule_annotation_unavailable")
    return listing.get("transcripts") or []


def _annotated_product(runtime, goal, candidates, flags):
    """Name a unique annotated reference only after checking its full structure."""
    from .curated_exon_nomenclature import fetch_curated_exon_nomenclature, reference_context
    from .declared_reference_catalog import _check_context
    rows = [c for c in candidates if all(c.get(f) is True for f in flags)]
    if len(rows) != 1:
        return None
    row = rows[0]
    version = row.get("versioned_id") or ""
    if (not re.fullmatch(r"ENST\d+\.\d+", version) or not row.get("assembly_name")
            or row.get("id") != version.partition(".")[0]):
        return None
    structure = runtime._fetch_transcript_structure(row["id"])
    _check_context(runtime, structure, goal, version)
    if not runtime._source_identifier_matches(structure, version) or not structure.get("exons_tx"):
        return None
    context = reference_context({**row, **structure, "gene_symbol": goal.get("gene_symbol")})
    if context["transcript_id"] != version:
        return None
    receipt = fetch_curated_exon_nomenclature(transcript_id=version,
        transcript_exons=structure["exons_tx"], context=context)
    product = receipt.get("refseq_product_annotation")
    if (receipt.get("status") != "verified" or receipt.get("source_transcript_id") != version
            or not product or not re.fullmatch(r"N[MR]_\d+\.\d+", product["accession"])):
        return None
    evidence = {"reference": version, "refseq_accession": product["accession"],
                "refseq_product_name": product["name"], "exon_count": len(structure["exons_tx"]),
                "coding_bp_length": row.get("coding_bp_length"),
                "protein_length_aa": row.get("protein_length_aa"),
                "source_url": receipt["source_url"], "source_sha256": receipt["source_sha256"],
                "reference_fingerprint": receipt["reference_fingerprint"], "expression_verified": False}
    return row, structure, evidence


def resolve_transcript_rule(runtime, goal, final_payload, user_evidence):
    lock = goal.get("transcript_lock")
    explicit_rule = isinstance(lock, dict) and lock.get("kind") == "verbal_rule"
    scope_rule = (not lock and goal.get("isoform_scope_source") == "user_specified"
                  and isinstance(goal.get("isoform_scope"), str) and bool(goal["isoform_scope"].strip()))
    # Some intake responses retain the requested rule only in an objective's
    # label. Check the original evidence before sending that label to web alias
    # matching. Named alternatives and gene-wide scopes keep their own resolver.
    unbound_objectives = (not lock and not goal.get("transcript_id") and not goal.get("isoform_transcripts")
                         and bool(goal.get("splice_isoform_objectives")))
    if not explicit_rule and not scope_rule and not unbound_objectives:
        previous = goal.get("transcript_rule_resolution") or {}
        if (previous.get("status") == "resolved" and isinstance(previous.get("rule"), str)
                and isinstance(lock, dict) and lock.get("value")
                and lock["value"] == previous.get("selected_transcript_id")):
            versioned = (previous.get("annotation") or {}).get("versioned_id") or previous["selected_transcript_id"]
            instruction = numbering_instruction(previous["rule"], user_evidence, versioned)
            if instruction:
                previous["numbering_instruction"] = instruction
                final_payload["transcript_rule_resolution"] = deepcopy(previous)
                bind_confirmed_exon_ordinals(goal, final_payload)
        return {"status": "not_required"}
    rule = str((lock.get("value") if explicit_rule else goal.get("isoform_scope")) or "").strip()
    if explicit_rule and not rule:
        raise ValueError("transcript_rule_missing")
    objectives = [item for item in goal.get("splice_isoform_objectives") or [] if isinstance(item, dict)]
    bindable_labels = {o["isoform_label"] for o in objectives
                       if isinstance(o.get("isoform_label"), str) and o["isoform_label"]}
    request = {
        "rule": rule, "user_evidence": user_evidence,
        "objectives": objectives, "bindable_objective_labels": sorted(bindable_labels),
        "available_annotation_fields": sorted(_BOOL_FIELDS | _STRING_FIELDS | _ORDER_FIELDS),
    }
    # Lookup hints only. Selection still requires a source quote and a unique
    # match against the entire same-gene catalog after the rule is interpreted.
    flags = {field for field, pattern in (("is_canonical", r"\bcanonical\b"),
                                           ("is_mane_select", r"\bMANE\s+Select\b"))
             if re.search(pattern, rule or user_evidence or "", re.I)}
    candidates, annotated = None, None
    if flags and goal.get("gene_symbol") and runtime.normalize_species(goal.get("species")) == "human":
        candidates = _catalog(runtime, goal)
        annotated = _annotated_product(runtime, goal, candidates, flags)
        if annotated:
            row, _, evidence = annotated
            request["curated_product"] = evidence
            candidates = [{**c, "refseq_product_name": evidence["refseq_product_name"]}
                          if c is row else c for c in candidates]
    response = Runner._run_sync(_rule_agent, input=json.dumps(request), max_steps=1)
    parsed = load_model_json(response.final_output) if isinstance(response.final_output, str) else response.final_output
    if not isinstance(parsed, dict) or set(parsed) != {"selection", "objective_labels", "rule_quote"}:
        raise ValueError("transcript_rule_response_invalid")
    plan, labels = parsed["selection"], parsed["objective_labels"]
    if isinstance(plan, dict) and isinstance(plan.get("filters"), dict):
        # Older saved responses can contain just the active predicates.
        # Unknown names must still reach predicate validation, even if null.
        plan = {**plan, "filters": {key: value for key, value in plan["filters"].items()
                                    if value is not None or key not in _FILTER_TYPES}}
    if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
        raise ValueError("transcript_rule_objective_binding_invalid")
    if not bindable_labels:
        # The accession is resolved at goal scope. Unnamed exon objectives have
        # no identity to bind; never create a named isoform from model output.
        labels = []
    elif set(labels) - bindable_labels:
        raise ValueError("transcript_rule_objective_binding_invalid")
    if plan is None and not explicit_rule and not labels and parsed["rule_quote"] is None:
        return {"status": "not_required"}
    quote = parsed["rule_quote"]
    if not isinstance(quote, str) or not quote.strip() or quote not in user_evidence:
        raise ValueError("transcript_rule_quote_unverified")
    rule = rule or quote
    if candidates is None:
        candidates = _catalog(runtime, goal)
    matches = select_rule_match(plan, candidates)
    if plan["filters"].get("refseq_product_name") and (
            not annotated or any(plan["filters"].get(flag) is not True for flag in flags)):
        matches = []
    if len(matches) != 1:
        return {"status": "needs_clarification", "rule": rule, "plan": plan,
                "matching_transcript_ids": [row["id"] for row in matches],
                "questions": [f'Which transcript accession should I use for “{rule}”? '
                              'The available annotations do not identify one unique match.']}
    selected = matches[0]
    transcript_id = str(selected["id"])
    from .declared_reference_catalog import _check_context
    has_product = annotated and annotated[0]["id"] == transcript_id
    structure = annotated[1] if has_product else runtime._fetch_transcript_structure(transcript_id)
    _check_context(runtime, structure, goal, transcript_id)
    if not runtime._source_identifier_matches(structure, transcript_id) or not structure.get("exons_tx"):
        raise ValueError("transcript_rule_structure_unverified")
    current = goal.get("transcript_id")
    if current and current not in {rule, transcript_id, selected.get("versioned_id")}:
        raise ValueError("transcript_rule_conflicts_with_declared_reference")
    receipt = {"status": "resolved", "rule": rule, "rule_quote": quote, "plan": plan,
               "objective_labels": labels,
               "selected_transcript_id": transcript_id,
               "annotation": deepcopy(selected), "original_lock": deepcopy(lock)}
    if has_product:
        receipt["curated_product"] = deepcopy(annotated[2])
    # A positive instruction can lock both the transcript and its exon numbering.
    # Keep the verbatim instruction and only the numeric exon labels the user named.
    numbering = numbering_instruction(rule, user_evidence, selected.get("versioned_id") or transcript_id)
    if numbering:
        receipt["numbering_instruction"] = numbering
    bound = deepcopy(goal)
    _bind_references(bound, rule, transcript_id)
    for objective in bound.get("splice_isoform_objectives") or []:
        if isinstance(objective, dict) and objective.get("isoform_label") in labels:
            explicit = {objective.get(key) for key in _REFERENCE_FIELDS if objective.get(key)}
            if explicit - {transcript_id, selected.get("versioned_id")}:
                raise ValueError("transcript_rule_conflicts_with_objective_reference")
            objective["transcript_id"] = transcript_id
    bound["transcript_id"] = transcript_id
    bound["transcript_policy"] = "user_locked"
    bound["transcript_lock"] = {"kind": "explicit_id", "value": transcript_id,
                                "source": "resolved_user_rule", "original_rule": rule}
    bound["transcript_rule_resolution"] = receipt
    catalog = bound.setdefault("isoform_transcripts", {})
    from .gapmer_selectivity import resolve_catalog_label
    if resolve_catalog_label(transcript_id, catalog, catalog) is None:
        catalog[transcript_id] = {"transcript_id": transcript_id,
            "metadata": {**runtime.resolved_transcript_metadata(structure, selected),
                         "transcript_rule_resolution": deepcopy(receipt)},
            "sites": runtime._extract_splice_sites(structure),
            "exons_tx": deepcopy(structure["exons_tx"]),
            "chrom": structure.get("seq_region_name"),
            "strand": "-" if str(structure.get("strand")) in {"-", "-1"} else "+"}
    goal.clear()
    goal.update(bound)
    _bind_references(final_payload, rule, transcript_id)
    for key in ("transcript_id", "transcript_policy", "transcript_lock", "transcript_rule_resolution", "isoform_transcripts", "splice_isoform_objectives"):
        if key in goal:
            final_payload[key] = deepcopy(goal[key])
    bind_confirmed_exon_ordinals(goal, final_payload)
    return receipt
