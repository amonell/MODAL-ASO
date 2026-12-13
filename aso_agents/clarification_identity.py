"""Conservative explicit choices for the coordinate-preservation fast path.

Unrecognized prose remains with semantic intake. Mere mentions, including
comparison/exclusion references, are not permission to replace a transcript.
"""
import re
from copy import deepcopy

_ID = re.compile(r"\b(?:ENS[A-Z]*T\d+(?:\.\d+)?|[NX][MR]_\d+(?:\.\d+)?)\b", re.I)
_CHOICE = re.compile(
    r"\b(?:use|choose|select|switch\s+to|target)\s+(?:(?:the|transcript|isoform)\s+)*$"
    r"|\b(?:transcript|isoform)(?:\s+id)?\s*(?:is|=|:)\s*$", re.I
)
_NON_CHOICE = re.compile(
    r"\b(?:absent\s+from|missing\s+from|excluded\s+from|rather\s+than|instead\s+of"
    r"|not\s+(?:present|included|found)\s+in|exclude|avoid|preserve|protect)\s*"
    r"(?:(?:the|transcript|isoform)\s+)*$"
    r"|\b(?:not|never|do\s+not|don't)\s+(?:use|choose|select|target)\s*"
    r"(?:(?:the|transcript|isoform)\s+)*$"
    r"|\bnot\s+(?:(?:the|transcript|isoform)\s+)*$", re.I
)


_ENSEMBL = r"ENS[A-Z]*T\d+(?:\.\d+)?"
_PRODUCT_SET = re.compile(
    r"(?:^|(?<=[.!?\n]))\s*"
    r"(?:(?:the\s+|my\s+)?(?:target\s+)?(?:products|transcripts|isoforms)"
    r"(?:\s+of\s+interest)?(?:\s+are|\s*[:=])"
    r"|(?:please\s+)?(?:compare|use|consider)\s+only(?:\s+(?:these|the)\s+(?:transcripts|isoforms))?:?)"
    rf"\s*(?P<ids>{_ENSEMBL}(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+){_ENSEMBL})+)"
    r"[ \t]*(?=\.(?:\s|$)|[!\n]|$)", re.I)


def declared_product_ids(text):
    """Recognize one affirmative list, never a collection of scattered ID mentions."""
    declaration = _PRODUCT_SET.search(text) if isinstance(text, str) else None
    if not declaration:
        return ()
    ids = [t.upper() for t in _ID.findall(declaration.group("ids"))]
    if len({t.partition(".")[0] for t in ids}) != len(ids) or len(_ID.findall(text)) != len(ids):
        return ()
    return tuple(sorted(ids))


def declared_product_scope(request, objectives):
    """Constrain equally many named products without assigning roles by list order."""
    ids = declared_product_ids(request)
    if not ids or len(objectives or []) != len(ids):
        return {}
    labels = set()
    for obj in objectives:
        if (not isinstance(obj, dict) or obj.get("objective_scope") != "specific_isoform"
                or obj.get("junction_changes") or not obj.get("isoform_label")):
            return {}
        labels.add(str(obj["isoform_label"]).strip())
    if len(labels) != len(ids) or "" in labels:
        return {}
    return dict.fromkeys(sorted(labels), ids)


def unclaimed_products(catalog, labels, current, selected, pending, confirmations):
    """Do not propose a sibling's reference for another member of the same set."""
    occupied = set()
    for rows in (selected, {p["isoform_label"]: p for p in pending}, confirmations):
        for label, row in rows.items():
            if label == current or label not in labels or row.get("decision") in {"skip", "upload", "omit"}:
                continue
            tid = row.get("transcript_id") or row.get("suggested_transcript_id")
            if tid:
                occupied.add(str(tid).partition(".")[0].upper())
    return [row for tid, row in catalog.items() if tid.partition(".")[0] not in occupied]


def _saved_replies(state):
    """Read both generations of saved history without changing a saved answer."""
    for name in ("clarification_qa_history", "clarification_history"):
        history = state.get(name)
        if not isinstance(history, list):
            continue
        for entry in history:
            if not isinstance(entry, dict):
                continue
            answers = entry.get("answers")
            if isinstance(answers, list):
                yield from _round_replies(answers, entry.get("answer_source"))
            else:
                yield entry

    current = state.get("clarification")
    if isinstance(current, dict) and isinstance(current.get("last_answers"), list):
        yield from _round_replies(current["last_answers"], current.get("answer_source"))


def _round_replies(answers, source):
    for item in answers:
        if isinstance(item, dict):
            # The host recorded the origin of this round independently of the answer text.
            yield {**item, "answer_source": source} if source else item


def _reply_key(item):
    return str(item.get("question") or "").strip(), str(item.get("answer") or "").strip()


def _controller_reply_keys(state):
    """Older versions omitted the source when caching a copy of a controller reply."""
    return {_reply_key(item) for item in _saved_replies(state) if item.get("answer_source") == "controller"}


def preserve_reply_sources(state):
    """Keep the source of older cache entries before replacing or aging out a round."""
    cache = state.get("clarification_qa_history")
    if not isinstance(cache, list):
        return
    generated = _controller_reply_keys(state)
    for item in cache:
        if isinstance(item, dict) and not item.get("answer_source") and _reply_key(item) in generated:
            item["answer_source"] = "controller"


def request_replies(state):
    """Retain legacy history unless the same question and answer came from the controller.

    An independently recorded caller can give the same answer. In that case only
    the caller's own references and instructions can contribute to the request.
    """
    generated = _controller_reply_keys(state)
    for item in _saved_replies(state):
        key = _reply_key(item)
        if not any(key):
            continue
        if key in generated and item.get("answer_source") not in ("external_user", "api"):
            continue
        yield key, item


def match_caller_replies(questions, replies):
    """Return replies in display order, or no matches if any would be ambiguous.

    A reply without a label uses the position supplied by the caller. An
    explicit label must identify the original question. Caller text is literal,
    even when it resembles JSON or contains no Latin letters.
    """
    if not isinstance(questions, list) or not isinstance(replies, list) or len(questions) != len(replies):
        return []
    if not all(isinstance(q, str) and q.strip() for q in questions):
        return []
    pending = [q.strip() for q in questions]
    matched = {}
    for position, reply in enumerate(replies):
        item = reply if isinstance(reply, dict) else {"answer": reply}
        label = item.get("question", "")
        text = item.get("answer")
        if not isinstance(label, str) or not isinstance(text, str) or not text.strip():
            return []
        question = label.strip() or pending[position]
        if question not in pending or question in matched:
            return []
        entry = {"question": question, "answer": text.strip()}
        if "evidence_refs" in item:
            entry["evidence_refs"] = item["evidence_refs"]
        matched[question] = entry
    return [matched[q] for q in pending]


def clarification_round_key(result, answers):
    """Identify an answered decision in the current run without relying on generated explanations."""
    planning = result.get("planning") or {}
    request = planning.get("clarification_request") or result.get("clarification_request") or {}
    kind = request.get("kind")
    choices = request.get("transcript_choices")
    if (kind == "isoform_transcript_confirmation" and isinstance(choices, list)
            and len(choices) == len(answers)
            and all(isinstance(c, dict) and c.get("isoform_label") and c.get("transcript_id") for c in choices)):
        # The interpreter may paraphrase the reason every time it rejects the
        # same response. The reference and isoform are the stable question.
        scope = tuple((str(c["isoform_label"]), str(c["transcript_id"])) for c in choices)
    else:
        scope = (str(request.get("context") or ""), tuple(a["question"] for a in answers))
    return (str(result.get("state_path")), str(result.get("current_task_id") or planning.get("task_id") or ""),
            str(kind), str(request.get("restart_stage")), scope, tuple(a["answer"] for a in answers))


_RESERVES_CHOICE = re.compile(
    r"\b(?:not|never|cannot|\w+n't)\s+(?:\w+\s+){0,3}"
    r"(?:use|accept|choose|select|pick|decide|delegate|proceed|assign|pair)\b"
    r"|\b(?:i|we)(?:'ll| will| prefer to| want to| need to) (?:pick|choose|select|decide|approve|confirm)\b"
    r"|\b(?:wait for (?:me|us|my|our)|ask (?:me|us) first|hold off|only if|unless)\b"
    r"|\b(?:after|until|once) (?:i|we|my|our) (?:approve|confirm|review|approval|confirmation)\b"
    r"|\b(?:another|different|alternative|new) (?:transcript|reference|isoform|accession)\b"
)
_DIRECTED_CHOICE = re.compile(
    r"(?:(?:can|could|would|will) you |you (?:(?:can|may|should) )?"
    r"|(?:i|we)(?: want you to| ask you to| authorize you to|(?:'ll| will)? let you) )?"
    r"(?:please )?(?:go ahead and )?(?:choose|select|pick|decide|assign|pair)\b"
)
_REFERENCE_OBJECT = re.compile(
    r"(?:(?:the|a|an|this|that|these|those|which|my|our|proposed|most|best|suitable|appropriate|relevant|"
    r"matching|supported|well-supported|canonical|preferred|primary|representative|correct|default|available) )*"
    r"(?:transcripts?|isoforms?|pairing|reference|accession)\b"
    r"(?!'s| (?:files?|folders?|format|names?|reports?|labels?|columns?|tables?)\b)"
)


def authorizes_transcript_choice(answer, quote):
    """Require affirmative delegation as well as the interpreter's decision.

    In a transcript confirmation a direct "you decide" can stand alone.
    A request to choose something else, a conditional offer or a withdrawn
    permission requires clarification. Never infer permission from silence.
    """
    def normalize(text):
        return " ".join(text.lower().replace("’", "'").split())

    if _RESERVES_CHOICE.search(normalize(answer)):
        return False
    sentence = normalize(quote)
    if re.search(r"\b(?:if|whether|until|before|without|not|never)\b", sentence):
        return False
    if "?" in sentence and not re.match(r"(?:can|could|would|will) you ", sentence):
        return False
    sentence = sentence.rstrip(".!?")
    if re.fullmatch(
        r"(?:i|we) (?:leave|delegate) (?:it|this|that|(?:(?:this|the) )?"
        r"(?:(?:transcript|isoform|reference) )?(?:choice|decision|selection|pairing)) to you"
        r"|(?:i|we) defer to you(?: on the choice of (?:transcript|isoform|reference))?"
        r"|(?:please )?use your (?:best )?judge?ment", sentence
    ):
        return True
    action = _DIRECTED_CHOICE.match(sentence)
    if not action:
        return False
    target = sentence[action.end():].strip()
    if target in {"", "for me", "for us", "one", "one for me", "one for us"}:
        return True
    # The user may assign several choices in the same sentence. A mention
    # in a prepositional phrase ("a file for the transcript") is insufficient.
    target = re.sub(r"^(?:one of|between|from|on) ", "", target)
    return any(_REFERENCE_OBJECT.match(part) for part in target.split(" and "))


def explicit_transcript_choices(answers):
    """Return positively designated IDs and other unclassified references."""
    choices = []
    unclear = []
    for item in answers:
        text = str(item.get("answer") or "").strip()
        for match in _ID.finditer(text):
            prefix = re.split(r"[;\n]|[.!?]\s+", text[:match.start()])[-1]
            if _NON_CHOICE.search(prefix):
                continue
            if _ID.fullmatch(text.rstrip(".")) or _CHOICE.search(prefix):
                if match.group() not in choices:
                    choices.append(match.group())
            else:
                if match.group() not in unclear:
                    unclear.append(match.group())
    return choices, unclear


def apply_confirmed_transcript_identities(goal, confirmations):
    """Bind explicit choices to every corresponding objective and retire stale references."""
    selected = {item.get("isoform_label"): item.get("transcript_id")
                for item in confirmations if item.get("decision") in {"accept", "user_selected"}
                and item.get("isoform_label") and item.get("transcript_id")}
    changes = []
    gene = str(goal.get("gene_symbol") or "").casefold()
    containers = [goal, *(goal.get("design_programs") or [])]
    for container in containers:
        if not isinstance(container, dict):
            continue
        targets = [container]
        for field in ("splice_isoform_objectives", "preservation_targets", "evaluation_targets"):
            targets.extend(item for item in container.get(field) or [] if isinstance(item, dict))
        for target in targets:
            target_gene = str(target.get("gene_symbol") or "").casefold()
            if gene and target_gene and gene != target_gene:
                continue
            tid = selected.get(target.get("isoform_label"))
            if tid and target.get("transcript_id") != tid:
                changes.append({"isoform_label": target["isoform_label"], "previous_transcript_id": target.get("transcript_id"),
                                "transcript_id": tid, "scope": "requested_identity"})
                target["transcript_id"] = tid
                if "ensembl_transcript_id" in target:
                    target["ensembl_transcript_id"] = tid
    for field in ("isoform_transcripts", "preseeded_isoform_transcripts"):
        catalog = goal.get(field)
        if not isinstance(catalog, dict):
            continue
        for label, tid in selected.items():
            entry = catalog.get(label)
            if not isinstance(entry, dict):
                continue
            metadata = entry.get("metadata") or {}
            aliases = {str(value).casefold() for value in (
                entry.get("transcript_id"), entry.get("id"), entry.get("versioned_id"),
                metadata.get("id"), metadata.get("versioned_id")) if value}
            if str(tid).casefold() not in aliases:
                goal.setdefault("superseded_isoform_transcript_selections", []).append({
                    "isoform_label": label, "catalog_field": field, "previous_reference": deepcopy(entry),
                    "requested_transcript_id": tid, "reason": "explicit_user_selection"})
                del catalog[label]
                changes.append({"isoform_label": label, "transcript_id": tid, "scope": field})
    if changes:
        goal.pop("isoform_resolution_locked", None)
    return changes
