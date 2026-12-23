"""Translate the current CLI decision into public, question-specific text."""
import re


_PRIVATE = re.compile(
    r"[/\\{}<>\[\]=]|(?:sk-|hf_|bearer |api.?key|token:|password|credential|"
    r"chain.of.thought|internal reasoning|tool_|reasoning:|confidence:|rationale:)|[ACGTN]{14}", re.I)
_ACCESSION = re.compile(r"\b(?:ENS[A-Z]*T\d+|N[MR]_\d+|X[MR]_\d+)(?:\.\d+)?\b", re.I)


def clean(value, limit=340):
    if not isinstance(value, str):
        return ""
    value = re.sub(r"/work/upload-[a-f0-9]{24}\.dna", "the attached SnapGene file", value)
    value = " ".join(value.split())
    return value if len(value) <= limit and value.isprintable() and not _PRIVATE.search(value) else ""


def sentence(value):
    value = clean(value)
    return re.split(r"(?<=[.!?])\s+", value, maxsplit=1)[0].strip(" .")


def transcript(question, choice, request):
    """Never turn a proposed accession or a ranking alone into evidence."""
    label = clean(choice.get("isoform_label"), 100)
    if not label:
        quoted = re.search(r"""[‘“"']([^’”"']{2,100})[’”"']""", question)
        label = clean(quoted[1]) if quoted else ""
    if label and _ACCESSION.search(label):
        label = ""
    phrase = f"“{label}”" if label else "the requested RNA form"
    source = clean(choice.get("lookup_source"), 90)
    tx = clean(choice.get("transcript_id"), 45)
    accession = clean(choice.get("versioned_id"), 55) or tx
    name = clean(choice.get("display_name"), 90)
    verified = (source and tx and accession.split(".")[0] == tx.split(".")[0]
                and _ACCESSION.fullmatch(accession) and label
                and choice.get("confidence") not in ("unverified", "unknown"))
    feature = sentence(choice.get("feature"))
    reason = sentence(choice.get("selection_reason"))
    if choice.get("is_default") is True:
        reason = "that source lists it as the default reference"
    elif name and label.casefold() == name.casefold():
        feature = "that exact transcript name"
        reason = "its annotated name matches the name you gave"
    elif not feature and choice.get("evidence_refs") and choice.get("method") not in ("fallback", "auto"):
        evidence = sentence(choice.get("evidence_summary"))
        if evidence and (label.casefold() in evidence.casefold() or tx in evidence):
            feature = "this annotation"
            reason = evidence
    if verified and feature and reason:
        record = f"{name} ({accession})" if name else accession
        multiple = choice.get("equal_matches") is True
        meaning = f"I interpreted {phrase} as {feature}"
        if multiple:
            meaning += f", which fits several transcripts equally well in {source}"
        else:
            meaning += f" in {source}"
        question = (f"Should I consider all matching transcripts, or only {record}?" if multiple else
                    f"Should I use {record} for {phrase}, or did you mean another transcript?")
        return (question, f"{meaning}. I suggested {name or accession} because {reason}. "
                "Choosing it limits the analysis to that transcript.", False)
    # Use an exon number only if it was actually supplied in this round.
    exon = re.search(r"\bexon \d+[a-z]?\b", f"{question} {request}", re.I)
    if exon and re.search(r"full[- ]length|inclusion|retain", f"{label} {question}", re.I):
        subject = f"retaining {exon[0]}"
    else:
        subject = "a feature shared by several RNA forms"
    return (f"What do you mean by {phrase}?",
            f"You may mean {subject} or a particular transcript. "
            "Describe the feature to check across transcripts, or name the single reference to use.", True)


# A question without a supplied explanation still needs a concrete consequence.
_DECISIONS = [
    (r"species|organism|human or mouse",
     "I need to know which species you mean", "The species determines which genome and transcript records I use"),
    (r"cell type|tissue|cell line",
     "I need to know which cells matter for this request", "Your answer tells me which tissue or cell type to consider when interpreting expression"),
    (r"file|annotat|snapgene|\.dna",
     "I need to know how to interpret the file annotation", "Name the feature to use or describe which part of the file to leave out"),
    (r"limit|constraint|require|avoid|preserv|length|exclude|number|how many",
     "I need to know which requirement is essential", "A strict requirement rules out candidates that miss it, while a preference allows alternatives"),
    (r"priority|prioriti|rank|objective|prefer",
     "The request leaves the priority between goals open", "Tell me which goal should take priority or whether to consider them together"),
    (r"transcript|isoform|exon",
     "I need to know which RNA forms you mean", "Your choice sets which transcripts and features I include in the comparison"),
]


def explain(question, fields, request):
    reason = sentence(fields.get("reason")) or sentence(fields.get("context"))
    effect = sentence(fields.get("why_this_matters"))
    suggestion = sentence(fields.get("recommendation"))
    default = (f"Your request leaves one decision open in “{question[:150]}”",
               "Tell me which option to use for this step or describe a different interpretation")
    missing, impact = next(((a, b) for pattern, a, b in _DECISIONS if re.search(pattern, question, re.I)), default)
    if not reason:
        phrase = next((s for s in re.findall(r"""[“"']([^”"']{2,90})[”"']""", question)
                       if s in request and clean(s)), "")
        reason = missing + (f" for “{phrase}”" if phrase else "")
    # A recommendation shared by several decisions cannot select one of them.
    if _ACCESSION.search(suggestion):
        suggestion = ""
    return ". ".join(dict.fromkeys(s for s in (reason, suggestion, effect or impact) if s)) + "."


def present(questions, context, request):
    context = context if isinstance(context, dict) else {}
    rows = context.get("transcript_choices") or []
    choices = rows if isinstance(rows, list) and len(rows) == len(questions) else []
    details = context.get("question_details")
    shown, explanations, open_choices = [], [], set()
    shared = []
    if not choices and context.get("kind") != "isoform_transcript_confirmation":
        for key in ("context", "reason", "why_this_matters", "recommendation") if len(questions) > 1 else ("context",):
            line = sentence(context.get(key))
            if line and not _ACCESSION.search(line) and (len(questions) > 1 or context.get("reason")):
                shared.append(line + ".")
    for index, original in enumerate(questions):
        question = clean(original, 2000) or "Which option should I use for this step?"
        choice = choices[index] if choices and isinstance(choices[index], dict) else {}
        if choice and (not clean(choice.get("isoform_label")) or choice["isoform_label"] not in question):
            choice = {}  # Never transfer a suggestion to a different question.
        if (choice or context.get("kind") == "isoform_transcript_confirmation"
                or (_ACCESSION.search(question) and re.search("suggest|use |confirm|accept|prefer", question, re.I))):
            question, why, opened = transcript(question, choice, request)
            if opened:
                open_choices.add(index)
        else:
            fields = context if len(questions) == 1 else {}
            if isinstance(details, list):
                fields = next((row for row in details if isinstance(row, dict)
                               and row.get("question") == original), fields)
            why = explain(question, fields, request)
        shown.append(question)
        explanations.append(why)
    message = {"status": "question", "questions": shown, "explanations": explanations}
    if shared:
        message["background"] = " ".join(dict.fromkeys(shared[:3]))
    return message, open_choices


def resolve(questions, context, request, send, receive):
    message, opened = present(questions, context, request)
    while True:
        send(message)
        answers = receive()["answers"]
        # Never pass a bare confirmation of a suggestion the user did not see.
        if not any(re.fullmatch(r"(yes|y|ok|accept|confirm|sure|correct)[.! ]*", answers[i].strip(), re.I)
                   for i in opened):
            break
        message["background"] = "Please name the transcript or describe what you mean. A yes alone cannot identify it."
    return [{"question": q, "answer": a} for q, a in zip(questions, answers, strict=True)]
