"""Translate the current CLI decision into public, question-specific text."""
import re


_PRIVATE = re.compile(
    r"(?<!\w)/|[\\{}<>\[\]=]|(?:sk-|hf_|bearer |api.?key|token:|password|credential|"
    r"chain.of.thought|internal reasoning|tool_|reasoning:|confidence:|rationale:)|[ACGTN]{14}", re.I)
_ACCESSION = re.compile(r"\b(?:ENS[A-Z]*T\d+|N[MR]_\d+|X[MR]_\d+)(?:\.\d+)?\b", re.I)
_LOCAL_FILE = re.compile(r"\b(?:(?:readable|local|absolute|file|directory) paths?|"
                         r"upload(?:ing)?|attach(?:ing)? (?:the|your|a) file)\b", re.I)
_INTERNAL = re.compile(
    r"\b(?:the user|proposed questions?|blocking (?:question|clarification|input)|"
    r"(?:question|input|clarification)s?(?: #?\d+)? (?:is |are )?blocking|sandbox[_ ]analysis|"
    r"no recorded clarification|request evidence|could not be parsed|clarification[_ ]history|"
    r"user[- ](?:local|specific|supplied) (?:facts?|choices?|information|inputs?)|"
    r"configured (?:public|reference)|(?:canonical|platform) (?:execution|capabilit\w+)|"
    r"(?:question|input) (?:index|#?\d+)|(?:non[- ]?)?blocking (?:requirement|issue|decision)|"
    r"request[_ ](?:envelope|workbench)|task[_ ](?:graph|id)|need_clarification)\b", re.I)


def clean(value, limit=340):
    if not isinstance(value, str):
        return ""
    value = re.sub(r"/work/upload-[a-f0-9]{24}\.dna", "the attached SnapGene file", value)
    # A literal missing-value marker is a typing instruction. Only translate
    # known markers, leaving other placeholders and private data blocked.
    value = re.sub(r"\[(blank|missing|empty|N/?A)\]", r"“\1”", value, flags=re.I)
    value = " ".join(value.split())
    return value if len(value) <= limit and value.isprintable() and not _PRIVATE.search(value) else ""


def explanation_text(value):
    value = clean(value)
    return "" if _INTERNAL.search(value) or _LOCAL_FILE.search(value) else value


def browser_question(original):
    """Keep the resolver's question identity, but only offer actions this form supports."""
    question = clean(original, 2000)
    if not _LOCAL_FILE.search(question):
        return question
    without_aside = re.sub(r"\s*\([^()]*\)", lambda match: "" if _LOCAL_FILE.search(match[0])
                           else match[0], question).strip()
    if not _LOCAL_FILE.search(without_aside) and re.search(r"\b(?:entries|column|rows|values|data|list)\b",
                                                           without_aside, re.I):
        return re.sub(r"^(?:please )?(?:provide|share|supply|send|give) ", "Please paste ",
                      without_aside, flags=re.I)
    return "Can you paste the relevant text here, or describe which information is unavailable?"


def sentence(value):
    value = explanation_text(value)
    return re.split(r"(?<=[.!?])\s+", value, maxsplit=1)[0].strip(" .")


def transcript(question, choice, request):
    """Never turn a proposed accession or a ranking alone into evidence."""
    label = clean(choice.get("isoform_label"), 100)
    if not label:
        quoted = re.search(r"""[‘“"']([^’”"']{2,100})[’”"']""", question)
        label = clean(quoted[1]) if quoted else ""
        if not label:
            phrases = re.findall(r"\bfull[- ]length [A-Za-z0-9-]+\b", request, re.I)
            label = clean(phrases[0], 100) if len(phrases) == 1 else ""
    if label and _ACCESSION.search(label):
        label = ""
    phrase = f"“{label}”" if label else "the requested RNA form"
    source = clean(choice.get("lookup_source"), 90)
    tx = clean(choice.get("transcript_id"), 45)
    accession = clean(choice.get("versioned_id"), 55) or tx
    name = clean(choice.get("display_name"), 90)
    verified = (source and tx and _ACCESSION.fullmatch(tx) and accession.split(".")[0] == tx.split(".")[0]
                and ("." not in tx or tx == accession)
                and _ACCESSION.fullmatch(accession) and label
                and choice.get("confidence") not in ("unverified", "unknown"))
    feature = sentence(choice.get("feature"))
    reason = sentence(choice.get("selection_reason"))
    if choice.get("is_default") is True:
        reason = "that source lists it as the default reference"
    elif name and label.casefold() == name.casefold() and name.casefold() in request.casefold():
        feature = "that exact transcript name"
        reason = "its annotated name matches the name you gave"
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
    exons = set(re.findall(r"\bexon \d+[a-z]?\b", f"{question} {request}".lower()))
    if len(exons) == 1 and re.search(r"full[- ]length|inclusion|retain", f"{label} {question}", re.I):
        subject = f"retaining {exons.pop()}"
    else:
        subject = "a feature shared by several RNA forms"
    return (f"What do you mean by {phrase}?",
            f"You may mean {subject} or a particular transcript. "
            "Describe the feature to check across transcripts, or name the single reference to use.", True)


# A question without a supplied explanation still needs a concrete consequence.
_DECISIONS = [
    (r"mean change|per[- ]row (?:change|difference)|paired (?:rows|values|observations)",
     "A change in the average can be calculated in two ways",
     "Using pairs keeps only rows with both values. Averaging each column separately uses every available value"),
    (r"duplicate|repeated (?:identical )?(?:rows|entries)|counted (?:separately|only once)",
     "A repeated row can be a separate entry or a copy of an earlier one",
     "Your answer determines whether each repetition adds to the count or counts just once"),
    (r"group (?:the )?(?:counts|results)|group(?:ed)? by|overall .*\b(?:by|per)\b",
     "A single total can hide differences between groups",
     "I can combine all entries or calculate a separate result for each group"),
    (r"denominator|which .*(?:count towards?|included? in (?:the )?total)",
     "The percentage depends on which entries you include in the total",
     "I’ll divide the count by the size of the group you choose"),
    (r"\b(?:symbols?|codes?|letters?|labels?)\b.*\b(?:means?|indicate|mark|stand for|represent)\b|"
     r"\b(?:define|definitions?|meanings?|key for)\b.*\b(?:symbols?|codes?|letters?|labels?)\b",
     "The same code can have different meanings in different reports",
     "Your definitions determine which entries I count in each category"),
    (r"(?:status|local)[- ](?:letters?|codes?|key)",
     "The same code can mean different things in different reports",
     "Tell me how to read the codes so I can count only the entries that match your definition"),
    (r"status (?:list|column|entries)|list of (?:the )?statuses|(?:paste|send|supply|provide).*\bstatuses\b",
     "I need the status of each entry to count the results",
     "Include one status per entry and mark any blanks so each row counts once"),
    (r"\b(?:sum|add(?:ing)?|total)\b.*\b(?:mean|average)\b|\b(?:mean|average)\b.*\b(?:sum|add|total)\b",
     "A total and an average answer different questions",
     "I can add the entries or divide their sum by the number of values"),
    (r"\b(?:paste|provide|share|supply|send|enter|give)\b.*\b(?:numeric|numbers|measurements?)\b",
     "I need the values you want me to analyze",
     "Mark any missing entries so I can tell them apart from zeros in the calculation"),
    (r"\b(?:paste|provide|share|supply|send|enter|give)\b.*\b(?:column|values|entries|symbols?)\b",
     "I need the entries in their original order",
     "Mark each blank explicitly so I can keep it separate from the recorded values"),
    (r"paste the relevant text here",
     "This form cannot open a file on your computer",
     "Pasting the relevant text lets me check it here"),
    (r"\b(?:paste|provide|share|supply|send|enter|give)\b.*\b(?:rows|table|data)\b",
     "I need the entries you want me to analyze",
     "Include the column names so I can match each value to the right field"),
    (r"\bwhich\b.*\b(?:column|rows?|table|values)\b",
     "I need to know which part of the table you mean",
     "Your choice determines which entries I include in the analysis"),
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


_COUNT_INPUT = re.compile(
    r"\b(?P<rows>row[- ](?:labels?|names?|ids?|identifiers?)|list of (?:displayed )?(?:rows|labels))\b"
    r"|\b(?P<total>summary[- ](?:count|total|number)|(?:count|total|number) (?:shown |listed )?"
    r"(?:in|from|on) (?:the )?summary|reported (?:count|total))\b", re.I)


def comparison_explanation(question, request):
    """Explain a named two-way choice without asserting the two results differ."""
    paired = re.search(r"\b(?:matched|paired|complete)[- ](?:rows?|pairs?)\b|\bper[- ]row\b", question, re.I)
    columns = re.search(r"\bcolumn[- ](?:means?|averages?)\b|\b(?:mean|average)s? (?:of|for) (?:each|both) columns?\b",
                        question, re.I)
    if (paired and columns and re.search(r"\bor\b", question, re.I)
            and re.search(r"\b(?:missing|blank|unreported|NA)\b", request, re.I)):
        return ("Missing values can change which rows contribute to the comparison. "
                "Using pairs keeps only rows with both values. "
                "Averaging each column separately uses every available value in that column.")


def decision(question):
    # The same question may mention both sides of a comparison. Read the
    # object of the instruction before any explanation of what it is for.
    action = re.search(r"\b(?:paste|provide|supply|share|send|enter|give|list|type)\b", question, re.I)
    subject = question[action.end():] if action else question
    match = _COUNT_INPUT.search(subject)
    if match and (action or re.search(r"\b(?:what|which|how many)\b", question, re.I)):
        if match["rows"]:
            return ("I need a label for each row you want counted",
                    "Keep repeated labels in the list so I can include each row in the total")
        return ("I need the number shown in the summary to check it against the rows",
                "I’ll compare the two totals and report any difference")
    for pattern, reason, impact in _DECISIONS:
        if re.search(pattern, question, re.I):
            return reason, impact
    return ("I need this detail to apply your request without making an assumption",
            "Describe what to include or leave out so I can use the right information")


def explain(question, fields, request, *, shared=()):
    comparison = comparison_explanation(question, request)
    if comparison and not fields.get("recommendation"):
        return comparison
    reason = sentence(fields.get("reason")) or sentence(fields.get("context"))
    suggestion = sentence(fields.get("recommendation"))
    missing, impact = decision(question)
    if not reason or _ACCESSION.search(reason):
        reason = missing
    # A recommendation shared by several decisions cannot select one of them.
    if _ACCESSION.search(suggestion):
        suggestion = ""
    # The second sentence often describes the other choice. Keep both effects
    # when there's room, without forwarding an unsupported transcript suggestion.
    effects = re.split(r"(?<=[.!?])\s+", explanation_text(fields.get("why_this_matters")))
    effects = [s.rstrip(".!?") for s in effects[:2] if s and not _ACCESSION.search(s)]
    if len(effects) == 2:
        suggestion = ""  # Both consequences matter more than an optional recommendation.
    parts = dict.fromkeys(s for s in (reason, suggestion, *(effects or [impact])) if s)
    specific = [s for s in parts if s + "." not in shared]
    if not shared and len(specific) == 1 and impact not in specific:
        specific.append(impact)
    return ". ".join(specific or [impact]) + "."


def scope_questions(context):
    """Keep the actual numbered alternatives from the resolver's two-part question."""
    raw = str(context.get("context") or "").partition("Inferred objectives: ")[2]
    choices = []
    for entry in raw.split(" | "):
        option = clean(entry, 150)
        if re.match(r"^\d+\) ", option) and "not shown" not in option:
            choices.append(option)
    options = "\n".join(choices[:6])
    second = ("Which goal should come first? Give its number, or say to keep all goals together."
              if options else "Which RNA form and change should come first, or should I keep all goals together?")
    result = {
        "status": "question",
        "questions": ["Should I prioritize one goal or consider them together?", second],
        "explanations": [
            "I found several possible goals for the RNA forms in your request. "
            "Choosing one puts it first when comparing candidates, while keeping them together weighs all the goals.",
            "The order in which the goals appear does not tell me which matters most. "
            "Your answer identifies the priority or confirms that I should consider the goals together.",
        ],
    }
    if options:
        result["background"] = "I found these possible goals in your request.\n" + options
    return result


def present(questions, context, request):
    context = context if isinstance(context, dict) else {}
    if (context.get("kind") == "isoform_scope" and len(questions) == 2
            and "primary-objective mode" in questions[1]):
        return scope_questions(context), set()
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
            question, why, opened = transcript(question, choice, request + " " + clean(context.get("context")))
            if opened:
                open_choices.add(index)
        else:
            question = browser_question(question)
            fields = context if len(questions) == 1 else {}
            if isinstance(details, list):
                fields = next((row for row in details if isinstance(row, dict)
                               and row.get("question") == original), fields)
            why = explain(question, fields, request, shared=shared[:3])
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
