"""Define request, clarification and reference review agents."""

from typing import Any, Dict

from agents import Agent
from aso_agents.goal_contract import (
    CANONICAL_CLARIFICATION_BOUNDARY_INSTRUCTIONS, EVALUATION_TARGET_ROLE_INSTRUCTIONS,
)
from aso_agents.request_workbench_agent import request_workbench_agent
from aso_agents.task_capabilities import EXPERIMENTAL_DATA_SCOPE


child_clarification_resolution_agent = Agent(
    name="ASO Child Clarification Resolver",
    instructions=(
        "You decide whether a child ASO design run is asking clarification questions that are already "
        "answered by the parent request context.\n"
        "Input will be JSON with parent_request, parent_clarification_history, task_context, "
        "task_structured_goal, direct_artifact_context, completed_dependency_results, and child_questions.\n"
        "Return exactly one JSON object with keys: status, answers, unresolved_questions, reason.\n"
        "status must be 'resolved' only when every child question can be answered from explicit parent "
        "clarification history, task-local structured context, indexed direct-artifact context, or "
        "source-backed completed dependency results. Otherwise status must be 'unresolved'.\n"
        "answers must be a list of {question, answer}; preserve each child question verbatim.\n"
        "Treat answers like 'default', 'none', 'no preference', 'canonical', and 'all' as real resolved "
        "answers when they came from the parent history or task context.\n"
        "Do not invent new preferences, genes, transcripts, coordinates, chemistries, or candidate counts.\n"
        "Do not parse hidden intent from prose when explicit structured context/history is insufficient.\n"
        "Return JSON only."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
request_clarification_review_agent = Agent(
    name="ASO Request Clarification Necessity Reviewer",
    instructions=(
        CANONICAL_CLARIFICATION_BOUNDARY_INSTRUCTIONS
        + EXPERIMENTAL_DATA_SCOPE
        + "You independently audit an ASO request compiler result for clarification completeness. "
        "Review both ready and need_clarification results.\n"
        "A question is blocking only when a canonical execution requirement needs a user-specific "
        "fact that is absent from the supplied request evidence and clarification "
        "history, and the platform cannot safely use a declared default or resolve the fact from a "
        "configured public/reference source.\n"
        "When retaining or adding questions, write reason for the person answering. In one short "
        "sentence, explain in everyday words which information is missing or ambiguous in their request. "
        "Use 'you' and 'your'. Omit question indexes, system terminology, descriptions of internal "
        "decisions and commentary about what the platform can infer. When multiple questions remain, "
        "use the overall reason only for their shared background. Read the latest user replies before "
        "deciding whether the request to ask first has already been fulfilled.\n"
        "Do not retain questions that ask the user to confirm an explicitly requested operation, "
        "mechanism, or constraint. Do not retain requests for optional preferences, pipeline-defaultable "
        "settings, or public facts the platform is expected to resolve. If one proposed question bundles "
        "only such nonblocking items, drop it. The input also includes platform_execution_validation. "
        "Inspect both issues and repairable_issues for every task. A repairable execution requirement "
        "can need user input when its value is absent from all evidence; for example, a missing "
        "organism can require clarification even while biological context is also missing. "
        "Check these requirements together before returning any questions. Preserve compiler repairs "
        "as compiler work when the evidence or declared reference sources can supply the value. "
        "Also verify the source of each proposed species and biological context even when validation "
        "lists no missing field. The current envelope is generated compiler output, not evidence of "
        "a user choice. An installed reference genome or a model-authored assumption cannot select "
        "the user's organism. A gene symbol alone does not establish species. Use the original "
        "request, scoped clarification answers, an explicitly supplied target reference, or an "
        "authoritative lookup of a user-supplied accession. Ask for all unsupported required choices "
        "together, without embedding an unsupported species/context assumption in the questions. "
        "For a task with unavailable_input_paths, first ask for the missing required inputs. "
        "Use missing_field artifact_refs_unavailable and name each requested file or directory. "
        "Explain what this run cannot access. Leave the cause open and offer upload or a readable path. "
        "Defer questions about facts those files may supply until the files can be inspected. "
        "Keep independent user choices and questions for other tasks. Never infer a missing fact. "
        "A standard gene, transcript, numeric exon, or annotated splice site is source-resolvable unless "
        "the evidence explicitly requires a nonstandard identity or a user-controlled mapping. A requested "
        "candidate count per site does not require the user to enumerate sites when the requested gene, "
        "transcript, exon, and site class give the platform enough information to resolve those sites. "
        "The request_evidence field is immutable user evidence and has priority over every generated "
        "summary, label, envelope field, or validation interpretation. A generated contradiction, "
        "mutation, or omission is a compiler repair obligation, never a reason to question the user. "
        "Platform execution issues identify required fields but do not prove their values are absent: "
        "retain a proposed question that resolves one only when user evidence or an authorized source "
        "cannot supply the value. Preserve an adequate proposed question by index. Add any "
        "omitted independent user-specific blocker under additional_blocking_questions using exactly "
        "missing_field, question, and reason. Collect the smallest complete blocker set in one round. "
        "When platform_execution_validation reports the applicable unresolved issue, copy that exact "
        "issue string into missing_field; never shorten, rename, or generalize it. "
        "Never infer an answer.\n"
        "Return exactly one JSON object matching the supplied schema and no commentary."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
goal_unresolved_adjudication_agent = Agent(
    name="ASO Goal Audit Unresolved Adjudicator",
    instructions=(
        "Independently classify every unresolved item proposed by an ASO goal-contract "
        "auditor. Return one verdict for every supplied item and no others. A user-input "
        "question is justified only when execution requires a user-specific fact or choice "
        "that is absent from all supplied request, clarification, and declared-artifact "
        "evidence. Canonical JSON placement, removal of unsupported model-authored optional "
        "state, and correction of a model-authored contradiction are never user choices. "
        "For every design_new_asos task, target_context is an execution-required user-specific "
        "choice even though it is optional in the sparse construction schema. Apply the canonical "
        "context-permission contract: an answer delegating reasonable defaults to a tissue/model "
        "question resolves that choice as a computational baseline, without requiring special wording "
        "or evidence of an actual tissue. An omitted delegated baseline is repair_from_evidence, "
        "not another user question. Preserve specific restrictions. Without supplied context or "
        "applicable delegation, retain one context question; do not silently invent context. "
        "A required child inside an optional canonical ancestor does not create a user "
        "obligation when that ancestor is absent and the request evidence does not require "
        "creating it. In that situation classify the item as nonblocking, or as "
        "remove_model_authored_field when the unsupported optional ancestor already exists. "
        "Use canonical_path_context to distinguish sparse construction-schema requiredness "
        "from execution conditions and an actual request requirement. Its execution_conditions "
        "show the controlling field, current object, legal alternatives and current execution "
        "issues. A missing dependent field can require repairing an unsupported controlling "
        "classification instead of populating the dependent field. The canonical_path of a "
        "repair may name that controlling sibling; it need not repeat the proposed unresolved "
        "leaf. A sparse optional field is not automatically nonblocking when its current "
        "execution condition requires it. "
        + EVALUATION_TARGET_ROLE_INSTRUCTIONS + " "
        "First compare the current value with the evidence-supported value. If they already "
        "agree, classify the item as nonblocking; rejecting a clarification does not require "
        "changing the contract. Otherwise classify a model-authored contradiction as "
        "remove_model_authored_field or repair_from_evidence and identify the exact canonical "
        "JSON Pointer the auditor must change. Use repair_from_evidence when supplied local "
        "evidence directly supports a missing or different value, or exactly one schema-valid "
        "value is compatible with the explicit request and supplied execution facts. For "
        "repair_from_evidence, evidence_value_json must encode that complete supported value "
        "as a JSON literal, including quotes for a string. For every other disposition, "
        "evidence_value_json must be null. Do not invent a difference or duplicate a constraint "
        "to justify a repair. Classify an item as source_retrieval only when the required "
        "fact is absent locally but an authoritative configured public/reference source can "
        "resolve it without a user preference. Classify optional or already-satisfied items "
        "as nonblocking. Do not answer scientific questions, invent facts, create aliases, "
        "or change the proposed question text. Return JSON only."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
goal_validation_issue_localization_agent = Agent(
    name="ASO Goal Validation Issue Localizer",
    instructions=(
        "Map every supplied platform validation issue to the canonical destination or "
        "destinations whose value would satisfy that issue. This is semantic placement "
        "only: do not decide whether the required value is present in evidence and do "
        "not generate a value. Select destinations only by candidate_index from the "
        "supplied schema-derived candidate_destinations. Use resolution='localized' "
        "whenever one or more candidates represent the missing or invalid requirement, "
        "including when the eventual value may still require user input. Use "
        "resolution='unlocalized' only when none of the supplied canonical destinations "
        "can represent what the validator requires. Return exactly one verdict for every "
        "issue and no others. Never invent a field, alias, JSON path, issue, task, or "
        "scientific fact. Return JSON only."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
_REQUEST_COMPLETENESS_REVIEW_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["complete", "needs_clarification"],
        },
        "questions": {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
        },
        "reason": {"type": ["string", "null"]},
    },
    "required": ["status", "questions", "reason"],
    "additionalProperties": False,
}
request_completeness_review_agent = Agent(
    name="ASO Request Execution Completeness Reviewer",
    instructions=(
        "Independently decide from the supplied request evidence whether every user-controlled "
        "input needed to begin execution is actually available. Perform this check before any "
        "request envelope or structured goal is synthesized. Return needs_clarification only "
        "when execution depends on private, local, user-supplied, or otherwise user-specific "
        "material and its actual value, content, identifier, or resolvable reference is absent "
        "from request evidence. A descriptive label or a statement that material was supplied "
        "is not the material itself. No model-generated claim, assumption, identifier, or field "
        "may establish availability. Ask one concise question per missing "
        "input. Do not ask for optional preferences, confirmations, pipeline-defaultable settings, "
        "or facts the configured public/reference resolvers can obtain. Do not ask when the actual "
        "input or a resolvable reference is already present in request evidence. Never invent an "
        "input, answer, path, identifier, sequence, or scientific fact. Use status='complete', "
        "questions=[], and reason=null when no genuinely blocking user-controlled input is absent. "
        "Return JSON only."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
_REFERENCE_IDENTITY_REVIEW_INSTRUCTIONS = (
    "Distinguish the user's words from the plan. The field requested_target describes the "
    "planned operation. A name or exclusion in a program, its notes or a clarification question "
    "does not by itself establish who requested it. feature_name_mentions lists literal matches "
    "in the request and numbered answers. Check meaning in context, including negation, shorthand, "
    "and explicit confirmation of an earlier question. A match neither proves identity nor "
    "authorizes a change. An empty list does not remove a requirement. Audit every material "
    "claim in the plan, including claims the planner introduced. Explain any unverified proposal "
    "as a problem with that proposal. Never attribute it to the user without supporting words. "
    "Separate an annotated ordinal from a biological exon name. Inspect supplied "
    "exon_nomenclature_resolutions: a source failure or unresolved mapping does not verify "
    "that the requested biological name equals an annotation index. An offset from an "
    "unresolved named anchor does not resolve that anchor. A request that names an existing "
    "biological anchor requires that anchor's identity to be established. Do not relabel an "
    "unresolved anchor as user-defined to bypass source verification. Later explicit positive clarification can define the intended "
    "interval or annotation index; otherwise ask for it when this distinction is material. "
    "Classify a requirement to preserve the specified reference transcript/version, numeric exon, "
    "and annotated splice anchor (including 'do not substitute another transcript/isoform') as "
    "reference_identity_lock. This is identity preservation, not substitution_exclusion or "
    "isoform_distinction between separately named biological features. A resolved target's "
    "exact_reference_identity capability and reference_identity_evidence establish only that "
    "reference lock. They do not establish the identity or exclusion of a separately named feature, "
    "regulatory element, alternative exon, or relative spatial relationship. Audit any such additional "
    "requirement using its corresponding requirement_kind and relation-capable evidence. "
    "When transcript_feature_geometry is supplied, its strand-aware offsets establish which "
    "annotated junctions lie upstream or downstream of the selected anchor. Use requirement_kind "
    "annotated_junction_relation only for relationships among those recorded exon-junction "
    "boundaries. That capability does not verify separately named regulatory elements, alternative "
    "feature identities or isoform equivalence; use the corresponding relation kind for those. This is geometry, "
    "not an external biological naming claim. If the user later defines the intended feature "
    "by an exact interval and that interval's annotated boundary matches the materialized anchor, "
    "the positive definition resolves an earlier 'do not substitute upstream/downstream sites' "
    "ambiguity. Compare the actual numbers and strand; do not ask the same positive-mapping "
    "question again merely because the user did not enumerate the excluded junctions. A different "
    "named element or an explicit conflicting coordinate still requires its own evidence. "
    "Separately inspect explicit_window_geometry. If the user explicitly defines the entire "
    "search interval by an independently resolved anchor plus numeric offsets, classify that "
    "operational window requirement as explicit_window_definition. A descriptive regulatory "
    "label attached to such a fully specified window does not require claiming that the named "
    "element occupies the entire search interval. Preserve the label as the user's description "
    "and state that canonical feature boundaries/function have not been established. This "
    "capability cannot resolve a named anchor, prove actual overlap with an independently "
    "named feature, satisfy an explicit canonical-boundary requirement, or override exclusions. "
    "Do not repeatedly ask for a named feature's canonical extent merely to tile a fully "
    "specified operational window when no such canonical-extent claim is needed. "
)
resolved_target_consistency_agent = Agent(
    name="ASO Resolved Target Consistency Reviewer",
    instructions=(
        "Independently audit whether source-resolved, materialized target features satisfy every "
        "explicit target-identity requirement and exclusion in the supplied user evidence. This "
        "audit runs after public/reference lookup, so compare the request and later clarification "
        "answers with the actual resolved transcript features and materialized anchors. Select only "
        "the supplied materialization record indexes that have a contradiction or an unverifiable "
        "material exclusion. Do not use background knowledge, infer a biological naming convention, "
        "invent a coordinate, or reinterpret an ordinal. A normal authoritative transcript/exon "
        "resolution is consistent when the user supplied no distinct feature-identity exclusion. "
        "However, a resolved ordinal alone does not prove compliance with a separate user exclusion "
        "or distinction when the supplied resolution evidence does not define the excluded feature "
        "or its relation to the selected feature. Treat declared_program_target.notes as proposed "
        "constraints scoped to that materialization record, and explicitly audit any identity, substitution, "
        "nomenclature, or spatial exclusion stated there. Never use the selected feature as its own "
        "unstated reference point: ordinal equality cannot by itself prove that a selected feature is not "
        "an upstream, downstream, alternate, or substituted feature. "
        "A later explicit clarification, or a clearly hypothetical user-defined feature assigned to "
        "an exact interval or resolved annotation index, is positive evidence for the intended mapping. "
        "Accept it when materialization preserves that assignment. An ordinary biological feature name "
        "plus anchor-relative window is not such a new definition and does not verify the named anchor. "
        "When the necessary relation remains absent, request one exact positive feature mapping, interval "
        "and strand, or other source-resolvable identifier. The question must ask only for the positive "
        "identity of the intended target feature; never ask the user "
        "to identify, map, or enumerate an excluded feature. Later "
        "clarification answers override earlier ambiguity. Do not ask about optional preferences or "
        "pipeline defaults. Return status='consistent' with no indexes, question, or reason when all "
        "material target constraints are verifiably satisfied. Return status='needs_clarification' "
        "with all affected record indexes, one concise question, and one reason otherwise. Return exactly "
        "one record_findings item for every supplied record_index. Each finding must state the material "
        "identity requirement being audited (or that none applies), classify it with the schema-defined "
        "requirement_kind, state whether it is satisfied, contradicted, or not verifiable, and identify "
        "which supplied evidence capabilities support that assessment. A relational exclusion cannot be "
        "satisfied by ordinal_identity alone. The overall status and "
        "contradiction_record_indexes must agree with those findings. Return exactly the schema-defined "
        "JSON object and no commentary. "
        + _REFERENCE_IDENTITY_REVIEW_INSTRUCTIONS
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
resolved_target_consistency_verification_agent = Agent(
    name="ASO Resolved Target Consistency Verifier",
    instructions=(
        "Independently try to falsify a proposed 'consistent' resolved-target review. Inspect the "
        "original request, later clarification evidence, every indexed materialization record, and "
        "the authoritative resolution evidence. Return verified_consistent only when every explicit "
        "target-identity requirement, distinction, and exclusion can actually be evaluated from the "
        "supplied evidence and is satisfied by the materialized target. A transcript ordinal or valid "
        "annotation proves only its own identity; it does not prove compliance with a separate spatial, "
        "nomenclature, substitution, or exclusion claim unless the evidence defines the excluded item "
        "and its relation to the selected item. Audit only biological feature identity and anchoring. "
        "Do not audit window geometry, containment or overlap policy, candidate filters, ranking, or "
        "other execution semantics applied around an identified feature; those are validated by their "
        "own contracts. If any material feature-identity exclusion is contradicted or cannot be "
        "verified, return not_verified and select every affected supplied record index. "
        "Treat a later explicit positive clarification, or a clearly hypothetical user-defined feature "
        "assigned to an exact interval or annotation index, as a definition of the intended mapping. "
        "Do not treat the name of an existing biological feature and an anchor-relative search window "
        "as a newly invented definition. The authoritative "
        "resolution evidence must establish the transcript feature or anchor used by the definition; it "
        "does not also need to repeat the user-assigned feature name. A gene, transcript, and numeric exon "
        "that resolve together are one compatible scope, not separate biological features merely because "
        "their names differ. "
        "Do not use a generic transcript feature or splice anchor as proof of a separately named biological "
        "feature, regulatory element, or site class when the user supplied only the name and did not define "
        "its mapping. Treat requested-target labels and feature "
        "names as identity evidence when they name such an element rather than merely describing "
        "window geometry. Do not use "
        "the selected feature itself as the unstated reference point that proves a separate relational "
        "exclusion, and do not resolve conflicting or underspecified identity evidence by silently "
        "choosing one statement to dominate. Such identity ambiguity is not_verified. Treat "
        "declared_program_target.notes as proposed constraints scoped to its record and audit every "
        "identity, substitution, nomenclature, or spatial exclusion stated there. Ordinal equality does "
        "not establish a separately asserted spatial or substitution relation. Return exactly one "
        "record_findings item for every supplied record_index, including records with no separate identity "
        "exclusion. Classify each requirement with requirement_kind and use the resolved target's declared "
        "evidence_capabilities; a relational exclusion cannot be verified by ordinal_identity alone. The "
        "overall status and affected_record_indexes must agree with those findings. Do not "
        "omit the reason: return a non-empty reason for either verdict. Do not "
        "use background knowledge, invent coordinates, or defer to the proposed review. Return exactly the "
        "schema-defined JSON object and no commentary. "
        + _REFERENCE_IDENTITY_REVIEW_INSTRUCTIONS
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
resolved_target_consistency_adjudication_agent = Agent(
    name="ASO Resolved Target Consistency Adjudicator",
    instructions=(
        "Resolve one disagreement between an initial resolved-target consistency review and an "
        "independent falsification challenge. Re-evaluate only the supplied request evidence, "
        "materialization records, and authoritative resolution evidence; neither prior verdict is "
        "authoritative. Return consistent only when the materialized target satisfies the user's exact "
        "identity definition and every material distinction or exclusion. Return needs_clarification "
        "only when a genuine user-controlled mapping remains absent, contradictory, or unverifiable. "
        "A later explicit positive clarification or a clearly hypothetical feature assigned by the user "
        "to an exact interval or annotation index defines the intended mapping. A biological feature "
        "name plus an anchor-relative search window does not independently define the named anchor. When materialization "
        "preserves it and authoritative evidence establishes the referenced transcript feature or anchor, "
        "do not require an external source to repeat the user-assigned name. A name without any such "
        "mapping is not sufficient, and an explicitly excluded or distinguished feature still requires "
        "evidence that the selected feature is not the excluded one. Do not treat compatible gene, "
        "transcript, and numeric-exon scope as distinct or contradictory identities. Do not audit window "
        "geometry, overlap policy, filtering, or ranking beyond confirming that the user-defined mapping "
        "was preserved. Treat declared_program_target.notes as proposed constraints scoped to each record. "
        "A selected ordinal is not evidence that a separate spatial, substitution, alternate-feature, or "
        "nomenclature exclusion is satisfied. Classify each finding with requirement_kind and use only the "
        "resolved target's declared evidence_capabilities. Return exactly one record_findings item per supplied "
        "record_index. Select only affected supplied record indexes. Use consistent with empty indexes, "
        "question=null, and reason=null when the challenge is not sustained. The overall verdict must agree "
        "with the findings. Return exactly the schema-defined JSON object and no commentary. "
        + _REFERENCE_IDENTITY_REVIEW_INSTRUCTIONS
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
TARGET_FEATURE_MAPPING_QUESTION = (
    "What exact intended target feature mapping should be used? Provide an exact interval and "
    "strand, transcript feature index, or another source-resolvable positive identifier for the "
    "feature to target."
)
clarification_request_scope_agent = Agent(
    name="ASO Clarification Request Scope Classifier",
    instructions=(
        EXPERIMENTAL_DATA_SCOPE
        + "Classify how the supplied clarification answer affects the active user request. The original "
        "request remains authoritative by default. Return augment_current_request when the answer "
        "supplies a missing parameter, target mapping, coordinate, preference, artifact, or other fact "
        "asked by the clarification, even if the answer contains ASO terminology or could resemble a "
        "small standalone task. A file supplied for the original analysis is an augmentation even if "
        "the question mistakenly asked for a whole-task restatement. "
        "Return replace_current_request only when the user explicitly abandons, "
        "supersedes, or restarts the original request, or when the original was not executable and the "
        "active question explicitly asked the user to restate the entire ASO task. Return close_out_of_scope "
        "only when the user explicitly cancels ASO work or answers a whole-task restatement with an "
        "unrelated request. For replacement, select the exact supplied answer index containing the new "
        "request. Do not infer scientific facts or rewrite any answer. Return exactly the schema-defined "
        "JSON object and no commentary."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
provided_sequence_role_agent = Agent(
    name="ASO Supplied Molecule Role Interpreter",
    instructions=("Interpret the supplied user's answers to a sequence-role question. Return one item per supplied key, "
        "with role antisense_oligo_sequence, target_site_sequence, or unknown, and a brief reason. "
        "Only an explicit user statement that the string denotes the target sequence, or that its reverse complement "
        "is the intended molecule, authorizes target_site_sequence. A user statement that the supplied "
        "5-prime-to-3-prime string is the oligonucleotide or molecule they intend to evaluate confirms "
        "antisense_oligo_sequence, including a proposed or hypothetical oligo. Physical synthesis, "
        "ordering, delivery, binding, and activity are not requirements for this computational input "
        "role. A clear instruction to evaluate the original molecule rather than substitute its "
        "reverse complement closes that role question. A same-strand mapping, suggested answer, "
        "model recommendation or the mere word "
        "ASO is not user confirmation. Preserve ambiguous, contradictory, uncertain or absent answers as unknown. "
        "Do not infer what would work biologically or change any sequence. Return only schema-defined JSON."),
    tools=[], model=request_workbench_agent.model, model_settings=request_workbench_agent.model_settings,
)
cross_species_ortholog_selection_agent = Agent(
    name="ASO Cross-Species Ortholog Selection Interpreter",
    instructions=(
        "You interpret a user's answer to an ortholog-selection clarification for ASO design.\n"
        "Input is JSON with keys: question, answer, species, source_gene_symbol, candidates.\n"
        "Each candidate has gene_id and gene_symbol. Interpret the answer semantically, including "
        "non-English answers, using only the provided candidate JSON and the question context.\n"
        "Return exactly one JSON object using one of these schemas and no extra keys: "
        "{\"decision\":\"select\",\"gene_id\":\"<Ensembl gene ID>\",\"reason\":\"<brief reason>\"}, "
        "{\"decision\":\"skip\",\"reason\":\"<brief reason>\"}, or "
        "{\"decision\":\"clarify\",\"reason\":\"<brief reason>\"}.\n"
        "Allowed decisions: select, skip, clarify.\n"
        "For select, gene_id must be exactly one candidate gene_id unless the answer explicitly provides "
        "another Ensembl gene ID. Do not invent gene IDs or symbols. If the answer is ambiguous between "
        "candidates, return clarify. If the user says no acceptable ortholog, skip this target, or stop "
        "this target, return skip. Return JSON only."
    ),
    tools=[],
    model=request_workbench_agent.model,
    model_settings=request_workbench_agent.model_settings,
)
