"""Canonical model-facing contract for executable ASO design goals."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List

from .coordinate_contract import COORDINATE_ORIGIN_INSTRUCTIONS
from .role_selection import ROLE_SELECTION_SCHEMA


def canonical_gapmer_programs_exclude_splicing(goal: Any) -> bool:
    """Explicit RNase-H programs do not imply a splice route from isoform metadata.

    Keep legacy/incomplete goals and explicit splice requests with their existing
    resolvers. Isoform abundance and preservation metadata also describe direct
    mature-RNA knockdown and cannot alone turn its coordinates into splice sites.
    """
    if not isinstance(goal, dict):
        return False
    programs = goal.get("design_programs")
    if not isinstance(programs, list) or not programs:
        return False
    if any(not isinstance(program, dict)
           or str(program.get("modality") or "").strip().lower() != "gapmer"
           or str(program.get("intent") or "").strip().lower() != "knockdown"
           for program in programs):
        return False
    for scope in [goal, *programs]:
        if str(scope.get("desired_effect") or "").strip().lower() in {"inclusion", "skipping"}:
            return False
        for flag in ("run_splice_eval", "run_splice_router"):
            value = scope.get(flag)
            if value is not None and str(value).strip().lower() not in {"", "false", "no", "n", "0"}:
                return False
    return True


CANONICAL_TARGET_TYPES = frozenset({
    "gene", "transcript", "transcript_cohort", "isoform", "isoform_cohort",
    "exon", "splice_junction", "splice_acceptor", "splice_donor", "splice_site",
    "splice_site_window", "binding_site", "region", "regulatory_region", "sequence",
    "mutant_variant", "wildtype_variant", "protein", "other",
})


EVALUATION_TARGET_ROLE_CONTRACT = {
    "identity_anchor": {
        "desired_delta": "forbidden",
        "meaning": "Target identity or coordinates needed for execution, with no requested change in this entity's abundance or usage.",
    },
    "primary_outcome": {
        "desired_delta": "required",
        "meaning": "A requested directional biological outcome for this identified entity.",
    },
    "route_target": {
        "desired_delta": "required",
        "meaning": "A requested directional biological outcome assigned to an intervention route.",
    },
    "monitoring_safeguard": {
        "desired_delta": "forbidden",
        "meaning": "A requested observation whose outcome direction was not specified.",
    },
}


EVALUATION_TARGET_ROLE_INSTRUCTIONS = (
    "Every evaluation_targets item classifies objective_type as identity_anchor, "
    "primary_outcome, route_target, or monitoring_safeguard. An identity_anchor "
    "preserves a site, coordinate, exon endpoint or other target identity needed "
    "for execution without requesting a change in that entity's abundance or usage; "
    "it applies to directional and non-directional programs alike and omits desired_delta. "
    "A primary_outcome or route_target requires an evidence-supported desired_delta "
    "of increase or decrease for that identified biological outcome. A named panel "
    "role or sequence-coverage requirement alone does not establish such an outcome. "
    "A monitoring_safeguard records a requested observation without a specified "
    "direction and also omits desired_delta. If an unsupported model-authored role "
    "makes direction required, repair objective_type from the request evidence; "
    "do not invent a direction, treat an enum value as a neutral placeholder, or "
    "ask the user to complete that generated classification. Preserve real requested "
    "directional outcomes and clarify a genuinely missing required user choice."
)


def explicit_target_metadata(target: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the role, requested transcript and numbering references distinct."""
    fields = (
        "objective_type",
        "transcript_id",
        "reference_transcript_id",
        "exon_numbering_reference_transcript_id",
        "exon_numbering_transcript_id",
    )
    result: Dict[str, Any] = {
        field: value for field in fields if (value := str(target.get(field) or "").strip())
    }
    # An ordinal identifying an exon in a named reference is neither a
    # biological exon name nor an instruction to lock the whole request.
    if result.get("objective_type") == "identity_anchor" and result.get("reference_transcript_id"):
        index = target.get("reference_exon_index")
        if (target.get("target_type") == "exon" and not target.get("transcript_id")
                and not target.get("isoform_label") and target.get("exon_label") is None
                and not target.get("exon_numbering_transcript_id")
                and not target.get("exon_numbering_reference_transcript_id")):
            index = target.get("exon_index")
        if type(index) is int and index > 0:
            result["reference_exon_index"] = index
    return result


def evaluation_target_direction_issues(target: Dict[str, Any]) -> List[str]:
    """Execution rules shared by validation and the repair context, without inference."""
    role = str(target.get("objective_type") or "").strip().lower()
    direction = str(target.get("desired_delta") or "").strip().lower()
    rule = EVALUATION_TARGET_ROLE_CONTRACT.get(role)
    issues = [] if rule else ["objective_type"]
    if rule and rule["desired_delta"] == "forbidden":
        if direction:
            issues.append("desired_delta")
    elif (direction and direction not in {"increase", "decrease"}) or (
        rule and rule["desired_delta"] == "required" and not direction
    ):
        issues.append("desired_delta")
    return issues


CANONICAL_TASK_TYPES = frozenset(
    {
        "analyze_artifact",
        "answer_question",
        "build_composite_report",
        "compare_aso_sets",
        "design_new_asos",
        "evaluate_existing_aso_set",
        "sandbox_analysis",
        "trace_filter_decisions",
    }
)


CANONICAL_TASK_CONTEXT_FIELDS = frozenset(
    {
        "num_mismatches",
        "off_target_screening",
        "artifact_refs",
        "artifact_operation",
        "chemistry",
        "chemistry_policy",
        "oligoai_evaluation",
        "comparison_contract",
        "evaluation_targets",
        "gene_id",
        "gene_symbol",
        "platform",
        "provided_aso_files",
        "provided_asos",
        "provided_sequence_role",
        "species",
        "species_targets",
        "structured_goal",
        "target_context",
        "transcript_id",
        "web_retrieval",
    }
)

CANONICAL_TASK_CONTEXT_FIELD_SEMANTICS = {
    "num_mismatches": "Explicit requested maximum substitution count for off-target sequence searching in this task, including zero. This is a search budget, not a maximum off-target hit count or permission to mismatch the intended target.",
    "off_target_screening": "For supplied-ASO evaluation or comparison, enabled requests external transcriptome gene screening and disabled explicitly excludes that screening. Matching against the requested reference transcripts still runs. Preserve explicit user exclusions independently from local-reference mismatch counts; omit when unspecified to retain normal screening.",
    "oligoai_evaluation": "Explicit OligoAI prediction conditions: enabled, dosage_nm, transfection_method, unmodeled_conditions and unresolved_conditions. Preserve requested dose/delivery; omit unstated values so runtime assumptions remain labelled.",
    "artifact_refs": "User-supplied run, file, or artifact references consumed by this task.",
    "artifact_operation": "The complete purpose of an artifact analysis. Use read_records for questions, lookups, calculations, or mixed requests. Use inventory only to locate files, rank_candidates only for a new ranking, and annotation_overview only for a general annotation summary.",
    "chemistry": "User-supplied ASO chemistry or mechanism context for this task.",
    "chemistry_policy": "Explicit chemical-architecture selection policy: select or leave_unspecified, independent of biological mechanism.",
    "comparison_contract": "User-specified physical eligibility and deterministic pooled sequence-metric ranking for a comparison task.",
    "evaluation_targets": "Structured biological targets evaluated by this task.",
    "gene_id": "Explicitly supplied stable gene identifier for this task.",
    "gene_symbol": "Explicitly supplied gene symbol for this task.",
    "platform": "User-supplied experimental or computational platform context.",
    "provided_aso_files": "Files whose records the user supplied as candidate observations for ASO evaluation, preserving their explicitly declared sequence role, including target_site_sequence. Every readable sequence record becomes an observation. Reference transcripts, target windows, genomes and annotations used only as evidence belong in artifact_refs; file format, name, sequence length or sequence-like content does not establish a candidate-input role.",
    "provided_asos": "Existing ASO values supplied by the user for evaluation or comparison.",
    "provided_sequence_role": "Explicit user-declared role of the supplied 5-prime to 3-prime sequence strings in this task: antisense molecules, target sites, or unknown. Per-row declarations take precedence; binding outcomes do not change this input fact.",
    "species": "Requested organism for this task.",
    "species_targets": "Structured organisms included in this task.",
    "structured_goal": "Authoritative executable goal for a design task.",
    "target_context": "Tissue, cell type, disease model, or other biological context for this task.",
    "transcript_id": "Explicitly supplied transcript identifier for this task.",
    "web_retrieval": "Source-retrieval requirements for externally resolvable task facts.",
}

CANONICAL_STRUCTURED_GOAL_FIELDS = frozenset(
    {
        "num_mismatches",
        "artifact_refs",
        "aso_overlap_requirement",
        "candidate_limit",
        "shortlist_size_preference",
        "sequence_motif_rules",
        "thermodynamic_reference_conditions",
        "candidate_limit_per_site",
        "candidate_minimum",
        "candidate_minimum_genomic_gap_nt",
        "candidate_panel_objectives",
        "candidate_role_selection",
        "candidate_selection_policy",
        "conditional_exon_skip_events",
        "target_accessibility",
        "target_accessibility_request_quote",
        "oligoai_evaluation",
        "chemistry",
        "chemistry_policy",
        "constraints",
        "cross_species_requirement",
        "design_programs",
        "evaluation_targets",
        "explicit_splice_targets",
        "flanks",
        "focus_exons_only",
        "gene_id",
        "gene_symbol",
        "intent",
        "isoform_scope",
        "isoform_scope_source",
        "junction_gapmers",
        "min_asos_per_site",
        "minimum_overlap_bp",
        "mirna_binding",
        "motif_tiling",
        "off_target_expression",
        "off_target_species",
        "patient_variant",
        "use_supplied_sequence_variants",
        "supplied_sequence_roles",
        "preservation_targets",
        "rbp_binding",
        "region_constraints",
        "run_splice_eval",
        "run_splice_router",
        "site_direction_hints",
        "source_attribution",
        "species",
        "species_targets",
        "splice_isoform_objectives",
        "target_context",
        "target_region",
        "target_scope",
        "transcript_lock",
        "transcript_policy",
    }
)

CANONICAL_GOAL_COLLECTION_FIELDS = {
    "design_programs": frozenset(
        {
            "coordinate_space",
            "coordinate_convention",
            "transcript_ids",
            "chemistry",
            "chemistry_policy",
            "desired_delta",
            "desired_effect",
            "end",
            "execution_policy",
            "exon_label",
            "exon_index",
            "exon_labels",
            "flanks",
            "focus_exons_only",
            "intent",
            "isoform_label",
            "label",
            "length",
            "modality",
            "notes",
            "oligoai_evaluation",
            "objective",
            "position",
            "program_id",
            "region_constraints",
            "run_splice_eval",
            "run_splice_router",
            "site_context",
            "site_kind",
            "splice_event",
            "start",
            "target_context",
            "target_region",
            "target_type",
            "targeting_policy",
            "transcript_id",
        }
    ),
    "evaluation_targets": frozenset(
        {
            "artifact_ref_path",
            "chrom",
            "desired_delta",
            "desired_effect",
            "end",
            "exon_label",
            "exon_index",
            "gene_symbol",
            "isoform_label",
            "label",
            "objective_type",
            "position",
            "reference_transcript_id",
            "site_kind",
            "splice_relative_window",
            "start",
            "strand",
            "target_type",
            "transcript_id",
        }
    ),
    "preservation_targets": frozenset(
        {
            "action",
            "gene_symbol",
            "isoform_label",
            "label",
            "notes",
            "preservation_target_type",
            "rationale",
            "transcript_id",
        }
    ),
    "splice_isoform_objectives": frozenset(
        {
            "artifact_ref_path",
            "aggregate_class",
            "desired_abundance",
            "desired_effect",
            "exon_label",
            "exon_index",
            "exon_labels",
            "isoform_label",
            "junction_changes",
            "notes",
            "objective_scope",
            "rationale",
            "reference_accession",
            "role",
            "transcript_id",
        }
    ),
}

CANONICAL_GOAL_COLLECTION_REQUIRED_FIELDS = {
    "design_programs": frozenset(
        {
            "program_id",
            "label",
            "modality",
            "intent",
            "objective",
        }
    ),
    # Every evaluation target declares its semantic role. Direction is then
    # conditionally required by the semantic validator for outcome/route
    # targets and forbidden for identity anchors and monitoring safeguards.
    "evaluation_targets": frozenset({"objective_type"}),
    "preservation_targets": frozenset({"action", "preservation_target_type"}),
    "splice_isoform_objectives": frozenset({"desired_abundance"}),
}

_REGION_INTERVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "chrom": {"type": "string", "description": "Coordinate reference: chromosome for coordinate_space=genomic; exact transcript identifier for coordinate_space=cdna. The field name does not force genomic coordinates."},
        "genome_build": {"type": "string"},
        "end": {"type": "integer", "minimum": 0},
        "label": {"type": "string"},
        "score": {"type": "number"},
        "start": {"type": "integer", "minimum": 0},
        "strand": {"type": "string", "enum": ["+", "-", "."]},
    },
    "required": ["chrom", "start", "end"],
    "additionalProperties": False,
}

_SPLICE_RELATIVE_WINDOW_SCHEMA = {
    "type": "object",
    "properties": {
        "anchor_site": {"type": "string", "enum": ["acceptor", "donor"]},
        "exon_label": {"type": ["string", "integer"]},
        "feature_name": {"type": "string"},
        "reference_transcript_id": {"type": "string"},
        "relative_end_nt": {"type": "integer"},
        "relative_start_nt": {"type": "integer"},
    },
    "additionalProperties": False,
}

_EVALUATION_SPLICE_RELATIVE_WINDOW_SCHEMA = deepcopy(_SPLICE_RELATIVE_WINDOW_SCHEMA)
_EVALUATION_SPLICE_RELATIVE_WINDOW_SCHEMA["properties"]["exon_index"] = {
    "type": "integer", "minimum": 1,
    "description": "Explicit one-based transcript annotation exon ordinal, distinct from the biological exon_label.",
}
_SPLICE_RELATIVE_WINDOW_SCHEMA['properties']['exon_index'] = deepcopy(
    _EVALUATION_SPLICE_RELATIVE_WINDOW_SCHEMA['properties']['exon_index'])
_EVALUATION_SPLICE_RELATIVE_WINDOW_SCHEMA["description"] = (
    "Evaluation feature interval relative to a transcript exon splice boundary. "
    "Identify the anchor with reference_transcript_id and exon_index or exon_label. "
    "Signed endpoints are inclusive and follow transcript orientation on either strand; "
    "offset zero is the donor's last exonic nucleotide or the acceptor's first exonic nucleotide. "
    "These offsets are not genomic start/end coordinates and impose no ASO design filter."
)


def _closed_object(properties: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }


_OLIGOAI_CONDITIONS_SCHEMA = _closed_object({
    "enabled": {"type": "boolean"},
    "dosage_nm": {"type": "number", "exclusiveMinimum": 0,
                  "description": "Explicit concentration converted to nM; 0.025 µM is 25 nM. Omit when unspecified."},
    "transfection_method": {"type": "string", "enum": ["Electroporation", "Gymnosis", "Other", "Lipofection"],
                            "description": "Explicit delivery category. Free uptake maps to Gymnosis; lipid transfection maps to Lipofection. Use Other only for an explicit delivery method outside these categories."},
    "unmodeled_conditions": {"type": "array", "items": {"type": "string", "minLength": 1},
                             "description": "Requested experimental conditions outside the model inputs, such as cell type, treatment duration, medium or delivery reagent. Retain their supplied values as readable descriptions."},
    "unresolved_conditions": {"type": "array", "items": {"type": "string", "minLength": 1},
                              "description": "Explicit dose or delivery requirements that cannot be represented unambiguously. Explain the missing information. These prevent a reference-condition prediction from substituting for the request."},
})

OLIGOAI_CONDITIONS_INSTRUCTIONS = (
    "Preserve explicitly requested prediction conditions in oligoai_evaluation, including dose and delivery even when the user does not name OligoAI. "
    "Convert concentration units to positive dosage_nm (0.025 µM = 25 nM). Map free uptake to Gymnosis, lipid transfection to Lipofection, "
    "and electroporation to Electroporation; use Other for an explicitly supplied delivery method outside these categories. "
    "Preserve cell type, treatment duration, medium and reagent details as readable unmodeled_conditions; these describe the requested experiment and remain outside the model inputs. "
    "If an explicit dose or delivery cannot be represented (for example mg/kg without a molar concentration, conflicting doses or an ambiguous method), "
    "record the requirement and missing information in unresolved_conditions and request clarification. OligoAI waits for resolution while other analyses can continue. "
    "Omit unspecified fields; defaults are a labelled 100 nM lipofection reference. Never infer delivery from cell type. "
    "Bind program-specific conditions to that program; root conditions apply across programs. Preserve each explicitly requested condition set separately. "
    "Respect an explicit enabled=false."
)


_STRING_OR_INTEGER_SCHEMA = {
    "anyOf": [{"type": "string"}, {"type": "integer"}],
}

_JSON_SCALAR_SCHEMA = {
    "anyOf": [
        {"type": "string"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
    ],
}

_ARTIFACT_REF_SCHEMA = _closed_object(
    {
        "path": {"type": "string"},
        "required": {"type": "boolean", "description": "Defaults to true. Set false for a conditional input or a request to check availability itself."},
        "artifact_type": {"type": "string"},
        "label": {"type": "string"},
    }
)

_PROVIDED_ASO_FILE_SCHEMA = _closed_object(
    {
        "path": {"type": "string"},
        "required": {"type": "boolean", "description": "Defaults to true. Set false for a conditional input or a request to check availability itself."},
        "file_format": {"type": "string"},
        "label": {"type": "string"},
    }
)

_PROVIDED_ASO_SCHEMA = {
    "anyOf": [
        {"type": "string"},
        _closed_object(
            {
                "name": {"type": "string"},
                "sequence": {"type": "string"},
                "sequence_role": {"type": "string", "enum": ["antisense_oligo_sequence", "target_site_sequence", "unknown"]},
                "chemistry": {"type": "string"},
                "platform": {"type": "string"},
                "notes": {"type": "string"},
            }
        ),
    ]
}

_FLANKS_SCHEMA = _closed_object(
    {
        "up": {"type": "integer", "minimum": 0},
        "down": {"type": "integer", "minimum": 0},
    }
)

_CROSS_SPECIES_REQUIREMENT_SCHEMA = _closed_object(
    {
        "required": {"type": "boolean"},
        "species": {"type": "array", "items": {"type": "string"}},
        "match_type": {"type": "string"},
        "mode": {"type": "string"},
        "return_nonconserved_candidates": {"type": "boolean"},
    }
)

_RBP_BINDING_SCHEMA = _closed_object(
    {
        "rbp": {"type": "string"},
        "assay": {"type": "string"},
        "biosample_hint": {"type": "string"},
        "max_peaks": {"type": "integer", "minimum": 1},
        "aso_overlap_requirement": {
            "type": "string",
            "enum": ["any_overlap", "full_containment", "contains_feature"],
        },
    }
)

_MIRNA_BINDING_SCHEMA = _closed_object(
    {
        "mirnas": {"type": "array", "items": {"type": "string"}},
        "source": {"type": "string"},
        "target_level": {"type": "string"},
        "operator": {"type": "string", "enum": ["union", "intersect"]},
        "max_sites": {"type": "integer", "minimum": 1},
        "aso_overlap_requirement": {
            "type": "string",
            "enum": ["any_overlap", "full_containment", "contains_feature"],
        },
    }
)

_MOTIF_TILING_SCHEMA = _closed_object(
    {
        "motifs": {"type": "array", "items": {"type": "string"}},
        "target_level": {
            "type": "string",
            "enum": ["pre_mrna", "mature_mrna"],
        },
        "operator": {"type": "string", "enum": ["union", "intersect"]},
        "max_hits": {"type": "integer", "minimum": 1},
        "strand_mode": {"type": "string", "enum": ["transcribed", "both"]},
        "aso_overlap_requirement": {
            "type": "string",
            "enum": ["any_overlap", "full_containment", "contains_feature"],
        },
    }
)

_OFF_TARGET_EXPRESSION_SCHEMA = _closed_object(
    {
        "target_context": {"type": "string"},
        "max_cells": {"type": "integer", "minimum": 1},
        "sample_seed": {"type": "integer", "minimum": 0},
        "max_h5ad_bytes": {"type": "integer", "minimum": 1},
        "max_h5ad_gb": {"type": "number", "exclusiveMinimum": 0},
        "use_census": {"type": "boolean"},
        "allow_h5ad_fallback": {"type": "boolean"},
    }
)

_SOURCE_ATTRIBUTION_SCHEMA = _closed_object(
    {
        "required": {"type": "boolean"},
        "sources": {"type": "array", "items": {"type": "string"}},
    }
)

_TRANSCRIPT_LOCK_SCHEMA = _closed_object(
    {
        "kind": {
            "type": "string",
            "enum": ["explicit_id", "reference_accession", "verbal_rule"],
        },
        "value": {"type": "string"},
        "version": {"type": "integer", "minimum": 1},
        "note": {"type": "string"},
        "source": {"type": "string"},
    }
)

_JUNCTION_GAPMERS_SCHEMA = _closed_object(
    {
        "enabled": {"type": "boolean"},
        "scope": {
            "type": "string",
            "enum": ["focused_exons", "splice_plan", "all_exons"],
        },
        "span_min_each_side": {"type": "integer", "minimum": 0},
    }
)

_WEB_RETRIEVAL_SCHEMA = _closed_object(
    {
        "needed": {"type": "boolean"},
        "required": {"type": "boolean"},
        "reason": {"type": "string"},
        "queries": {"type": "array", "items": {"type": "string"}},
        "source_policy": {
            "type": "string",
            "enum": ["official_first", "primary_sources_only", "general_web"],
        },
        "max_searches": {"type": "integer", "minimum": 1, "maximum": 3},
    }
)

_PROGRAM_EXECUTION_POLICY_SCHEMA = _closed_object(
    {
        "role": {"type": "string", "enum": ["primary", "fallback"]},
        "activation_condition": {
            "type": "string",
            "enum": ["always", "no_viable_primary_routes"],
        },
    }
)

_AGGREGATE_CLASS_SCHEMA = _closed_object(
    {
        "basis": {
            "type": "string",
            "enum": ["exon_presence", "role", "residual_other_isoforms"],
        },
        "exon_label": deepcopy(_STRING_OR_INTEGER_SCHEMA),
        "exon_index": {"type": "integer", "minimum": 1,
                       "description": "Transcript-order exon explicitly identified by the user; preserve the requested biological label separately."},
        "presence": {"type": "string", "enum": ["included", "excluded"]},
        "role": {
            "type": "string",
            "enum": ["beneficial", "pathogenic", "context"],
        },
    }
)

_EXPLICIT_SPLICE_TARGET_SCHEMA = _closed_object(
    {
        "chrom": {"type": "string"},
        "genome_build": {"type": "string"},
        "reference_transcript_id": {"type": "string"},
        "start": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "One-based inclusive genomic start of the complete exon span, not an ASO search-window edge."
            ),
        },
        "end": {
            "type": "integer",
            "minimum": 1,
            "description": (
                "One-based inclusive genomic end of the complete exon span, not an ASO search-window edge."
            ),
        },
        "strand": {"type": "string", "enum": ["+", "-", "."]},
        "label": {"type": "string"},
        "isoform_label": {"type": "string"},
        "exon_label": deepcopy(_STRING_OR_INTEGER_SCHEMA),
        "requested_exon_label": deepcopy(_STRING_OR_INTEGER_SCHEMA),
        "desired_delta": {"type": "string", "enum": ["increase", "decrease"]},
        "notes": {"type": "string"},
    }
)
_EXPLICIT_SPLICE_TARGET_SCHEMA["required"] = ["chrom", "start", "end"]

_SITE_DIRECTION_HINT_SCHEMA = _closed_object(
    {
        "isoform_label": {"type": "string"},
        "site_hint": {"type": "string"},
        "desired_delta": {"type": "string", "enum": ["increase", "decrease"]},
        "exon_label": deepcopy(_STRING_OR_INTEGER_SCHEMA),
        "exon_index": {"type": "integer", "minimum": 1},
        "notes": {"type": "string"},
    }
)

_SPECIES_TARGET_SCHEMA = _closed_object(
    {
        "species": {"type": "string"},
        "label": {"type": "string"},
        "gene_symbol": {"type": "string"},
        "gene_id": {"type": "string"},
        "transcript_id": {"type": "string"},
    }
)

CANONICAL_REGION_CONSTRAINT_FIELDS = frozenset(
    {
        "allow_coordinate_conversion",
        "aso_overlap_requirement",
        "constraint_id",
        "coordinate_convention",
        "coordinate_space",
        "exon_label",
        "exon_index",
        "exon_numbering_transcript_id",
        "feature_name",
        "gene_symbol",
        "genome_build",
        "intervals_bed0_half_open",
        "isoform_label",
        "label",
        "minimum_overlap_bp",
        "mirna_binding",
        "motif_tiling",
        "notes",
        "operator",
        "rbp_binding",
        "reference_transcript_id",
        "rows",
        "score",
        "source",
        "source_type",
        "splice_relative_window",
        "strand",
        "transcript_id",
    }
)

_MINIMUM_OVERLAP_SEMANTICS = (
    "Threshold on the positive overlap predicate, evaluated before the constraint operator. "
    "For any_overlap the predicate is overlap_nt >= minimum_overlap_bp; exclude negates it. "
    "To allow at most M overlapping bases (M >= 0), use exclude, any_overlap and minimum_overlap_bp=M+1. "
    "To require fewer than M overlapping bases (M > 0), the exclusion threshold is M. "
    "An exclusion threshold of 1 forbids every overlap, including partial overlaps that a positive upper bound permits. "
    "A minimum requested overlap uses the positive predicate with the requested threshold."
)


_REGION_CONSTRAINT_SCHEMA = {
    "type": "object",
    "properties": {
        "allow_coordinate_conversion": {"type": "boolean"},
        "aso_overlap_requirement": {
            "type": "string",
            "enum": ["any_overlap", "full_containment", "contains_feature"],
        },
        "constraint_id": {"type": "string"},
        "coordinate_convention": {"type": "string"},
        "coordinate_space": {"type": "string", "enum": ["genomic", "cdna"], "description": "Origin of the supplied interval numbers. Mature-RNA/transcript positions are cdna even when a genome assembly is named. Preserve this origin independently of zero/one-based indexing."},
        "exon_label": {"type": ["string", "integer"]},
        "exon_index": {"type": "integer", "minimum": 1},
        "exon_numbering_transcript_id": {"type": "string"},
        "feature_name": {"type": "string", "enum": ["start_codon", "cds"]},
        "gene_symbol": {"type": "string"},
        "genome_build": {"type": "string"},
        "intervals_bed0_half_open": {
            "type": "array",
            "items": _REGION_INTERVAL_SCHEMA,
        },
        "isoform_label": {"type": "string"},
        "label": {"type": "string"},
        "minimum_overlap_bp": {"type": "integer", "minimum": 1,
                               "description": _MINIMUM_OVERLAP_SEMANTICS},
        "mirna_binding": _MIRNA_BINDING_SCHEMA,
        "motif_tiling": _MOTIF_TILING_SCHEMA,
        "notes": {"type": "string"},
        "operator": {
            "type": "string",
            "enum": ["union", "intersect", "include", "exclude"],
            "description": "Ordered Boolean combination of candidate-match results, not geometric merging of feature intervals. union/include accepts either the preceding result or this constraint; intersect requires both; exclude requires the preceding result and failure of this constraint. The first constraint seeds the result (negated for exclude). Rows within one constraint are alternative locations for that constraint.",
        },
        "rbp_binding": _RBP_BINDING_SCHEMA,
        "reference_transcript_id": {"type": "string"},
        "rows": {
            "type": "array",
            "items": {
                "type": "array",
                "items": deepcopy(_JSON_SCALAR_SCHEMA),
            },
        },
        "score": {"type": "number"},
        "source": {"type": "string"},
        "source_type": {
            "type": "string",
            "enum": [
                "rbp_binding",
                "mirna_binding",
                "motif_tiling",
                "exon",
                "explicit_rows",
                "splice_relative_window",
                "transcript_feature",
            ],
        },
        "splice_relative_window": _SPLICE_RELATIVE_WINDOW_SCHEMA,
        "strand": {"type": "string", "enum": ["+", "-", "."]},
        "transcript_id": {"type": "string"},
    },
    "required": ["aso_overlap_requirement"],
    "allOf": [{
        "if": {"properties": {"source_type": {"const": "explicit_rows"}}, "required": ["source_type"]},
        "then": {"anyOf": [
            {"properties": {"intervals_bed0_half_open": {"minItems": 1}}, "required": ["intervals_bed0_half_open"]},
            {"properties": {"rows": {"minItems": 1}}, "required": ["rows"]},
        ]},
    }, {
        "if": {"properties": {"source_type": {"const": "transcript_feature"}}, "required": ["source_type"]},
        "then": {
            "required": ["feature_name"],
            "not": {"anyOf": [{"required": ["rows"]}, {"required": ["intervals_bed0_half_open"]}]},
        },
    }],
    "additionalProperties": False,
}

CANONICAL_SEQUENCE_CONSTRAINT_FIELDS = frozenset(
    {"allele_specific", "gc_content", "homopolymers", "max_binding_sites"}
)

_ALLELE_SPECIFIC_SCHEMA = {
    "type": "object",
    "properties": {
        "non_target_allele": {"type": "string"},
        "require_variant_overlap": {"type": "boolean"},
        "rsid": {"type": "string"},
        "target_allele": {"type": "string"},
    },
    "required": ["target_allele", "non_target_allele", "require_variant_overlap"],
    "additionalProperties": False,
}

_PATIENT_VARIANT_SCHEMA = {
    "type": "object",
    "properties": {
        "alt": {"type": "string"},
        "chr": {"type": "string"},
        "gene_symbol": {"type": "string"},
        "genome_build": {"type": "string"},
        "kind": {
            "type": "string",
            "enum": ["genomic", "cdna", "protein", "hgvs", "unknown"],
        },
        "non_target_allele": {"type": "string"},
        "notation": {"type": "string"},
        "pos": {"type": "integer", "minimum": 1},
        "ref": {"type": "string"},
        "reference_accession": {"type": "string"},
        "rsid": {"type": "string"},
        "target_allele": {"type": "string"},
        "transcript_id": {"type": "string"},
    },
    "required": ["notation", "kind"],
    "additionalProperties": False,
}

_GC_CONTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "max": {"type": "number", "minimum": 0, "maximum": 1},
        "max_inclusive": {"type": "boolean"},
        "max_percent": {"type": "number", "minimum": 0, "maximum": 100},
        "min": {"type": "number", "minimum": 0, "maximum": 1},
        "min_inclusive": {"type": "boolean"},
        "min_percent": {"type": "number", "minimum": 0, "maximum": 100},
    },
    "additionalProperties": False,
}

_HOMOPOLYMER_SCHEMA = {
    "type": "object",
    "properties": {
        "avoid_sequences": {"type": "array", "items": {"type": "string"}},
        "max_run": {"type": "integer", "minimum": 0},
        "per_base_max": {
            "type": "object",
            "properties": {
                base: {"type": "integer", "minimum": 0} for base in ("A", "C", "G", "T")
            },
            "additionalProperties": False,
        },
    },
    "additionalProperties": False,
}

_SEQUENCE_CONSTRAINT_SCHEMA = {
    "type": "object",
    "properties": {
        "allele_specific": _ALLELE_SPECIFIC_SCHEMA,
        "gc_content": _GC_CONTENT_SCHEMA,
        "homopolymers": _HOMOPOLYMER_SCHEMA,
        "max_binding_sites": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}

CANONICAL_GOAL_FIELD_SCHEMAS = {
    "artifact_ref_path": {"type": "string", "minLength": 1,
        "description": "Exact declared path of the supplied file defining this isoform outcome. Pair it with an isoform_label; artifact_refs alone does not bind a biological target. This field does not declare the file to contain ASO observations or to define a patient genetic background."},
    "num_mismatches": {"type": "integer", "minimum": 0, "description": "Explicit off-target substitution search budget. Preserve requested values, including zero; runtime supports 0 through 3 and must report larger requests as unsupported rather than silently reduce them."},
    "transcript_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True,
                       "description": "Required transcript cohort for this program. For a shared-sequence gapmer panel every selected target must match every member. Avoided or preserved transcripts belong in preservation_targets, and reference-only sequences in artifact_refs; neither is an additional required knockdown target. Independent transcript panels use separate programs; alternative isoform directions use splice_isoform_objectives."},
    "coordinate_space": {"type": "string", "enum": ["genomic", "cdna"]},
    "coordinate_convention": {"type": "string", "enum": ["bed0_half_open", "one_based_inclusive"]},
    "action": {"type": "string", "enum": ["preserve"]},
    "aggregate_class": _AGGREGATE_CLASS_SCHEMA,
    "artifact_refs": {"type": "array", "items": _ARTIFACT_REF_SCHEMA},
    "aso_overlap_requirement": {
        "type": "string",
        "enum": ["any_overlap", "full_containment", "contains_feature"],
    },
    "candidate_limit": {"type": ["integer", "null"], "minimum": 1,
        "description": "Maximum distinct eligible molecules in the selected panel, not the number of rows or windows retained in a complete library."},
    "shortlist_size_preference": {"type":"string", "enum":["all_eligible"],
        "description":"Only when the user explicitly wants every eligible molecule in the recommendation panel. Otherwise preserve an explicit count or leave it unstated for an automatically sized, evidence-reviewed shortlist."},
    "sequence_motif_rules": {"type":"array", "items":{"type":"object", "properties":{
        "rule_id":{"type":"string","minLength":1}, "motif":{"type":"string","pattern":"^[ACGTURYSWKMBDHVNacgturyswkmbdhvn]+$"},
        "action":{"type":"string","enum":["flag","exclude"]}, "reason":{"type":"string"}},
        "required":["rule_id","motif","action"], "additionalProperties":False},
        "description":"Explicit user rules on the synthesized antisense strand 5prime-to-3prime; IUPAC patterns, not regex. Published contextual motif flags are automatic and are never universal toxicity exclusions."},
    "thermodynamic_reference_conditions": {"type":"object", "properties":{
        "temperature_c":{"type":"number","exclusiveMinimum":-273.15},
        "strand_concentration_nm":{"type":"number","exclusiveMinimum":0}}, "additionalProperties":False,
        "description":"Conditions for the unmodified RNA/DNA reference calculation at 1 M sodium; defaults 37C and 500nM each strand. Never describe these as measured or validated 2MOE/PS binding affinities."},
    "candidate_limit_per_site": {"type": "integer", "minimum": 1,
        "description": "Maximum selected eligible molecules for each independently requested site; not the size of a tiling or annotation table."},
    "candidate_minimum": {"type": "integer", "minimum": 0,
        "description": "Minimum distinct eligible molecules in the selected panel. A complete library may also contain failed windows and does not set this minimum."},
    "candidate_selection_policy": {"type": "string", "enum": ["ranked", "diverse_target_sites", "nonoverlapping_target_sites"]},
    "candidate_role_selection": deepcopy(ROLE_SELECTION_SCHEMA),
    "candidate_minimum_genomic_gap_nt": {"type": "integer", "minimum": 0,
        "description": "Explicit hard minimum number of untargeted genomic bases between distinct selected molecules' target blocks on the same chromosome, for the complete design panel. Requires verified physical coordinates and implies nonoverlap, including when zero. Not start-to-start distance, mature-RNA distance, or a branch-local constraint."},
    "candidate_panel_objectives": {"type": "array", "minItems": 1, "items": {
        "type": "object", "required": ["metric", "aggregate", "direction"],
        "properties": {
            "metric": {"type": "string", "enum": ["gc_fraction", "gc_percent", "length_nt", "longest_homopolymer", "genomic_start_1based", "mature_start_1based"]},
            "aggregate": {"type": "string", "enum": ["sum", "maximum", "minimum", "sorted_ascending", "sorted_descending"]},
            "direction": {"type": "string", "enum": ["minimize", "maximize"]},
            "absolute_distance_from": {"type": "number"},
            "reference_transcript_id": {"type": "string", "minLength": 1}},
        "allOf": [{"if": {"properties": {"metric": {"const": "mature_start_1based"}}},
                   "then": {"required": ["reference_transcript_id"]}}],
        "additionalProperties": False},
        "description": "Explicit global joint-panel objectives, in strict priority order after satisfying counts and hard eligibility. Aggregates operate over selected physical molecules. Transform each metric by absolute_distance_from only when requested. Sorted aggregates compare ordered value vectors lexicographically. Mature coordinates require the exact declared reference; individual candidate ordering and branch-local objectives are different contracts."},
    "conditional_exon_skip_events": {"type": "array", "items": {"type": "object", "properties": {
        "exon_label": {"type": "integer", "minimum": 1},
        "transcript_id": {"type": ["string", "null"]},
        "request_quote": {"type": "string"}}, "required": ["exon_label", "request_quote"]}},
    "target_accessibility": {"type": "boolean"},
    "target_accessibility_request_quote": {"type": "string", "minLength": 1},
    "oligoai_evaluation": deepcopy(_OLIGOAI_CONDITIONS_SCHEMA),
    "chemistry": {"type": "string"},
    "chemistry_policy": {"type": "string", "enum": ["select", "leave_unspecified"],
                         "description": "Permission to select chemistry: select allows delegated/default platform choice; leave_unspecified prohibits chemical specification by explicit user instruction. Missing chemistry alone permits selection."},
    "chrom": {"type": "string"},
    "constraints": _SEQUENCE_CONSTRAINT_SCHEMA,
    "cross_species_requirement": _CROSS_SPECIES_REQUIREMENT_SCHEMA,
    "end": {"type": "integer", "minimum": 0},
    "evaluation_targets": {"type": "array", "items": {}},
    "reference_transcript_id": {"type": "string"},
    "splice_relative_window": _EVALUATION_SPLICE_RELATIVE_WINDOW_SCHEMA,
    "execution_policy": _PROGRAM_EXECUTION_POLICY_SCHEMA,
    "explicit_splice_targets": {
        "type": "array",
        "items": _EXPLICIT_SPLICE_TARGET_SCHEMA,
        "description": (
            "Complete exon spans explicitly supplied as biological splice targets. "
            "The runtime can construct an alternative exon model from these boundaries. "
            "ASO tiling windows, junction flanks and required binding footprints belong "
            "in region_constraints; they do not define replacement exon boundaries."
        ),
    },
    "exon_label": deepcopy(_STRING_OR_INTEGER_SCHEMA),
    "exon_index": {
        "type": "integer", "minimum": 1,
        "description": "Explicit one-based transcript annotation exon ordinal in 5-prime to 3-prime order. Preserve a separately supplied biological name in exon_label.",
    },
    "exon_labels": {
        "type": "array",
        "items": deepcopy(_STRING_OR_INTEGER_SCHEMA),
    },
    "flanks": _FLANKS_SCHEMA,
    "focus_exons_only": {"type": "boolean"},
    "gene_id": {"type": "string"},
    "gene_symbol": {"type": "string"},
    "desired_delta": {"type": "string", "enum": ["increase", "decrease"]},
    "desired_abundance": {
        "type": "string",
        "enum": ["increase", "decrease"],
    },
    "desired_effect": {"type": "string", "enum": ["inclusion", "skipping"]},
    "splice_event": {"type":"object", "properties":{
        "event_type":{"type":"string","enum":["intron_retention","intron_excision"]},
        "intron_number":{"type":"integer","minimum":1},
        "reference_transcript_id":{"type":"string","minLength":1}},
        "required":["event_type","intron_number","reference_transcript_id"],"additionalProperties":False,
        "description":"Explicit intron event on a resolved transcript. Intron number is 1-based between successive exons in transcript order. Do not encode intron inclusion as exon inclusion/skipping; preserve an unresolved reference or ordinal for clarification."},
    "modality": {"type": "string", "enum": ["steric", "gapmer"]},
    "intent": {
        "type": "string",
        "enum": ["knockdown", "splice_modulation", "binding"],
    },
    "isoform_label": {"type": "string"},
    "isoform_scope": {
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}},
        ]
    },
    "isoform_scope_source": {
        "type": "string",
        "enum": [
            "user_specified",
            "resolver_inferred",
            "default_exon_splice_context",
        ],
    },
    "junction_gapmers": _JUNCTION_GAPMERS_SCHEMA,
    "label": {"type": "string"},
    "length": {"type": "integer", "minimum": 1},
    "minimum_overlap_bp": {"type": "integer", "minimum": 1},
    "min_asos_per_site": {"type": "integer", "minimum": 1,
        "description": "Minimum selected eligible molecules for every independently requested site; never the number of enumerated windows."},
    "mirna_binding": _MIRNA_BINDING_SCHEMA,
    "motif_tiling": _MOTIF_TILING_SCHEMA,
    "notes": {"type": "string"},
    "objective": {"type": "string"},
    "objective_scope": {
        "type": "string",
        "enum": [
            "specific_transcript",
            "specific_isoform",
            "aggregate_class",
            "default_exon_context",
        ],
    },
    "junction_changes": {
        "type": "array", "minItems": 1,
        "description": "Explicit splice-boundary changes defining a requested product on reference_accession. Unchanged exons retain the verified reference geometry. Preserve the supplied coordinate convention and distinguish intronic splice dinucleotides from exonic boundary bases.",
        "items": {
            "type": "object", "additionalProperties": False,
            "required": ["exon_label", "site_kind", "chrom", "coordinate_convention", "coordinate_role"],
            "properties": {
                "exon_label": {"type": "integer", "minimum": 1},
                "site_kind": {"type": "string", "enum": ["acceptor", "donor"]},
                "chrom": {"type": "string"},
                "strand": {"type": "string", "enum": ["+", "-"], "description": "Preserve an explicitly supplied strand; otherwise omit it and use the verified parent reference at execution."},
                "coordinate_convention": {"type": "string", "enum": ["one_based_inclusive", "bed0_half_open"]},
                "coordinate_role": {"type": "string", "enum": ["exon_boundary", "splice_dinucleotide"]},
                "position": {"type": "integer", "minimum": 0},
                "start": {"type": "integer", "minimum": 0},
                "end": {"type": "integer", "minimum": 1},
            },
        },
    },
    "objective_type": {
        "type": "string",
        "enum": list(EVALUATION_TARGET_ROLE_CONTRACT),
        "description": EVALUATION_TARGET_ROLE_INSTRUCTIONS,
    },
    "off_target_expression": _OFF_TARGET_EXPRESSION_SCHEMA,
    "off_target_species": {"type": "array", "items": {"type": "string"}},
    "patient_variant": _PATIENT_VARIANT_SCHEMA,
    "use_supplied_sequence_variants": {"type":"boolean", "description":"True only when a supplied genomic sequence defines the intended patient/custom genetic background: derive verified differences against the declared assembly and apply them for prediction. False for annotation/reference-only files. Never infer this from the presence of a DNA file alone; clarify an unresolved role."},
    "supplied_sequence_roles": {"type": "array", "items": {"type": "object", "properties": {
        "artifact_ref_path": {"type": "string"},
        "role": {"type": "string", "enum": ["design_background", "annotation_only"]},
        "source_quote": {"type": "string", "description": "Exact user-authored passage establishing this file's background role; do not invent a default or quote model prose."}
    }, "required": ["artifact_ref_path", "role", "source_quote"], "additionalProperties": False}},
    "position": {"type": "integer", "minimum": 0},
    "preservation_target_type": {
        "type": "string",
        "enum": ["gene", "isoform", "transcript"],
    },
    "preservation_targets": {"type": "array", "items": {}},
    "program_id": {"type": "string"},
    "rbp_binding": _RBP_BINDING_SCHEMA,
    "rationale": {"type": "string"},
    "reference_accession": {"type": "string"},
    "region_constraints": {
        "type": "array",
        "items": _REGION_CONSTRAINT_SCHEMA,
    },
    "role": {
        "type": "string",
        "enum": ["beneficial", "pathogenic", "context"],
    },
    "run_splice_eval": {"type": "boolean"},
    "run_splice_router": {"type": "boolean"},
    "site_context": {
        "type": "string",
        "enum": ["site_window", "upstream_intron", "downstream_intron", "exon_body"],
    },
    "site_direction_hints": {
        "type": "array",
        "items": _SITE_DIRECTION_HINT_SCHEMA,
    },
    "source_attribution": _SOURCE_ATTRIBUTION_SCHEMA,
    "species": {"type": "string"},
    "species_targets": {"type": "array", "items": _SPECIES_TARGET_SCHEMA},
    "splice_isoform_objectives": {"type": "array", "items": {},
        "description": "Preserve every requested isoform outcome. For an isoform defined by a supplied sequence/annotation file, use artifact_ref_path with the exact declared path and an isoform_label; listing the file only in artifact_refs is not an executable target binding."},
    "start": {"type": "integer", "minimum": 0},
    "strand": {"type": "string", "enum": ["+", "-", "."]},
    "target_context": {"type": "string"},
    "target_region": {"type": "string"},
    "target_scope": {"type": "string"},
    "target_type": {"type": "string", "enum": sorted(CANONICAL_TARGET_TYPES)},
    "targeting_policy": {
        "type": "string",
        "enum": ["explicit_user_region", "default_exploratory"],
        "description": "Physical ASO binding scope for either modality. An exon mentioned only to identify an isoform abundance outcome does not impose exon-body containment. Use explicit_user_region for an actual binding-location requirement; otherwise default_exploratory.",
    },
    "transcript_id": {"type": "string"},
    "transcript_lock": _TRANSCRIPT_LOCK_SCHEMA,
    "transcript_policy": {
        "type": "string",
        "enum": ["user_locked", "agent_choice"],
    },
    "site_kind": {"type": "string", "enum": ["acceptor", "donor", "both"]},
}


CANONICAL_TASK_CONTEXT_FIELD_SCHEMAS = {
    "artifact_operation": {"type": "string", "enum": ["read_records", "inventory", "rank_candidates", "annotation_overview"],
                           "description": CANONICAL_TASK_CONTEXT_FIELD_SEMANTICS["artifact_operation"]},
    "num_mismatches": {"type": "integer", "minimum": 0, "description": "Requested off-target substitution search budget for this task, independent of hit-count filters."},
    "off_target_screening": {"type": "string", "enum": ["enabled", "disabled"],
                             "description": CANONICAL_TASK_CONTEXT_FIELD_SEMANTICS["off_target_screening"]},
    "oligoai_evaluation": deepcopy(_OLIGOAI_CONDITIONS_SCHEMA),
    "artifact_refs": {"type": "array", "items": _ARTIFACT_REF_SCHEMA},
    "chemistry": {"type": "string"},
    "chemistry_policy": {"type": "string", "enum": ["select", "leave_unspecified"],
                         "description": "Permission to select chemistry: select allows delegated/default platform choice; leave_unspecified prohibits chemical specification by explicit user instruction. Missing chemistry alone permits selection."},
    "comparison_contract": {
        "type": "object",
        "required": ["transcript_id", "exon_ordinal", "binding_requirement", "ranking_metric", "tie_breaker",
                     "length_nt", "max_homopolymer_nt", "gc_min", "gc_max", "gc_target"],
        "properties": {
            "transcript_id": {"type": "string"},
            "exon_ordinal": {"type": "integer"},
            "binding_requirement": {"type": "string", "enum": ["exact_antisense_in_exon"]},
            "ranking_metric": {"type": "string", "enum": ["absolute_gc_distance"]},
            "ranking_order": {"type": "string", "enum": ["ascending"],
                              "description": "Absolute-distance ranking minimizes distance; ascending is the implemented default."},
            "observation_policy": {"type": "string", "enum": ["preserve_all_origins"],
                                   "description": "Retain every submitted/generated observation, including repeated sequences across origins; this is the implemented default."},
            "tie_breaker": {"type": "string", "enum": ["ascending_observation_id"]},
            "length_nt": {"type": "integer"},
            "max_homopolymer_nt": {"type": "integer"},
            "gc_min": {"type": "number"},
            "gc_max": {"type": "number"},
            "gc_target": {"type": "number"},
        },
        "additionalProperties": False,
    },
    "evaluation_targets": {"type": "array", "items": {}},
    "gene_id": {"type": "string"},
    "gene_symbol": {"type": "string"},
    "platform": {"type": "string"},
    "provided_aso_files": {
        "type": "array",
        "items": _PROVIDED_ASO_FILE_SCHEMA,
    },
    "provided_asos": {"type": "array", "items": _PROVIDED_ASO_SCHEMA},
    "provided_sequence_role": {"type": "string", "enum": ["antisense_oligo_sequence", "target_site_sequence", "unknown"]},
    "species": {"type": "string"},
    "species_targets": {"type": "array", "items": _SPECIES_TARGET_SCHEMA},
    "target_context": {"type": "string"},
    "transcript_id": {"type": "string"},
    "web_retrieval": _WEB_RETRIEVAL_SCHEMA,
}


# These descriptions define meaning, not spellings that should be accepted as
# aliases.  They are supplied to the semantic checker so it can move a
# supported fact to an existing canonical destination without teaching the
# runtime every malformed key a model might invent.
CANONICAL_GOAL_FIELD_SEMANTICS = {
    "candidate_role_selection": ROLE_SELECTION_SCHEMA["description"],
    "num_mismatches": "Explicit off-target substitution search budget; separate from maximum allowed binding-site count, and from mismatches permitted at an intended target.",
    "action": "Canonical preservation action requested for a protected biological entity.",
    "artifact_refs": "User-supplied local or external artifacts that are inputs to the design.",
    "aso_overlap_requirement": "any_overlap means the ASO intersects the feature; full_containment means the ASO lies inside the feature; contains_feature means the ASO covers the entire feature and may extend beyond it.",
    "candidate_limit": "Maximum distinct eligible molecules in the final selected panel for the complete goal or one design program. A complete enumeration, annotation table, or unfiltered library has a separate reporting scope and never sets this count. Use null when no maximum applies to the selected panel; independent per-site limits retain their own field.",
    "shortlist_size_preference": "Preserve an explicit all-eligible panel preference. Otherwise use the requested counts; if unstated, leave them unspecified; the recommendation review chooses and explains a compact panel size.",
    "sequence_motif_rules": "Explicit user IUPAC motif flags or exclusions on synthesized antisense sequence. Published context-qualified flags are automatic; do not turn them into universal toxicity filters.",
    "thermodynamic_reference_conditions": "Optional temperature and strand concentration for the unmodified RNA/DNA reference at 1 M sodium. No validated modified-ASO parameters are implied.",
    "splice_event": "Intron retention or excision with the exact transcript reference and 1-based intron ordinal. Separate from exon inclusion/skipping; flanking splice-site effects are only mechanistic proxies.",
    "use_supplied_sequence_variants": "Whether a supplied genomic sequence defines the design's genetic background, distinct from its additional isoform annotation role.",
    "supplied_sequence_roles": "Per-file genetic-background decisions grounded in exact user quotes. Annotation-only means preserve isoform annotation without applying sequence differences. Omit unresolved roles so verified differences can trigger a clarification before prediction.",
    "candidate_limit_per_site": "Maximum selected eligible molecules independently retained for each requested target site. An enumeration window is not a separate requested selection site, and the complete library size never sets this limit.",
    "candidate_minimum": "Minimum number of distinct eligible oligonucleotide sequences required in the final selected panel; paired with candidate_limit for an acceptable selection count range. The total number of enumerated or reported windows, including failed windows, is not a selection minimum. Omission requires at least one. Set zero only when the user permits a documented empty selection after the requested search; unavailable evidence must remain a limitation, never a claim of biological absence.",
    "candidate_selection_policy": "ranked retains the best individual candidates; diverse_target_sites is a soft preference for separated targets and may add overlapping alternatives to meet a count. nonoverlapping_target_sites is required when the user makes mutual target nonoverlap a hard condition: choose distinct physical molecules jointly, preserve all count constraints, never fill with overlapping targets, and report unmet counts only for the verified eligible pool. Keep exact requested counts in candidate_minimum and candidate_limit; separate program labels do not guarantee different molecules.",
    "candidate_minimum_genomic_gap_nt": "Preserve an explicitly requested minimum number of untargeted genomic bases between every selected target as this integer. Selection enforces the gap jointly with counts on verified genomic blocks, on either strand; an exact gap equal to the minimum passes. Do not infer a positive gap from nonoverlap, diversity, or different-site language alone. Do not convert mature-RNA or start-to-start distance to genomic gap, and do not globalize a requirement limited to one design branch. Keep the request's coordinate space and scope explicit; unavailable geometry cannot prove compliance.",
    "candidate_panel_objectives": "For an explicitly requested joint comparison of complete feasible panels, preserve every criterion in order, its metric units, aggregation, minimization/maximization direction, any requested absolute-distance target, and exact transcript reference for mature coordinates. Minimize the worst distance with aggregate=maximum and direction=minimize; an ordered ascending coordinate tuple uses sorted_ascending and minimize. Do not invent a preferred numeric target, replace a maximum with a sum, or scalar-weight priorities. Ordinary individual candidate ranking, branch-local sorting and experimental efficacy are not joint panel objectives. Count and physical constraints stay separate and remain hard; unresolved objective evidence must not be represented as an optimal default ranking.",
    "target_accessibility": "Whether candidate selection requires sequence-based target RNA accessibility predictions. This measures full binding-window unpaired probability on the target transcript, separately from oligo self-folding. It provides relative ranking, not an experimentally validated efficacy threshold.",
    "target_accessibility_request_quote": "An exact passage from the user's request explicitly requiring sequence-based target RNA accessibility prediction. Required when target_accessibility is true; generic evidence or accessibility of a genomic region is insufficient.",
    "oligoai_evaluation": OLIGOAI_CONDITIONS_INSTRUCTIONS,
    "conditional_exon_skip_events": "User-requested hypothetical complete exon removals to assess from the named reference sequence, independent of the desired ASO intervention direction.",
    "chemistry": "Requested oligonucleotide chemical architecture, distinct from mechanism and selection policy.",
    "chemistry_policy": "select permits ordinary chemistry selection. leave_unspecified records an explicit instruction to defer chemical architecture/platform and deliver base sequences without synthesis encoding. Omitted chemistry alone does not imply leave_unspecified; scope this policy per affected design program.",
    "constraints": "User-requested executable sequence and mapping filters only.",
    "cross_species_requirement": "Required cross-species target matching or conservation policy.",
    "design_programs": "Distinct requested ASO design branches or routes.",
    "evaluation_targets": "Structured biological sites, isoforms, exons, or intervals against which the result is evaluated.",
    "explicit_splice_targets": "Explicitly supplied complete exon spans used to reconstruct splice-target models; not tiling windows, junction flanks or binding footprints.",
    "flanks": "Requested upstream and downstream sequence-window sizes.",
    "focus_exons_only": "Whether targeting is restricted to the specified exons.",
    "gene_id": "Explicitly supplied stable gene identifier.",
    "gene_symbol": "Explicitly supplied gene symbol.",
    "intent": "Canonical biological design intent: knockdown, splice modulation, or steric binding.",
    "isoform_scope": "Requested scope over transcripts or isoforms.",
    "isoform_scope_source": "Evidence provenance for the chosen isoform scope.",
    "junction_gapmers": "Requested gapmer targeting policy for transcript junctions.",
    "min_asos_per_site": "Minimum selected eligible molecules required for every independently requested target site. This is separate from complete library enumeration or annotation counts.",
    "minimum_overlap_bp": _MINIMUM_OVERLAP_SEMANTICS,
    "mirna_binding": "Required miRNA-site overlap restricting candidate eligibility. Omit for annotation-only overlap analysis, which belongs in a downstream analysis task and must preserve the requested library.",
    "motif_tiling": "Required sequence-motif targeting that restricts candidate eligibility. Omit when motifs are only annotations on an otherwise complete library.",
    "off_target_expression": "Off-target expression analysis settings, including biological context.",
    "off_target_species": "Organisms explicitly requiring genome/transcriptome-wide off-target screening. Target conservation alone does not request this extra analysis. The primary design organism is screened by default; optional secondary screens report their actual coverage.",
    "patient_variant": "Typed user-supplied variant identity used to resolve a patient, disease, or allele-specific sequence context.",
    "preservation_targets": "User-named genes, transcripts, or isoforms whose abundance or function must be preserved by selectivity.",
    "rbp_binding": "Required RNA-binding-protein-site targeting that restricts candidate eligibility. Omit for annotation-only overlap analysis.",
    "region_constraints": "Executable genomic, cDNA, exon, or splice-relative targeting regions.",
    "run_splice_eval": "Whether the design branch requires model-based splice-effect evaluation. Explicit false excludes these predictions while preserving biological intent, target identity, reference verification and sequence design.",
    "run_splice_router": "Whether the design branch requires splice-route selection.",
    "site_direction_hints": "User-supported directional hints for splice sites.",
    "source_attribution": "Sources that the user requires the design or answer to cite.",
    "species": "Requested organism for the design.",
    "species_targets": "Structured organisms included in a multi-species request.",
    "splice_isoform_objectives": "Desired abundance or exon effect for each requested isoform objective.",
    "target_context": "Tissue, cell type, disease model, or explicitly broad biological context.",
    "target_region": "User-described biological region to target.",
    "target_scope": "Whether targeting is isoform-specific or gene-wide.",
    "transcript_lock": "A design reference chosen by the user. A transcript prefix in variant notation alone supplies variant coordinates.",
    "transcript_policy": "Whether transcript selection is user-locked or delegated to the platform.",
    "aggregate_class": "Typed membership definition for a group of isoforms. A reference accession locates the defining feature and must not replace the group with one transcript.",
    "chrom": "Chromosome or contig for a genomic target.",
    "coordinate_convention": "Coordinate indexing and interval-boundary convention supplied by the user or source.",
    "coordinate_space": "Whether target coordinates are genomic or transcript cDNA coordinates.",
    "desired_abundance": "Requested increase or decrease in an isoform's abundance.",
    "desired_delta": "Requested increase or decrease produced by a design program or evaluated target.",
    "desired_effect": "Exon outcome the ASOs should promote: inclusion or skipping. Reducing exon skipping means promoting inclusion.",
    "end": "End coordinate or relative endpoint for a target.",
    "execution_policy": "Whether a design program is primary or fallback and the canonical condition that activates it.",
    "exon_label": "One requested exon label or number.",
    "exon_index": "Explicit one-based transcript annotation exon ordinal, distinct from biological exon nomenclature.",
    "exon_labels": "Multiple requested exon labels or numbers.",
    "exon_numbering_transcript_id": "Transcript whose exon numbering defines the requested exon label.",
    "gc_content": "Canonical lower and upper GC-fraction bounds.",
    "genome_build": "Reference genome assembly for genomic coordinates.",
    "homopolymers": "Canonical limits on repeated identical bases or forbidden repeated sequences.",
    "intervals_bed0_half_open": "Normalized zero-based, half-open genomic intervals.",
    "isoform_label": "User-supplied isoform name when no stable transcript identifier was supplied.",
    "label": "Human-readable label for a program, target, interval, or constraint.",
    "length": "Explicit requested ASO length in nucleotides.",
    "max_binding_sites": "Maximum allowed number of genomic binding or mapping sites.",
    "modality": "Canonical ASO modality: steric or gapmer.",
    "notes": "Non-executable user-supported context that does not replace structured fields.",
    "objective": "Concise biological objective for one design program.",
    "objective_scope": "Whether an isoform objective applies to a transcript, named isoform, aggregate class, or default exon context.",
    "objective_type": "Canonical role of an evaluation target: identity_anchor, primary_outcome, route_target, or monitoring_safeguard.",
    "operator": "Ordered combination of per-candidate constraint matches: union/include is OR, intersect is AND, exclude is AND NOT. This does not merge source intervals before testing overlap. Rows within a constraint are alternative locations.",
    "position": "Single site position supplied for a target.",
    "preservation_target_type": "Whether a protected biological entity is a gene, isoform, or transcript.",
    "program_id": "Stable platform-generated identifier for one design branch within the request; it is not a user-supplied biological fact.",
    "rationale": "User-supported rationale for an isoform objective.",
    "reference_accession": "Reference defining exon context. For a junction_changes product this is the unchanged parent template; the product has its own isoform_label.",
    "junction_changes": "Typed junction coordinates defining a modified product on its parent reference.",
    "reference_transcript_id": "Transcript used to interpret a relative or exon-numbered region.",
    "role": "Whether an isoform is beneficial, pathogenic, or contextual.",
    "rows": "Explicit tabular region rows preserved from a supplied artifact or request.",
    "score": "User-supplied score attached to a region or interval.",
    "site_context": "User-described local context around a requested site.",
    "site_kind": "Requested splice-site kind: acceptor, donor, or both.",
    "source": "Name or identifier of the source defining a region constraint.",
    "source_type": "Canonical kind of evidence or coordinates defining a region constraint.",
    "splice_relative_window": "Window expressed relative to a splice acceptor or donor.",
    "start": "Start coordinate or relative endpoint for a target.",
    "strand": "Reference strand for a genomic target.",
    "target_type": "Canonical biological entity whose direction is specified. Splice acceptor/donor/junction/site targets use transcript_id to locate a feature; transcript/isoform targets refer to abundance of that RNA outcome. Resolve descriptive categories semantically to the enum and keep the description in label. Use other only for an entity outside the supported categories, not for an unresolved choice between them.",
    "targeting_policy": "Requested targeting policy for one design program.",
    "transcript_id": "Explicitly supplied stable transcript identifier at a program, target, or constraint.",
}


def _canonical_object_schema(
    fields: Any,
    field_schemas: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    schemas = CANONICAL_GOAL_FIELD_SCHEMAS if field_schemas is None else field_schemas
    missing = sorted(str(field) for field in fields if str(field) not in schemas)
    if missing:
        raise ValueError(f"canonical fields lack schemas: {', '.join(missing)}")
    return {
        "type": "object",
        "properties": {
            str(field): deepcopy(schemas[str(field)]) for field in sorted(fields)
        },
        "additionalProperties": False,
    }


def canonical_structured_goal_schema() -> Dict[str, Any]:
    """Return the strict schema shared by model output and runtime validation."""

    scalar_fields = CANONICAL_STRUCTURED_GOAL_FIELDS.difference(
        CANONICAL_GOAL_COLLECTION_FIELDS
    )
    properties = _canonical_object_schema(scalar_fields)["properties"]
    for collection, fields in CANONICAL_GOAL_COLLECTION_FIELDS.items():
        item_schema = _canonical_object_schema(fields)
        required_fields = CANONICAL_GOAL_COLLECTION_REQUIRED_FIELDS.get(
            collection,
            frozenset(),
        )
        if required_fields:
            item_schema["required"] = sorted(required_fields)
        properties[collection] = {
            "type": "array",
            "items": item_schema,
        }
        if collection == "design_programs":
            properties[collection]["minItems"] = 1
    return {
        "type": "object",
        "properties": properties,
        "required": ["design_programs"],
        "additionalProperties": False,
    }


def canonical_task_context_schema() -> Dict[str, Any]:
    """Return the strict schema for task-local request context."""

    context_schemas = deepcopy(CANONICAL_TASK_CONTEXT_FIELD_SCHEMAS)
    context_schemas["evaluation_targets"] = {
        "type": "array",
        "items": _canonical_object_schema(
            CANONICAL_GOAL_COLLECTION_FIELDS["evaluation_targets"]
        ),
    }
    context_schemas["structured_goal"] = canonical_structured_goal_schema()
    schema = _canonical_object_schema(
        CANONICAL_TASK_CONTEXT_FIELDS,
        context_schemas,
    )
    schema["properties"]["structured_goal"] = canonical_structured_goal_schema()
    return schema


def _unique_patch_value_schema(
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    candidates = [deepcopy(candidate) for candidate in candidates]
    unique: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or not candidate:
            continue
        digest = repr(candidate)
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(candidate)
    return {"anyOf": unique}


def canonical_goal_patch_value_schema() -> Dict[str, Any]:
    """Return the exact value union accepted by structured-goal patches."""

    candidates: List[Dict[str, Any]] = [
        {"type": "string"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
    ]
    candidates.extend(
        deepcopy(schema)
        for field, schema in CANONICAL_GOAL_FIELD_SCHEMAS.items()
        if field not in CANONICAL_GOAL_COLLECTION_FIELDS
    )
    for fields in CANONICAL_GOAL_COLLECTION_FIELDS.values():
        item_schema = _canonical_object_schema(fields)
        candidates.extend(
            [item_schema, {"type": "array", "items": deepcopy(item_schema)}]
        )
    return _unique_patch_value_schema(candidates)


def canonical_patch_value_schema() -> Dict[str, Any]:
    """Return the union accepted across goal and non-design context patches."""

    candidates = list(canonical_goal_patch_value_schema()["anyOf"])
    candidates.extend(
        deepcopy(schema)
        for field, schema in CANONICAL_TASK_CONTEXT_FIELD_SCHEMAS.items()
        if field != "evaluation_targets"
    )
    return _unique_patch_value_schema(candidates)


def _registry_schema_summary(schema: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: deepcopy(schema[key])
        for key in ("type", "enum", "const", "minimum", "maximum")
        if key in schema
    }


def canonical_goal_field_registry() -> List[Dict[str, Any]]:
    """Return semantic, machine-readable canonical destination metadata."""

    entries: List[Dict[str, Any]] = []

    def _walk(schema: Dict[str, Any], path: str, scope: str) -> None:
        properties = schema.get("properties")
        if not isinstance(properties, dict):
            return
        for field in sorted(properties):
            field_schema = properties[field]
            if not isinstance(field_schema, dict):
                continue
            field_path = f"{path}.{field}"
            entries.append(
                {
                    "path_pattern": field_path,
                    "semantic_role": CANONICAL_GOAL_FIELD_SEMANTICS.get(
                        field,
                        f"Canonical {field.replace('_', ' ')} value in this scope.",
                    ),
                    "applies_to": scope,
                    "schema": _registry_schema_summary(field_schema),
                    "incompatible_with": [],
                }
            )
            if field_schema.get("type") == "object":
                _walk(field_schema, field_path, scope)
            elif field_schema.get("type") == "array" and isinstance(
                field_schema.get("items"), dict
            ):
                _walk(field_schema["items"], f"{field_path}[*]", field)

    _walk(
        canonical_structured_goal_schema(),
        "context.structured_goal",
        "structured_goal",
    )
    return entries


def canonical_task_context_field_registry() -> List[Dict[str, Any]]:
    """Return semantic metadata for exact task-context destinations."""

    schema = canonical_task_context_schema()
    properties = schema.get("properties") if isinstance(schema, dict) else {}
    return [
        {
            "path_pattern": f"tasks[*].context.{field}",
            "semantic_role": CANONICAL_TASK_CONTEXT_FIELD_SEMANTICS.get(
                field,
                f"Canonical {field.replace('_', ' ')} value for one task.",
            ),
            "applies_to": "task_context",
            "schema": _registry_schema_summary(properties.get(field) or {}),
            "incompatible_with": [],
        }
        for field in sorted(CANONICAL_TASK_CONTEXT_FIELDS)
    ]


def canonical_goal_destination_catalog() -> Dict[str, List[str]]:
    """Return compact, schema-derived legal object fields by canonical path."""

    catalog: Dict[str, List[str]] = {}

    def _walk(node: Dict[str, Any], path: str) -> None:
        if not isinstance(node, dict):
            return
        if node.get("type") != "object":
            return
        properties = node.get("properties")
        if not isinstance(properties, dict):
            return
        catalog[path] = sorted(str(field) for field in properties)
        for field, nested in properties.items():
            if not isinstance(nested, dict):
                continue
            nested_path = f"{path}.{field}"
            if nested.get("type") == "object":
                _walk(nested, nested_path)
                continue
            if nested.get("type") == "array" and isinstance(
                nested.get("items"),
                dict,
            ):
                _walk(nested["items"], f"{nested_path}[*]")

    _walk(canonical_structured_goal_schema(), "context.structured_goal")
    return catalog


def canonical_goal_requirement_catalog() -> Dict[str, List[str]]:
    """Return schema-derived required child fields for every goal object path."""

    catalog: Dict[str, List[str]] = {}

    def _walk(node: Dict[str, Any], path: str) -> None:
        if not isinstance(node, dict) or node.get("type") != "object":
            return
        properties = node.get("properties")
        if not isinstance(properties, dict):
            return
        catalog[path] = sorted(str(field) for field in node.get("required", []))
        for field, nested in properties.items():
            if not isinstance(nested, dict):
                continue
            nested_path = f"{path}.{field}"
            if nested.get("type") == "object":
                _walk(nested, nested_path)
            elif nested.get("type") == "array" and isinstance(
                nested.get("items"), dict
            ):
                _walk(nested["items"], f"{nested_path}[*]")

    _walk(canonical_structured_goal_schema(), "context.structured_goal")
    return catalog


CANONICAL_TARGET_CONTEXT_INSTRUCTIONS = (
    "- Every design_new_asos task requires target_context for execution: a supplied tissue, cell type, disease/model context, or a user-delegated computational baseline. The sparse construction schema may omit it while clarification is pending. A missing biological context is not a public-reference fact and must not be silently invented.\n"
    "- Interpret context permission in the scope of the user's request and the question they answered. An explicit instruction to choose reasonable defaults, use your judgment, or proceed without additional context preferences in reply to a tissue/model question delegates a broad computational baseline. The user need not repeat a particular phrase such as 'broad baseline'. Record general baseline for the supported organism, identify it as a user-delegated design assumption, and do not ask the same context question again. This records permission, not knowledge of an experimental tissue or patient.\n"
    "- Preserve every more specific tissue/model requirement or restriction. Default permission for another field does not authorize changing context; inability to supply information is not permission. Never use context-default delegation to invent a missing patient variant, custom reference, assay measurement, target identity, or biological result. If neither a context nor applicable delegation exists, ask once for context or permission to use a broad baseline.\n"
)


CANONICAL_CLARIFICATION_BOUNDARY_INSTRUCTIONS = (
    "Clarification boundary contract:\n"
    "- Public gene, transcript, sequence, and standard annotation facts belong to authoritative source resolution and must not be shifted to the user.\n"
    + CANONICAL_TARGET_CONTEXT_INSTRUCTIONS
    +
    "- A source cited to substantiate a clarification answer is authoritative only within that paired question-and-answer scope. It is provenance for the answer, not an additional user request. Never import unrelated objectives, identifiers, directions, constraints, or deliverables from clarification source evidence.\n"
    "- A named public isoform or transcript product remains a public-reference resolution target even when it is disease-associated or produced by alternative, cryptic, or noncanonical splicing. Its label is sufficient to begin source resolution unless the request says the target is private, custom, unannotated, allele-specific, or rejects the standard public mapping. Do not require the user to supply its mutation, transcript ID, sequence, or coordinates merely because the mechanism is noncanonical.\n"
    "- A user-defined, private, unannotated, cryptic, or otherwise nonstandard target feature is not safely resolvable from a partial label. When execution depends on its exact identity and the request supplies neither an exact genomic interval with strand nor an explicit mapping to a standard annotated feature, request that user-specific identity once. Never infer the mapping from a numeric fragment or a similarly named public feature.\n"
    "- A transcript exon ordinal is standard only when the user supplies an unqualified integer ordinal. A qualified exon label is not made resolvable merely by also supplying a transcript identifier; require its exact interval and strand or an explicit mapping to a standard annotated exon.\n"
    "- When a request explicitly rejects the authoritative feature or coordinate that its otherwise standard label resolves to, that rejection removes the standard mapping. If the request does not identify the intended replacement by an exact interval with strand or an explicit standard-feature mapping, ask once for target_feature_mapping_missing; do not guess which alternative feature the user intended.\n"
    "- Genomic intervals from different genome assemblies cannot be combined in one coordinate-space operation without an explicit target genome build or user-approved normalization policy. Ask once for that user-specific choice rather than silently merging or lifting coordinates.\n"
    "- For an RNA target whose gene or transcript identity is supplied, transcribed strand is an authoritative public-annotation fact. Do not ask the user for strand unless the requested target is genuinely independent of that resolvable transcription context or the supplied evidence explicitly conflicts.\n"
    "- Do not infer a candidate-count impossibility from target-interval length alone. any_overlap permits an oligo to extend beyond the constrained feature, whereas full_containment does not; sequence materialization and ranking determine the available unique candidates. Ask about count feasibility only when the explicit overlap semantics and executable search space establish a real user choice that no declared platform policy can handle.\n"
    "- Collect every independent user-specific execution blocker visible in the current evidence in one clarification round. Do not ask for optional metadata or platform-defaultable settings.\n"
)


def canonical_resolution_capability_catalog() -> List[Dict[str, str]]:
    """Declare source/default capabilities shared by clarification reviewers."""

    return [
        {
            "capability": "public_gene_and_transcript_resolution",
            "scope": "Canonical public gene, transcript, sequence, annotation, and coordinate lookup.",
        },
        {
            "capability": "public_named_isoform_resolution",
            "scope": (
                "Named public isoform and transcript-product labels can be mapped "
                "through configured transcript annotation and source-backed lookup, "
                "including disease-associated alternative or cryptic splice products."
            ),
        },
        {
            "capability": "public_binding_source_resolution",
            "scope": "Canonical RBP/CLIP and miRNA target-source requests represented in the structured goal.",
        },
        {
            "capability": "pipeline_defaults",
            "scope": "Unspecified execution settings for which the platform has an explicit default policy.",
        },
        {
            "capability": "splice_relative_window_overlap_default",
            "scope": (
                "An exact splice-relative ASO tiling window defaults to full "
                "containment when the window itself is targeted, or any overlap "
                "when the window represents a separately named embedded feature; "
                "an explicit supported user policy overrides it."
            ),
        },
    ]


REGION_CONSTRAINT_SCOPE_INSTRUCTIONS = (
    "Region-constraint scope follows execution: top-level region_constraints are inherited by every design program, "
    "then that program's local region_constraints are appended and the ordered union/intersect/exclude predicates are evaluated. "
    "The top-level list is not an inventory of mentioned features, a summary of the primary program, or defaults replaced by local lists. "
    "Put a branch/role-specific coverage or exclusion rule only in that branch's program; put a shared outer window at top level only "
    "when the request applies it to every program. Keep annotation-only features as context or evaluation targets. "
    "Audit the effective inherited-plus-local policy for each program against the request, including whether a global overlap rule "
    "silently excludes a zero-overlap target that a local maximum-overlap rule permits, or a local union broadens a shared restriction. "
    "Do not infer scope from repeated coordinates, labels or a plausible biological relationship. Preserve genuinely shared filters "
    "and legitimate alternatives; correct model-authored scope errors through evidence-bound patches, not user clarification.\n"
    + _MINIMUM_OVERLAP_SEMANTICS + " "
    "Keep an upper overlap bound separate from any required covered feature or lower overlap bound. "
    "Check the resulting Boolean predicate at zero overlap and at the requested bound and its adjacent integers. "
    "An instruction not to cover an entire feature negates contains_feature; it does not necessarily forbid partial overlap.\n"
)


CANONICAL_DESIGN_GOAL_INSTRUCTIONS = (
    CANONICAL_CLARIFICATION_BOUNDARY_INSTRUCTIONS
    + COORDINATE_ORIGIN_INSTRUCTIONS
    + REGION_CONSTRAINT_SCOPE_INSTRUCTIONS
    + "Canonical executable design-goal contract:\n"
    "- desired_effect is the exon outcome the ASOs should promote. Reducing exon skipping requires desired_effect='inclusion' and desired_delta='increase' for an exon-level program; increasing exon skipping requires desired_effect='skipping' and desired_delta='decrease'. Interpret the complete requested change before selecting enums, including reductions of an undesired event.\n"
    "- A single ASO set can have several simultaneous outcomes. Keep those outcomes together in one design program with separate evaluation_targets. Favoring one splice product while reducing another can describe a joint objective for the same molecules. Create additional programs for independently requested interventions or executable variants.\n"
    "- Explicit ordered role selection belongs in candidate_role_selection: roles in the user's processing order, each with role_id (the user's role name), program_id (its scoped design branch), count, and ordered individual criteria. Preserve the requested reuse_policy (distinct_sequences, distinct_molecules, or allow_shared_molecules). A role's GC distance, homopolymer and coordinate tuple ranks individual eligible candidates; it is not a joint-panel aggregate. Keep eligibility in that role's program and the full library in its analysis/export scope. Do not assign the global panel count to every role, let an enumeration program fill a selection role, or leave the role algorithm only in prose.\n"
    "- When an ASO must cover an annotated start codon or satisfy a coding-sequence boundary, use a region constraint with source_type='transcript_feature', feature_name='start_codon' or 'cds', and reference_transcript_id when supplied. The platform resolves annotation coordinates; do not invent absolute rows or assume the start codon occupies transcript bases 1-3. Preserve the requested overlap relation. Constraints that must all hold use intersect, including features on different explicitly requested transcripts. A shared panel stores every required transcript in its program transcript_ids.\n"
    "- chemistry_policy is a permission decision, not a record of whether the user named a chemical formula. select authorizes platform selection and is the meaning of delegated/default chemistry. leave_unspecified prohibits selecting modifications, backbone and synthesis platform and is used only when the user deliberately defers that choice. If the user simply omits chemistry, omit the policy so ordinary platform selection remains available. Preserve an explicit chemical formula separately in chemistry. Scope different policies to their own programs.\n"
    "- Treat the user request and recorded clarification answers as evidence. Preserve every explicitly supplied design fact. Do not use biological background knowledge to invent a gene, species, transcript, isoform, exon, coordinate, route, direction, length, chemistry, or target context. The species field contains only an organism supported by request or clarification evidence, or an organism established from an explicit identifier by an authoritative source; never store a lookup instruction, uncertainty note, or resolution plan in species. Omit unresolved species during intake and let authoritative resolution supply it instead of encoding how to find it as though it were an organism.\n"
    "- Every design task must store its authoritative goal at context.structured_goal. Do not leave executable facts only in the task label, request summary, assumptions, or prose.\n"
    "- Explicit mature-transcript windows use coordinate_space='cdna' and an exact reference transcript. Executable windows belong in region_constraints with BED0 half-open bounds; use operator='intersect' when a second required feature must also be satisfied. A required covered feature uses contains_feature; a minimum partial overlap uses any_overlap plus integer minimum_overlap_bp, never a newly invented overlap enum. Program-local start/end windows must carry coordinate_space and coordinate_convention ('bed0_half_open' or 'one_based_inclusive'); absolute endpoints are not flanks. Keep an outer allowed window and a required covered feature as separate constraints.\n"
    "- An available source may supply values without making every value a requested execution constraint. Create an optional canonical object or collection only when request or clarification evidence requires its semantics. If that optional structure has required children whose values are unsupported, omit the structure instead of asking the user to complete model-authored state.\n"
    "- context.structured_goal.design_programs is required and contains one object per requested design branch or route. Each object uses program_id, label, modality, intent, and objective. Add desired_delta when the evidence defines a biological direction.\n"
    "- design_programs[*].program_id is a platform-generated structural identifier. Generate a concise, non-empty identifier that is unique within the goal and stable for the branch semantics. It does not require a literal in user evidence, and the user must never be asked to supply or approve it.\n"
    "- A design program represents a distinct intervention branch, modality, objective, control-flow role, targeting policy, or executable variant required to preserve a finite user-specified parameter domain; it does not represent each site or interval. Multiple sites served by the same branch remain one design program and are represented as distinct evaluation_targets and region-constraint rows.\n"
    "- When the request makes one design program conditional on another program failing, encode that control flow at design_programs[*].execution_policy. Use {role:'primary', activation_condition:'always'} for the primary program and {role:'fallback', activation_condition:'no_viable_primary_routes'} for the dormant fallback. Do not leave program priority or activation only in a label, objective, note, or invented field. Omit execution_policy when the user did not define primary/fallback control flow.\n"
    "- design_programs[*].modality must be exactly 'steric' or 'gapmer'. design_programs[*].intent must be exactly 'knockdown', 'splice_modulation', or 'binding'. Use 'knockdown' when the requested end result is lower total gene or RNA output, including a splice-mediated route; use 'splice_modulation' when altered exon inclusion or isoform balance is itself the requested end result; use 'binding' for a non-splicing steric blockade. Translating explicit request language into these schema enums is normalization, not invention.\n"
    "- Use design_programs[*].desired_delta, with exactly 'increase' or 'decrease', for the requested biological direction of that program. It is required for knockdown and splice-modulation programs, whose requested mechanism determines a direction, and for a binding program only when the user states a downstream biological direction. A non-splicing binding-site blockade remains executable without an abundance-direction claim; omit desired_delta rather than inventing one or asking the user. When desired_effect='skipping', a design program's desired_delta must be 'decrease'; when desired_effect='inclusion', it must be 'increase'. Apply that pairing to an evaluation target only when its identity is the exon and desired_delta therefore describes exon usage. A transcript, isoform, transcript-cohort, or isoform-cohort evaluation target uses desired_delta for the abundance of that identified outcome, independently of the structural splice event that produces it. For splice_isoform_objectives, desired_abundance likewise describes the abundance of the identified isoform or transcript and is independent of the structural splice event: an exon-skipped isoform may be requested to increase, and an exon-included isoform may be requested to decrease. Only a default_exon_context objective, which has no identified isoform abundance of its own, pairs desired_effect='skipping' with desired_abundance='decrease' and desired_effect='inclusion' with desired_abundance='increase'. These outcome fields are distinct from the downstream router's site-action direction. When the request defines separate directional routes, every route must have its own desired_delta. Do not encode a supported direction only in objective, route_goal, route_label, notes, safeguards, or a key named direction.\n"
    "- When the user explicitly gives one oligo length, store it as the positive integer design_programs[*].length on every affected program. When the user gives a finite set or bounded inclusive integer range of allowed oligo lengths, exhaustively create otherwise-equivalent program variants so every allowed integer appears exactly once at design_programs[*].length for each affected branch. Give every variant a unique program_id. Do not choose a preferred or default member, omit an allowed member, or encode the domain only inside chemistry, a label, objective, note, or assumption. Omit length when the user did not specify it.\n"
    "- Separate complete-library coverage from selected-panel cardinality. A request to retain every tiled or supplied row, including failed candidates, defines an enumeration/reporting obligation, not a requirement that every row pass selection. If the request also nominates a smaller selected subset, candidate_minimum, candidate_limit, and any independently requested per-site counts describe only that eligible subset. Preserve the full-library obligation, original source inputs, all-row metrics, and failed-selection annotations for the analysis/export tasks; never replace the complete library with the filtered selected panel. Do not infer per-site counts merely because the library targets one site or contains many windows.\n"
    "- Preserve requested candidate counts without aggregation. For an inclusive global count range, set candidate_minimum to its lower bound and top-level candidate_limit to its upper bound; a finite panel range cannot have a null candidate_limit. For an exact global count, set both fields to that count. Use top-level candidate_limit only for a maximum that applies to the complete design task. When the request says a count applies independently to each site, window, or route, store that exact number at top-level candidate_limit_per_site. Never multiply a per-unit count by the number of branches, convert it into an overall total, or leave it only on program-local candidate_limit fields. For an exact per-unit count, also store that number at min_asos_per_site. For a minimum-only count, set min_asos_per_site without inventing an upper bound. Distinguish the count of molecules from oligo length and tiling/search-row counts.\n"
    "- Put each target fact in the object whose scope the evidence supports. Global biological outcomes belong in evaluation_targets and splice_isoform_objectives. Put a target identity on a design program only when the evidence explicitly assigns that identity to that intervention branch; never distribute global outcome identities across parallel programs merely because their counts match. Use exon_label for a numeric exon, site_kind for acceptor/donor/both, transcript_id for an explicitly supplied transcript identifier in that object's scope, isoform_label for a user-supplied isoform description without an identifier, and desired_delta for direction. Do not leave target identity only in prose.\n"
    "- Preserve every file-defined isoform outcome as an isoform objective and primary_outcome target with its own isoform_label and artifact_ref_path containing the exact declared input path. Listing that file only in artifact_refs is insufficient. Do not assign the file to a different named isoform. Its genetic-background role is a separate choice; clarify that role when unresolved.\n"
    "- transcript_id holds one accession. A program targeting a transcript cohort stores its members in transcript_ids, never a comma-joined singular ID. Distinct requested isoform directions remain in splice_isoform_objectives; shared knockdown and splice switching are separate programs with their own mechanisms. Exact per-site or per-panel counts set both candidate_limit_per_site and min_asos_per_site.\n"
    "- When the request assigns a named isoform or transcript to a particular intervention route, store that identity on the route_target evaluation target, the corresponding design program, and a corresponding splice_isoform_objectives item. Use design_programs[*].isoform_label or design_programs[*].transcript_id; a name present only in the program label or objective is not executable route scope. The splice objective must use the same typed identity, objective_scope='specific_isoform' or 'specific_transcript' as appropriate, and the evidence-supported desired_abundance. Never downgrade a named isoform-abundance route to default_exon_context. A transcript supplied only to locate an exon or splice junction is a reference identity, not an isoform-abundance outcome: preserve it on transcript_lock and the program, use an exon evaluation target and default_exon_context for the structural splice objective, and do not alternate that objective between default_exon_context and specific_transcript during repair. Do not add an identity to a program when the evidence states only a global outcome.\n"
    "- " + EVALUATION_TARGET_ROLE_INSTRUCTIONS + "\n"
    "- When the user asks to spare, preserve, protect, or avoid changing a named gene, transcript, or isoform, add one preservation_targets item per protected entity. Set action='preserve', set preservation_target_type to exactly 'gene', 'transcript', or 'isoform', and store its identity in gene_symbol, transcript_id, or isoform_label. Do not represent a preservation constraint as increase/decrease, and do not leave it only in objective, label, notes, assumptions, or request prose.\n"
    "- Keep the accession and version in a variant description with patient_variant. The coordinate reference alone cannot identify an altered RNA product or lock its design transcript. Use independent evidence to assign that accession to a program, evaluation target, isoform objective or transcript_lock. Use kind=reference_accession for RefSeq and explicit_id for Ensembl.\n"
    "- Use patient_variant for a user-supplied variant that defines the patient, disease, or target sequence context, whether or not the requested ASO must discriminate between alleles. Preserve the supplied notation without inventing an accession; downstream authoritative resolution qualifies a bare or gene-qualified cDNA coordinate against an explicit reference accession when available or a source-backed canonical transcript otherwise. The presence of patient_variant alone does not imply allele-specific targeting. Add constraints.allele_specific only when request or clarification evidence explicitly requires selecting a target allele while avoiding a non-target allele; in that case, preserve target_allele, non_target_allele, and require_variant_overlap there.\n"
    "- Treat exon_label, exon_labels, and requested_exon_label as request-nomenclature fields. Preserve the exact biological label or ordered labels stated by the user; they are not storage for a resolver's structural transcript-exon index. Public annotation, declared artifacts, and resolved coordinates may map a requested label to a different internal exon index for execution, but they must not renumber the request-facing fields. Keep the requested label in the canonical goal and let explicit target coordinates or downstream resolution metadata carry the structural mapping. Change request nomenclature only when the user request or a later user clarification explicitly supplies the replacement label.\n"
    "- When the user clarifies a physical exon, preserve the original exon_label. Record an explicitly confirmed transcript-order number as exon_index in the relevant program, evaluation target, region constraint or aggregate_class, together with its reference transcript. A biological exon number alone never supplies exon_index. For a complete genomic exon interval, use explicit_splice_targets with exon_label, reference_transcript_id, chrom, start, end and genome_build. Binding windows remain region_constraints. If a requested feature remains unresolved after public lookup, ask the user to identify its physical exon before design or recommendation; never choose an annotation-order fallback.\n"
    "- For either gapmer or steric programs, distinguish isoform identity from required ASO binding location. An exon-included or exon-skipped description identifies an isoform outcome; it does not require binding within that exon or the same ordinal on another transcript. Preserve the typed isoform/transcript outcome and use targeting_policy='default_exploratory' unless the user separately requires a binding region. For an explicit exon, feature, interval or junction binding requirement, use targeting_policy='explicit_user_region' and preserve its typed location/constraints. Do not manufacture exon-body containment from an isoform name.\n"
    "- A requested splice product defined by an alternative acceptor or donor has its own specific_isoform objective with isoform_label, reference_accession for the parent template, and junction_changes for the changed boundaries. Preserve genomic motif intervals as coordinate_role='splice_dinucleotide' with start/end and the supplied coordinate_convention; preserve an explicitly supplied exon-edge base as coordinate_role='exon_boundary' with position. Omit junction_changes[*].strand when the user has not supplied it: the host resolves orientation from the verified parent reference, checks any supplied strand against it, converts motif coordinates to exonic boundaries, and derives the complete exon span. Transcript strand does not require an intake clarification or source-retrieval step. Do not assign the parent transcript_id to this product or resolve the product to an unchanged public transcript. Bind a program for that product through its isoform_label; keep the parent on transcript_lock. An aggregate exon-included/excluded class remains aggregate_class even when a transcript_id locates its exon.\n"
    "- An exon-to-exon junction named by its two endpoint exons must preserve both ordered exon labels at design_programs[*].exon_labels and as distinct evaluation_targets items with numeric exon_label values. Never collapse a junction pair into one endpoint or encode the pair as a compound exon_label string.\n"
    "- Copy explicitly supplied gene, species, and target context into the structured goal. Every design_new_asos task requires target_context for runtime execution even though the sparse construction schema permits it to be absent while clarification is pending. Apply the shared target-context permission contract: copy supplied context or materialize an explicitly delegated computational baseline in every affected structured goal. Do not leave that resolved permission only in assumptions, and do not request it again. If neither context nor applicable delegation is supplied, preserve one context clarification. When the user explicitly locks a transcript as the design reference, store it as transcript_policy='user_locked' and transcript_lock={value: the supplied identifier, source: 'user_request'}, and also put transcript_id on each program and evaluation target to which the evidence assigns that lock. If the supplied transcript identifier includes an explicit numeric version, also store that integer at transcript_lock.version; never leave an explicitly supplied version only in prose. Naming transcripts as biological outcomes does not by itself lock or assign a design-reference transcript. Do not create a top-level transcript_id key.\n"
    "- For a coupled multi-species design, species is one anchor organism used for primary reference resolution, while species_targets and cross_species_requirement.species preserve the complete requested organism set. The anchor must be one member of that set. Never concatenate, join, or invent a composite species name. Do not split a coupled conservation objective into separate tasks merely to represent its organisms.\n"
    "- Distinguish missing user intent from source-resolvable execution facts. When the request supplies a biological target and organism plus a reference-selection policy or resolvable scope, preserve that scope and let downstream authoritative resolution obtain the accession, annotation, sequence, and coordinates. Use transcript_policy='agent_choice' when the evidence delegates reference selection. Do not ask the user to provide public-reference identifiers, sequences, or coordinates merely because they are absent from request evidence. Clarify only when a material user-specific choice remains ambiguous or no supplied identity can be resolved.\n"
    "- Use isoform_scope_source='user_specified' when the isoform scope is explicitly supplied by the user, 'resolver_inferred' when it comes from transcript resolution, and 'default_exon_splice_context' for an exon splice objective without a separately stated isoform-abundance outcome, including when the exon is located using a user-specified reference transcript. Use no other value and omit this optional field when its provenance is unsupported.\n"
    "- For knockdown or preservation of all transcripts containing or excluding an exon, use objective_scope='aggregate_class' and aggregate_class={basis:'exon_presence', exon_label:<requested name>, presence:'included'|'excluded'}. This applies to gapmers as well as splice designs. Preserve the class through transcript clarification: an accession supplied to identify its exon is only the numbering reference, never a substitute specific_transcript or specific_isoform objective. Do not infer class membership from a biological nickname. Keep unknown membership explicit until the defining feature is verified.\n"
    "- Canonical biological genomic coordinates in evaluation_targets, explicit_splice_targets, and design_program target fields are one-based and inclusive, matching genomic coordinates presented in ordinary user requests and transcript annotations. Preserve the supplied biological start and end there. BED conversion is scoped only to region_constraints[*].intervals_bed0_half_open: for a one-based inclusive interval [s,e], that row is [s-1,e). Never copy a BED0 start back into a biological target object. The synthesis pass and every semantic audit pass must treat a one-base start discrepancy between these representations as a contract error and repair the biological target from request evidence.\n"
    "- explicit_splice_targets describes complete exon spans: its boundaries can replace or insert an exon in a constructed transcript model. Omit it for ordinary annotated splice-site targeting unless the evidence explicitly supplies the complete exon span. Keep annotated exon/site identity in evaluation_targets and ASO enumeration windows, junction flanks, and required overlap footprints in region_constraints. A window around an exon boundary is not the exon itself; never copy such a window into explicit_splice_targets or classify it as target_type='exon'. Preserve each interval's stated role in synthesis and every semantic audit.\n"
    "- For explicitly supplied genomic intervals, preserve one labeled entry per interval in evaluation_targets. Coordinates in a source describe target identity or context; they do not by themselves prove that the user requested an executable overlap filter. Create a region_constraints entry only when request or clarification evidence explicitly makes the interval an execution constraint and supports the entry's required overlap semantics. For an exact splice_relative_window requested for ASO tiling, the declared platform default is full_containment when the window itself is the target and any_overlap when the window represents a separately named embedded feature; an explicit supported user policy always overrides that default. When an explicit genomic-row constraint is supported, use source_type='explicit_rows', coordinate_space='genomic', and intervals_bed0_half_open containing the corresponding converted chrom/start/end/strand rows; preserve an explicitly supplied genome build, coordinate convention, aso_overlap_requirement, and minimum_overlap_bp. Otherwise omit the optional region_constraints entry while retaining the interval as target identity/context. Do not put chrom, strand, genome-build, overlap, or GC aliases inside design_programs.\n"
    "- For source coordinates on different assemblies, preserve each original genome_build and coordinate convention on its region constraint/interval. Clarify conversion permission AND ambiguous coordinate conventions together. If user evidence authorizes validated conversion, set allow_coordinate_conversion=true on the relevant region_constraints; keep original-build coordinates there and let the native materializer perform evidenced conversion to the installed reference. Never invent converted coordinates, keep asking an already answered conversion question, or remove the original build labels. If source intervals were explicitly BED0, retain their original starts in intervals_bed0_half_open and express their one-based biological identities as start+1/end in evaluation_targets. Conversion admission is not proof that mapping succeeded; report each conversion result and original interval.\n"
    "- Preserve the direction of containment: full_containment means the complete ASO lies INSIDE a target interval. contains_feature means the complete target feature lies INSIDE the ASO. To require junction crossing with at least U bases before and D bases after an acceptor boundary, use a splice_relative_window from -U to D-1 with contains_feature; for a donor use 1-U to D because offset zero is the last exonic base. Both offset conventions follow transcript orientation on either genomic strand. Create separate acceptor and donor constraints with operator=union when either junction is allowed; a whole-exon any_overlap constraint does not encode junction crossing. Never encode the required covered core as full_containment.\n"
    "- region_constraints, aso_overlap_requirement, and minimum_overlap_bp are direct children of context.structured_goal, never children of constraints. constraints contains only gc_content, homopolymers, and max_binding_sites. Represent GC bounds at constraints.gc_content with min, max, min_inclusive, and max_inclusive; use fractional values from 0 through 1. Keep an explicitly supplied oligo length on each affected design program.\n"
    "- Preserve an explicit off-target substitution search budget at context.num_mismatches for evaluation/comparison tasks and context.structured_goal.num_mismatches for design tasks. A request for exact plus one-mismatch evidence has budget 1, including separate exact evidence. Zero means exact-only. When near-perfect off-target hits are requested without a numeric budget, leave num_mismatches unset for the native search default. Exact conservation between target species belongs in cross_species_requirement and must never supply an off-target budget of zero. This is independent of max_binding_sites and any filtering threshold. Do not silently lower an unsupported request.\n"
    "- For supplied-ASO evaluation/comparison, represent an explicit exclusion of new genome-wide or transcriptome-wide off-target screening as context.off_target_screening='disabled'. An explicit request to perform that screening can use 'enabled'; omit when unspecified. Matching to the user's named or supplied reference transcripts remains independent and must still run. Do not turn a local-reference mismatch allowance into permission for an excluded wider search. Scope this setting to the applicable task, not unrelated design branches.\n"
    "- evaluation_targets contain target identity and coordinates only. A transcript-level primary outcome does not acquire a splice-site kind merely because the request also defines splice-site intervention routes; site_kind is present only when evidence explicitly scopes it to that target. Store genome_build, coordinate_convention, source_type, operator, and intervals_bed0_half_open on region_constraints items, not on evaluation_targets.\n"
    "- Store program target fields directly at design_programs[*].transcript_id, isoform_label, exon_label, exon_labels, site_kind, position, start, or end as applicable. Do not wrap them in a target or evaluation_target object. For an exon-level splice program that does not restrict targeting to one junction, use site_kind='both' to declare that the execution plan must consider both acceptor and donor sites.\n"
    "- If the user leaves intervention site choice to you for an isoform or exon outcome, keep the exploration open at intake. Use site_kind='both' for an unrestricted exon inclusion or skipping strategy. Describe the outcome in program_id, label and objective. Leave a preference for a particular junction to the later comparison of evidence. Preserve any explicit site, binding window, exclusion or separate branch exactly.\n"
    "- For a splice_modulation program with splice_relative_window constraints, site_kind is the execution anchor, not a claim that the named feature is itself a splice junction. When all of that program's windows use one anchor_site, set site_kind to that exact acceptor or donor value; when its windows use both anchor types, set site_kind='both'. Do not remove the anchor merely because the window describes a regulatory feature.\n"
    "- Represent count-style splice-window language as inclusive relative offsets without changing its nucleotide count. For an acceptor whose offset 0 is the first exonic nucleotide, N nucleotides upstream through M nucleotides into the exon is relative_start_nt=-N and relative_end_nt=M-1. For a donor whose offset 0 is the last exonic nucleotide, N nucleotides upstream through M nucleotides downstream is relative_start_nt=-(N-1) and relative_end_nt=M. Preserve explicitly signed endpoint offsets verbatim instead of applying this count conversion.\n"
    "- When request evidence names a specific biological feature represented by a splice-relative window, store that exact name at region_constraints[*].splice_relative_window.feature_name. Do not leave the feature identity only in the constraint label, program label, objective, or notes.\n"
    "- If distinct routes refer to distinct transcripts, isoforms, sites, or windows, emit distinct evaluation_targets whose structured fields distinguish those routes. Never collapse distinct routes into identical generic targets.\n"
    "- For every program whose requested route changes splicing, including splice-mediated knockdown, set design_programs[*].run_splice_router=true and explicitly record design_programs[*].run_splice_eval as a JSON boolean. Use run_splice_eval=true by default for splice-effect evaluation, but set it false when the request excludes model-based splice scores or explicitly limits the work to sequence/reference analysis without predicted biological effects. The intended biological effect does not override that execution exclusion: retain intent, desired_effect, target sites, reference checks and requested sequence design. Do not leave execution flags implied by label or objective prose.\n"
    "- Use splice_isoform_objectives[*].desired_abundance for isoform abundance direction and design_programs[*].desired_delta for program direction. These are the only canonical direction keys for those objects. Both fields accept exactly 'increase' or 'decrease'.\n"
    "- Do not infer pathogenic or beneficial disease roles from an increase/decrease instruction, exon inclusion/skipping, or a reference transcript lock. A structural reference is contextual. Retain an explicitly supported disease role, but otherwise omit the optional role or use context.\n"
    "- When an exon-level effect is supported, store it at design_programs[*].desired_effect and/or splice_isoform_objectives[*].desired_effect using exactly 'inclusion' or 'skipping'. Do not emit variants such as 'exon_inclusion' or 'exon_skipping'. splice_isoform_objectives[*].role is optional; when supported, it must be exactly 'beneficial', 'pathogenic', or 'context'. Omit an unsupported optional role instead of turning an intervention type or action into a role.\n"
    "- A splice effect is scoped to the exact object supported by the evidence. Never copy evaluation_targets[*].desired_effect or splice_isoform_objectives[*].desired_effect into a design program merely because only one target exists. A program receives desired_effect, site_kind, run_splice_router, and run_splice_eval only when the evidence assigns a splice-changing mechanism to that program.\n"
    "- desired_effect and site_kind describe splice effects and splice sites. Omit them for non-splicing binding programs and binding-site evaluation targets unless the request explicitly defines a splice effect or splice site.\n"
    "- Targeting sequence across an exon-to-exon junction does not by itself request splice modulation. Do not infer desired_effect, site_kind, run_splice_router, or run_splice_eval solely from junction targeting when the requested mechanism is cleavage or binding.\n"
    "- When a gapmer request explicitly targets sequence spanning an exon-to-exon junction in spliced RNA, set junction_gapmers.enabled=true. Treat it as gapmer cDNA tiling with run_splice_router=false and run_splice_eval=false unless the evidence separately requests splice modulation. Do not leave junction-spanning execution only in target prose or exon labels.\n"
    "- When the request names evidence or annotation sources, or requires source attribution, store the exact user-supplied source names at context.structured_goal.source_attribution as {required: true, sources: [...]}. Do not substitute similar source names or leave provenance only in assumptions. Omit source_attribution when the request does not require or name sources.\n"
    "- If an executable field is required but is not supported by the request or clarification history, return need_clarification and identify that canonical field in blocked_tasks[*].missing_fields. Do not fill it with a plausible default or unsupported identifier.\n"
)
