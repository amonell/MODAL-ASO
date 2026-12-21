"""Resolve declared motifs and find matching annotated features."""

import json
import os
import re
from copy import deepcopy
from pyfaidx import Fasta
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    catalog as reference_sequences, overlap as overlap_rules, programs as program_rules, services,
    strategy as strategy_rules, transcript_choice as reference_choice,
)
from .normalization import _coerce_positive_int
from aso_agents.goal_values import parse_bool as _coerce_bool
from aso_agents.species_config import normalize_species


def _normalize_chromosome_label(chrom: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    if not chrom:
        return None, None
    chrom_str = str(chrom)
    if chrom_str.lower().startswith("chr"):
        return chrom_str[3:], chrom_str
    return chrom_str, f"chr{chrom_str}"


def _encode_organism_name(species: Optional[str]) -> str:
    key = normalize_species(species)
    if key == "mouse":
        return "Mus musculus"
    return "Homo sapiens"


def _extract_rbp_binding_request(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(structured_goal, dict):
        return None
    raw = structured_goal.get("rbp_binding")
    if not raw and isinstance(structured_goal.get("binding_site_tiling"), dict):
        tiling = structured_goal.get("binding_site_tiling") or {}
        binding_text = " ".join(
            str(tiling.get(key) or "")
            for key in ("source", "database", "assay", "feature_type", "site_type")
        ).lower()
        if any(token in binding_text for token in ("rbp", "eclip", "encode", "clip")):
            raw = {
                "rbp": tiling.get("rbp") or tiling.get("factor") or tiling.get("target") or tiling.get("protein"),
                "assay": tiling.get("assay") or "eCLIP",
                "biosample_hint": tiling.get("biosample_hint") or tiling.get("cell_line") or tiling.get("biosample"),
                "max_peaks": tiling.get("max_peaks") or tiling.get("top_n") or tiling.get("limit"),
                "aso_overlap_requirement": (
                    tiling.get("aso_overlap_requirement")
                    or tiling.get("overlap_requirement")
                    or tiling.get("overlap_rule")
                    or structured_goal.get("aso_overlap_requirement")
                ),
            }
    if not raw:
        return None
    if isinstance(raw, str):
        rbp = raw.strip()
        return {"rbp": rbp} if rbp else None
    if isinstance(raw, dict):
        rbp = raw.get("rbp") or raw.get("target") or raw.get("name")
        rbp_text = str(rbp).strip() if rbp else ""
        if not rbp_text:
            return None
        request = dict(raw)
        request["rbp"] = rbp_text
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            raw.get("aso_overlap_requirement")
            or raw.get("overlap_requirement")
            or raw.get("tile_overlap_requirement")
            or structured_goal.get("aso_overlap_requirement")
        )
        if overlap_requirement:
            request["aso_overlap_requirement"] = overlap_requirement
        return request
    if isinstance(raw, list):
        for entry in raw:
            if isinstance(entry, str) and entry.strip():
                return {"rbp": entry.strip()}
            if isinstance(entry, dict):
                rbp = entry.get("rbp") or entry.get("target") or entry.get("name")
                rbp_text = str(rbp).strip() if rbp else ""
                if rbp_text:
                    request = dict(entry)
                    request["rbp"] = rbp_text
                    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
                        entry.get("aso_overlap_requirement")
                        or entry.get("overlap_requirement")
                        or entry.get("tile_overlap_requirement")
                        or structured_goal.get("aso_overlap_requirement")
                    )
                    if overlap_requirement:
                        request["aso_overlap_requirement"] = overlap_requirement
                    return request
    return None


def _normalize_mirna_text_token(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = text.replace("microRNA", "miR").replace("MicroRNA", "miR")
    text = re.sub(r"\s+", "", text)
    text = text.replace("_", "-")
    text = re.sub(r"^(?!mir-|let-)[a-z]{3}-", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^mirna-", "miR-", text, flags=re.IGNORECASE)
    text = re.sub(r"^mirna", "miR", text, flags=re.IGNORECASE)
    text = re.sub(r"^mir(?=\d)", "miR-", text, flags=re.IGNORECASE)
    text = re.sub(r"^mir-", "miR-", text, flags=re.IGNORECASE)
    return text


def _mirna_alias_variants(value: Any) -> Set[str]:
    token = _normalize_mirna_text_token(value)
    if not token:
        return set()
    variants: Set[str] = {token.lower()}

    def _without_arm(text: str) -> str:
        return re.sub(r"-(?:3p|5p)$", "", text, flags=re.IGNORECASE)

    variants.add(_without_arm(token).lower())
    parts = [part for part in token.split("/") if part]
    if len(parts) > 1:
        prefix = ""
        first = parts[0]
        match = re.match(r"^([A-Za-z]+-)", first)
        if match:
            prefix = match.group(1)
        for part in parts:
            expanded = part
            if prefix and re.match(r"^\d", expanded):
                expanded = f"{prefix}{expanded}"
            expanded = _normalize_mirna_text_token(expanded)
            if expanded:
                variants.add(expanded.lower())
                variants.add(_without_arm(expanded).lower())
    return {variant for variant in variants if variant}


def _extract_mirna_ids_from_value(value: Any) -> List[str]:
    values: List[Any] = []
    if value is None:
        return []
    if isinstance(value, list):
        for item in value:
            values.extend(_extract_mirna_ids_from_value(item))
        return list(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))
    if isinstance(value, dict):
        for key in (
            "mirnas",
            "miRNAs",
            "mirna_ids",
            "miRNA_ids",
            "mirna_family_or_id",
            "miRNA_family_or_id",
            "mirna_family",
            "miRNA_family",
            "family",
            "id",
            "name",
            "target",
            "targets",
        ):
            if key in value:
                values.extend(_extract_mirna_ids_from_value(value.get(key)))
        return list(dict.fromkeys(str(item).strip() for item in values if str(item).strip()))

    text = str(value or "").strip()
    if not text:
        return []
    chunks = [text]
    chunks.extend(
        part
        for part in re.split(r"\s*(?:,|;|\+|\band\b|\bor\b)\s*", text, flags=re.IGNORECASE)
        if part and part != text
    )
    out: List[str] = []
    for chunk in chunks:
        chunk_text = _normalize_mirna_text_token(chunk)
        if not chunk_text:
            continue
        out.append(chunk_text)
        if "/" in chunk_text:
            parts = [part for part in chunk_text.split("/") if part]
            prefix = ""
            match = re.match(r"^([A-Za-z]+-)", parts[0]) if parts else None
            if match:
                prefix = match.group(1)
            for part in parts:
                expanded = part
                if prefix and re.match(r"^\d", expanded):
                    expanded = f"{prefix}{expanded}"
                expanded = _normalize_mirna_text_token(expanded)
                if expanded:
                    out.append(expanded)
    return list(dict.fromkeys(item for item in out if item))


def _normalize_mirna_binding_request(
    raw: Any,
    structured_goal: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    from . import region_rows as row_geometry
    goal = structured_goal if isinstance(structured_goal, dict) else {}
    constraints = goal.get("constraints") if isinstance(goal.get("constraints"), dict) else {}
    request: Dict[str, Any] = {}
    if isinstance(raw, str):
        request["mirnas"] = [raw]
    elif isinstance(raw, list):
        request["mirnas"] = raw
    elif isinstance(raw, dict):
        request = dict(raw)
    else:
        return None

    mirnas = _extract_mirna_ids_from_value(request)
    if not mirnas:
        return None
    source = str(
        request.get("source")
        or request.get("database")
        or request.get("annotation_source")
        or "TargetScan"
    ).strip() or "TargetScan"
    target_level = overlap_rules._normalize_motif_target_level(
        request.get("target_level")
        or request.get("target_space")
        or request.get("coordinate_space")
        or "mature_mrna"
    ) or "mature_mrna"
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        request.get("aso_overlap_requirement")
        or request.get("overlap_requirement")
        or request.get("overlap_rule")
        or goal.get("aso_overlap_requirement")
        or constraints.get("aso_overlap_requirement")
        or constraints.get("overlap_requirement")
    ) or "any_overlap"
    operator = row_geometry._normalize_bed_operator(
        request.get("operator") or request.get("region_operator")
    ) or "union"
    normalized = {
        "mirnas": mirnas,
        "source": source,
        "target_level": target_level,
        "operator": operator,
        "aso_overlap_requirement": overlap_requirement,
    }
    for key in (
        "species_taxon_id",
        "max_sites",
        "transcript_id",
        "release",
        "include_nonconserved",
        "min_pct",
        "site_types",
    ):
        value = request.get(key)
        if value not in (None, "", [], {}):
            normalized[key] = deepcopy(value)
    return normalized


def _target_feature_as_mirna_binding(feature: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(feature, dict):
        return None
    descriptor = " ".join(
        str(feature.get(key) or "")
        for key in (
            "feature_type",
            "site_type",
            "source",
            "database",
            "annotation_source",
            "label",
            "name",
        )
    ).lower()
    has_mirna_keys = any(
        key in feature
        for key in (
            "mirnas",
            "miRNAs",
            "mirna_family_or_id",
            "miRNA_family_or_id",
            "mirna_family",
            "miRNA_family",
        )
    )
    if not has_mirna_keys and not any(token in descriptor for token in ("mirna", "microrna", "targetscan")):
        return None
    return _normalize_mirna_binding_request(feature, structured_goal)


def _target_feature_as_rbp_binding(feature: Dict[str, Any], structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(feature, dict):
        return None
    descriptor = " ".join(
        str(feature.get(key) or "")
        for key in ("feature_type", "site_type", "source", "database", "annotation_source", "label", "name", "assay")
    ).lower()
    if any(token in descriptor for token in ("mirna", "microrna", "targetscan")):
        return None
    rbp = feature.get("rbp") or feature.get("factor") or feature.get("protein") or feature.get("target")
    if not rbp:
        return None
    if not any(token in descriptor for token in ("rbp", "eclip", "encode", "clip", "binding")):
        return None
    request = {
        "rbp": rbp,
        "assay": feature.get("assay") or "eCLIP",
        "biosample_hint": feature.get("biosample_hint") or feature.get("biosample") or feature.get("cell_line"),
        "max_peaks": feature.get("max_peaks") or feature.get("top_n") or feature.get("limit"),
        "aso_overlap_requirement": (
            feature.get("aso_overlap_requirement")
            or feature.get("overlap_requirement")
            or feature.get("overlap_rule")
            or structured_goal.get("aso_overlap_requirement")
        ),
    }
    probe = {"rbp_binding": request, "aso_overlap_requirement": structured_goal.get("aso_overlap_requirement")}
    return _extract_rbp_binding_request(probe)


def _append_canonical_region_constraint(
    scope: Dict[str, Any],
    *,
    source_type: str,
    request_key: str,
    request: Dict[str, Any],
    label: str,
    operator: Optional[str] = None,
    overlap_requirement: Optional[str] = None,
) -> None:
    if not isinstance(scope, dict) or not isinstance(request, dict) or not request:
        return
    constraints = scope.get("region_constraints")
    if not isinstance(constraints, list):
        constraints = []
    else:
        constraints = list(constraints)
    entry = {
        "constraint_id": f"{source_type}_constraint_{len(constraints) + 1:02d}",
        "label": label,
        "source_type": source_type,
        "operator": operator or request.get("operator") or "union",
        "aso_overlap_requirement": overlap_requirement
        or overlap_rules._normalize_aso_overlap_requirement(request.get("aso_overlap_requirement"))
        or "any_overlap",
        request_key: deepcopy(request),
    }
    def _semantic_fingerprint(item: Dict[str, Any]) -> str:
        comparable = {
            "source_type": item.get("source_type"),
            "operator": item.get("operator"),
            "aso_overlap_requirement": item.get("aso_overlap_requirement"),
            request_key: item.get(request_key),
        }
        return json.dumps(comparable, sort_keys=True, default=str)

    fingerprint = _semantic_fingerprint(entry)
    existing = {
        _semantic_fingerprint(item)
        for item in constraints
        if isinstance(item, dict)
    }
    if fingerprint not in existing:
        constraints.append(entry)
    scope["region_constraints"] = constraints


def _normalize_binding_site_schemas_in_goal(structured_goal: Optional[Dict[str, Any]]) -> None:
    if not isinstance(structured_goal, dict):
        return

    if not isinstance(structured_goal.get("flanks"), dict) and isinstance(structured_goal.get("target_region"), dict):
        from_region = strategy_rules._canonicalize_relative_flanks(structured_goal["target_region"])
        if "up" in from_region or "down" in from_region:
            structured_goal["flanks"] = {key: from_region[key] for key in ("up", "down") if key in from_region}
    if isinstance(structured_goal.get("flanks"), dict):
        structured_goal["flanks"] = strategy_rules._canonicalize_relative_flanks(structured_goal["flanks"])
    target_region = strategy_rules._normalize_target_region(structured_goal.get("target_region"))
    if target_region:
        structured_goal["target_region"] = target_region
    elif "target_region" in structured_goal:
        structured_goal.pop("target_region", None)
    if str(structured_goal.get("intent") or "").strip().lower() == "binding":
        if _coerce_bool(structured_goal.get("run_splice_router")) is None:
            structured_goal["run_splice_router"] = False
        if _coerce_bool(structured_goal.get("run_splice_eval")) is None:
            structured_goal["run_splice_eval"] = False

    tiling = structured_goal.get("binding_site_tiling")
    if isinstance(tiling, dict):
        rbp_probe = _extract_rbp_binding_request({"binding_site_tiling": tiling, **structured_goal})
        if rbp_probe and not isinstance(structured_goal.get("rbp_binding"), dict):
            structured_goal["rbp_binding"] = rbp_probe
        mirna_probe = _normalize_mirna_binding_request(tiling, structured_goal)
        tiling_text = json.dumps(tiling, ensure_ascii=False, default=str).lower()
        if mirna_probe and any(token in tiling_text for token in ("mirna", "microrna", "targetscan")) and not isinstance(structured_goal.get("mirna_binding"), dict):
            structured_goal["mirna_binding"] = mirna_probe

    mirna_request = _normalize_mirna_binding_request(structured_goal.get("mirna_binding"), structured_goal)
    if mirna_request:
        structured_goal["mirna_binding"] = mirna_request

    target_features = structured_goal.get("target_features")
    if isinstance(target_features, list):
        for feature in target_features:
            if not isinstance(feature, dict):
                continue
            rbp_request = _target_feature_as_rbp_binding(feature, structured_goal)
            if rbp_request:
                if not isinstance(structured_goal.get("rbp_binding"), dict):
                    structured_goal["rbp_binding"] = rbp_request
                _append_canonical_region_constraint(
                    structured_goal,
                    source_type="rbp_binding",
                    request_key="rbp_binding",
                    request=rbp_request,
                    label=f"RBP:{rbp_request.get('rbp')}",
                    operator=feature.get("operator") or feature.get("region_operator") or "union",
                )
            mirna_feature = _target_feature_as_mirna_binding(feature, structured_goal)
            if mirna_feature:
                if not isinstance(structured_goal.get("mirna_binding"), dict):
                    structured_goal["mirna_binding"] = mirna_feature
                _append_canonical_region_constraint(
                    structured_goal,
                    source_type="mirna_binding",
                    request_key="mirna_binding",
                    request=mirna_feature,
                    label=f"miRNA:{';'.join(mirna_feature.get('mirnas') or [])}",
                    operator=feature.get("operator") or feature.get("region_operator") or "union",
                )

    for program in program_rules._iter_design_programs(structured_goal):
        changed = False
        if not isinstance(program.get("flanks"), dict) and isinstance(program.get("target_region"), dict):
            from_region = strategy_rules._canonicalize_relative_flanks(program["target_region"])
            if "up" in from_region or "down" in from_region:
                program["flanks"] = {key: from_region[key] for key in ("up", "down") if key in from_region}
                changed = True
        if isinstance(program.get("flanks"), dict):
            canonical_flanks = strategy_rules._canonicalize_relative_flanks(program["flanks"])
            if canonical_flanks != program["flanks"]:
                program["flanks"] = canonical_flanks
                changed = True
        program_region = strategy_rules._normalize_target_region(program.get("target_region"))
        if program_region:
            program["target_region"] = program_region
            changed = True
        if str(program.get("intent") or structured_goal.get("intent") or "").strip().lower() == "binding":
            if _coerce_bool(program.get("run_splice_router")) is None:
                program["run_splice_router"] = False
                changed = True
            if _coerce_bool(program.get("run_splice_eval")) is None:
                program["run_splice_eval"] = False
                changed = True
        tiling_program = program.get("binding_site_tiling")
        if isinstance(tiling_program, dict):
            mirna_program = _normalize_mirna_binding_request(tiling_program, structured_goal)
            tiling_text = json.dumps(tiling_program, ensure_ascii=False, default=str).lower()
            if mirna_program and any(token in tiling_text for token in ("mirna", "microrna", "targetscan")):
                _append_canonical_region_constraint(
                    program,
                    source_type="mirna_binding",
                    request_key="mirna_binding",
                    request=mirna_program,
                    label=f"miRNA:{';'.join(mirna_program.get('mirnas') or [])}",
                    operator=tiling_program.get("operator") or "union",
                )
                changed = True
            rbp_program = _extract_rbp_binding_request({"binding_site_tiling": tiling_program, **structured_goal})
            if rbp_program:
                _append_canonical_region_constraint(
                    program,
                    source_type="rbp_binding",
                    request_key="rbp_binding",
                    request=rbp_program,
                    label=f"RBP:{rbp_program.get('rbp')}",
                    operator=tiling_program.get("operator") or "union",
                )
                changed = True
        program_features = program.get("target_features")
        if isinstance(program_features, list):
            for feature in program_features:
                if not isinstance(feature, dict):
                    continue
                rbp_program = _target_feature_as_rbp_binding(feature, structured_goal)
                if rbp_program:
                    _append_canonical_region_constraint(
                        program,
                        source_type="rbp_binding",
                        request_key="rbp_binding",
                        request=rbp_program,
                        label=f"RBP:{rbp_program.get('rbp')}",
                        operator=feature.get("operator") or feature.get("region_operator") or "union",
                    )
                    changed = True
                mirna_program = _target_feature_as_mirna_binding(feature, structured_goal)
                if mirna_program:
                    _append_canonical_region_constraint(
                        program,
                        source_type="mirna_binding",
                        request_key="mirna_binding",
                        request=mirna_program,
                        label=f"miRNA:{';'.join(mirna_program.get('mirnas') or [])}",
                        operator=feature.get("operator") or feature.get("region_operator") or "union",
                    )
                    changed = True
        if changed:
            raw_programs = structured_goal.get("design_programs")
            if isinstance(raw_programs, list):
                for idx, raw_program in enumerate(raw_programs):
                    if (
                        isinstance(raw_program, dict)
                        and str(raw_program.get("program_id") or "").strip()
                        == str(program.get("program_id") or "").strip()
                    ):
                        raw_programs[idx] = program
                        break


def _normalize_binding_site_schemas_in_intake(intake_out: Dict[str, Any]) -> None:
    if not isinstance(intake_out, dict):
        return
    structured_goal = intake_out.get("structured_goal")
    if isinstance(structured_goal, dict):
        _normalize_binding_site_schemas_in_goal(structured_goal)


_IUPAC_MOTIF_REGEX: Dict[str, str] = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "U": "T",
    "R": "[AG]",
    "Y": "[CT]",
    "S": "[GC]",
    "W": "[AT]",
    "K": "[GT]",
    "M": "[AC]",
    "B": "[CGT]",
    "D": "[AGT]",
    "H": "[ACT]",
    "V": "[ACG]",
    "N": "[ACGT]",
}


def _normalize_motif_display_sequence(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().upper().replace(" ", "")
    if not text:
        return None
    allowed = set(_IUPAC_MOTIF_REGEX.keys()) | {"U"}
    if any(ch not in allowed for ch in text):
        return None
    return text


def _normalize_motif_sequence(value: Any) -> Optional[str]:
    text = _normalize_motif_display_sequence(value)
    if not text:
        return None
    text = text.replace("U", "T")
    if any(ch not in _IUPAC_MOTIF_REGEX for ch in text):
        return None
    return text


def _extract_embedded_motif_tokens(value: Any) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, str):
        return []
    text = str(value).strip().upper()
    if not text:
        return []
    tokens: List[str] = []
    seen: Set[str] = set()
    for match in re.findall(r"[ACGTURYSWKMBDHVN]{6,}", text):
        normalized = _normalize_motif_sequence(match)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        tokens.append(normalized)
    return tokens


def _motif_sequence_values_from_mapping(value: Any) -> List[Any]:
    if not isinstance(value, dict):
        return []
    values: List[Any] = []
    for key in (
        "motif",
        "motifs",
        "sequence",
        "sequences",
        "pattern",
        "patterns",
        "consensus",
        "consensus_sequence",
        "iupac",
        "iupac_motif",
        "motif_sequence",
        "motif_sequences",
    ):
        raw = value.get(key)
        if raw in (None, "", [], {}):
            continue
        if isinstance(raw, list):
            values.extend(raw)
        else:
            values.append(raw)
    return values


def _detect_motif_input_alphabet(motifs_input: List[str]) -> Optional[str]:
    cleaned = [str(motif).strip().upper() for motif in motifs_input if str(motif).strip()]
    if not cleaned:
        return None
    has_u = any("U" in motif for motif in cleaned)
    has_t = any("T" in motif for motif in cleaned)
    if has_u and has_t:
        return "mixed"
    if has_u:
        return "rna"
    return "dna"


def _motif_to_regex(motif: str) -> Optional[str]:
    normalized = _normalize_motif_sequence(motif)
    if not normalized:
        return None
    chunks: List[str] = []
    for ch in normalized:
        token = _IUPAC_MOTIF_REGEX.get(ch)
        if not token:
            return None
        chunks.append(token)
    return "".join(chunks)


def _revcomp_iupac(seq: str) -> str:
    complement = {
        "A": "T",
        "C": "G",
        "G": "C",
        "T": "A",
        "R": "Y",
        "Y": "R",
        "S": "S",
        "W": "W",
        "K": "M",
        "M": "K",
        "B": "V",
        "D": "H",
        "H": "D",
        "V": "B",
        "N": "N",
    }
    normalized = _normalize_motif_sequence(seq) or ""
    return "".join(complement.get(ch, "N") for ch in reversed(normalized))


def _extract_motif_tiling_request(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    from . import region_rows as row_geometry
    if not isinstance(structured_goal, dict):
        return None

    raw_constraints = structured_goal.get("constraints")
    constraints = raw_constraints if isinstance(raw_constraints, dict) else {}
    raw_request = overlap_rules._raw_motif_tiling_request(structured_goal)
    if not raw_request:
        return None

    motifs_raw: Any = None
    motifs_input_raw: Any = None
    operator: Optional[str] = None
    max_hits: Optional[int] = None
    strand_mode = "transcribed"
    target_level = overlap_rules._normalize_motif_target_level(
        structured_goal.get("motif_target_level")
        or constraints.get("motif_target_level")
    )
    overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
        structured_goal.get("aso_overlap_requirement")
        or constraints.get("aso_overlap_requirement")
        or constraints.get("overlap_requirement")
        or constraints.get("tile_overlap_requirement")
    )

    if isinstance(raw_request, str):
        motifs_raw = [raw_request]
    elif isinstance(raw_request, list):
        motifs_raw = raw_request
    elif isinstance(raw_request, dict):
        motifs_raw = (
            raw_request.get("motifs")
            if raw_request.get("motifs") is not None
            else raw_request.get("patterns")
            if raw_request.get("patterns") is not None
            else raw_request.get("sequences")
            if raw_request.get("sequences") is not None
            else raw_request.get("motif")
        )
        motifs_input_raw = (
            raw_request.get("motifs_input")
            if raw_request.get("motifs_input") is not None
            else raw_request.get("motifs_display")
            if raw_request.get("motifs_display") is not None
            else raw_request.get("motifs_original")
        )
        operator = raw_request.get("operator") or raw_request.get("region_operator")
        max_hits = _coerce_positive_int(raw_request.get("max_hits"))
        strand_mode_raw = str(raw_request.get("strand_mode") or raw_request.get("search_strand") or "").strip().lower()
        if strand_mode_raw in {"both", "transcribed"}:
            strand_mode = strand_mode_raw
        overlap_requirement = overlap_rules._normalize_aso_overlap_requirement(
            raw_request.get("aso_overlap_requirement")
            or raw_request.get("overlap_requirement")
            or raw_request.get("tile_overlap_requirement")
            or overlap_requirement
        )
        target_level = overlap_rules._normalize_motif_target_level(
            raw_request.get("target_level")
            or raw_request.get("target_space")
            or raw_request.get("coordinate_space")
            or raw_request.get("coordinate_system")
            or target_level
        )
    else:
        return None

    if motifs_raw is None:
        return None
    if not isinstance(motifs_raw, list):
        motifs_raw = [motifs_raw]
    if motifs_input_raw is None:
        motifs_input_raw = motifs_raw
    if not isinstance(motifs_input_raw, list):
        motifs_input_raw = [motifs_input_raw]

    motifs: List[str] = []
    motifs_input: List[str] = []
    seen: Set[str] = set()
    for idx, entry in enumerate(motifs_raw):
        display_entry = motifs_input_raw[idx] if idx < len(motifs_input_raw) else entry
        candidate_motifs: List[Tuple[str, str]] = []
        sequence_entries = _motif_sequence_values_from_mapping(entry) if isinstance(entry, dict) else [entry]
        display_entries = (
            _motif_sequence_values_from_mapping(display_entry)
            if isinstance(display_entry, dict)
            else [display_entry]
        )
        for seq_idx, sequence_entry in enumerate(sequence_entries):
            display_value = display_entries[seq_idx] if seq_idx < len(display_entries) else sequence_entry
            motif = _normalize_motif_sequence(sequence_entry)
            if motif:
                motif_display = _normalize_motif_display_sequence(display_value)
                if not motif_display:
                    motif_display = _normalize_motif_display_sequence(sequence_entry) or motif
                candidate_motifs.append((motif, motif_display))
            if display_value is not sequence_entry:
                display_motif = _normalize_motif_sequence(display_value)
                if display_motif:
                    candidate_motifs.append((display_motif, _normalize_motif_display_sequence(display_value) or display_motif))
            if not isinstance(sequence_entry, dict):
                embedded_tokens = _extract_embedded_motif_tokens(sequence_entry)
                candidate_motifs.extend((token, token) for token in embedded_tokens)

        for motif, motif_display in candidate_motifs:
            if not motif or motif in seen:
                continue
            seen.add(motif)
            motifs.append(motif)
            motifs_input.append(motif_display or motif)
    if not motifs:
        return None

    op = row_geometry._normalize_bed_operator(operator) or "intersect"
    return {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": _detect_motif_input_alphabet(motifs_input),
        "aso_overlap_requirement": overlap_requirement,
        "operator": op,
        "max_hits": max_hits,
        "strand_mode": strand_mode,
        "target_level": target_level,
    }


def _build_motif_bed_rows(
    structured_goal: Dict[str, Any],
    base_rows: Optional[List[List[Any]]],
) -> Tuple[List[List[Any]], Optional[Dict[str, Any]]]:
    request = _extract_motif_tiling_request(structured_goal)
    if not request:
        return [], None
    target_level = overlap_rules._normalize_motif_target_level(request.get("target_level"))
    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")
    if target_level != "pre_mrna":
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows or []),
            "error": "motif_target_level_not_pre_mrna",
        }
    if not base_rows:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_base_regions_empty",
        }

    species = normalize_species(structured_goal.get("species"))
    reference_fasta = reference_sequences._resolve_patient_reference_fasta(structured_goal)
    if not reference_fasta or not os.path.exists(reference_fasta):
        try:
            reference_fasta = os.fspath(services.get_species_config(species).genome_fasta)
        except Exception:
            reference_fasta = None
    if not reference_fasta or not os.path.exists(reference_fasta):
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows),
            "error": "motif_reference_fasta_missing",
        }

    try:
        fasta = Fasta(reference_fasta, rebuild=False)
    except Exception as exc:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": len(base_rows),
            "error": f"motif_reference_open_failed:{exc}",
        }

    motifs = [str(m) for m in (request.get("motifs") or []) if str(m).strip()]
    if not motifs:
        return [], None
    operator = request.get("operator") or "intersect"
    strand_mode = request.get("strand_mode") or "transcribed"
    max_hits = _coerce_positive_int(request.get("max_hits"))

    regex_cache: Dict[str, re.Pattern[str]] = {}
    for motif in motifs:
        pattern = _motif_to_regex(motif)
        if not pattern:
            continue
        regex_cache[motif] = re.compile(f"(?=({pattern}))")
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            if rc and rc not in regex_cache:
                rc_pattern = _motif_to_regex(rc)
                if rc_pattern:
                    regex_cache[rc] = re.compile(f"(?=({rc_pattern}))")

    rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, int, str]] = set()
    motif_counts: Dict[str, int] = {motif: 0 for motif in motifs}

    def _chrom_candidates(chrom_value: Any) -> List[str]:
        chrom_text = str(chrom_value or "").strip()
        if not chrom_text:
            return []
        chrom_short, chrom_pref = _normalize_chromosome_label(chrom_text)
        candidates = [chrom_text]
        if chrom_pref and chrom_pref not in candidates:
            candidates.append(chrom_pref)
        if chrom_short and chrom_short not in candidates:
            candidates.append(chrom_short)
        return candidates

    for source_row in base_rows:
        if not isinstance(source_row, list) or len(source_row) < 3:
            continue
        chrom_raw = source_row[0]
        try:
            start0 = int(source_row[1])
            end_bp = int(source_row[2])
        except Exception:
            continue
        if end_bp <= start0:
            continue
        row_strand = source_row[5] if len(source_row) > 5 and source_row[5] in {"+", "-"} else "."

        seq = None
        chrom_used = None
        for candidate in _chrom_candidates(chrom_raw):
            try:
                if candidate not in fasta:
                    continue
                fetched = str(fasta[candidate][start0:end_bp]).upper()
            except Exception:
                continue
            if fetched:
                seq = fetched
                chrom_used = candidate
                break
        if not seq or chrom_used is None:
            continue

        for motif in motifs:
            search_terms: List[str]
            if strand_mode == "both":
                rc = _revcomp_iupac(motif)
                search_terms = [motif]
                if rc and rc != motif:
                    search_terms.append(rc)
            elif strand_mode == "transcribed" and row_strand == "-":
                search_terms = [_revcomp_iupac(motif)]
            else:
                search_terms = [motif]

            for search_motif in search_terms:
                regex = regex_cache.get(search_motif)
                if regex is None:
                    continue
                for match in regex.finditer(seq):
                    hit_start0 = start0 + int(match.start())
                    hit_end = hit_start0 + len(search_motif)
                    if hit_end <= hit_start0:
                        continue
                    label = f"motif_{motif}"
                    bed_row = (str(chrom_used), hit_start0, hit_end, label, 0, row_strand)
                    if bed_row in seen_rows:
                        continue
                    seen_rows.add(bed_row)
                    rows.append([bed_row[0], bed_row[1], bed_row[2], bed_row[3], bed_row[4], bed_row[5]])
                    motif_counts[motif] = motif_counts.get(motif, 0) + 1
                    if max_hits is not None and len(rows) >= max_hits:
                        break
                if max_hits is not None and len(rows) >= max_hits:
                    break
            if max_hits is not None and len(rows) >= max_hits:
                break
        if max_hits is not None and len(rows) >= max_hits:
            break

    summary: Dict[str, Any] = {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": motif_input_alphabet,
        "operator": operator,
        "strand_mode": strand_mode,
        "max_hits": max_hits,
        "target_level": target_level,
        "hit_count": len(rows),
        "hits_by_motif": motif_counts,
        "source_regions": len(base_rows),
        "reference_fasta": reference_fasta,
    }
    if not rows:
        summary["error"] = "motif_hits_empty"
    return rows, summary


def _build_motif_cdna_rows(
    structured_goal: Dict[str, Any],
    isoform_transcripts: Dict[str, Dict[str, Any]],
    iso_label_primary: Optional[str],
) -> Tuple[List[List[Any]], Optional[Dict[str, Any]]]:
    request = _extract_motif_tiling_request(structured_goal)
    if not request:
        return [], None
    target_level = overlap_rules._normalize_motif_target_level(request.get("target_level"))
    if target_level != "mature_mrna":
        return [], None

    motifs_input = request.get("motifs_input") or request.get("motifs") or []
    motif_input_alphabet = request.get("motif_input_alphabet")
    if not isinstance(isoform_transcripts, dict) or not isoform_transcripts:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_isoform_transcripts_missing",
        }

    iso_label = iso_label_primary
    if not iso_label or iso_label not in isoform_transcripts:
        iso_label = next(iter(isoform_transcripts.keys()), None)
    if not iso_label or iso_label not in isoform_transcripts:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 0,
            "error": "motif_primary_isoform_missing",
        }

    entry = isoform_transcripts.get(iso_label) or {}
    species = structured_goal.get("species") or "human"
    patient_fasta = reference_sequences._resolve_patient_reference_fasta(structured_goal)
    cdna_map = reference_sequences._build_isoform_cdna_sequences({iso_label: entry}, species, reference_fasta=patient_fasta)
    cdna_seq = cdna_map.get(iso_label)
    if not cdna_seq:
        return [], {
            "motifs": request.get("motifs") or [],
            "motifs_input": motifs_input,
            "motif_input_alphabet": motif_input_alphabet,
            "operator": request.get("operator") or "intersect",
            "strand_mode": request.get("strand_mode") or "transcribed",
            "max_hits": request.get("max_hits"),
            "target_level": target_level,
            "hit_count": 0,
            "source_regions": 1,
            "error": "motif_cdna_sequence_missing",
        }

    motifs = [str(m) for m in (request.get("motifs") or []) if str(m).strip()]
    if not motifs:
        return [], None
    operator = request.get("operator") or "intersect"
    strand_mode = request.get("strand_mode") or "transcribed"
    max_hits = _coerce_positive_int(request.get("max_hits"))

    regex_cache: Dict[str, re.Pattern[str]] = {}
    for motif in motifs:
        pattern = _motif_to_regex(motif)
        if not pattern:
            continue
        regex_cache[motif] = re.compile(f"(?=({pattern}))")
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            if rc and rc not in regex_cache:
                rc_pattern = _motif_to_regex(rc)
                if rc_pattern:
                    regex_cache[rc] = re.compile(f"(?=({rc_pattern}))")

    strand_val = entry.get("strand")
    if strand_val is None and isinstance(entry.get("metadata"), dict):
        strand_val = entry["metadata"].get("strand")
    strand_char = "+" if str(strand_val) not in {"-", "-1"} else "-"
    chrom_label = entry.get("transcript_id") or entry.get("id") or iso_label

    rows: List[List[Any]] = []
    seen_rows: Set[Tuple[str, int, int, str, int, str]] = set()
    motif_counts: Dict[str, int] = {motif: 0 for motif in motifs}
    seq_upper = str(cdna_seq).upper()

    for motif in motifs:
        search_terms: List[str]
        if strand_mode == "both":
            rc = _revcomp_iupac(motif)
            search_terms = [motif]
            if rc and rc != motif:
                search_terms.append(rc)
        elif strand_mode == "transcribed" and strand_char == "-":
            search_terms = [_revcomp_iupac(motif)]
        else:
            search_terms = [motif]

        for search_motif in search_terms:
            regex = regex_cache.get(search_motif)
            if regex is None:
                continue
            for match in regex.finditer(seq_upper):
                hit_start0 = int(match.start())
                hit_end = hit_start0 + len(search_motif)
                if hit_end <= hit_start0:
                    continue
                label = f"motif_{motif}"
                bed_row = (str(chrom_label), hit_start0, hit_end, label, 0, strand_char)
                if bed_row in seen_rows:
                    continue
                seen_rows.add(bed_row)
                rows.append([bed_row[0], bed_row[1], bed_row[2], bed_row[3], bed_row[4], bed_row[5]])
                motif_counts[motif] = motif_counts.get(motif, 0) + 1
                if max_hits is not None and len(rows) >= max_hits:
                    break
            if max_hits is not None and len(rows) >= max_hits:
                break
        if max_hits is not None and len(rows) >= max_hits:
            break

    summary: Dict[str, Any] = {
        "motifs": motifs,
        "motifs_input": motifs_input,
        "motif_input_alphabet": motif_input_alphabet,
        "operator": operator,
        "strand_mode": strand_mode,
        "max_hits": max_hits,
        "target_level": target_level,
        "hit_count": len(rows),
        "hits_by_motif": motif_counts,
        "source_regions": 1,
        "isoform_label": iso_label,
        "transcript_id": str(chrom_label),
        "cdna_length": len(seq_upper),
    }
    if not rows:
        summary["error"] = "motif_hits_empty"
    return rows, summary


def _compute_gene_span(structured_goal: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    spans: Dict[str, Dict[str, Any]] = {}

    def _update_span(chrom_raw: Any, start_val: Any, end_val: Any, strand_val: Any) -> None:
        if chrom_raw is None or start_val is None or end_val is None:
            return
        try:
            start_bp = int(start_val)
            end_bp = int(end_val)
        except Exception:
            return
        low = min(start_bp, end_bp)
        high = max(start_bp, end_bp)
        start0 = max(0, low - 1)
        chrom_short, chrom_pref = _normalize_chromosome_label(chrom_raw)
        chrom_norm = chrom_pref or chrom_short or str(chrom_raw)
        span = spans.get(chrom_norm)
        if not span:
            spans[chrom_norm] = {
                "chrom": chrom_norm,
                "chrom_short": chrom_short,
                "chrom_pref": chrom_pref,
                "start0": start0,
                "end": high,
                "strand": strand_val,
                "count": 1,
            }
            return
        span["start0"] = min(span["start0"], start0)
        span["end"] = max(span["end"], high)
        span["count"] = int(span.get("count", 0)) + 1
        if not span.get("strand") and strand_val:
            span["strand"] = strand_val

    isoform_transcripts = structured_goal.get("isoform_transcripts")
    if isinstance(isoform_transcripts, dict):
        for entry in isoform_transcripts.values():
            if not isinstance(entry, dict):
                continue
            chrom_entry = entry.get("chrom") or (entry.get("metadata") or {}).get("seq_region_name")
            strand_entry = entry.get("strand") or (entry.get("metadata") or {}).get("strand")
            for exon in entry.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                chrom = exon.get("seq_region_name") or chrom_entry
                _update_span(chrom, exon.get("start"), exon.get("end"), strand_entry)

    gene_wide = structured_goal.get("gene_wide_exons")
    if isinstance(gene_wide, dict):
        chrom_hint = gene_wide.get("chrom_hint")
        strand_hint = gene_wide.get("strand_hint")
        for exon in gene_wide.get("exons") or []:
            if not isinstance(exon, dict):
                continue
            chrom = exon.get("chrom") or chrom_hint
            _update_span(chrom, exon.get("start"), exon.get("end"), exon.get("strand") or strand_hint)

    if not spans:
        gene_symbol = structured_goal.get("gene_symbol")
        species = structured_goal.get("species")
        gene_id = structured_goal.get("gene_id")
        if gene_symbol:
            try:
                transcript_id = reference_sequences._pick_canonical_transcript_id(str(gene_symbol), str(species or "human"), gene_id=gene_id)
            except Exception:
                transcript_id = None
            if transcript_id:
                try:
                    tx = reference_choice._fetch_transcript_structure(transcript_id)
                except Exception:
                    tx = None
                if isinstance(tx, dict):
                    chrom_hint = tx.get("seq_region_name")
                    strand_hint = tx.get("strand")
                    for exon in tx.get("exons_tx") or []:
                        if not isinstance(exon, dict):
                            continue
                        chrom = exon.get("seq_region_name") or chrom_hint
                        _update_span(chrom, exon.get("start"), exon.get("end"), exon.get("strand") or strand_hint)

    if not spans:
        return None
    ranked = sorted(
        spans.values(),
        key=lambda s: (int(s.get("count", 0)), int(s.get("end", 0)) - int(s.get("start0", 0))),
        reverse=True,
    )
    return ranked[0]


def _pick_encode_peak_candidate(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(result, dict):
        return None
    selected = result.get("selected")
    if isinstance(selected, dict) and selected.get("file_format") == "bed":
        return selected
    candidates = result.get("candidates") if isinstance(result.get("candidates"), list) else []
    for candidate in candidates:
        if isinstance(candidate, dict) and candidate.get("file_format") == "bed":
            return candidate
    return selected if isinstance(selected, dict) else None
