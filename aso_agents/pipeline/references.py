"""Check reference assets and apply provisioning decisions."""

import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from . import (
    checkpoints as checkpoint_store, clarifications as clarification_rules, exploratory, goal_audit,
    programs as program_rules, recommendations as panel_review, runtime as runtime_services,
    stage as stage_control, state as run_state, target_questions, task_graph as task_dependencies,
    tasks as task_results, tiling as tiling_tools,
)
from .review_agents import TARGET_FEATURE_MAPPING_QUESTION
from .runtime import _coerce_standard_exon_constraint_label
from agents import function_tool
from aso_agents.run_layout import ensure_run_parent
from aso_agents.runtime_binaries import (
    bowtie_1_install_hint, bowtie_1_ready, ensure_bowtie_1, ensure_run_runtime, snakemake_install_hint,
    snakemake_ready, tiling_cli_install_hint, tiling_cli_missing, tiling_cli_tools_ready,
)
from aso_agents.species_config import (
    is_static_species, normalize_species, resolve_ensembl_species, set_reference_data_root,
)
from aso_agents.splice_eval_assets import ensure_splicetransformer_assets
from aso_agents.splicing_agent import (
    OPENSPLICEAI_CONDA_ENV, OPENSPLICEAI_MODEL_PATH, OPENSPLICEAI_MODELS_URL,
    OPENSPLICEAI_MOUSE_10000NT_URL, OPENSPLICEAI_SCRIPT, resolve_openspliceai_model,
    SPLICETRANSFORMER_WEIGHTS_URL,
)
from aso_agents.transcript_chooser_agent import _source_identifier_matches


def _required_tiling_reference_files(species: Optional[str]) -> List[str]:
    species_key = normalize_species(species)
    species_cfg = runtime_services.get_species_config(species_key)
    bowtie_prefix = Path(species_cfg.bowtie_prefix)
    required = [
        str(species_cfg.genome_fasta),
        str(species_cfg.chrom_sizes_path),
        str(species_cfg.gtf_path),
        f"{bowtie_prefix}.1.ebwt",
        f"{bowtie_prefix}.2.ebwt",
        f"{bowtie_prefix}.3.ebwt",
        f"{bowtie_prefix}.4.ebwt",
        f"{bowtie_prefix}.rev.1.ebwt",
        f"{bowtie_prefix}.rev.2.ebwt",
    ]
    if str(getattr(species_cfg, "conservation_mode", "available") or "available") != "disabled":
        required.extend([str(species_cfg.phastcons_path), str(species_cfg.phylop_path)])
    return required


def _required_human_splice_eval_files() -> List[str]:
    from aso_agents.splice_eval_assets import required_splicetransformer_files

    return [str(path) for path in required_splicetransformer_files()]


def _required_openspliceai_files(model_path: Optional[str] = None) -> List[str]:
    return [
        str(OPENSPLICEAI_SCRIPT),
        str(model_path or OPENSPLICEAI_MODEL_PATH),
    ]


def _openspliceai_runtime_missing_reason() -> str:
    if OPENSPLICEAI_CONDA_ENV:
        if not shutil.which("conda"):
            return "conda executable missing"
        try:
            proc = subprocess.run(
                ["conda", "env", "list", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                return (proc.stderr or proc.stdout or "conda env list failed").strip()
            payload = json.loads(proc.stdout or "{}")
            env_paths = payload.get("envs") if isinstance(payload, dict) else []
            env_names = {Path(str(path)).name for path in env_paths if str(path).strip()}
            if OPENSPLICEAI_CONDA_ENV not in env_names:
                return f"conda env {OPENSPLICEAI_CONDA_ENV!r} not found"
        except Exception as exc:
            return f"conda env check failed: {exc}"
        return ""
    try:
        import importlib.util

        if importlib.util.find_spec("openspliceai") is None:
            return "openspliceai package not importable in current Python environment"
    except Exception as exc:
        return f"openspliceai import check failed: {exc}"
    return ""


def _preflight_species_keys(structured_goal: Dict[str, Any]) -> List[str]:
    species_keys: List[str] = []

    def _add(value: Any) -> None:
        key = normalize_species(str(value)) if value not in (None, "") else ""
        if key and key not in species_keys:
            species_keys.append(key)

    _add(structured_goal.get("species") or "human")
    try:
        for species_key in panel_review._requested_species_from_contexts(None, structured_goal):
            _add(species_key)
    except Exception:
        pass
    return species_keys or ["human"]


def _preflight_reference_requirements(run_dir: str) -> Dict[str, Any]:
    context = stage_control._goal_payload_context(run_dir)
    structured_goal = context.get("structured_goal") if isinstance(context.get("structured_goal"), dict) else {}
    primary_species = normalize_species(structured_goal.get("species") or stage_control._extract_species_from_run(run_dir) or "human")
    species_keys = _preflight_species_keys(structured_goal)
    run_splice_eval = stage_control._resolve_run_splice_eval(run_dir)

    programs = program_rules._design_programs(structured_goal)
    gapmer_only = bool(
        (programs and all(program.get("modality") == "gapmer" for program in programs))
        or (not programs and structured_goal.get("intent") == "knockdown")
    )
    resource_operations = {
        key: (["ortholog_cdna_conservation"] if key != primary_species and gapmer_only
              else ["genomic_tiling_and_mapping"])
        for key in species_keys
    }
    for key in structured_goal.get("off_target_species") or []:
        species_key = normalize_species(key)
        if species_key not in species_keys:
            species_keys.append(species_key)
        resource_operations.setdefault(species_key, []).append("genomic_offtarget_screening")
    if run_splice_eval:
        resource_operations[primary_species].append("splice_prediction")

    required: List[str] = []
    missing: List[str] = []
    missing_components: List[str] = []
    missing_requirements: List[str] = []
    hints: List[str] = []
    species_status: Dict[str, Dict[str, Any]] = {}
    downloadable_species: List[str] = []
    unresolved_species: Dict[str, Any] = {}
    model_missing_species: List[str] = []
    download_default_dirs: Dict[str, str] = {}

    for species_key in species_keys:
        species_resolution = resolve_ensembl_species(species_key)
        cfg = runtime_services.get_species_config(species_key)
        species_entry: Dict[str, Any] = {
            "species": species_key,
            "operations": resource_operations[species_key],
            "ensembl": species_resolution,
            "reference_source": getattr(cfg, "reference_source", "static"),
            "conservation_mode": getattr(cfg, "conservation_mode", "available"),
        }
        if species_resolution.get("status") != "resolved":
            species_entry["status"] = "unresolved_species"
            species_entry["error"] = species_resolution.get("error") or species_resolution.get("status")
            unresolved_species[species_key] = species_resolution
            missing_components.append("species_resolution")
            missing_requirements.append(f"{species_key} organism present in Ensembl")
            species_status[species_key] = species_entry
            continue

        if run_splice_eval and species_key == primary_species and not is_static_species(species_key):
            model_info = resolve_openspliceai_model(species_key)
            species_entry["openspliceai_model"] = model_info
            if model_info.get("error"):
                if "splice_eval" not in missing_components:
                    missing_components.append("splice_eval")
                missing_requirements.append(f"{species_key} OpenSpliceAI model")
                model_missing_species.append(species_key)
                env_key = f"OPENSPLICEAI_MODEL_{species_key.upper()}"
                download_url = str(model_info.get("download_url") or OPENSPLICEAI_MODELS_URL)
                hints.append(
                    f"OpenSpliceAI model for {species_key}: choose a released checkpoint from "
                    f"{download_url} and set {env_key}=/absolute/path/to/model_or_directory."
                )

        needs_genome = any(operation in {"genomic_tiling_and_mapping", "genomic_offtarget_screening"}
                           for operation in resource_operations[species_key])
        tiling_required = _required_tiling_reference_files(species_key) if needs_genome else []
        tiling_groups = stage_control._tiling_reference_requirement_groups(species_key) if needs_genome else []
        species_missing = [path for path in tiling_required if not Path(path).exists()]
        species_missing_set = set(species_missing)
        required.extend(tiling_required)
        missing.extend(species_missing)
        species_entry["required_files"] = tiling_required
        species_entry["missing_files"] = species_missing
        species_entry["download_default_dir"] = str(cfg.genome_fasta.parent)
        download_default_dirs[species_key] = str(cfg.genome_fasta.parent)
        if species_missing:
            if "tiling" not in missing_components:
                missing_components.append("tiling")
            for label, paths in tiling_groups:
                if any(path in species_missing_set for path in paths):
                    missing_requirements.append(label)
            downloadable_species.append(species_key)
            if is_static_species(species_key):
                script = "python -m aso_agents.reference_assets --species human"
                if species_key == "mouse":
                    script += " --species mouse"
                hints.append(f"Run: {script} (Bowtie 1 .ebwt indexes are required).")
            else:
                hints.append(
                    "Run: python scripts/download_ensembl_reference_assets.py "
                    f"--species {species_key} (downloads Ensembl FASTA/GTF and builds Bowtie 1 index)."
                )
        if species_missing:
            species_entry["status"] = "missing_reference_data"
        elif species_key in model_missing_species:
            species_entry["status"] = "missing_openspliceai_model"
        else:
            species_entry["status"] = "ready"
        species_status[species_key] = species_entry

    backend_info = runtime_services.resolve_splice_eval_backend(primary_species)
    splice_backend = str(backend_info.get("backend") or "")
    required_splice_eval: List[str] = []
    openspliceai_runtime_reason = ""
    if run_splice_eval and not backend_info.get("error"):
        if splice_backend == "splicetransformer":
            required_splice_eval = _required_human_splice_eval_files()
        elif splice_backend == "openspliceai":
            required_splice_eval = _required_openspliceai_files(str(backend_info.get("model") or ""))
        required.extend(required_splice_eval)
        splice_missing = [path for path in required_splice_eval if not Path(path).exists()]
        missing.extend(splice_missing)
        if splice_missing:
            if "splice_eval" not in missing_components:
                missing_components.append("splice_eval")
            missing_requirements.append(
                "OpenSpliceAI model/script"
                if splice_backend == "openspliceai"
                else "SpliceTransformer submodule/weights/reference FASTA"
            )
        openspliceai_runtime_reason = (
            _openspliceai_runtime_missing_reason()
            if splice_backend == "openspliceai" and not splice_missing
            else ""
        )
    elif run_splice_eval and backend_info.get("error"):
        if "splice_eval" not in missing_components:
            missing_components.append("splice_eval")
        missing_requirements.append("supported splice-evaluation backend")

    if openspliceai_runtime_reason:
        if "splice_eval" not in missing_components:
            missing_components.append("splice_eval")
        missing_requirements.append(f"OpenSpliceAI runtime ({openspliceai_runtime_reason})")

    if run_splice_eval and backend_info.get("error"):
        if str(backend_info.get("details") or backend_info.get("error") or "").strip():
            hints.append(
                f"No configured OpenSpliceAI model/backend is available for species {primary_species!r}. "
                f"Released models: {OPENSPLICEAI_MODELS_URL}. "
                "Provide a model path via clarification or skip that species/task."
            )
    elif run_splice_eval and splice_backend == "openspliceai":
        model_path = str(backend_info.get("model") or OPENSPLICEAI_MODEL_PATH)
        download_url = str(backend_info.get("download_url") or "")
        if not download_url:
            download_url = OPENSPLICEAI_MOUSE_10000NT_URL if primary_species == "mouse" else OPENSPLICEAI_MODELS_URL
        if OPENSPLICEAI_CONDA_ENV:
            hints.append(
                f"OpenSpliceAI model: {model_path}; ensure conda env {OPENSPLICEAI_CONDA_ENV!r} is available."
            )
        else:
            hints.append(
                f"OpenSpliceAI model: {model_path}; ensure openspliceai is importable in the active Python environment."
            )
        hints.append(f"OpenSpliceAI released models: {download_url}")
    elif run_splice_eval and splice_backend == "splicetransformer":
        hints.append(
            "SpliceTransformer submodule: git submodule update --init --recursive "
            "spliceAI_integration/SpliceTransformer"
        )
        hints.append(
            "SpliceTransformer checkpoint path: "
            "spliceAI_integration/SpliceTransformer/model/weights/SpTransformer_pytorch.ckpt"
        )
        hints.append(f"SpliceTransformer weights: {SPLICETRANSFORMER_WEIGHTS_URL}")
        hints.append("SpliceTransformer reference FASTA/GTF setup: see spliceAI_integration/README.md")

    missing_requirements = list(dict.fromkeys(str(item) for item in missing_requirements if str(item).strip()))
    missing_components = list(dict.fromkeys(str(item) for item in missing_components if str(item).strip()))
    downloadable_species = list(dict.fromkeys(downloadable_species))
    missing = list(dict.fromkeys(missing))
    if not bowtie_1_ready():
        if "bowtie" not in missing_components:
            missing_components.insert(0, "bowtie")
        missing_requirements.insert(0, "Bowtie 1 (bowtie and bowtie-build)")
        hints.insert(0, bowtie_1_install_hint() + ". Do not start the reference download until Bowtie 1 is installed.")
        # Prebuilt Bowtie 2 indexes cannot be used, and a missing bowtie-build
        # cannot finish a human/mouse reference download.
        downloadable_species = []
    if not snakemake_ready():
        insert_at = 1 if missing_components[:1] == ["bowtie"] else 0
        if "snakemake" not in missing_components:
            missing_components.insert(insert_at, "snakemake")
        if "Snakemake" not in missing_requirements:
            missing_requirements.insert(insert_at, "Snakemake")
        hints.insert(insert_at, snakemake_install_hint())
    if not tiling_cli_tools_ready():
        missing_names = tiling_cli_missing()
        if "tiling_cli" not in missing_components:
            missing_components.append("tiling_cli")
        missing_components.extend(name for name in missing_names if name not in missing_components)
        missing_requirements.append(
            "Steric tiling CLI tools (" + ", ".join(missing_names or ["bedtools", "samtools", "featureCounts", "RNAfold", "bedToBigBed"]) + ")"
        )
        hints.append(tiling_cli_install_hint())

    accessibility_runtime_ready = (structured_goal.get("target_accessibility") is not True or shutil.which("RNAplfold") is not None)
    if not accessibility_runtime_ready:
        missing_components.append("target_accessibility")
        missing_requirements.append("RNAplfold (ViennaRNA target accessibility prediction)")
        hints.append("Use an installed ViennaRNA environment with RNAplfold on PATH.")
    error_message = ""
    if missing_requirements:
        error_message = (
            f"reference_data_missing: missing required reference assets or backend support "
            f"({', '.join(missing_requirements)})."
        )

    return {
        "ok": (
            not missing
            and not unresolved_species
            and not model_missing_species
            and not (run_splice_eval and backend_info.get("error"))
            and not openspliceai_runtime_reason
            and accessibility_runtime_ready
            and bowtie_1_ready()
            and snakemake_ready()
            and tiling_cli_tools_ready()
        ),
        "species": primary_species,
        "requested_species": species_keys,
        "species_status": species_status,
        "resource_operations": resource_operations,
        "splice_eval_backend": splice_backend or None,
        "splice_eval_backend_info": backend_info,
        "run_splice_eval": run_splice_eval,
        "required_components": (["tiling"] + (["splice_eval"] if run_splice_eval else [])
                                + (["target_accessibility"] if structured_goal.get("target_accessibility") is True else [])),
        "missing_components": missing_components,
        "missing_requirements": missing_requirements,
        "required_files": required,
        "missing_files": missing,
        "downloadable_species": downloadable_species,
        "download_default_dirs": download_default_dirs,
        "unresolved_species": unresolved_species,
        "model_missing_species": list(dict.fromkeys(model_missing_species)),
        "openspliceai_runtime_missing_reason": openspliceai_runtime_reason,
        "hints": hints,
        "hint": " | ".join(hints) if hints else "",
        "error_message": error_message,
    }


def _reference_preflight_questions(preflight: Dict[str, Any]) -> Tuple[List[str], str, str]:
    questions: List[str] = []
    unresolved = preflight.get("unresolved_species") if isinstance(preflight.get("unresolved_species"), dict) else {}
    if unresolved:
        species_list = ", ".join(sorted(unresolved))
        questions.append(
            f"I could not resolve these organism(s) in Ensembl: {species_list}. "
            "Please provide the exact Ensembl species name(s), or say which species/task to skip."
        )

    backend_info = (
        preflight.get("splice_eval_backend_info")
        if isinstance(preflight.get("splice_eval_backend_info"), dict)
        else {}
    )
    if preflight.get("run_splice_eval") and backend_info.get("error"):
        species = str(preflight.get("species") or "the requested species")
        questions.append(
            f"No splice-evaluation backend/OpenSpliceAI model is configured for {species}. "
            "Provide a local OpenSpliceAI model path for this species, or say to skip this species/task. "
            f"Released models: {OPENSPLICEAI_MODELS_URL}."
        )

    model_missing_species = [
        str(item) for item in (preflight.get("model_missing_species") or []) if str(item).strip()
    ]
    downloadable = [str(item) for item in (preflight.get("downloadable_species") or []) if str(item).strip()]
    if model_missing_species and downloadable:
        defaults = preflight.get("download_default_dirs") if isinstance(preflight.get("download_default_dirs"), dict) else {}
        default_bits = [
            f"{species}: {defaults.get(species)}"
            for species in downloadable
            if defaults.get(species)
        ]
        questions.append(
            "These Ensembl organism(s) are missing required OpenSpliceAI model support and reference assets: "
            f"{', '.join(sorted(set(model_missing_species) | set(downloadable)))}. "
            "Provide a local OpenSpliceAI model path and say where to download references "
            "('download to default' or an absolute directory), or say 'skip'/'stop'. "
            f"Released models: {OPENSPLICEAI_MODELS_URL}."
        )
        if default_bits:
            questions[-1] += " Default reference directories: " + "; ".join(default_bits) + "."
    elif model_missing_species:
        questions.append(
            "These Ensembl organism(s) do not have a configured OpenSpliceAI model: "
            f"{', '.join(model_missing_species)}. Provide a local model path, or say to skip the species/task. "
            f"Released models: {OPENSPLICEAI_MODELS_URL}."
        )

    if downloadable and not model_missing_species:
        defaults = preflight.get("download_default_dirs") if isinstance(preflight.get("download_default_dirs"), dict) else {}
        default_bits = [
            f"{species}: {defaults.get(species)}"
            for species in downloadable
            if defaults.get(species)
        ]
        question = (
            "Reference assets are missing for "
            f"{', '.join(downloadable)}. Should I download them now? "
            "Answer with 'download to default', provide an absolute directory path, or say 'skip'/'stop'."
        )
        if default_bits:
            question += " Default directories: " + "; ".join(default_bits) + "."
        questions.append(question)

    missing_requirements = [
        str(item).strip()
        for item in (preflight.get("missing_requirements") or [])
        if str(item).strip()
    ]
    missing_components = [
        str(item).strip()
        for item in (preflight.get("missing_components") or [])
        if str(item).strip()
    ]
    if not questions and (
        "bowtie" in missing_components
        or "snakemake" in missing_components
        or "tiling_cli" in missing_components
    ):
        runtime_bits = [
            item
            for item in missing_requirements
            if item.startswith("Bowtie") or item == "Snakemake" or item.startswith("Steric tiling CLI")
        ]
        questions.append(
            "Required runtime tools are missing: "
            f"{', '.join(runtime_bits or missing_requirements)}. "
            "I tried to install them automatically before this check. "
            "Install them manually if needed, then rerun, or say 'stop'."
        )
    if not questions and missing_requirements:
        missing_files = [
            str(item).strip()
            for item in (preflight.get("missing_files") or [])
            if str(item).strip()
        ]
        question = (
            "Reference or splice-evaluation assets are missing: "
            f"{', '.join(missing_requirements)}. "
            "Should I install them now? Answer with 'install splice assets', "
            "or say 'skip this species/task'/'stop'."
        )
        if missing_files:
            shown_files = missing_files[:4]
            question += " Missing files include: " + "; ".join(shown_files)
            if len(missing_files) > len(shown_files):
                question += f"; and {len(missing_files) - len(shown_files)} more"
            question += "."
        questions.append(question)

    reason = str(preflight.get("error_message") or "Reference data or splice-evaluation assets are missing.").strip()
    context = str(preflight.get("hint") or "").strip()
    return questions, reason, context


def _reference_clarification_answer_text(state: Dict[str, Any]) -> str:
    chunks: List[str] = []
    try:
        qa_history = clarification_rules._clarification_qa_history(state)
    except Exception:
        qa_history = []
    for item in qa_history:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        text = f"{question}\n{answer}".strip()
        lower = text.lower()
        if any(
            token in lower
            for token in (
                "reference asset",
                "download",
                "openspliceai",
                "splice-evaluation",
                "splicetransformer",
                "install splice",
                "assets installed",
                "ensembl species",
            )
        ):
            chunks.append(answer)
    return "\n".join(chunk for chunk in chunks if chunk).strip()


def _reference_root_from_scoped_clarification(state: Dict[str, Any]) -> str:
    """An attachment/output directory is not a reference installation choice."""
    clarification = state.get("clarification") or {}
    if clarification.get("kind") != "reference_preflight":
        return ""
    decision = target_questions._parse_reference_provisioning_decision(state, state.get("preflight") or {})
    if decision.get("action") != "use_existing":
        return ""
    return str(decision.get("reference_data_root") or "").strip()


def _apply_reference_data_root_choice(root: str) -> str:
    root_text = str(root or "").strip()
    if not root_text:
        return ""
    selected = set_reference_data_root(root_text)
    return str(selected)


@function_tool
def tool_download_reference_assets(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic preflight tool: download approved missing reference assets for requested species."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_download_reference_assets",
        stage_name="preflight",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="preflight",
        invalidation_default_summary="Reference asset download rerun requested; downstream outputs invalidated.",
        invalidate_on_force=False,
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    bowtie_status = ensure_bowtie_1()
    if str(bowtie_status.get("status") or "").strip().lower() != "ok":
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_download_reference_assets",
            stage_name="preflight",
            phase="tool_reference_download_failed",
            error_kind="tool_reference_download_failed",
            error_message="bowtie_1_not_installed",
            details={"run_dir": run_dir, "bowtie": bowtie_status},
            fatal=True,
        )
    request = state.get("reference_download_request") if isinstance(state.get("reference_download_request"), dict) else {}
    species_list = [str(item).strip() for item in (request.get("species") or []) if str(item).strip()]
    if not species_list:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_download_reference_assets",
            stage_name="preflight",
            phase="tool_reference_download_failed",
            error_kind="tool_reference_download_failed",
            error_message="reference_download_request_missing_species",
            details={"run_dir": run_dir},
            fatal=True,
        )

    repo_root = runtime_services._repo_root()
    results: Dict[str, Any] = {}
    requested_dir = str(request.get("download_dir") or "").strip()
    for species_key_raw in species_list:
        species_key = normalize_species(species_key_raw)
        cfg = runtime_services.get_species_config(species_key)
        if is_static_species(species_key):
            cmd = [sys.executable, "-m", "aso_agents.reference_assets", "--species", species_key]
            data_dir = str(cfg.genome_fasta.parent)
            if requested_dir:
                data_dir = str(Path(requested_dir).expanduser().resolve())
            cmd.extend(["--data-dir", data_dir])
            download_env = os.environ.copy()
            download_env["PYTHON"] = sys.executable
            proc = subprocess.run(cmd, cwd=str(repo_root), text=True, env=download_env)
            results[species_key] = {
                "species": species_key,
                "command": cmd,
                "returncode": int(proc.returncode),
                "data_dir": data_dir,
            }
            if proc.returncode != 0:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_download_reference_assets",
                    stage_name="preflight",
                    phase="tool_reference_download_failed",
                    error_kind="tool_reference_download_failed",
                    error_message=f"curated_reference_download_failed:{species_key}:{proc.returncode}",
                    details={"run_dir": run_dir, "results": results},
                    fatal=True,
                )
            continue

        output_json = run_state._write_run_path(run_dir, f"reference_download_{species_key}.json")
        ensure_run_parent(output_json)
        from ..paths import resource_root
        script = resource_root() / "scripts" / "download_ensembl_reference_assets.py"
        cmd = [
            sys.executable,
            str(script),
            "--species",
            species_key,
            "--output-json",
            str(output_json),
        ]
        if requested_dir:
            base_dir = Path(requested_dir).expanduser()
            species_dir = base_dir if len(species_list) == 1 else base_dir / species_key
            cmd.extend(["--species-dir", str(species_dir), "--link-configured-paths"])
        proc = subprocess.run(cmd, cwd=str(repo_root), text=True)
        try:
            manifest = json.loads(output_json.read_text(encoding="utf-8")) if output_json.exists() else {}
        except Exception:
            manifest = {}
        results[species_key] = {
            "species": species_key,
            "command": cmd,
            "returncode": int(proc.returncode),
            "manifest_path": str(output_json),
            "manifest": manifest,
        }
        if proc.returncode != 0 or str(manifest.get("status") or "").strip().lower() not in {"complete", "planned"}:
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_download_reference_assets",
                stage_name="preflight",
                phase="tool_reference_download_failed",
                error_kind="tool_reference_download_failed",
                error_message=f"ensembl_reference_download_failed:{species_key}:{proc.returncode}",
                details={"run_dir": run_dir, "results": results},
                fatal=True,
            )

    state["reference_download_results"] = results
    selected_reference_root = str(Path(requested_dir).expanduser().resolve()) if requested_dir else ""
    if selected_reference_root:
        selected_reference_root = _apply_reference_data_root_choice(selected_reference_root)
        state["reference_data_root"] = selected_reference_root
        try:
            context = tiling_tools._load_goal_context_from_run_dir(run_dir)
            payload = context["payload"]
            final_payload = context["final_payload"]
            structured_goal = context["structured_goal"]
            final_payload["reference_data_root"] = selected_reference_root
            structured_goal["reference_data_root"] = selected_reference_root
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
        except Exception:
            pass
    if isinstance(request, dict):
        request["status"] = "complete"
        request["completed_at"] = run_state._timestamp()
        if selected_reference_root:
            request["reference_data_root"] = selected_reference_root
        state["reference_download_request"] = request
    run_state._save_state(state_path, state, snapshot_reason="reference_assets_downloaded")
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_download_reference_assets",
        status="reference_assets_downloaded",
        phase="reference_assets_downloaded",
        message="Reference assets were downloaded; preflight should be rerun.",
        snapshot_reason="tool_reference_download_complete",
        extra={"reference_download_results": results},
    )


def _persist_preflight_species_identity(run_dir, preflight):
    resolutions = []
    for requested, entry in (preflight.get("species_status") or {}).items():
        resolved = entry.get("ensembl") or {}
        canonical = resolved.get("species_key")
        if resolved.get("status") == "resolved" and canonical and requested != canonical:
            resolutions.append({"requested": requested, "reference_name": canonical})
    if resolutions:
        from aso_agents.reference_decisions import apply_species_resolutions
        context = tiling_tools._load_goal_context_from_run_dir(run_dir)
        apply_species_resolutions(context["structured_goal"], resolutions)
        apply_species_resolutions(context["final_payload"], resolutions)
        checkpoint_store._save_goal_payload(run_dir, context["payload"], context["structured_goal"], context["final_payload"])


@function_tool
def tool_reference_preflight(
    state_path: str,
    force_rerun: bool = False,
    issue_summary: str = "",
) -> Dict[str, Any]:
    """Atomic goal tool: verify reference requirements before compute-heavy branches."""
    prepared = stage_control._prepare_execution_stage(
        state_path=state_path,
        tool_name="tool_reference_preflight",
        stage_name="preflight",
        force_rerun=force_rerun,
        issue_summary=issue_summary,
        invalidation_stage="preflight",
        invalidation_default_summary="Preflight rerun requested; downstream outputs invalidated.",
    )
    if prepared.get("status") != "ok":
        return prepared
    state_path = str(prepared.get("state_path") or state_path)
    state = prepared["state"]
    run_dir = prepared["run_dir"]
    cached_preflight = state.get("preflight")
    if not prepared.get("force_stage") and isinstance(cached_preflight, dict) and cached_preflight.get("ok") is True:
        _persist_preflight_species_identity(run_dir, cached_preflight)
        return stage_control._promote_atomic_status(
            state_path=state_path,
            tool_name="tool_reference_preflight",
            status="preflight_ready",
            phase="preflight_ready",
            message="Reference preflight reused from prior successful validation.",
            snapshot_reason="tool_reference_preflight_cached_complete",
            extra={"preflight": cached_preflight, "cached": True},
        )
    ensure_run_runtime()
    preflight = _preflight_reference_requirements(run_dir)
    _persist_preflight_species_identity(run_dir, preflight)
    state["preflight"] = preflight
    if not preflight.get("ok"):
        decision = target_questions._parse_reference_provisioning_decision(state, preflight)
        if decision.get("action") == "continue" and decision.get("species_resolutions"):
            from aso_agents.reference_decisions import apply_species_resolutions
            context = tiling_tools._load_goal_context_from_run_dir(run_dir)
            changed = apply_species_resolutions(context["structured_goal"], decision["species_resolutions"])
            apply_species_resolutions(context["final_payload"], decision["species_resolutions"])
            if changed:
                checkpoint_store._save_goal_payload(run_dir, context["payload"], context["structured_goal"], context["final_payload"])
                preflight = _preflight_reference_requirements(run_dir)
                state["preflight"] = preflight
                if preflight.get("ok"):
                    run_state._save_state(state_path, state, snapshot_reason="reference_identity_applied")
                    return stage_control._promote_atomic_status(state_path=state_path, tool_name="tool_reference_preflight",
                        status="preflight_ready", phase="preflight_ready", message="Reference identity resolved.",
                        snapshot_reason="reference_identity_preflight_complete", extra={"preflight": preflight})
        model_path = str(decision.get("model_path") or "").strip() if decision.get("action") != "ask" else ""
        if model_path:
            model_species = [
                str(item) for item in (preflight.get("model_missing_species") or []) if str(item).strip()
            ] or [str(preflight.get("species") or "")]
            if len(model_species) != 1:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    stage_name="preflight",
                    phase="tool_reference_preflight_failed",
                    error_kind="missing_reference_data",
                    error_message="multiple_species_missing_openspliceai_model; provide one model path per species",
                    details={"run_dir": run_dir, "preflight": preflight, "answer": decision.get("answer")},
                    fatal=True,
                )
            registered = target_questions._register_openspliceai_model(model_species[0], model_path)
            state["openspliceai_model_registration"] = registered
            if registered.get("error"):
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    stage_name="preflight",
                    phase="tool_reference_preflight_failed",
                    error_kind="missing_reference_data",
                    error_message=str(registered.get("error")),
                    details={"run_dir": run_dir, "preflight": preflight},
                    fatal=True,
                )
            preflight = _preflight_reference_requirements(run_dir)
            state["preflight"] = preflight
            if preflight.get("ok"):
                run_state._save_state(state_path, state, snapshot_reason="reference_preflight_recomputed")
                return stage_control._promote_atomic_status(
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    status="preflight_ready",
                    phase="preflight_ready",
                    message="Reference preflight completed.",
                    snapshot_reason="tool_reference_preflight_complete",
                    extra={"preflight": preflight},
                )

        if decision.get("action") == "install_splice":
            install_result = ensure_splicetransformer_assets()
            state["splice_eval_asset_install"] = install_result
            preflight = _preflight_reference_requirements(run_dir)
            state["preflight"] = preflight
            if preflight.get("ok"):
                run_state._save_state(state_path, state, snapshot_reason="reference_preflight_splice_assets_installed")
                return stage_control._promote_atomic_status(
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    status="preflight_ready",
                    phase="preflight_ready",
                    message="Splice-evaluation assets were installed and preflight completed.",
                    snapshot_reason="tool_reference_preflight_complete",
                    extra={"preflight": preflight, "splice_eval_asset_install": install_result},
                )
            if install_result.get("error"):
                hints = list(preflight.get("hints") or [])
                hints.insert(0, str(install_result.get("error")))
                preflight["hints"] = hints
                preflight["hint"] = " | ".join(str(item) for item in hints if str(item).strip())
                state["preflight"] = preflight

        if (
            decision.get("action") == "download"
            and preflight.get("downloadable_species")
            and not preflight.get("model_missing_species")
        ):
            download_request = target_questions._prepare_reference_download_request(state, preflight, decision)
            if download_request.get("error"):
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    stage_name="preflight",
                    phase="tool_reference_preflight_failed",
                    error_kind="missing_reference_data",
                    error_message=str(download_request.get("error")),
                    details={"run_dir": run_dir, "preflight": preflight},
                    fatal=True,
                )
            state["reference_download_request"] = download_request
            run_state._save_state(state_path, state, snapshot_reason="reference_download_requested")
            return stage_control._promote_atomic_status(
                state_path=state_path,
                tool_name="tool_reference_preflight",
                status="reference_download_requested",
                phase="reference_download_requested",
                message="Reference asset download was approved and queued.",
                snapshot_reason="tool_reference_preflight_download_requested",
                extra={"preflight": preflight, "reference_download_request": download_request},
            )

        if decision.get("action") == "use_existing":
            try:
                selected_root = _apply_reference_data_root_choice(str(decision.get("reference_data_root") or ""))
            except Exception as exc:
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    stage_name="preflight",
                    phase="tool_reference_preflight_failed",
                    error_kind="missing_reference_data",
                    error_message=f"reference_data_root_apply_failed:{exc}",
                    details={"run_dir": run_dir, "preflight": preflight, "answer": decision.get("answer")},
                    fatal=True,
                )
            context = tiling_tools._load_goal_context_from_run_dir(run_dir)
            payload = context["payload"]
            final_payload = context["final_payload"]
            structured_goal = context["structured_goal"]
            if selected_root:
                final_payload["reference_data_root"] = selected_root
                structured_goal["reference_data_root"] = selected_root
                state["reference_data_root"] = selected_root
                checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            preflight = _preflight_reference_requirements(run_dir)
            state["preflight"] = preflight
            if preflight.get("ok"):
                run_state._save_state(state_path, state, snapshot_reason="reference_preflight_recomputed")
                return stage_control._promote_atomic_status(
                    state_path=state_path,
                    tool_name="tool_reference_preflight",
                    status="preflight_ready",
                    phase="preflight_ready",
                    message="Reference preflight completed using the provided local reference-data directory.",
                    snapshot_reason="tool_reference_preflight_existing_root_complete",
                    extra={"preflight": preflight, "reference_data_root": selected_root},
                )

        if decision.get("action") == "skip":
            context = tiling_tools._load_goal_context_from_run_dir(run_dir)
            payload = context["payload"]
            final_payload = context["final_payload"]
            structured_goal = context["structured_goal"]
            skip_record = {
                "status": "skipped",
                "reason": "reference_preflight_skip_requested_by_user",
                "answer": decision.get("answer"),
                "preflight": preflight,
                "skipped_at": run_state._timestamp(),
            }
            final_payload["reference_preflight_skip"] = skip_record
            structured_goal["reference_preflight_skip"] = skip_record
            checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
            state["preflight"] = preflight
            state["reference_preflight_skip"] = skip_record
            state["status"] = "reference_preflight_skipped"
            state["phase"] = "reference_preflight_skipped"
            state["last_error"] = None
            state["pending_questions"] = []
            run_state._mark_last_tool(state, "tool_reference_preflight", "ok")
            run_state._event(state, "reference_preflight_skipped", "Reference preflight was skipped by user request.")
            run_state._save_state(state_path, state, snapshot_reason="reference_preflight_skipped")
            return {
                "status": "ok",
                "state_path": str(run_state._state_path_to_obj(state_path)),
                "run_dir": run_dir,
                "skipped": True,
                "preflight": preflight,
            }

        if decision.get("action") == "stop":
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_reference_preflight",
                stage_name="preflight",
                phase="tool_reference_preflight_failed",
                error_kind="missing_reference_data",
                error_message="reference_preflight_stop_requested_by_user",
                details={"run_dir": run_dir, "preflight": preflight, "answer": decision.get("answer")},
                fatal=True,
            )

        questions, reason, context_text = _reference_preflight_questions(preflight)
        if questions:
            clarification = state.get("clarification")
            if not isinstance(clarification, dict):
                clarification = {"isoform_scope_confirmed": False}
                state["clarification"] = clarification
            clarification["kind"] = "reference_preflight"
            clarification["reason"] = reason
            clarification["restart_stage"] = "preflight"
            clarification["requested_at"] = run_state._timestamp()
            clarification["questions_count"] = len(questions)
            if context_text:
                clarification["context"] = context_text
            else:
                clarification.pop("context", None)
            clarification["why_this_matters"] = (
                "The pipeline cannot safely run tiling/off-target mapping or splice evaluation "
                "for this species until the required reference assets and model support are available."
            )
            if preflight.get("downloadable_species"):
                clarification["recommendation"] = (
                    "Use 'download to default' unless you want the large reference files in a custom absolute directory."
                )
                clarification["suggested_answers"] = [
                    "download to default",
                    "download to /absolute/path",
                    "skip this species/task",
                ]
            elif "splice_eval" in (preflight.get("missing_components") or []):
                clarification["recommendation"] = (
                    "Press Enter to install the missing SpliceTransformer submodule, hg38 FASTA, "
                    "and model weights. This can take several minutes."
                )
                clarification["suggested_answers"] = [
                    "install splice assets",
                    "skip this species/task",
                    "stop",
                ]
            else:
                clarification["recommendation"] = "Supply the unresolved reference identifier or the specific missing resource shown above."
                clarification["suggested_answers"] = []
            state["pending_questions"] = list(questions)
            state["status"] = "needs_user_input"
            state["phase"] = "awaiting_clarification"
            state["last_error"] = None
            run_state._mark_last_tool(state, "tool_reference_preflight", "ok")
            run_state._event(state, "awaiting_clarification", "Clarification requested (reference_preflight).")
            run_state._save_state(state_path, state, snapshot_reason="reference_preflight_clarification_requested")
            return {
                "status": "ok",
                "state_path": str(run_state._state_path_to_obj(state_path)),
                "run_dir": run_dir,
                "needs_user_input": True,
                "questions": questions,
                "reason": reason,
                "clarification_kind": "reference_preflight",
                "context": context_text,
                "why_this_matters": clarification["why_this_matters"],
                "recommendation": clarification["recommendation"],
                "suggested_answers": clarification["suggested_answers"],
            }
        missing_files = preflight.get("missing_files") if isinstance(preflight.get("missing_files"), list) else []
        missing_requirements = (
            preflight.get("missing_requirements") if isinstance(preflight.get("missing_requirements"), list) else []
        )
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_reference_preflight",
            stage_name="preflight",
            phase="tool_reference_preflight_failed",
            error_kind="missing_reference_data",
            error_message=str(preflight.get("error_message") or "reference_data_missing"),
            details={
                "species": preflight.get("species"),
                "missing_components": preflight.get("missing_components"),
                "missing_requirements": missing_requirements,
                "missing_files": missing_files,
                "hint": preflight.get("hint"),
                "run_dir": run_dir,
            },
            fatal=True,
        )
    run_state._save_state(state_path, state, snapshot_reason="reference_preflight_recomputed")
    return stage_control._promote_atomic_status(
        state_path=state_path,
        tool_name="tool_reference_preflight",
        status="preflight_ready",
        phase="preflight_ready",
        message="Reference preflight completed.",
        snapshot_reason="tool_reference_preflight_complete",
        extra={"preflight": preflight},
    )


def _compact_target_transcript_identity(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return text.split("::", 1)[0].split(".", 1)[0].casefold()


def _compact_explicit_target_evidence_bindings(
    record: Dict[str, Any],
    explicit_targets: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Bind typed explicit targets to one materialization without interpreting prose."""

    requested = (
        record.get("requested_target")
        if isinstance(record.get("requested_target"), dict)
        else {}
    )
    resolved = (
        record.get("resolved_target")
        if isinstance(record.get("resolved_target"), dict)
        else {}
    )
    declared = (
        record.get("declared_program_target")
        if isinstance(record.get("declared_program_target"), dict)
        else {}
    )
    record_transcripts = {
        identity
        for identity in (
            _compact_target_transcript_identity(
                requested.get("reference_transcript_id")
            ),
            _compact_target_transcript_identity(resolved.get("transcript_id")),
            _compact_target_transcript_identity(declared.get("transcript_id")),
            _compact_target_transcript_identity(declared.get("isoform_label")),
        )
        if identity
    }
    anchor_position = resolved.get("anchor_position")
    if isinstance(anchor_position, bool):
        anchor_position = None
    try:
        anchor_position = int(anchor_position)
    except (TypeError, ValueError):
        anchor_position = None

    materialized_rows = (
        resolved.get("materialized_rows")
        if isinstance(resolved.get("materialized_rows"), list)
        else []
    )
    record_chromosomes: Set[str] = set()
    record_strands: Set[str] = set()
    for row in materialized_rows:
        if not isinstance(row, (list, tuple)):
            continue
        if row:
            record_chromosomes.update(
                alias.casefold() for alias in exploratory._chrom_aliases(row[0])
            )
        if len(row) >= 6:
            strand = str(row[5] or "").strip()
            if strand in {"+", "-"}:
                record_strands.add(strand)

    bindings: List[Dict[str, Any]] = []
    for target_index, target in enumerate(explicit_targets):
        if not isinstance(target, dict):
            continue
        start = target.get("start")
        end = target.get("end")
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        try:
            span_start = min(int(start), int(end))
            span_end = max(int(start), int(end))
        except (TypeError, ValueError):
            continue
        if anchor_position is None or not span_start <= anchor_position <= span_end:
            continue

        target_transcripts = {
            identity
            for identity in (
                _compact_target_transcript_identity(target.get("transcript_id")),
                _compact_target_transcript_identity(target.get("base_isoform_label")),
                _compact_target_transcript_identity(target.get("isoform_label")),
            )
            if identity
        }
        if target_transcripts and not record_transcripts.intersection(
            target_transcripts
        ):
            continue

        target_chromosomes = {
            alias.casefold()
            for alias in exploratory._chrom_aliases(target.get("chrom"))
        }
        if (
            target_chromosomes
            and record_chromosomes
            and not target_chromosomes.intersection(record_chromosomes)
        ):
            continue
        target_strand = str(target.get("strand") or "").strip()
        if (
            target_strand in {"+", "-"}
            and record_strands
            and target_strand not in record_strands
        ):
            continue

        evidence_refs = task_dependencies._normalize_text_list(target.get("evidence_refs"))
        binding: Dict[str, Any] = {
            "source_type": "explicit_splice_target",
            "target_index": target_index,
            "source": str(target.get("source") or "explicit_splice_targets").strip(),
            "chrom": target.get("chrom"),
            "start": span_start,
            "end": span_end,
            "strand": target_strand or None,
            "transcript_id": target.get("transcript_id"),
        }
        if evidence_refs:
            binding["evidence_refs"] = evidence_refs
        bindings.append(binding)
    return bindings


def _resolved_target_reference_identity_evidence(
    record: Dict[str, Any],
    isoforms: Any,
) -> Optional[Dict[str, Any]]:
    """Prove a reference lock from native annotation, never from target labels.

    This proves the selected transcript, ordinal and annotated anchor only. It
    intentionally cannot verify separately named features or spatial exclusions.
    Materialized windows may be offset from the anchor; their geometry is audited
    by the region contract, while their chromosome and strand must agree here.
    """
    requested = record["requested_target"]
    resolved = record["resolved_target"]
    requested_id = str(requested.get("reference_transcript_id") or "").strip()
    resolved_id = str(resolved.get("transcript_id") or "").strip()
    exon_number = _coerce_standard_exon_constraint_label(requested.get("exon_label"))
    resolved_ordinal = _coerce_standard_exon_constraint_label(resolved.get("resolved_exon_label"))
    site = requested.get("anchor_site")
    if (
        not isinstance(isoforms, dict)
        or not requested_id or not resolved_id
        or exon_number is None
        or resolved.get("status") != "materialized"
        or resolved_ordinal is None
        or _coerce_standard_exon_constraint_label(resolved.get("requested_exon_label")) != exon_number
        or site not in {"acceptor", "donor"}
        or resolved.get("anchor_site") != site
    ):
        return None
    proofs = []
    for entry in isoforms.values():
        if not isinstance(entry, dict):
            continue
        metadata = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        source = {**metadata, **entry}
        source["id"] = entry.get("transcript_id") or entry.get("id") or metadata.get("id")
        from ..supplied_reference_identity import verified_supplied_receipt
        supplied_receipt = verified_supplied_receipt(entry, requested_id) if metadata.get("source") == "snapgene" else None
        supplied_proof = (supplied_receipt or {}).get("supplied_reference_identity")
        # Local lookup stamps this provenance on native source metadata. A
        # request-supplied version, label or route-plan alias is not sufficient.
        native_identity = (
            source.get("reference_source") == "local_gtf"
            and source.get("reference_annotation")
            and _source_identifier_matches(source, requested_id)
            and _source_identifier_matches(source, resolved_id)
        )
        supplied_identity = bool(supplied_proof and resolved_id == entry.get("transcript_id"))
        if not (native_identity or supplied_identity):
            continue
        mapping = (entry.get("exon_nomenclature_resolutions") or
                   metadata.get("exon_nomenclature_resolutions") or {}).get(str(exon_number)) or {}
        from ..curated_exon_nomenclature import verified_mapping_for_entry
        if resolved_ordinal != exon_number and not (
            verified_mapping_for_entry(mapping, entry)
            and mapping.get("resolved_transcript_ordinal") == resolved_ordinal
        ):
            continue
        exons = [e for e in entry.get("exons_tx") or []
                 if isinstance(e, dict) and e.get("index") == resolved_ordinal]
        if len(exons) != 1:
            continue
        exon = exons[0]
        start, end = exon.get("start"), exon.get("end")
        if any(not isinstance(v, int) or isinstance(v, bool) for v in (start, end)):
            continue
        source_strand = source.get("strand")
        strand = {1: "+", -1: "-"}.get(source_strand, source_strand)
        chrom = exon.get("seq_region_name") or source.get("chrom") or source.get("seq_region_name")
        if start < 1 or end < start or strand not in {"+", "-"} or not chrom:
            continue
        anchor = start if (strand, site) in {("+", "acceptor"), ("-", "donor")} else end
        actual_anchor = resolved.get("anchor_position")
        if isinstance(actual_anchor, bool) or actual_anchor != anchor:
            continue
        rows = resolved.get("materialized_rows") or []
        chrom_aliases = set(exploratory._chrom_aliases(chrom))
        if not rows or any(
            not isinstance(row, (list, tuple)) or len(row) < 6
            or not chrom_aliases.intersection(exploratory._chrom_aliases(row[0]))
            or row[5] != strand
            for row in rows
        ):
            continue
        versioned_id = source.get("versioned_id") or source["id"]
        if "." not in str(versioned_id) and source.get("version") is not None:
            versioned_id = f"{versioned_id}.{source['version']}"
        proofs.append({
            "source_type": "supplied_reference" if supplied_identity else "local_gtf",
            "reference_annotation": supplied_proof.get("reference_annotation") if supplied_identity else source["reference_annotation"],
            "source_transcript_id": versioned_id,
            "exon_number": resolved_ordinal,
            "chrom": chrom,
            "strand": strand,
            "exon_start_1based": start,
            "exon_end_1based_inclusive": end,
            "anchor_site": site,
            "anchor_position_1based": anchor,
        })
        if supplied_identity:
            proofs[-1]["accession_resolution"] = deepcopy(supplied_receipt)
        if resolved_ordinal != exon_number:
            proofs[-1]["requested_exon_label"] = exon_number
            proofs[-1]["nomenclature_resolution"] = deepcopy(mapping)
    # Duplicate aliases of identical native metadata are harmless. Conflicting
    # resolutions must not be silently selected by dictionary iteration order.
    unique = {json.dumps(p, sort_keys=True): p for p in proofs}
    return next(iter(unique.values())) if len(unique) == 1 else None


def _compact_resolved_target_materialization_records(
    structured_goal: Dict[str, Any],
) -> List[Dict[str, Any]]:
    materialized = structured_goal.get("materialized_region_constraints")
    if not isinstance(materialized, dict):
        return []
    scoped_entries: List[Tuple[str, Any]] = []
    by_program = materialized.get("by_program")
    if isinstance(by_program, dict):
        for program_id, entries in by_program.items():
            if not isinstance(entries, list):
                continue
            scoped_entries.extend((str(program_id or "").strip(), entry) for entry in entries)
    global_entries = materialized.get("global")
    if isinstance(global_entries, list):
        scoped_entries.extend(("", entry) for entry in global_entries)

    programs_by_id = {
        str(program.get("program_id") or "").strip(): program
        for program in structured_goal.get("design_programs") or []
        if isinstance(program, dict)
        and str(program.get("program_id") or "").strip()
    }
    raw_explicit_targets = structured_goal.get("explicit_splice_targets")
    explicit_targets = (
        [raw_explicit_targets]
        if isinstance(raw_explicit_targets, dict)
        else [
            target
            for target in raw_explicit_targets or []
            if isinstance(target, dict)
        ]
    )

    records: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for program_id, entry in scoped_entries:
        if not isinstance(entry, dict):
            continue
        source_type = str(entry.get("source_type") or "").strip()
        summary = (
            entry.get("materialization_summary")
            if isinstance(entry.get("materialization_summary"), dict)
            else {}
        )
        if source_type != "splice_relative_window" or not summary:
            continue
        window = (
            entry.get("splice_relative_window")
            if isinstance(entry.get("splice_relative_window"), dict)
            else {}
        )
        rows = entry.get("materialized_rows")
        compact_rows = []
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, (list, tuple)) and len(row) >= 3:
                    compact_rows.append(list(row[:6]))
        declared_program = programs_by_id.get(program_id, {})
        anchor_resolution = (
            summary.get("anchor_resolution")
            if isinstance(summary.get("anchor_resolution"), dict)
            else {}
        )
        anchor_source = str(anchor_resolution.get("source") or "").strip().lower()
        evidence_capabilities = ["ordinal_identity"]
        if anchor_source == "explicit_splice_target_mapping":
            evidence_capabilities.append("explicit_positive_mapping")
        elif anchor_source == "splice_site_plan_route_signal":
            evidence_capabilities.append("isoform_route_relation")
        if bool(summary.get("authoritative_relation_mapping")):
            evidence_capabilities.append("authoritative_relation_mapping")
        record = {
            "program_id": program_id or None,
            "constraint_id": str(entry.get("constraint_id") or "").strip() or None,
            "declared_program_target": {
                key: deepcopy(declared_program.get(key))
                for key in (
                    "label",
                    "objective",
                    "notes",
                    "transcript_id",
                    "isoform_label",
                    "exon_label",
                    "exon_labels",
                    "site_kind",
                    "target_region",
                )
                if declared_program.get(key) is not None
            },
            "requested_target": {
                "label": str(entry.get("label") or "").strip() or None,
                "reference_transcript_id": str(
                    window.get("reference_transcript_id")
                    or entry.get("exon_numbering_transcript_id")
                    or entry.get("transcript_id")
                    or ""
                ).strip()
                or None,
                "exon_label": window.get("exon_label", entry.get("exon_label")),
                "anchor_site": window.get("anchor_site"),
                "relative_start_nt": window.get("relative_start_nt"),
                "relative_end_nt": window.get("relative_end_nt"),
                "feature_name": window.get("feature_name"),
                "aso_overlap_requirement": entry.get("aso_overlap_requirement"),
            },
            "resolved_target": {
                "status": summary.get("status"),
                "transcript_id": summary.get("transcript_id"),
                "requested_exon_label": summary.get("exon_label"),
                "resolved_exon_label": summary.get("resolved_exon_label"),
                "anchor_site": summary.get("anchor_site"),
                "anchor_position": summary.get("anchor_position"),
                "anchor_resolution": deepcopy(anchor_resolution),
                "evidence_capabilities": evidence_capabilities,
                "materialized_rows": compact_rows,
            },
        }
        identity_evidence = _resolved_target_reference_identity_evidence(
            record, structured_goal.get("isoform_transcripts")
        )
        if identity_evidence:
            evidence_capabilities.append("exact_reference_identity")
            record["resolved_target"]["reference_identity_evidence"] = identity_evidence
        from ..target_geometry import transcript_feature_geometry, explicit_window_geometry
        geometry = transcript_feature_geometry(record, structured_goal.get("isoform_transcripts") or {})
        if geometry:
            record["resolved_target"]["transcript_feature_geometry"] = geometry
            if geometry['selected_feature']['is_splice_junction']:
                evidence_capabilities.append("annotated_junction_geometry")
            window_geometry = explicit_window_geometry(record, geometry)
            if window_geometry:
                record["resolved_target"]["explicit_window_geometry"] = window_geometry
                evidence_capabilities.append("explicit_window_geometry")
        evidence_bindings = _compact_explicit_target_evidence_bindings(
            record,
            explicit_targets,
        )
        if evidence_bindings:
            resolved_target = record["resolved_target"]
            resolved_target["evidence_bindings"] = evidence_bindings
            if "explicit_positive_mapping" not in evidence_capabilities:
                evidence_capabilities.append("explicit_positive_mapping")
            if any(
                binding.get("evidence_refs")
                for binding in evidence_bindings
                if isinstance(binding, dict)
            ) and "authoritative_relation_mapping" not in evidence_capabilities:
                evidence_capabilities.append("authoritative_relation_mapping")
        dedupe_key = json.dumps(record, ensure_ascii=False, sort_keys=True, default=str)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        records.append(record)
    for index, record in enumerate(records):
        record["record_index"] = index
    return records


def _compact_resolved_target_reference_evidence(
    structured_goal: Dict[str, Any],
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    referenced_transcripts: Set[str] = set()
    for record in records:
        requested = record.get("requested_target") if isinstance(record.get("requested_target"), dict) else {}
        resolved = record.get("resolved_target") if isinstance(record.get("resolved_target"), dict) else {}
        for value in (
            requested.get("reference_transcript_id"),
            resolved.get("transcript_id"),
        ):
            text = str(value or "").strip()
            if text:
                referenced_transcripts.add(text)
                referenced_transcripts.add(text.split(".", 1)[0])

    transcript_features: List[Dict[str, Any]] = []
    isoforms = structured_goal.get("isoform_transcripts")
    if isinstance(isoforms, dict):
        for isoform_label, entry in isoforms.items():
            if not isinstance(entry, dict):
                continue
            identifiers = {
                str(isoform_label or "").strip(),
                str(entry.get("transcript_id") or "").strip(),
                str(entry.get("id") or "").strip(),
            }
            identifiers.update(
                identifier.split(".", 1)[0]
                for identifier in list(identifiers)
                if identifier
            )
            if referenced_transcripts and not identifiers.intersection(referenced_transcripts):
                continue
            exons: List[Dict[str, Any]] = []
            for exon in entry.get("exons_tx") or []:
                if not isinstance(exon, dict):
                    continue
                exons.append(
                    {
                        "index": exon.get("index"),
                        "chrom": exon.get("seq_region_name") or entry.get("chrom"),
                        "start": exon.get("start"),
                        "end": exon.get("end"),
                    }
                )
            transcript_features.append(
                {
                    "isoform_label": str(isoform_label or ""),
                    "transcript_id": entry.get("transcript_id") or entry.get("id"),
                    "reference_identity": {
                        key: entry.get(key) or (entry.get("metadata") or {}).get(key)
                        for key in ("versioned_id", "version", "reference_source", "reference_annotation")
                        if entry.get(key) or (entry.get("metadata") or {}).get(key)
                    },
                    "strand": entry.get("strand")
                    or ((entry.get("metadata") or {}).get("strand") if isinstance(entry.get("metadata"), dict) else None),
                    "exons_in_transcript_order": exons,
                    "exon_nomenclature_resolutions": deepcopy(
                        entry.get("exon_nomenclature_resolutions") or
                        (entry.get("metadata") or {}).get("exon_nomenclature_resolutions") or {}
                    ),
                }
            )
            from ..supplied_reference_identity import verified_supplied_receipt
            receipts = [verified_supplied_receipt(entry, reference) for reference in sorted(referenced_transcripts)]
            verified = [receipt for receipt in receipts if receipt]
            if verified:
                transcript_features[-1]["reference_identity"]["supplied_reference_accessions"] = deepcopy(verified)

    splice_sites: List[Dict[str, Any]] = []
    for entry in structured_goal.get("splice_site_plan") or []:
        if not isinstance(entry, dict):
            continue
        if str(entry.get("source") or "").strip().lower() == "explicit_splice_target":
            continue
        splice_sites.append(
            {
                key: deepcopy(entry.get(key))
                for key in (
                    "chrom",
                    "position",
                    "site",
                    "strand",
                    "exon_label",
                    "exon_indices",
                    "present_in",
                    "absent_in",
                    "delta_direction",
                    "delta_per_isoform",
                    "uniqueness",
                    "covers_all_isoforms",
                )
                if entry.get(key) is not None
            }
        )
    explicit_targets = [
        deepcopy(entry)
        for entry in structured_goal.get("explicit_splice_targets") or []
        if isinstance(entry, dict)
    ]
    return {
        "transcript_features": transcript_features,
        "splice_site_plan": splice_sites,
        "explicit_splice_targets": explicit_targets,
    }


def _resolved_target_consistency_review_payload(
    *,
    state: Dict[str, Any],
    structured_goal: Dict[str, Any],
) -> Dict[str, Any]:
    records = _compact_resolved_target_materialization_records(structured_goal)
    clarification_history = []
    for item in clarification_rules._clarification_qa_history(state):
        clarification_history.append(
            {
                "question": str(item.get("question") or "").strip(),
                "answer": str(item.get("answer") or "").strip(),
                "evidence_refs": clarification_rules._clarification_evidence_refs(item),
            }
        )
    from ..feature_name_sources import review_mentions

    mentions = review_mentions(state.get("request"), clarification_history, records)
    return {
        **({"feature_name_mentions": mentions} if mentions else {}),
        "request_evidence": {
            "original_request": str(state.get("request") or "").strip(),
            "clarification_history": clarification_history,
        },
        "materialization_records": records,
        "authoritative_resolution_evidence": _compact_resolved_target_reference_evidence(
            structured_goal,
            records,
        ),
    }


def _review_materialized_target_consistency(
    *,
    state: Dict[str, Any],
    state_path: str,
    run_dir: str,
    payload: Dict[str, Any],
    structured_goal: Dict[str, Any],
    final_payload: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    review_payload = _resolved_target_consistency_review_payload(
        state=state,
        structured_goal=structured_goal,
    )
    records = review_payload.get("materialization_records")
    if not isinstance(records, list) or not records:
        return None
    if not runtime_services.provider_credentials_available():
        return None
    review = goal_audit._run_resolved_target_consistency_sync(review_payload)
    if str(review.get("error") or "").strip():
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_resolved_target_consistency_review_failed",
            error_kind="resolved_target_consistency_review_failed",
            error_message=str(
                review.get("reason")
                or review.get("error")
                or "resolved target consistency review failed"
            ),
            details={"run_dir": run_dir},
        )

    if str(review.get("status") or "").strip().lower() == "consistent":
        verification = goal_audit._run_resolved_target_consistency_verification_sync(
            {
                "review_input": review_payload,
                "proposed_review": review,
            }
        )
        if str(verification.get("error") or "").strip():
            return checkpoint_store._tool_failure(
                state=state,
                state_path=state_path,
                tool_name="tool_materialize_region_constraints",
                stage_name="region_assembly",
                phase="tool_resolved_target_consistency_verification_failed",
                error_kind="resolved_target_consistency_verification_failed",
                error_message=str(
                    verification.get("reason")
                    or verification.get("error")
                    or "resolved target consistency verification failed"
                ),
                details={"run_dir": run_dir},
            )
        initial_review = deepcopy(review)
        if (
            str(verification.get("status") or "").strip().lower()
            == "not_verified"
        ):
            adjudication = goal_audit._run_resolved_target_consistency_adjudication_sync(
                {
                    "review_input": review_payload,
                    "initial_review": initial_review,
                    "verification_challenge": verification,
                }
            )
            if str(adjudication.get("error") or "").strip():
                return checkpoint_store._tool_failure(
                    state=state,
                    state_path=state_path,
                    tool_name="tool_materialize_region_constraints",
                    stage_name="region_assembly",
                    phase="tool_resolved_target_consistency_adjudication_failed",
                    error_kind="resolved_target_consistency_adjudication_failed",
                    error_message=str(
                        adjudication.get("reason")
                        or adjudication.get("error")
                        or "resolved target consistency adjudication failed"
                    ),
                    details={"run_dir": run_dir},
                )
            if (
                str(adjudication.get("status") or "").strip().lower()
                == "needs_clarification"
            ):
                review = {
                    **deepcopy(adjudication),
                    "initial_review": initial_review,
                    "verification": deepcopy(verification),
                    "adjudication": deepcopy(adjudication),
                }
            else:
                review = {
                    **initial_review,
                    "verification": deepcopy(verification),
                    "adjudication": deepcopy(adjudication),
                }
        else:
            review = {
                **review,
                "verification": deepcopy(verification),
            }

    structured_goal["resolved_target_consistency_review"] = deepcopy(review)
    final_payload["resolved_target_consistency_review"] = deepcopy(review)
    if str(review.get("status") or "").strip().lower() != "needs_clarification":
        return None

    question = str(review.get("question") or "").strip()
    reason = str(review.get("reason") or "").strip()
    if not question or not reason:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_resolved_target_consistency_review_failed",
            error_kind="resolved_target_consistency_review_failed",
            error_message="review requested clarification without a question and reason",
            details={"run_dir": run_dir},
        )

    current_task = task_results._current_task_payload(state)
    task_id = str(
        state.get("current_task_id")
        or current_task.get("task_id")
        or ""
    ).strip()
    if not task_id:
        return checkpoint_store._tool_failure(
            state=state,
            state_path=state_path,
            tool_name="tool_materialize_region_constraints",
            stage_name="region_assembly",
            phase="tool_resolved_target_consistency_review_failed",
            error_kind="resolved_target_consistency_review_failed",
            error_message="current design task is unavailable for clarification",
            details={"run_dir": run_dir},
        )

    from ..feature_name_sources import feature_question_context

    checkpoint_store._save_goal_payload(run_dir, payload, structured_goal, final_payload)
    return task_results._block_v2_task_for_clarification(
        state=state,
        state_path=state_path,
        tool_name="tool_materialize_region_constraints",
        run_dir=run_dir,
        task_id=task_id,
        questions=[TARGET_FEATURE_MAPPING_QUESTION],
        reason=reason,
        missing_fields=["target_feature_mapping_missing"],
        artifacts={
            "resolved_target_consistency_review": deepcopy(review),
            "feature_name_mentions": deepcopy(review_payload.get("feature_name_mentions", {})),
        },
        clarification_kind="target_feature_mapping",
        restart_stage="intake",
        context=feature_question_context(review_payload, review),
        why_this_matters="A valid location on the transcript can still refer to a different feature.",
        recommendation="Confirm the intended location using the reference you want us to follow.",
    )
