"""Check reference assets and apply provisioning decisions."""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import (
    clarifications as clarification_rules, programs as program_rules, runtime as runtime_services,
    stage as stage_control, target_questions,
)
from aso_agents.runtime_binaries import (
    bowtie_1_install_hint, bowtie_1_ready, snakemake_install_hint, snakemake_ready,
    tiling_cli_install_hint, tiling_cli_missing, tiling_cli_tools_ready,
)
from aso_agents.species_config import (
    is_static_species, normalize_species, resolve_ensembl_species, set_reference_data_root,
)
from aso_agents.splicing_agent import (
    OPENSPLICEAI_CONDA_ENV, OPENSPLICEAI_MODEL_PATH, OPENSPLICEAI_MODELS_URL,
    OPENSPLICEAI_MOUSE_10000NT_URL, OPENSPLICEAI_SCRIPT, resolve_openspliceai_model,
    SPLICETRANSFORMER_WEIGHTS_URL,
)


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
    from aso_agents import pipeline_tools as pipeline_api
    species_keys: List[str] = []

    def _add(value: Any) -> None:
        key = normalize_species(str(value)) if value not in (None, "") else ""
        if key and key not in species_keys:
            species_keys.append(key)

    _add(structured_goal.get("species") or "human")
    try:
        for species_key in pipeline_api._requested_species_from_contexts(None, structured_goal):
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
