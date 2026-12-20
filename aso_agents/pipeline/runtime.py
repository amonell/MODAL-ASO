"""Resolve scalar settings, paths and dependencies shared across pipeline stages."""

import importlib
from pathlib import Path
from typing import Any, Optional

from aso_agents.feature_identity import exon_number
from aso_agents.evaluation_evidence import exact_gene_count_scope  # noqa: F401
from aso_agents.llm_provider import get_provider_config, provider_credentials_available  # noqa: F401
from aso_agents.off_target_expression_agent import annotate_off_target_expression  # noqa: F401
from aso_agents.paths import runs_root as managed_runs_root  # noqa: F401
from aso_agents.species_config import get_species_config  # noqa: F401
from aso_agents.splicing_agent import resolve_splice_eval_backend  # noqa: F401


def _repo_root() -> Path:
    return Path.cwd()


_GOAL_RUNTIME_MODULE: Optional[Any] = None


def _goal_runtime_module() -> Any:
    global _GOAL_RUNTIME_MODULE
    if _GOAL_RUNTIME_MODULE is not None:
        return _GOAL_RUNTIME_MODULE
    _GOAL_RUNTIME_MODULE = importlib.import_module("run_goal_intake")
    return _GOAL_RUNTIME_MODULE


def _coerce_positive_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(str(value).strip())
    except Exception:
        return None
    if parsed <= 0:
        return None
    return parsed


def _coerce_exon_label_int(value: Any) -> Optional[int]:
    """Convert an explicit exon number without reinterpreting a description."""
    return exon_number(value)


def _coerce_standard_exon_constraint_label(value: Any) -> Optional[int]:
    return exon_number(value)


def _coerce_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y", "on"}:
            return True
        if text in {"0", "false", "no", "n", "off"}:
            return False
    return None
