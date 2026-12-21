"""Recognize local input references in caller text and resolve their paths."""

import re
from pathlib import Path
from typing import Any, Dict, List, Set

from . import runtime as runtime_services


def _request_text_artifact_ref_candidates(request_text: str) -> List[Dict[str, Any]]:
    from . import task_graph as task_dependencies
    text = str(request_text or "")
    refs: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _add(raw: Any) -> None:
        cleaned = task_dependencies._clean_request_artifact_path_token(raw)
        if not cleaned or cleaned in seen:
            return
        seen.add(cleaned)
        refs.append({"path": cleaned})

    for match in re.finditer(r"(?<![A-Za-z0-9_])(?:~|/|\./|\.\./)[^\s,;]+", text):
        _add(match.group(0))

    for match in re.finditer(r"(?<![A-Za-z0-9_])runs/goal_[A-Za-z0-9_.-]+", text):
        _add(match.group(0))

    runs_root = runtime_services.managed_runs_root()
    for match in re.finditer(r"(?<![A-Za-z0-9_])(goal_\d+(?:_[A-Za-z0-9_.-]+)?)(?![A-Za-z0-9_.-])", text):
        goal_id = task_dependencies._clean_request_artifact_path_token(match.group(1))
        if not goal_id:
            continue
        direct = runs_root / goal_id
        if direct.exists():
            _add(str(direct))
            continue
        matches = sorted(runs_root.glob(f"{goal_id}*")) if runs_root.exists() else []
        if len(matches) == 1:
            _add(str(matches[0]))

    return refs


def _artifact_ref_is_local_path(ref: str) -> bool:
    text = str(ref or "").strip()
    if not text:
        return False
    scheme, separator, _ = text.partition("://")
    return not (separator and scheme.isascii() and scheme[:1].isalpha()
                and all(char.isalnum() or char in "+.-" for char in scheme))


def _artifact_ref_path(ref: str) -> Path:
    path = Path(str(ref or "").strip()).expanduser()
    if not path.is_absolute():
        path = (runtime_services._repo_root() / path).resolve()
    return path
