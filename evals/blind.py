"""Supply an isolated judge with the comparison packet inline and verify its event stream."""
import io
import json
import os
import re
from zipfile import ZipFile

from .suite import input_names


_DISABLED = (
    "apps", "plugins", "hooks", "multi_agent", "code_mode", "shell_tool", "unified_exec",
    "image_generation", "view_image", "browser_use", "browser_use_external", "in_app_browser",
)
_ENV = (
    "HOME", "USERPROFILE", "SYSTEMROOT", "PATH", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "CODEX_HOME", "CODEX_API_KEY",
)


def environment():
    """Keep the judge's own login and platform paths. Never inherit the worker configuration."""
    return {name: os.environ[name] for name in _ENV if name in os.environ}


def command(directory, schema, model):
    if not re.fullmatch(r"[a-zA-Z0-9][\w./:-]*", model):
        raise ValueError("Invalid Codex review model")
    args = ["codex", "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--sandbox", "read-only", "--cd", str(directory), "--model", model,
            "--output-schema", str(schema), "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0"]
    for feature in _DISABLED:
        args.extend(["--disable", feature])
    return [*args, "-"]


def _fixture(folder, name):
    if not re.fullmatch(r"[\w .-]+", name) or name in {".", ".."}:
        raise ValueError("Invalid filename in review packet")
    path = folder / name
    if folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError(f"Expected a small, local review fixture for {name}")
    raw = path.read_bytes()
    if path.suffix.lower() in {".csv", ".tsv", ".txt", ".fa", ".fasta"}:
        return raw.decode("utf-8-sig")
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Unsupported review input {name}")
    from openpyxl import load_workbook

    with ZipFile(io.BytesIO(raw)) as book:
        if sum(entry.file_size for entry in book.infolist()) > 8_000_000:
            raise ValueError("Workbook exceeds the inline review size")
    wb = load_workbook(io.BytesIO(raw), read_only=True, data_only=False, keep_links=False)
    try:
        sheets = {}
        remaining = 50_000
        for sheet in wb.worksheets:
            if (sheet.max_row or 0) * (sheet.max_column or 0) > remaining:
                raise ValueError("Too many cells for inline review")
            rows = sheets[sheet.title] = []
            for row in sheet.values:
                remaining -= len(row)
                if remaining < 0:
                    raise ValueError("Too many cells for inline review")
                rows.append(row)
        return sheets
    finally:
        wb.close()


def prompt(root, packet, case):
    names = [n for n in input_names(case) if n not in case.get("missing", [])]
    if "inputs" in packet and packet["inputs"] != names:
        raise ValueError("Review files must match the case")
    fixtures = {n: _fixture(root / "inputs", n) for n in names}
    data = json.dumps({**packet, "fixtures": fixtures}, ensure_ascii=False, default=str, allow_nan=False)
    return (root / "JUDGING.md").read_text(encoding="utf-8").strip() + "\n\nReview packet\n" + data


def verdict(stdout):
    """An answer accompanying an external lookup, command or unfinished turn cannot become gold."""
    state = "thread.started"
    answer = None
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event.get("type") if isinstance(event, dict) else None
        if state == "thread.started" and kind == state:
            state = "turn.started"
        elif state == "turn.started" and kind == state:
            state = "running"
        elif state == "running" and kind in {"item.started", "item.updated", "item.completed"}:
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") not in {"agent_message", "reasoning"}:
                raise ValueError("Unexpected tool or item in Codex review")
            if kind == "item.completed" and item["type"] == "agent_message":
                answer = item.get("text")
        elif state == "running" and kind == "turn.completed":
            state = "done"
        else:
            raise ValueError("Unexpected event in Codex review")
    if state != "done" or not isinstance(answer, str) or not answer.strip():
        raise ValueError("Incomplete Codex review")
    result = json.loads(answer)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON review object")
    return result
