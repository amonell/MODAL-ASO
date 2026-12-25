"""Bounded execution and artifact verification for generated data analyses."""
from __future__ import annotations

import ast
import csv
import json
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
import subprocess
import sys
from typing import Callable

from aso_agents.artifact_io import file_sha256, write_json
from aso_agents.delimited_tables import open_table
from aso_agents.provider_recovery import INTERRUPTION_SIGNALS, ProviderInterruption
from aso_agents.runtime_warnings import request_check


def _inexact_decimal_boundary_lines(code: str) -> list[int]:
    """Find strict numeric gates built from binary floats and decimal literals.

    This is a conservative syntax-level guard, independent of column names,
    threshold values, gene names and requested outcome. It covers both a
    fraction computed with ``/`` and a decimal parsed with ``float``. A
    generated program can instead compare ``Fraction`` or ``Decimal`` values
    formed from the source strings, then format them for display afterwards.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    def scope_nodes(root: ast.AST):
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                    continue
                stack.append(child)

    scopes = [tree, *(node for node in ast.walk(tree)
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)))]
    lines: set[int] = set()
    for scope in scopes:
        assignments: dict[str, list[ast.AST]] = {}
        nodes = list(scope_nodes(scope))
        for node in nodes:
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
                targets = (node.targets if isinstance(node, ast.Assign)
                           else [node.target])
                for target in targets:
                    if isinstance(target, ast.Name):
                        assignments.setdefault(target.id, []).append(node.value)

        def contains(node: ast.AST, *, decimal_literal: bool, seen: frozenset[str] = frozenset()) -> bool:
            if isinstance(node, ast.Name) and node.id in assignments and node.id not in seen:
                return any(contains(value, decimal_literal=decimal_literal, seen=seen | {node.id})
                           for value in assignments[node.id])
            if decimal_literal:
                if isinstance(node, ast.Constant) and isinstance(node.value, float):
                    return not node.value.is_integer()
            else:
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                    return True
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
                    return True
            return any(contains(child, decimal_literal=decimal_literal, seen=seen)
                       for child in ast.iter_child_nodes(node))

        for node in nodes:
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
                continue
            operands = [node.left, *node.comparators]
            if any(contains(item, decimal_literal=True) for item in operands) and any(
                contains(item, decimal_literal=False) for item in operands
            ):
                lines.add(node.lineno)
    return sorted(lines)


def _file_signature(path: Path) -> tuple[int, str] | None:
    """Fingerprint content; cached network timestamps cannot prove a write."""
    if path.is_symlink() or not path.is_file():
        return None
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            size += len(block)
            digest.update(block)
    return size, digest.hexdigest()


def _archive_previous_outputs(paths: list[Path], local: Path, archived: list[dict]) -> None:
    """Preserve existing declared outputs before requiring new files to appear.

    Only explicit outputs are removed from their old locations. Conventional
    basename aliases may be inputs and are never moved by this helper.
    """
    for path in dict.fromkeys(paths):
        if not path.exists():
            continue
        signature = _file_signature(path)
        if signature is None:
            raise ValueError(f'Declared output is not a regular file: {path}')
        backup = local / 'previous_outputs' / str(len(archived))
        backup.parent.mkdir(parents=True, exist_ok=True)
        with path.open('rb') as source, backup.open('xb') as destination:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        if _file_signature(backup) != signature or _file_signature(path) != signature:
            raise ValueError(f'Previous output changed while being archived: {path}')
        entry = {'path': str(path), 'archive': str(backup), 'sha256': signature[1]}
        # Keep recovery provenance even if a subsequent output cannot be moved
        # or the process exits before its final execution receipt is written.
        with backup.with_suffix('.json').open('x') as metadata:
            metadata.write(json.dumps(entry, indent=2))
            metadata.flush()
            os.fsync(metadata.fileno())
        archived.append(entry)
        path.unlink()


def _promote_same_named_exports(
    directory: Path, required_outputs: list[Path], before: dict[Path, tuple[int, str] | None],
) -> list[tuple[Path, Path]]:
    """Deliver only fresh, unambiguous files saved in conventional work locations.

    A generated program may use the declared export's basename relative to its
    working directory or its output/ subdirectory. The requested absolute path
    remains authoritative. No renamed, stale, multiply written, symlinked or
    already delivered file is substituted.
    """
    names = [path.name for path in required_outputs]
    promoted = []
    for output in required_outputs:
        if names.count(output.name) != 1 or output.exists():
            continue
        candidates = [directory / output.name, directory / "output" / output.name]
        fresh = [source for source in candidates
                 if source != output
                 and not source.parent.is_symlink()
                 and (signature := _file_signature(source)) is not None
                 and signature != before.get(source)]
        if len(fresh) != 1:
            continue
        source = fresh[0]
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            shutil.copyfile(source, temporary)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
        promoted.append((source, output))
    return promoted


def _validate_completed_evaluation_export_rows(payload: dict, required_outputs: list[Path]) -> None:
    """Do not accept header-only exports of completed physical evaluations.

    The native evaluator supplies a structured molecule count to the final
    output writer. If that count is positive, an all-empty set of requested
    tables is a delivery failure, even when every file exists and a generated
    program exits successfully. The writer can repair its source traversal on
    the next attempt; no observations or rows are synthesized here.
    """
    if payload.get("operation") != "render_requested_outputs":
        return
    declared = payload.get("declared_inputs")
    completed = declared.get("completed_run") if isinstance(declared, dict) else None
    evidence = completed.get("evaluation_evidence") if isinstance(completed, dict) else None
    source_rows = sum(
        entry["total_rows"] for entry in evidence or []
        if isinstance(entry, dict) and type(entry.get("total_rows")) is int
        and entry["total_rows"] > 0
    )
    if not source_rows:
        return
    tables = [path for path in required_outputs if path.suffix.lower() in {".csv", ".tsv"}]
    if not tables:
        return
    exported_rows = []
    for path in tables:
        with open_table(path) as handle:
            reader = csv.reader(handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ",")
            next(reader, None)
            exported_rows.append(sum(1 for row in reader if any(value.strip() for value in row)))
    if not any(exported_rows):
        raise ValueError(
            "All requested CSV/TSV exports contain zero data rows, although "
            f"completed native evaluation evidence contains {source_rows} physical molecule rows. "
            "Read the declared completed_run.evaluation_evidence rows or its source_json_path, "
            "then write a source-grounded table; do not treat a header-only file as complete."
        )


def _computed_report_tables(result: dict, directory: Path, root: Path, source_tables: list[Path]) -> list[Path]:
    """Admit explicitly declared tables from this attempt's fresh directory."""
    nested = result.get('sandbox_result')
    views = result.get('report_tables') or (nested.get('report_tables') if isinstance(nested, dict) else [])
    if not isinstance(views, list):
        return []  # The renderer reports invalid/conflicting declarations.
    readonly = {path.resolve() for path in source_tables}
    tables = []
    for view in views:
        if not isinstance(view, dict):
            continue
        path = Path(str(view.get('source_path') or ''))
        if not path.is_absolute():
            path = directory / path
        resolved = path.resolve()
        if resolved in readonly:
            continue
        if path.suffix.lower() not in {'.csv', '.tsv', '.xlsx'}:
            continue
        if (root.resolve() != root or not resolved.is_relative_to(root)
                or any(parent.is_symlink() for parent in [path, *path.parents]
                       if parent.is_relative_to(root))
                or _file_signature(path) is None):
            raise ValueError('An intermediate report table must be a new regular file under '
                             'execution_contract.report_table_views.computed_table_directory: '
                             + str(root) + '. Recreate the table there and update source_path; '
                             'do not reuse a previous attempt or a read-only input as a computed result.')
        tables.append(resolved)
    return list(dict.fromkeys(tables))


class _AnalysisNeedsInput(Exception):
    def __init__(self, outcome: dict):
        self.outcome = outcome


def _withhold_unfinished_exports(originals: dict[Path, Path | None], local: Path) -> None:
    """Keep a paused attempt's partial files and restore any prior deliveries."""
    for index, (path, original) in enumerate(originals.items()):
        if path.exists() or path.is_symlink():
            target = local / 'unfinished_exports' / str(index)
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(path), str(target))
        if original is not None:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                restored = Path(handle.name)
            try:
                shutil.copy2(original, restored)
                restored.replace(path)
            finally:
                restored.unlink(missing_ok=True)


def _review_interrupted(prior: Path) -> bool:
    """Only a recorded pause on an intact, unreviewed program releases an attempt."""
    path = prior / "execution.json"
    program, plan = prior / "generated_code.py", prior / "plan.json"
    if any(p.is_symlink() for p in (prior, path, program, plan)):
        return False
    try:
        info = json.loads(path.read_text())
        return (isinstance(info, dict) and info.get("status") == "interrupted"
                and info.get("interrupted_stage") == "review"
                and isinstance(info.get("interruption_reason"), str) and bool(info["interruption_reason"])
                and type(info.get("attempt")) is int and info["attempt"] == int(prior.name)
                and type(info.get("exit_code")) is int and info["exit_code"] == 0
                and info.get("error") is None and not info.get("restored_output_paths")
                and "contract_review" not in info and not (prior / "contract_review.json").exists()
                and info.get("code_sha256") == file_sha256(program)
                and info.get("plan_file_sha256") == file_sha256(plan))
    except (OSError, ValueError):
        return False


def used_analysis_attempts(directory: Path) -> int:
    """Keep the export retry limit across resumes, including incomplete histories."""
    return sum(not _review_interrupted(p) for p in (directory / "execution_attempts").glob("*")
               if p.is_dir() and p.name.isdigit())


def execute_analysis_program(
    *, directory: Path, payload: dict, generate: Callable[[dict], dict],
    required_outputs: list[Path], timeout_seconds: float | None = None, max_attempts: int = 3,
    readonly_outputs: list[Path] | None = None,
    source_tables: list[Path] | None = None,
    validate_result: Callable[[dict], None] | None = None,
    review_program: Callable[[dict], dict] | None = None,
    first_review_repair: bool = False,
    allow_input_clarification: bool = False,
) -> dict:
    """Repair execution/serialization faults without substituting scientific data.

    Every generated program and error stays on disk. Success requires a valid
    result, an actual summary and all explicitly requested files. An exit-zero
    program that only promises files is incomplete. Opting into first-review
    repair permits one additional attempt if earlier execution failures delay
    the first actionable content review until the regular attempt limit.
    """
    from .analysis_process import analysis_timeout_seconds, run_program
    from .analysis_repair import normalize_fstring_quotes
    timeout_seconds = analysis_timeout_seconds(timeout_seconds)
    payload = {**payload, 'resource_limits': {
        **(payload.get('resource_limits') or {}), 'timeout_seconds': timeout_seconds}}
    directory = directory.resolve()
    required_outputs = [path.resolve() for path in required_outputs]
    readonly_outputs = [path.resolve() for path in (readonly_outputs or [])]
    source_tables = [path.resolve() for path in (source_tables or [])]
    if not set(source_tables).issubset(readonly_outputs):
        raise ValueError('Report source tables must be protected read-only inputs')
    directory.mkdir(parents=True, exist_ok=True)
    result_path, summary_path = directory / 'sandbox_result.json', directory / 'sandbox_summary.md'
    expected_outputs = [result_path, summary_path, *required_outputs]
    if set(expected_outputs) & set(readonly_outputs):
        raise ValueError('Generated output paths must not replace read-only input files')
    errors, attempts = [], []
    retried_pasted_input = False
    original_exports: dict[Path, Path | None] = {}
    pending_exports = None
    last_program = None
    request = dict(payload)
    request['requested_output_paths'] = [str(p) for p in required_outputs]
    request['readonly_output_paths'] = [str(p) for p in readonly_outputs]
    from .analysis_helpers import shared_analysis_helpers, validate_shared_helper_bindings
    execution_contract = {'working_directory': str(directory),
        'result_json': str(result_path), 'summary_markdown': str(summary_path),
        'required_output_files': [str(p) for p in [result_path, summary_path, *required_outputs]],
        'relative_path_base': str(directory), 'readonly_output_files': [str(p) for p in readonly_outputs],
        'report_source_tables': [str(p) for p in source_tables],
        'report_table_views': {
            'declaration': 'sandbox_result.json.report_tables',
            'allowed_source_paths': [str(p) for p in required_outputs
                                     if p.suffix.lower() in {'.csv', '.tsv', '.xlsx'}]
                                    + [str(p) for p in source_tables],
            'workbook_identity': 'For XLSX, source_sheet is the exact worksheet name; '
                                 'header_row is a positive one-based row, default 1. '
                                 'Use unique nonempty headers and computed values, not formulas.',
            'rendering': 'Write {{table:ID}} markers in Markdown and declare id/source_path, '
                         'optional columns, rank_column and preview_limit. The host renders '
                         'after execution; do not import or implement a Markdown binder.',
        },
        'shared_analysis_helpers': shared_analysis_helpers()}
    from .analysis_columns import literal_headers, validate_headers
    declared_headers = literal_headers(str(payload.get("request_text") or ""), required_outputs)
    if declared_headers:
        execution_contract["requested_headers_in_order"] = {
            str(path): list(names) for path, names in declared_headers.items()}
    request['execution_contract'] = execution_contract
    previous = [int(p.name) for p in (directory / "execution_attempts").glob("*") if p.is_dir() and p.name.isdigit()]
    offset = max(previous, default=0)
    review_seen, failed_execution_seen = False, False
    for number in previous:
        prior = directory / 'execution_attempts' / f'{number:02d}'
        review_seen |= (prior / 'contract_review.json').exists()
        try:
            prior_receipt = json.loads((prior / 'execution.json').read_text())
            if not isinstance(prior_receipt, dict):
                raise ValueError('Invalid execution receipt')
        except (OSError, ValueError):
            # An incomplete history cannot prove this is the first review.
            review_seen = True
            continue
        review_seen |= prior_receipt.get('contract_review') is not None or bool(prior_receipt.get('first_review_repair'))
        failed_execution_seen |= bool(prior_receipt.get('error')
                                      and prior_receipt.get('contract_review') is None
                                      and not prior_receipt.get('restored_output_paths'))
    regular_last_attempt = offset + max_attempts
    extra_attempt_authorized = False
    computed_root = (directory / 'computed_tables'
                     if not any(path.suffix.lower() in {'.csv', '.tsv', '.xlsx'}
                                for path in required_outputs) else None)
    if computed_root is not None and any(path.is_relative_to(computed_root) for path in readonly_outputs):
        raise ValueError('The reserved computed_tables directory cannot contain read-only inputs')
    for attempt in range(offset + 1, regular_last_attempt + 1 + int(first_review_repair)):
        if attempt > regular_last_attempt and not extra_attempt_authorized:
            break
        if computed_root is not None:
            execution_contract = {**execution_contract, 'report_table_views': {
                **execution_contract['report_table_views'],
                'computed_table_directory': str(computed_root),
                'computed_table_policy': 'No tabular final output is assigned to this task. '
                    'A short answer needs no computed table. Report it in the summary and '
                    'keep supporting values in the result JSON. When a table is needed for '
                    'the requested report or a downstream task, write the derived CSV, TSV '
                    'or XLSX inside this fresh directory and declare '
                    'their exact paths in report_tables. For a table-only answer, write only '
                    'the {{table:ID}} marker in sandbox_summary.md. The host inserts the table. '
                    'Do not also write out the rows. Computed tables support the analysis summary '
                    'and downstream handoff; they do not replace requested final deliverables. '
                    'The host preserves and clears this directory before each execution. '
                    'Never reuse a previous attempt directory or overwrite a read-only source.',
            }}
            request = {**request, 'execution_contract': execution_contract}
        # A turn that returns no program cannot consume an execution attempt.
        try:
            plan = generate(request)
        except INTERRUPTION_SIGNALS:
            if pending_exports is not None:
                _withhold_unfinished_exports(original_exports, pending_exports)
            raise
        local = directory / 'execution_attempts' / f'{attempt:02d}'
        local.mkdir(parents=True, exist_ok=False)
        protected = {}
        for index, path in enumerate(readonly_outputs):
            backup = local / 'preserved_outputs' / str(index)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            protected[path] = backup
        clarification = None
        input_recheck = None
        review_pause = None
        code = str(plan.get('python_code') or '').strip()
        code, quote_lines = normalize_fstring_quotes(code)
        if quote_lines:
            original_plan = local / 'original_plan.json'
            original_plan.write_text(json.dumps(plan, indent=2))
            plan = {**plan, 'python_code': code}
        (local / 'plan.json').write_text(json.dumps(plan, indent=2))
        code_path = directory / 'generated_code.py'
        code_path.write_text(code)
        (local / 'generated_code.py').write_text(code)
        same_named_before = {
            source: _file_signature(source)
            for path in required_outputs
            for source in (directory / path.name, directory / "output" / path.name)
        }
        stdout = stderr = ''
        exit_code = 1
        promoted: list[tuple[Path, Path]] = []
        archived_outputs: list[dict] = []
        contract_review = None
        computed_tables = []
        computed_archive = None
        try:
            if not code:
                detail = plan.get('error')
                raise ValueError('No executable analysis program was returned'
                                 + (': ' + json.dumps(detail, ensure_ascii=False) if detail else ''))
            from .analysis_dependencies import validate_program_dependencies
            from .analysis_control_flow import validate_program_control_flow
            preflight_errors = []
            for validator in (validate_program_dependencies, validate_program_control_flow,
                              validate_shared_helper_bindings):
                try:
                    validator(code)
                except ValueError as exc:
                    preflight_errors.append(str(exc))
            inexact_lines = _inexact_decimal_boundary_lines(code)
            if inexact_lines:
                preflight_errors.append(
                    'Inexact decimal-boundary comparison at generated code lines '
                    + ', '.join(map(str, inexact_lines))
                    + '. Retain source decimal strings and integer counts as '
                    'Decimal or Fraction through every threshold comparison; '
                    'convert only for final display or serialization.'
                )
            from .analysis_input_paths import declared_input_path_errors
            manifest_path = directory / 'declared_inputs.json'
            manifest = None
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text())
                preflight_errors.extend(declared_input_path_errors(code, directory, manifest))
                # Avoid retaining a second copy of the full tables during execution.
                manifest = ({
                    'request_text': manifest.get('request_text'),
                    'artifact_refs': bool(manifest.get('artifact_refs')),
                    'provided_input_files': bool(manifest.get('provided_input_files')),
                    'clarification_history': bool(manifest.get('clarification_history')),
                } if allow_input_clarification and isinstance(manifest, dict) else None)
            if preflight_errors:
                raise ValueError('Analysis preflight: ' + '; '.join(preflight_errors))
            diagnostic_path = local / "runtime_error.json"
            # A file's presence after a clean start proves creation without
            # relying on delayed/coarse/unstable filesystem timestamps. Keep
            # the previous bytes as evidence, including on unsuccessful retries.
            _archive_previous_outputs(expected_outputs, local, archived_outputs)
            pending_exports = local
            if not original_exports:
                backups = {item['path']: Path(item['archive']) for item in archived_outputs}
                original_exports = {path: backups.get(str(path)) for path in required_outputs}
            if computed_root is not None:
                if computed_root.exists() or computed_root.is_symlink():
                    if computed_root.is_symlink() or not computed_root.is_dir():
                        raise ValueError('The computed_tables directory must be a regular directory')
                    archive = local / 'previous_computed_tables'
                    shutil.move(str(computed_root), str(archive))
                    computed_archive = {'path': str(computed_root), 'archive': str(archive)}
                # Fresh files prove this execution created its observations;
                # the stable path also survives small generated-code repairs.
                computed_root.mkdir()
            (local / 'execution.json').write_text(json.dumps({
                'attempt': attempt, 'status': 'running', 'timeout_seconds': timeout_seconds,
                'program_path': str(local / 'generated_code.py'),
                'required_outputs': [str(p) for p in required_outputs],
                'previous_output_archives': archived_outputs,
            }, indent=2))
            with request_check("analysis_execute", retry=attempt > 1):
                process = run_program([sys.executable, str(Path(__file__).with_name("analysis_runtime.py")),
                    str(code_path.resolve()), str(diagnostic_path.resolve())], directory=directory,
                    timeout=timeout_seconds, stdout_path=local / 'stdout.log', stderr_path=local / 'stderr.log')
            stdout, stderr, exit_code = process.stdout, process.stderr, process.returncode
            if exit_code:
                raise ValueError(f'Analysis program exited {exit_code}: {stderr[-6000:]}')
            # Require a real result and summary before moving same-named
            # working-directory exports to their declared delivery paths.
            if result_path.is_file():
                preview = json.loads(result_path.read_text())
                outcome = preview.get('request_outcome') if isinstance(preview, dict) else None
                if allow_input_clarification and isinstance(outcome, dict) and outcome.get('status') == 'needs_input':
                    if not isinstance(outcome.get('question'), str) or not outcome['question'].strip():
                        raise ValueError('A request for additional input must include a specific question.')
                    _withhold_unfinished_exports(original_exports, local)
                    pending_exports = None
                    from .inline_records import missing_marker_is_present
                    inline_replies = (manifest and manifest["clarification_history"]
                                      and not manifest["artifact_refs"] and not manifest["provided_input_files"]
                                      and (payload.get("declared_inputs") or {}).get("clarification_history"))
                    if (not retried_pasted_input and attempt < regular_last_attempt
                            and (inline_replies or missing_marker_is_present(outcome, manifest, payload.get('request_text')))):
                        # Use one remaining repair, keeping both the question and
                        # normal review. A second question goes to the user.
                        input_recheck = outcome
                        retried_pasted_input = True
                        if inline_replies:
                            raise ValueError(
                                "Check the original request and the replies before asking again. "
                                "In declared_inputs.json read the top-level request_text and each "
                                "question and answer in the top-level clarification_history list. "
                                "Apply the latest relevant answers. If a detail is still missing, ask only for it."
                            )
                        raise ValueError(
                            "The record prefix reported missing occurs in the original request. "
                            "Read the top-level request_text string in declared_inputs.json. "
                            "The file is the manifest itself. Check the record contents and "
                            "ask for clarification if information is still missing."
                        )
                    raise _AnalysisNeedsInput(outcome)
                if isinstance(preview, dict):
                    from .design_workbooks import render_design_workbook_plans
                    render_design_workbook_plans(payload, preview, required_outputs)
                    result_path.write_text(json.dumps(preview, indent=2))
                if isinstance(preview, dict) and summary_path.is_file() and summary_path.read_text().strip():
                    promoted = _promote_same_named_exports(directory, required_outputs, same_named_before)
            missing = [str(p) for p in [result_path, summary_path, *required_outputs] if not p.is_file()]
            if missing:
                if any(item['path'] in missing for item in archived_outputs):
                    raise ValueError('The current attempt did not produce its output files: ' + ', '.join(missing))
                raise ValueError('Requested output files were not created: ' + ', '.join(missing))
            result = json.loads(result_path.read_text())
            if not isinstance(result, dict):
                raise ValueError('sandbox_result.json must contain an object')
            if validate_result is not None:
                validate_result(result)
            if computed_root is not None:
                computed_tables = _computed_report_tables(result, directory, computed_root, source_tables)
            validate_headers(declared_headers)
            from .tabular_reports import render_report_tables
            render_report_tables(result, required_outputs, summary_path,
                                 required=bool(payload.get('require_tabular_report_views')),
                                 source_tables=source_tables, computed_tables=computed_tables)
            _validate_completed_evaluation_export_rows(payload, required_outputs)
            from .analysis_evidence import validate_recorded_export_facts
            validate_recorded_export_facts(payload, required_outputs)
            from .design_workbooks import validate_design_workbooks
            validate_design_workbooks(payload, result, required_outputs)
            if result.get('report_table_rendering') or result.get('design_fact_validation'):
                result_path.write_text(json.dumps(result, indent=2))
            summary = summary_path.read_text().strip()
            if not summary:
                raise ValueError('Analysis summary is empty')
            if review_program is not None:
                from .analysis_review import assess_review, program_digest
                review_input = {
                    "request_text": str(payload.get("request_text") or ""),
                    "task_request_text": payload.get("task_request_text"),
                    "task_type": payload.get("task_type"),
                    "request_envelope": payload.get("request_envelope"),
                    "declared_inputs": payload.get("declared_inputs"),
                    "execution_contract": execution_contract,
                    "program": code, "program_sha256": program_digest(code),
                    "result": result, "summary": summary,
                    "output_paths": [str(path) for path in [*required_outputs, *computed_tables]],
                }
                try:
                    raw_review = review_program(review_input)
                except INTERRUPTION_SIGNALS:
                    raise
                except Exception as exc:
                    # A review transport failure is not a scientific finding or
                    # a reason to rewrite a successfully executed program.
                    raw_review = {"error": f"{type(exc).__name__}: {exc}"}
                contract_review = assess_review(raw_review, code, review_input["request_text"])
                review_path = local / "contract_review.json"
                review_path.write_text(json.dumps({
                    "program_sha256": program_digest(code),
                    "raw_review": raw_review, **contract_review,
                }, indent=2))
                if contract_review["findings"]:
                    raise ValueError("Analysis request requirements not implemented: "
                                     + json.dumps(contract_review["findings"], ensure_ascii=False))
                result["analysis_contract_review"] = {
                    "status": contract_review["status"], "receipt_path": str(review_path)}
                result_path.write_text(json.dumps(result, indent=2))
            error = None
        except INTERRUPTION_SIGNALS as pause:
            # Complete the read-only checks and save a receipt before unwinding.
            review_pause = pause
            error = None
        except _AnalysisNeedsInput as paused:
            clarification = paused.outcome
            error = None
        except (ValueError, SyntaxError, OSError, subprocess.TimeoutExpired) as exc:
            error = f'{type(exc).__name__}: {exc}'
            for _, output in promoted:
                output.unlink(missing_ok=True)
            if isinstance(exc, subprocess.TimeoutExpired):
                exit_code = 124
                stdout = exc.stdout or ''
                stderr = exc.stderr or ''
                stdout = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
                stderr = stderr.decode(errors='replace') if isinstance(stderr, bytes) else stderr
            result, summary = {}, ''
        changed_readonly = []
        for index, (path, backup) in enumerate(protected.items()):
            try:
                changed = path.is_symlink() or not path.is_file() or file_sha256(path) != file_sha256(backup)
            except OSError:
                changed = True
            if changed:
                changed_readonly.append(str(path))
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.is_dir() and not path.is_symlink():
                    shutil.move(str(path), str(local / f'rejected_output_directory_{index}'))
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                    restored = Path(handle.name)
                shutil.copy2(backup, restored)
                restored.replace(path)
        if review_pause is not None:
            _withhold_unfinished_exports(original_exports, local)
        if changed_readonly:
            error = (error + '; ' if error else '') + 'Modified previously delivered files; original contents restored: ' + ', '.join(changed_readonly)
            if review_pause is None:
                for _, output in promoted:
                    output.unlink(missing_ok=True)
            result, summary = {}, ''
        for name, text in [('stdout.log', stdout), ('stderr.log', stderr)]:
            (local / name).write_text(text)
            (directory / name).write_text(text)
        diagnostic_path = local / "runtime_error.json"
        diagnostics = json.loads(diagnostic_path.read_text()) if diagnostic_path.is_file() else {}
        receipt = {'attempt':attempt, 'exit_code':exit_code, 'error':error,
                   'status': 'completed' if error is None else 'timed_out' if exit_code == 124 else 'failed',
                   'timeout_seconds': timeout_seconds,
                   'code_sha256': hashlib.sha256(code.encode()).hexdigest(),
                   'program_path': str(local / 'generated_code.py'),
                   'plan_path': str(local / 'plan.json'),
                   'plan_file_sha256': hashlib.sha256((local / 'plan.json').read_bytes()).hexdigest(),
                   'runtime_diagnostics': diagnostics,
                   'required_outputs':[str(p) for p in required_outputs]}
        if quote_lines:
            receipt['python_compatibility'] = {
                'original_plan_path': str(original_plan),
                'original_plan_sha256': file_sha256(original_plan),
                'fstring_quote_lines': quote_lines,
            }
        if input_recheck is not None:
            receipt['input_recheck'] = input_recheck
        if clarification and error is None:
            receipt.update(status='needs_input', clarification=clarification)
        serialization_path = local / 'serialization.json'
        if serialization_path.is_file():
            receipt['serialization'] = json.loads(serialization_path.read_text())
        if archived_outputs:
            receipt['previous_output_archives'] = archived_outputs
        if contract_review is not None:
            receipt['contract_review'] = {
                'status': contract_review['status'],
                'receipt_path': str(local / 'contract_review.json'),
                'findings_count': len(contract_review['findings']),
            }
        if promoted:
            receipt['promoted_same_named_exports'] = [
                {'source': str(source), 'requested_output': str(output)} for source, output in promoted]
        if readonly_outputs:
            receipt['readonly_outputs'] = [str(p) for p in readonly_outputs]
            receipt['restored_output_paths'] = changed_readonly
        if computed_tables:
            receipt['computed_report_tables'] = [str(path) for path in computed_tables]
        if computed_archive is not None:
            receipt['previous_computed_tables'] = computed_archive
        if (first_review_repair and attempt == regular_last_attempt
                and failed_execution_seen and not review_seen and not changed_readonly
                and contract_review is not None and contract_review['findings']):
            extra_attempt_authorized = True
            receipt['first_review_repair'] = {
                'authorized_attempt': attempt + 1,
                'reason': 'Earlier execution failures delayed the first actionable content review until the regular attempt limit.',
            }
        if attempt > regular_last_attempt:
            receipt['review_repair_from_attempt'] = regular_last_attempt
        review_seen |= contract_review is not None
        failed_execution_seen |= bool(error and contract_review is None and not changed_readonly)
        if error:
            receipt['workspace_files'] = [str(path.relative_to(directory)) for path in sorted(directory.rglob('*'))
                if path.is_file() and not path.is_symlink()
                and path.relative_to(directory).parts[0] != 'execution_attempts'][:200]
        if review_pause is not None:
            cause = review_pause if isinstance(review_pause, ProviderInterruption) else review_pause.args[0]
            receipt.update(status='interrupted', interrupted_stage='review',
                           interruption_reason=cause.reason, pause_batch=cause.pause_batch)
        write_json(local / 'execution.json', receipt)
        if review_pause is not None:
            raise review_pause
        attempts.append(receipt)
        if clarification and error is None:
            return {'ok': False, 'clarification': clarification, 'exit_code': exit_code, 'attempts': attempts}
        if error is None:
            return {'ok':True, 'plan':plan, 'result':result, 'summary':summary,
                    'exit_code':0, 'attempts':attempts}
        errors.append(error)
        if exit_code == 124:
            return {'ok': False, 'plan': plan, 'result': {}, 'summary': '', 'exit_code': 124,
                    'error': error, 'error_code': 'analysis_timeout', 'attempts': attempts,
                    'resource_limits': payload['resource_limits']}
        if code:
            last_program = {'previous_code': code, 'previous_plan': plan, 'error': error,
                            'runtime_diagnostics': diagnostics}
        repair = dict(last_program or {'previous_code': '', 'previous_plan': plan,
                                      'error': error, 'runtime_diagnostics': diagnostics})
        if not code and last_program:
            # A rejected edit is not a replacement program. Preserve the last
            # real code, its bound plan and its execution error for the next edit.
            repair['latest_generation_error'] = error
        request = {**payload, 'requested_output_paths':[str(p) for p in required_outputs],
                   'readonly_output_paths': [str(p) for p in readonly_outputs],
                   'execution_contract': execution_contract,
                   'execution_repair':{**repair, 'previous_attempts': list(attempts),
                       'instruction':'Repair the program and create the requested files using only the same declared inputs. Do not invent missing data or change the requested scientific criteria.'}}
    return {'ok':False, 'plan':plan, 'result':{}, 'summary':'', 'exit_code':exit_code,
            'error':errors[-1], 'attempts':attempts}
