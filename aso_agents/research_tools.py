"""Check registered tool results and prevent avoidable stalls.

The host still owns the sandbox, process deadlines and resource limits.
"""
import ast
from functools import wraps
from hashlib import sha256
import inspect
import json
import posixpath
import re
import subprocess
from threading import Lock
from time import monotonic

from .provider_recovery import ProviderInterruption, interruptible_turn, propagate_worker_interruptions
from .review_limits import local_seconds


def _reported_result(value):
    """Read machine-readable signals without modifying the tool's output."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    # Only the host's final line specifies the process status. Earlier markers
    # can be part of diagnostic output from a nested operation.
    marker = re.search(r"(?:^|\n)\[exit (-?[0-9]+)\]\Z", text)
    if marker:
        if marker[1] != "0":
            return None
        text = text[:marker.start()].strip()
    if text == "null" or re.fullmatch(r"\[\s*\]", text):
        return None
    if text.startswith("{"):
        # A single object can span multiple lines. A printed dictionary can
        # also be a complete first line followed by a human-readable report.
        try:
            return json.loads(text)
        except (ValueError, RecursionError):
            first, _, rest = text.partition("\n")
            if not first.rstrip().endswith("}") or rest.lstrip().startswith("{"):
                return None
            if re.search(r"(?m)^\{", rest):
                return None
            # Use the first record's status and data. Do not let a footer
            # override an error or treat ambiguous record streams as one.
            from .report_values import parse_collection
            record = parse_collection(first)
            return record if isinstance(record, dict) else None
    return text


_TIMEOUTS = {"timeout", "timed_out", "timed out", "analysis_timeout"}
_DIAGNOSTICS = {"exit_code", "returncode", "status", "status_code", "headers", "url", "error",
                "stderr", "ok", "success", "elapsed", "duration", "reason", "message", "details", "pid",
                "job_id", "request_id", "content_length", "progress", "warning", "warnings",
                "elapsed_ms", "elapsed_seconds", "duration_ms", "duration_seconds"}
_NO_RESULT = _TIMEOUTS | {"failed", "failure", "error", "interrupted", "cancelled", "canceled", "pending",
                          "running", "queued", "in_progress", "in progress", "skipped", "unavailable"}


def _status(value):
    return str(value.get("status", "")).strip().lower()


def _has_payload(value):
    if isinstance(value, (str, bytes)):
        return bool(value.strip())
    return bool(value) or (type(value) in (int, float) and value == 0)


def tool_returned(value):
    """Check the tool payload and its machine-readable failure signals."""
    return _returned(_reported_result(value), check_stdout=True)


def _returned(value, *, check_stdout):
    if not isinstance(value, dict):
        return _has_payload(value)
    if not value or value.get("error") or value.get("ok") is False or value.get("success") is False:
        return False
    for key in ("returncode", "exit_code"):
        if key in value and str(value[key]).strip() != "0":
            return False
    if _status(value) in _NO_RESULT:
        return False
    for key in ("status", "status_code"):
        if key not in value:
            continue
        parts = str(value[key]).split(maxsplit=1)
        code = parts[0] if parts else ""
        if key == "status" and isinstance(value[key], str) and not code.isdigit():
            continue
        if not re.fullmatch(r"2[0-9]{2}", code) or code in {"202", "204", "205"}:
            return False
    # A successful exit, a job ID or a byte count cannot establish that
    # the tool returned any of its results. A measured zero still counts.
    fields = value.keys() - _DIAGNOSTICS
    primary = fields & {"stdout", "body", "bytes", "data", "result", "count"}
    for name in primary or fields:
        item = value[name]
        if name == "count":
            if (type(item) is int and item >= 0) or (isinstance(item, str) and item.strip().isdecimal()):
                return True
        elif name == "stdout" and check_stdout and ("exit_code" in value or "returncode" in value):
            # A successful launcher can print an error object from the program
            # it called. Check that one process envelope, never individual rows.
            if isinstance(item, bytes):
                item = item.decode("utf-8", errors="replace")
            if _returned(_reported_result(item), check_stdout=False):
                return True
        elif name == "bytes" and not isinstance(item, (str, bytes)):
            continue
        elif _has_payload(item):
            return True
    return False


def _literal(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _root(path):
    return path.startswith("/") and posixpath.normpath(path).strip("/") == ""


def _arg(call, key):
    if call.args:
        return call.args[0]
    return next((kw.value for kw in call.keywords if kw.arg == key), None)


def root_traversal(code):
    """Find unbounded recursive searches starting at / without evaluating code."""
    if not isinstance(code, str) or "/" not in code:
        return False
    try:
        nodes = list(ast.walk(ast.parse(code)))
    except (RecursionError, SyntaxError, ValueError):
        return False
    modules = {"glob", "pathlib", "os"}
    names = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name in modules:
                    names[item.asname or item.name] = item.name
        if isinstance(node, ast.ImportFrom) and node.module in modules and not node.level:
            for item in node.names:
                names[item.asname or item.name] = node.module + "." + item.name

    def name(expr):
        if isinstance(expr, ast.Name):
            return names.get(expr.id, expr.id)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
            return names.get(expr.value.id, expr.value.id) + "." + expr.attr
        return ""

    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = name(node.func)
        if func in ("os.walk", "os.fwalk") and _root(_literal(_arg(node, "top"))):
            return True
        if func in ("glob.glob", "glob.iglob"):
            pattern = _literal(_arg(node, "pathname"))
            recursive = next((kw.value for kw in node.keywords if kw.arg == "recursive"), None)
            if not (isinstance(recursive, ast.Constant) and recursive.value):
                continue
            prefix = next((_literal(kw.value) for kw in node.keywords if kw.arg == "root_dir"), "")
            pattern = posixpath.join(prefix, pattern)
            head, sep, tail = pattern.partition("**")
            if sep and _root(head) and (not tail or tail.startswith("/")):
                return True
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call):
            owner = node.func.value
            if name(owner.func) not in ("Path", "pathlib.Path") or len(owner.args) != 1:
                continue
            if _root(_literal(owner.args[0])):
                if node.func.attr in ("walk", "rglob"):
                    return True
                if node.func.attr == "glob" and _literal(_arg(node, "pattern")).split("/")[0] == "**":
                    return True
    return False


def _loop_size(expr):
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        if not any(isinstance(x, ast.Starred) for x in expr.elts):
            return len(expr.elts)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "range":
        if 1 <= len(expr.args) <= 3 and all(isinstance(a, ast.Constant) and type(a.value) is int for a in expr.args):
            try:
                return len(range(*(a.value for a in expr.args)))
            except (ValueError, OverflowError):
                pass
    return None


def _indexed_command(call, assignments):
    """Recognize an index argument or a program that typically loads a large index."""
    def resolve(expr):
        return assignments.get(expr.id, expr) if isinstance(expr, ast.Name) else expr

    def indexed(program, flags):
        return (posixpath.basename(program) in {"bowtie", "bowtie2", "bwa", "minimap2", "blastn"}
                or any(flag.partition("=")[0] in {"-x", "--index", "-db", "--db", "--database"} for flag in flags))

    command = resolve(_arg(call, "args"))
    if isinstance(command, (ast.List, ast.Tuple)) and command.elts:
        program = _literal(resolve(command.elts[0]))
        flags = [_literal(x) for x in command.elts[1:]]
        if (posixpath.basename(program) not in {"sh", "bash", "dash", "zsh"}
                or len(flags) < 2 or flags[0] not in {"-c", "-lc"}):
            return indexed(program, flags)
        # Inspect just the literal start of the script. Never expand
        # expressions or treat names in later arguments as programs.
        command = resolve(command.elts[2])
    if isinstance(command, ast.JoinedStr):
        command = command.values[0] if command.values else None
    words = _literal(command).split()
    return bool(words) and indexed(words[0], words[1:])


def _scans_data(expr):
    """An input-dependent range can start one process per position."""
    return (isinstance(expr, ast.Call) and getattr(expr.func, "id", None) == "range"
            and any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "len"
                    for n in ast.walk(expr)))


def _variable_input(process):
    return any(isinstance(node, ast.Name) for kw in process.keywords if kw.arg == "input"
               for node in ast.walk(kw.value))


def repeated_launch(code):
    """Find common subprocess calls inside data loops, including simple wrappers.

    This is an advisory check, not a complexity estimate. Never execute submitted
    code or assume a nonliteral loop bound. Small explicit batches are allowed.
    """
    if not isinstance(code, str) or "subprocess" not in code or "for" not in code:
        return False
    try:
        tree = ast.parse(code)
    except (RecursionError, SyntaxError, ValueError):
        return False
    modules, commands = set(), set()
    launchers = {"run", "Popen", "call", "check_call", "check_output"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(a.asname or a.name for a in node.names if a.name == "subprocess")
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess" and not node.level:
            commands.update(a.asname or a.name for a in node.names if a.name in launchers)

    def launches(call):
        fn = call.func
        if isinstance(fn, ast.Name):
            return fn.id in commands
        return (isinstance(fn, ast.Attribute) and fn.attr in launchers
                and isinstance(fn.value, ast.Name) and fn.value.id in modules)

    assignments = {target.id: n.value for n in tree.body if isinstance(n, ast.Assign)
                   for target in n.targets if isinstance(target, ast.Name)}
    # A one-level helper may contain the process call while its caller loops.
    helpers = {n.name: [c for c in ast.walk(n) if isinstance(c, ast.Call) and launches(c)]
               for n in tree.body if isinstance(n, ast.FunctionDef)}
    for loop in ast.walk(tree):
        if isinstance(loop, (ast.For, ast.AsyncFor)):
            iterables = [loop.iter]
            body = ast.Module(body=loop.body, type_ignores=[])
        elif isinstance(loop, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            iterables = [g.iter for g in loop.generators]
            body = loop.value if isinstance(loop, ast.DictComp) else loop.elt
        else:
            continue
        sizes = [_loop_size(expr) for expr in iterables]
        if all(n is not None and n <= 4 for n in sizes):
            continue
        many = any(n is not None and n >= 32 for n in sizes)
        scans_data = any(_scans_data(expr) for expr in iterables)
        for call in ast.walk(body):
            if not isinstance(call, ast.Call):
                continue
            processes = [call] if launches(call) else helpers.get(getattr(call.func, "id", None), [])
            if not processes or not (many or any(_indexed_command(c, assignments)
                                                  or (scans_data and _variable_input(c)) for c in processes)):
                continue
            args = [*call.args, *(k.value for k in call.keywords if k.arg in ("args", "input"))]
            if any(isinstance(x, ast.Name) for expr in args for x in ast.walk(expr)):
                return True
    return False


def sequential_inputs(code):
    """Fingerprints of literal FASTA inputs consumed sequentially by a Python request.

    Do not touch the host filesystem. Only the analysis tool can resolve the
    paths in its sandbox. Skip ambiguous assignments and short-circuit reads.
    """
    if not isinstance(code, str) or "SeqIO" not in code or "fasta" not in code.lower():
        return set()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return set()
    aliases, assignments = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.name in ("Bio", "Bio.SeqIO"):
                    aliases[item.asname or "Bio"] = item.name if item.asname else "Bio"
        elif isinstance(node, ast.ImportFrom) and node.module in ("Bio", "Bio.SeqIO") and not node.level:
            for item in node.names:
                aliases[item.asname or item.name] = node.module + "." + item.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assignments[node.targets[0].id] = node.value
    seen, reassigned = set(), set()
    reads = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            if node.id in seen:
                reassigned.add(node.id)
            seen.add(node.id)
        elif isinstance(node, ast.For) and not any(isinstance(x, (ast.Break, ast.Return)) for x in ast.walk(node)):
            reads.append(node.iter)
        elif isinstance(node, ast.comprehension):
            reads.append(node.iter)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", None) in ("list", "tuple", "set", "sorted"):
            reads.extend(node.args[:1])
    sources = set()
    for call in reads:
        if not isinstance(call, ast.Call):
            continue
        head = call.func
        parts = []
        while isinstance(head, ast.Attribute):
            parts.insert(0, head.attr)
            head = head.value
        if not isinstance(head, ast.Name) or head.id in seen:
            continue
        if ".".join([aliases.get(head.id, ""), *parts]) != "Bio.SeqIO.parse":
            continue
        fmt = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "format"), None)
        source = _arg(call, "handle")
        if isinstance(source, ast.Name) and source.id not in reassigned:
            source = assignments.get(source.id)
        path = _literal(source)
        if path and _literal(fmt).lower() == "fasta":
            sources.add(sha256(path.encode("utf-8", errors="surrogatepass")).digest())
    return sources


def scoped_analysis(tool):
    """Preserve the tool schema. Give a costly loop one chance to be batched."""
    if not callable(tool) or not getattr(tool, "_is_tool", False):
        return tool
    signature = inspect.signature(tool)
    if "code" not in signature.parameters:
        return tool
    warned = set()
    timed_out = set()
    slow_inputs = {}
    lock = Lock()

    @wraps(tool)
    def run(*args, **kwargs):
        call = signature.bind_partial(*args, **kwargs)
        code = call.arguments.get("code")
        digest = sha256(code.encode("utf-8", errors="surrogatepass")).digest() if isinstance(code, str) else None
        with lock:
            if digest is not None and digest in timed_out:
                return {"error": "previous_timeout",
                        "details": "This calculation timed out earlier and did not run again. "
                                   "Reduce the work or report the missing result."}
        if root_traversal(code):
            return {"error": "unbounded_directory_search",
                    "details": "This calculation did not run. Use the tool guide, installed paths "
                               "or environment variables to locate the resource. Search only the "
                               "relevant subdirectory. Avoid recursive searches from /."}
        sources = sequential_inputs(code)
        if sources:
            with lock:
                delay = max(slow_inputs.get(src, 0) for src in sources)
                if delay and digest not in warned:
                    warned.add(digest)
                    return {"error": "repeated_file_scan",
                            "details": f"An earlier calculation reading this FASTA sequentially took {delay:.0f} seconds. "
                                       "This calculation did not run. Use the supplied index for a local lookup or "
                                       "combine the reads and save the needed results. If a full pass is necessary, "
                                       "resubmit the same code once."}
        if repeated_launch(code):
            with lock:
                if digest not in warned:
                    warned.add(digest)
                    return {"error": "repeated_process_launch",
                            "details": "This calculation did not run. It appears to start an external program "
                                       "inside a loop. Repeated startup can exceed the time limit. Where possible, "
                                       "batch the inputs into one call and retain a result for each input. "
                                       "If separate calls are necessary and bounded, resubmit the same code once."}
        local_seconds()
        started = monotonic()
        try:
            with interruptible_turn():
                value = tool(*args, **kwargs)
        except ProviderInterruption as exc:
            if exc.reason != "analysis_timeout" or exc.pause_batch:
                propagate_worker_interruptions([exc])
        except subprocess.TimeoutExpired:
            pass  # Neither partial stdout nor the command belongs in a reply.
        else:
            reported = _reported_result(value)
            if not (isinstance(reported, dict) and
                    (reported.get("error") == "analysis_timeout" or _status(reported) in _TIMEOUTS)):
                local_seconds()
                return value
        finally:
            elapsed = monotonic() - started
            if sources and elapsed >= 30:
                with lock:
                    slow_inputs.update(dict.fromkeys(sources, elapsed))
        local_seconds()
        with lock:
            if digest is not None:
                timed_out.add(digest)
        return {"error": "analysis_timeout",
                "details": "The calculation timed out. Discard partial results. Do not repeat the same code. "
                           "Reduce the work, batch repeated calls, or report the missing evidence. "
                           "A second timeout will pause this run."}

    return run
