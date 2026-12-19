"""Cheap checks for avoidable stalls in registered analysis tools.

This is a performance guard for obvious literal directory traversals. The
host still owns the sandbox, process deadlines and resource limits.
"""
import ast
from functools import wraps
import inspect
import posixpath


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


def scoped_analysis(tool):
    """Keep the original tool schema and decline only literal full-tree walks."""
    if not callable(tool) or not getattr(tool, "_is_tool", False):
        return tool
    signature = inspect.signature(tool)
    if "code" not in signature.parameters:
        return tool

    @wraps(tool)
    def run(*args, **kwargs):
        call = signature.bind_partial(*args, **kwargs)
        if root_traversal(call.arguments.get("code")):
            return {"error": "unbounded_directory_search",
                    "details": "This calculation did not run. Use the tool guide, installed paths "
                               "or environment variables to locate the resource. Search only the "
                               "relevant subdirectory. Avoid recursive searches from /."}
        return tool(*args, **kwargs)

    return run
