"""Shared CodeARC source, argument and input checks for the writing task."""
from __future__ import annotations
import argparse, ast, copy, json, os, random, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


CALL_SECONDS, PROCESS_SECONDS, OUT_CHARS, MAX_TIMEOUTS = 1, 60, 300, 2   # a candidate stops after MAX_TIMEOUTS timed-out calls


def strip_docstring(code):
    """The function's source without its docstring (and without comments: ast.unparse)."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def entry_name(code):
    """The name of the last top-level function (CodeARC's entry point is its only or last function)."""
    names = [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    if not names: raise ValueError("no function in the code")
    return names[-1]


def call_name(invocation):
    """The name of the function that CodeARC's call 'print('Result 1: ' + str(f(ARGS)))' calls, or None."""
    try: tree = ast.parse(invocation.strip())
    except SyntaxError: return None
    calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id not in ("print", "str")]
    return calls[0] if len(calls) == 1 else None


def call_args(invocation):
    """The positional arguments of CodeARC's call 'print('Result 1: ' + str(f(ARGS)))' as one source string 'a, b', or None
    when they are not all literals (or there are keyword arguments)."""
    try: tree = ast.parse(invocation.strip())
    except SyntaxError: return None
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id not in ("print", "str")]
    if len(calls) != 1 or calls[0].keywords: return None
    try: [ast.literal_eval(a) for a in calls[0].args]
    except (ValueError, SyntaxError, TypeError): return None
    return ", ".join(ast.unparse(a) for a in calls[0].args)


def args_value(src): return ast.literal_eval(f"({src},)") if src else ()
def args_src(vals): return ", ".join(repr(v) for v in vals)


def perturb(v):
    """Values of the same type near v."""
    if isinstance(v, bool): return [not v]
    if isinstance(v, int): return [0, v + 1, v - 1, -v, 2 * v]
    if isinstance(v, float): return [0.0, v + 0.5, -v, round(v * 2, 6)]
    if isinstance(v, str): return ["", v[::-1], v[1:], v + v[:1], v.upper(), v.lower()]
    if isinstance(v, list): return [[], v[::-1], v[1:], v + v[:1], sorted(v) if all(isinstance(x, (int, float)) for x in v) else v]
    if isinstance(v, tuple): return [(), v[::-1], v[1:], v + v[:1]]
    if isinstance(v, dict): return [{}]
    return []


def input_pool(base):
    """The CodeARC inputs and the inputs with one argument perturbed, as argument source strings, without duplicates."""
    out, seen = [], set()
    def add(src):
        if src is not None and src not in seen: seen.add(src); out.append(src)
    for src in base: add(src)
    for src in base:
        vals = args_value(src)
        for i, v in enumerate(vals):
            for w in perturb(v): add(args_src(vals[:i] + (w,) + vals[i + 1:]))
    return out


# --------------------------------------------------------------------- running candidates (one process each)


_EMPTY = []
def empty_dir():
    """An empty folder for the candidates' processes (nothing in it can be imported)."""
    if not _EMPTY:
        import tempfile; _EMPTY.append(tempfile.mkdtemp(prefix="codearc-run-"))
    return _EMPTY[0]


SAFE_MODULES = {"typing", "re", "math", "cmath", "collections", "itertools", "functools", "operator", "string", "bisect", "heapq",
                "fractions", "decimal", "statistics", "copy", "numbers", "ipaddress", "hashlib", "pprint", "numpy", "os.path"}
UNSAFE_CALLS = {"exec", "open", "input", "__import__", "breakpoint", "exit", "quit", "globals", "help", "memoryview"}
ESCAPES = {"__globals__", "__builtins__", "__subclasses__", "__code__", "__bases__", "__mro__", "__loader__", "__spec__",
           "f_globals", "f_locals", "f_back", "gi_frame", "cr_frame"}


def screen(code):
    """None when the code passes, else the reason it is left out (module 0 of the build)."""
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.Import):
            bad = [a.name for a in n.names if a.name not in SAFE_MODULES and a.name.split(".")[0] not in SAFE_MODULES - {"os"}]
            if bad: return f"imports {', '.join(bad)}"
        elif isinstance(n, ast.ImportFrom):
            m = n.module or ""
            if m not in SAFE_MODULES and m.split(".")[0] not in SAFE_MODULES - {"os"}: return f"imports from {m}"
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in UNSAFE_CALLS: return f"calls {n.func.id}"
        elif isinstance(n, ast.Attribute) and n.attr in ESCAPES: return f"reads .{n.attr}"
        elif isinstance(n, ast.Name) and n.id in ESCAPES: return f"uses {n.id}"
    return None


def unstable(r):
    """A result that depends on the machine or the cap, not on the code alone: a timeout, a memory error, a process that died."""
    return r in ("error: TimeoutError", "error: MemoryError", "error: process") or r.startswith("error: definition")


def load_rows(problems, invocations, kind):
    lines = lambda f: [l for l in Path(f).read_text().split("\n") if l.strip()]   # not splitlines: outputs hold U+2028 and the like
    rows = [json.loads(l) for l in lines(problems)]
    inv = [json.loads(l) for l in lines(invocations)]
    calls, has_kind = {}, any(x.get("type") == kind for x in inv)   # the invocations of this type, or all when none has it
    for r in inv:
        if r.get("type", kind) == kind or not has_kind:
            calls.setdefault(r["problem_id"], []).append((r["index"], r["input"]))
    out = []
    for r in rows:
        if r.get("type", kind) != kind: continue
        c = [s for _, s in sorted(calls.get(r["problem_id"], []))]
        out.append((r["problem_id"], r["code"], c))
    return out
