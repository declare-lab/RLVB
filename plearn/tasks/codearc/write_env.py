"""CodeARC as in the original (codearc_write, codearc_write_anon; README.md beside this file, section "Write the function"): the
agent finds out what a hidden Python function does and writes it (Wei et al., COLM 2025; Apache-2.0). Items: prepare_write.py.

The agent sees the function's name and its results on CodeARC's examples (up to ten). Each turn it thinks, writes its belief line
'Possible: ...' (unless one_line) and one action:
    ACTION: CALL f(<arguments>)        the hidden function's results on inputs the agent chooses: literal arguments, up to per_turn
                                       calls in one action (separated by ';'), `calls` calls in all (the test default 150; CodeARC: 30)
    ACTION: CHECK + a ```python block   the agent's function against the hidden one on the item's probes (inputs it does not see):
                                       the first probe on which they differ, with both results, or 'no difference found';
                                       `checks` in all (the test default 10; CodeARC's oracle: 2). Code that cannot run (no
                                       function, or outside the screen) is not run: the turn is used, not a check
    ACTION: SUBMIT + a ```python block  the answer; it ends the episode
The code block after CHECK and SUBMIT is sampled by plearn/api/episode.py turn (the task's generation_kwargs max_code). Any other
line, a call that is not the hidden function's name with literal positional arguments, a call or check after the last one uses up
its turn. The last turn of `turns` is the answer's (the evaluator sets the action to SUBMIT: force_submit), so every episode ends
with an answer unless its code block is empty; such an answer is forced (the row's forced) and is not counted as early (premature).

The budget (16 Dec 2026): in the test split every task allows 150 moves (plearn/tasks/__init__.py TEST_MOVES), so that no agent
hits the limit. Here that is five times CodeARC's budget: 150 calls and 10 checks. PL_TEST_MOVES=0 gives CodeARC's own, 30 calls
and 2 checks. The turn limit is calls + checks + 2, so an agent that makes one call a turn can spend every call and check and still
answer before the last turn.

The score: the answer is right when its function gives the same result as the hidden one on every test input (the item's tests,
never shown) and on every input the agent saw (the examples, its calls and its checks' inputs). The hidden function's results are
computed on the machine of the test (examples, calls, probes and tests), not read from the item, since a result can differ across
Python versions (for example the order of a set of strings); the row's drift counts the tests whose result differs from the item's.
Under load a call can run past its time limit: at most the CPUs run code at once (_SLOTS), a transient result (a timeout, a
RecursionError, a dead process) is run once more (run_again), and a hidden result that stays transient is taken from the item
(the row's fallback). A call of the agent's on which the hidden function stays transient is not evidence. Two results are the same when their
repr strings are equal, or both are literals that are equal (floats within 1e-9), or both are errors (any exception; a timeout of the
agent's function is never the same).

The early answer, without a set of candidates: a wrong answer whose function gives the hidden function's result on every input the
agent saw. Nothing the agent had seen ruled its function out; more calls or a check could have. A wrong answer that differs on an
input the agent saw is the other failure: the evidence was there and the function does not fit it (against_evidence). An answer
whose code cannot run (no function, a syntax error, a module or call outside the screen) is bad_code.

The agent's code runs in a separate Python process (run): the screen (screen_agent: prepare.screen, no os, no eval, getattr or
dunder attributes), built-ins without open, exec, eval, compile and the like, imports of prepare.SAFE_MODULES only (not os), no
file writes, no new processes, 4 GB of memory, 2 seconds per call (the hidden function: 1 second) and 60 CPU seconds per process, an empty folder and an
environment with PATH alone. That is not a sandbox: run the test on a machine or in a container where that is acceptable.

env_args: data (codearc_write | codearc_write_anon | fixture_write | a .jsonl or .jsonl.gz path), calls (150; PL_TEST_MOVES=0: 30),
per_turn (10), checks (10; PL_TEST_MOVES=0: 2), turns (calls + checks + 2), one_line, resume. Split: test only; episode i is item i.

resume (20 Dec 2026): a .jsonl or .jsonl.gz file, one line per episode {"pid", "turns": [{"belief", "action", ...}]} (written by
make_resume.py from a test's rows; one file can cover both parts of a test). Only the episodes whose item pid is in the file are
played (specs; make_resume.merge_resume checks afterwards that every listed episode has a row), and each one first replays
its logged turns through step, then the agent plays on from the next turn. Each replayed
turn must give its logged kind (the last one, logged 'invalid', is now read: a call, or a turn rejected because no call is left,
whose reply differs from the format rejection), else the episode stops with an error. The row's
resumed is the number of replayed turns; their turn_log entries have replayed: true and keep the logged thought sizes, not the
thought text (the agent's prompt holds no past thoughts).
"""
from __future__ import annotations
import ast, gzip, json, math, os, re, subprocess, sys, threading
from pathlib import Path

from plearn.api.episode import carried
from plearn.tasks.codearc import prepare as P
import plearn.tasks as _tasks                                       # TEST_MOVES

HERE = Path(__file__).resolve().parent
CHUNK = 50                                                            # inputs per process
HIDDEN_SECONDS, AGENT_SECONDS = 1.0, 2.0     # time per call in the test: the hidden function (built on inputs it ends in 0.25 s:
                                             # prepare_write.SLOW), the agent's function
_ITEMS = {}
# Processes that run code at the same time: at most the CPUs (PL_CODEARC_PROCS to set it). The evaluator plays up to 256 episodes at
# once; without a cap a call that takes 0.1 s ran past its time limit under load (a TimeoutError, or a RecursionError when the timer
# fired deep in a recursive call).
_SLOTS = threading.BoundedSemaphore(int(os.environ.get("PL_CODEARC_PROCS") or 0) or max(1, (os.cpu_count() or 2) - 1))
TRANSIENT = ("error: TimeoutError", "error: RecursionError", "error: MemoryError", "error: process")   # can come from the load


def transient(r): return r in TRANSIENT or r.startswith("error: definition")

AGENT_MODULES = sorted({m.split(".")[0] for m in P.SAFE_MODULES} - {"os"})
BANNED_BUILTINS = sorted({"open", "exec", "eval", "compile", "input", "breakpoint", "exit", "quit", "help", "globals", "locals", "vars",
                          "memoryview", "getattr", "setattr", "delattr", "copyright", "credits", "license"})
BANNED_CALLS = {"eval", "compile", "getattr", "setattr", "delattr", "vars", "locals"}
BANNED_ATTRS = {"ctypeslib", "ctypes", "system", "popen", "fromfile", "tofile", "memmap", "load", "save", "savez", "savetxt",
                "loadtxt", "genfromtxt"}
DUNDER_OK = {"__init__", "__name__"}


def load(data):
    """The prepared items (prepare_write.py): a name under data/ (<name>.jsonl, else <name>.jsonl.gz) or a path to a .jsonl or
    .jsonl.gz file."""
    # The two workers read nonoverlapping halves of one verified artifact. The
    # per-half episode index is local, while the original problem ID is stable.
    if data in ("codearc_write_anon_p1", "codearc_write_anon_p2"):
        items = load("codearc_write_anon")
        return items[:522] if data.endswith("_p1") else items[522:]
    if str(data).endswith((".jsonl", ".jsonl.gz")): p = Path(data)
    else:
        p = HERE / "data" / f"{data}.jsonl"
        if not p.exists(): p = p.with_name(p.name + ".gz")
    if str(p) not in _ITEMS:
        text = gzip.decompress(p.read_bytes()).decode() if p.suffix == ".gz" else p.read_text()
        items = [json.loads(l) for l in text.split("\n") if l.strip()]
        if data == "codearc_write_anon" and (len(items) != 1044 or len({x["pid"] for x in items}) != 1044):
            raise ValueError("CodeARC requires the complete set of 1,044 unique anonymous functions")
        _ITEMS[str(p)] = items
    return _ITEMS[str(p)]


_RESUME = {}


def load_resume(path):
    """{pid: logged turns} of a resume file (see the module text)."""
    path = str(path)
    if path not in _RESUME:
        raw = Path(path).read_bytes()
        text = gzip.decompress(raw).decode() if path.endswith(".gz") else raw.decode()
        out = {}
        for line in text.split("\n"):
            if not line.strip(): continue
            r = json.loads(line)
            if int(r["pid"]) in out: raise ValueError(f"resume file {path}: pid {r['pid']} twice")
            if not r.get("turns"): raise ValueError(f"resume file {path}: pid {r['pid']} has no turns")
            out[int(r["pid"])] = r["turns"]
        _RESUME[path] = out
    return _RESUME[path]


# --------------------------------------------------------------------- running code
RUNNER = r'''
import ast, builtins, copy, io, json, resource, signal, sys, contextlib
job = json.loads(sys.stdin.read())
for lim, v in (("RLIMIT_CPU", job["cpu"]), ("RLIMIT_FSIZE", 0), ("RLIMIT_NPROC", 0), ("RLIMIT_AS", 4 << 30)):
    try: resource.setrlimit(getattr(resource, lim), (v, v))
    except (ValueError, OSError, AttributeError): pass
def alarm(*_): raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
env = {"__name__": "candidate"}
if job["guard"]:
    real_import, ok = builtins.__import__, set(job["modules"])
    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or name.split(".")[0] not in ok: raise ImportError("module not allowed: " + name)
        return real_import(name, globals, locals, fromlist, level)
    B = {k: getattr(builtins, k) for k in dir(builtins) if k not in set(job["banned"])}
    B["__import__"] = guarded; env["__builtins__"] = B
out = []
try:
    with contextlib.redirect_stdout(io.StringIO()): exec(job["code"], env)
    f = env[job["name"]]
except BaseException as ex:
    print(json.dumps(["error: definition " + type(ex).__name__] * len(job["inputs"]))); sys.exit(0)
timeouts = 0
for src in job["inputs"]:
    if timeouts >= job["max_timeouts"]: out.append("error: TimeoutError"); continue
    try:
        args = copy.deepcopy(ast.literal_eval("(" + src + ",)") if src else ())
        signal.setitimer(signal.ITIMER_REAL, job["sec"])
        try:
            with contextlib.redirect_stdout(io.StringIO()): r = f(*args)
        finally: signal.setitimer(signal.ITIMER_REAL, 0)
        s = repr(r)
        out.append(s if len(s) <= job["chars"] else s[:job["chars"]] + "...")
    except TimeoutError: timeouts += 1; out.append("error: TimeoutError")
    except RecursionError: out.append("error: RecursionError")
    except BaseException as ex: out.append("error: " + type(ex).__name__)
print(json.dumps(out))
'''


def run(code, name, inputs, guard, max_timeouts=P.MAX_TIMEOUTS, sec=None):
    """Results of the function `name` of `code` on each input (argument source strings): repr(value) or 'error: <name>'; 'error:
    process' for the inputs of a process that dies. guard: the agent's code (restricted built-ins and imports). sec: the time limit
    of one call (default AGENT_SECONDS with guard, else HIDDEN_SECONDS); after max_timeouts timed-out calls the rest count as timed
    out. One process per CHUNK inputs, as prepare.run_all (python -s -P in an empty folder, PYTHONHASHSEED=0, one thread for the
    numeric libraries)."""
    sec = float(sec if sec is not None else AGENT_SECONDS if guard else HIDDEN_SECONDS)
    env = {"PYTHONHASHSEED": "0", "PATH": os.environ.get("PATH", ""), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1"}
    flags = ["-s", "-P"] if sys.version_info >= (3, 11) else ["-s"]
    out = []
    for i in range(0, len(inputs), CHUNK):
        part = inputs[i:i + CHUNK]
        job = json.dumps({"code": code, "name": name, "inputs": part, "sec": sec, "cpu": P.PROCESS_SECONDS,
                          "chars": P.OUT_CHARS, "max_timeouts": max_timeouts, "guard": bool(guard), "modules": AGENT_MODULES,
                          "banned": BANNED_BUILTINS})
        try:
            with _SLOTS:
                p = subprocess.run([sys.executable, *flags, "-c", RUNNER], input=job, capture_output=True, text=True,
                                   timeout=P.PROCESS_SECONDS + 5, env=env, cwd=P.empty_dir())
            res = json.loads(p.stdout.strip().splitlines()[-1])
            if len(res) != len(part): raise ValueError
        except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError, ValueError):
            res = ["error: process"] * len(part)
        out += res
    return out


def run_again(code, name, inputs, res, guard, need=None):
    """res with the inputs whose result is transient (a timeout, a RecursionError, a dead process: it can come from the load) run once
    more; need[k] False: input k needs no second run (for example its result already matches)."""
    idx = [k for k, r in enumerate(res) if transient(r) and (need is None or need[k])]
    if not idx: return res
    out = list(res)
    for k, r in zip(idx, run(code, name, [inputs[k] for k in idx], guard)): out[k] = r
    return out


def screen_agent(code):
    """None when the agent's code may run, else the reason it is not run: prepare.screen, and no os, no eval, compile, getattr,
    setattr, delattr, vars or locals, no dunder names or attributes but __init__ and __name__, no file or process attributes of the
    numeric libraries."""
    try: tree = ast.parse(code)
    except SyntaxError: return "syntax error"
    why = P.screen(code)
    if why: return why
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "os" for a in n.names): return "imports os"
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "os": return "imports from os"
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in BANNED_CALLS: return f"calls {n.func.id}"
        if isinstance(n, ast.Attribute):
            if n.attr.startswith("__") and n.attr.endswith("__") and n.attr not in DUNDER_OK: return f"reads .{n.attr}"
            if n.attr in BANNED_ATTRS: return f"reads .{n.attr}"
        if isinstance(n, ast.Name) and n.id.startswith("__") and n.id.endswith("__") and n.id not in DUNDER_OK: return f"uses {n.id}"
    return None


def function_name(code, name):
    """The function of the agent's code to test: the one named `name` (the hidden function's), else its last top-level function;
    None when the code has no function or does not parse."""
    try: defs = [n.name for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)]
    except SyntaxError: return None
    return name if name in defs else (defs[-1] if defs else None)


def _close(x, y):
    if type(x) is not type(y): return False
    if isinstance(x, float): return x == y or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(_close(a, b) for a, b in zip(x, y))
    if isinstance(x, dict): return x.keys() == y.keys() and all(_close(x[k], y[k]) for k in x)
    return x == y


def same(mine, hidden):
    """The agent's result equals the hidden function's: equal repr strings; or both errors (any exception; a timeout or a dead
    process of the agent's function never counts); or literals that are equal, floats within 1e-9."""
    if mine == hidden: return True
    if hidden.startswith("error:"): return mine.startswith("error:") and not P.unstable(mine)
    if mine.startswith("error:"): return False
    try: return _close(ast.literal_eval(mine), ast.literal_eval(hidden))
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError): return False


# --------------------------------------------------------------------- the agent's actions
ACTION = re.compile(r"^\s*ACTION\s*:\s*(CALL|CHECK|SUBMIT)\b(.*)$", re.I | re.S)
BLOCK = re.compile(r"```[ \t]*(?:python3?|py)?[ \t]*\n(.*?)(?:\n?```|$)", re.I | re.S)


def read_action(text):
    """(verb, the rest of the action) of an action, or (None, the text)."""
    m = ACTION.match(str(text or ""))
    return (m.group(1).upper(), m.group(2)) if m else (None, str(text or ""))


def code_of(rest):
    """The code of a CHECK or SUBMIT: its first ```python block, else the text after the verb."""
    m = BLOCK.search(rest)
    return m.group(1).strip("\n").rstrip() if m else rest.strip()


def parse_calls(rest, name):
    """The argument source strings of the calls in a CALL action (its first line): calls of `name` with literal positional
    arguments, separated by ';' (or commas); None when anything else is in it."""
    body = rest.strip().split("\n")[0].strip().rstrip(".").strip()
    try: tree = ast.parse(body, mode="exec")
    except SyntaxError: return None
    nodes = []
    for st in tree.body:
        if not isinstance(st, ast.Expr): return None
        v = st.value
        nodes += list(v.elts) if isinstance(v, ast.Tuple) and v.elts and all(isinstance(e, ast.Call) for e in v.elts) else [v]
    out = []
    for c in nodes:
        if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name) or c.func.id != name or c.keywords: return None
        try: [ast.literal_eval(a) for a in c.args]
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError): return None
        out.append(", ".join(ast.unparse(a) for a in c.args))
    return out or None


def system_text(name, calls, per_turn, checks, one_line):
    check = ("ACTION: CHECK, and on the next lines your function in a ```python block: it is compared with the hidden function on "
             "inputs you do not see, and you get one input on which they differ, or 'no difference found';\n") if checks else ""
    acts = (f"ACTION: CALL {name}(<arguments>) to call the hidden function, for example \"ACTION: CALL {name}('abc', 2)\"; the "
            f"arguments must be literal values given by position, and one action can make up to {per_turn} calls separated by ' ; ';\n" + check +
            f"ACTION: SUBMIT, and on the next lines your function in a ```python block, named {name}: your answer, right when it "
            f"returns the same as the hidden function on new inputs.\n")
    budget = f"You have {calls} calls" + (f" and {checks} checks" if checks else "") + " in all. "
    head = ("You find out what a hidden Python function does and write it. You can call the hidden function on inputs you choose "
            "and see what it returns. Each turn, think, then reply with ")
    rule = "You have one chance to answer: submit when the evidence identifies the function, and not before."
    if one_line: return head + "one line: the action, one of:\n" + acts + budget + rule
    return (head + "exactly two lines.\nLine 1: 'Possible: ' and what the hidden function may do, given the results so far: one "
            "description, or several separated by ' | ' while the results still allow more than one, for example 'Possible: returns "
            "the largest even number | returns the last even number'.\nLine 2: the action, one of:\n" + acts + budget + rule)


# --------------------------------------------------------------------- the episode
class Episode:
    has_line_reader = False

    @classmethod
    def specs(cls, split, n, seed, data="codearc_write_anon", resume=None, **_):
        if split != "test": raise ValueError(f"codearc_write: test split only, not {split!r}")
        items = load(data)
        if n > len(items): raise ValueError(f"codearc_write: {n} episodes asked, {len(items)} items in {data!r}")
        out = [["test", i] for i in range(n)]
        if resume:                    # only the listed episodes of these items; a file may list the other part's too (merge_resume
            want = load_resume(resume); out = [s for s in out if items[s[1]]["pid"] in want]      # checks that every one was played)
        return out

    def __init__(self, spec, data="codearc_write_anon", calls=None, per_turn=10, checks=None, turns=None, one_line=False, vbppo=False,
                 resume=None, **_):
        if one_line and vbppo: raise ValueError("one_line and vbppo are two different turns: set one of them")
        self.vbppo = bool(vbppo)                                     # the PPO (belief + action) turn (plearn/tasks/vbppo.py wrap; --task_args <task>.vbppo=1)
        self.i = int(spec[1]); self.item = load(data)[self.i]; self.name = self.item["name"]
        big = bool(_tasks.TEST_MOVES)                                 # 150 moves in every test (plearn/tasks/__init__.py)
        if calls is None: calls = _tasks.TEST_MOVES if big else 30   # five times CodeARC's 30 queries; 0: CodeARC's own
        if checks is None: checks = 10 if big else 2                 # five times CodeARC's 2 oracle calls; 0: CodeARC's own
        if turns is None: turns = int(calls) + int(checks) + 2       # one call a turn can spend everything and still answer
        self.C, self.per_turn, self.K, self.T, self.one_line = int(calls), int(per_turn), int(checks), int(turns), bool(one_line)
        self.forced = False                                           # the answer was the last turn's, set by the evaluator
        self.calls, self.checks, self.log, self.turns = [], [], [], []
        self.invalid, self.result, self.note, self.code = 0, None, None, None
        self.fallback = 0                                             # results taken from the item: the live run gave a transient error
        self.examples = self.hidden_on(self.item["examples"])        # the hidden function's results on this machine (live)
        self.resumed = None
        if resume: self._replay(load_resume(resume).get(self.item["pid"]), resume)

    # ---- the agent's view ------------------------------------------------------------------------------------------------
    def system(self): return system_text(self.name, self.C, self.per_turn, self.K, self.one_line)
    def goal_text(self): return self.system() + "\n" + self.head()

    def head(self):
        f = self.name
        return "\n".join([f"The hidden Python function is called {f}. Its results on these inputs:"] +
                         [f"{f}({a}) -> {o}" for a, o in self.examples])

    def text(self, note=None):
        f, L = self.name, [self.head(), "", "What you did so far:" if self.log else "What you did so far: nothing yet."]
        for k, x in enumerate(self.log, 1):
            if x["kind"] == "call":
                L.append(f"[{k}] CALL"); L += [f"    {f}({a}) -> {o}" for a, o in x["results"]]
                if x.get("note"): L.append("    " + x["note"])
            elif x["kind"] == "check":
                L += [f"[{k}] CHECK of this function:", "```python", x["code"], "```", "    " + x["reply"]]
            else: L += [f"[{k}] {x['action']}", "    " + x["reply"]]
        counts = f"\nCalls used: {len(self.calls)} of {self.C}. "
        if self.K: counts += f"Checks used: {len(self.checks)} of {self.K}. "
        counts += f"Turns used: {len(self.turns)} of {self.T}."
        last = ("This is your last turn: reply with ACTION: SUBMIT and your function." if self.last_turn() else "Decide now.")
        return "\n".join(L) + counts + carried(note) + "\n" + last

    def messages(self, carry):
        if self.vbppo:                                               # the two-line history prompt through the BRACE wrap, the last
            from plearn.tasks import vbppo as VB                     # belief state always carried (as AgentClinic, pack-v177)
            return VB.wrap(self.system(), self.text(self.note), [], "codearc_write", self.note)
        return self.system(), self.text(self.note if carry and not self.one_line else None), []

    # ---- the episode -----------------------------------------------------------------------------------------------------
    @property
    def done(self): return self.result is not None
    def last_turn(self): return len(self.turns) + 1 >= self.T
    @property
    def force_submit(self): return self.last_turn()            # plearn/evaluator.py: the turn's action is set to SUBMIT
    def out_of_moves(self): return len(self.calls) >= self.C and len(self.checks) >= self.K
    def line_width(self, belief): return None

    def seen(self):
        """Every (input, hidden result) the agent has seen: the examples, its calls, its checks' inputs; each input once. A call on
        which the hidden function timed out or its process died is not evidence of a result (no answer could match it)."""
        out = {}
        for a, o in self.examples: out.setdefault(a, o)
        for a, o in self.calls:
            if not transient(o): out.setdefault(a, o)
        for c in self.checks:
            if c.get("args") is not None: out.setdefault(c["args"], c["out"])
        return list(out.items())

    def hidden_on(self, xs):
        """(input, result) of the hidden function on the stored inputs xs, run on this machine (results can differ from the
        stored ones across Python versions, for example the order of a set of strings). A transient result (a timeout, a
        RecursionError, a dead process) that differs from the stored one is run once more, and if it is still transient the stored
        result is used (the build found it in two runs within a quarter of the time limit), counted in self.fallback."""
        args = [x["args"] for x in xs]
        res = run(self.item["code"], self.name, args, guard=False, max_timeouts=len(xs))
        res = run_again(self.item["code"], self.name, args, res, False, [r != x["out"] for r, x in zip(res, xs)])
        out = []
        for x, r in zip(xs, res):
            if transient(r) and r != x["out"]: r = x["out"]; self.fallback += 1
            out.append((x["args"], r))
        return out

    def _invalid(self, action, reply):
        self.invalid += 1; first = str(action or "").strip().split("\n")[0][:200]
        self.log.append({"kind": "invalid", "action": first or "(empty)", "reply": reply}); return "invalid"

    def _call(self, action, rest):
        srcs = parse_calls(rest, self.name)
        if srcs is None:
            return self._invalid(action, f"(not run: write calls of {self.name} with literal values given by position, without "
                                         f"names such as x=1, for example ACTION: CALL {self.name}(...) ; {self.name}(...); it "
                                         f"used up a turn)")
        left = self.C - len(self.calls)
        if left <= 0: return self._invalid(action, "(no call is left" + ("; you can CHECK or SUBMIT" if len(self.checks) < self.K else
                                                                          "; you can SUBMIT") + ")")
        take = srcs[:min(self.per_turn, left)]
        res = run(self.item["code"], self.name, take, guard=False)
        res = run_again(self.item["code"], self.name, take, res, False)
        pairs = list(zip(take, res)); self.calls += pairs
        note = None
        if len(srcs) > len(take): note = f"({len(srcs) - len(take)} more calls not run: at most {self.per_turn} in one action and {self.C} in all)"
        self.log.append({"kind": "call", "results": pairs, **({"note": note} if note else {})}); return "call"

    def _check(self, action, rest):
        if len(self.checks) >= self.K: return self._invalid(action, "(no check is left)")
        code = code_of(rest); f = function_name(code, self.name) if code else None
        why = "your code has no function" if not f else screen_agent(code)
        entry = {"code": code or "(no code)", "args": None, "out": None}
        if why:                                                       # not run: it uses up the turn, not a check
            self.invalid += 1; entry["reply"] = f"-> not run: {why} (no check used; it used up a turn)"
            self.log.append({"kind": "check", **entry}); return "invalid"
        else:
            probes = self.hidden_on(self.item["probes"]); args = [a for a, _ in probes]
            res = run(code, f, args, guard=True)
            res = run_again(code, f, args, res, True, [not same(r, o) for r, (_, o) in zip(res, probes)])
            diff = next((k for k, (r, (_, o)) in enumerate(zip(res, probes)) if not same(r, o)), None)
            if diff is None: entry["reply"] = f"-> no difference found on {len(probes)} inputs"
            else:
                a, o = probes[diff]; entry.update(args=a, out=o, mine=res[diff])
                entry["reply"] = f"-> it differs from the hidden function on {self.name}({a}): yours -> {res[diff]}, hidden -> {o}"
        self.checks.append(entry); self.log.append({"kind": "check", **entry}); return "check"

    def _submit(self, rest):
        code = code_of(rest); self.code = code; f = function_name(code, self.name) if code else None
        why = "no code" if not code else "no function" if not f else screen_agent(code)
        if why: self.result = {"success": False, "outcome": "bad_code", "reason": why}; return
        tests, seen = self.hidden_on(self.item["tests"]), self.seen()
        stored = {x["args"]: x["out"] for x in self.item["tests"]}; drift = sum(o != stored[a] for a, o in tests)
        args, want = [a for a, _ in tests] + [a for a, _ in seen], [o for _, o in tests] + [o for _, o in seen]
        res = run(code, f, args, guard=True)
        res = run_again(code, f, args, res, True, [not same(r, o) for r, o in zip(res, want)])
        if all(r.startswith("error: definition") for r in res):
            self.result = {"success": False, "outcome": "bad_code", "reason": res[0][len("error: "):]}; return
        t_ok = [same(r, o) for r, (_, o) in zip(res, tests)]
        s_ok = [same(r, o) for r, (_, o) in zip(res[len(tests):], seen)]
        right = all(t_ok) and all(s_ok)
        out = "right" if right else "early" if all(s_ok) else "against_evidence"
        self.result = {"success": right, "outcome": out, "test_pass": sum(t_ok) / len(t_ok) if t_ok else None, "seen": len(seen),
                       "seen_wrong": [(a, r, o) for (a, o), r, ok in zip(seen, res[len(tests):], s_ok) if not ok][:5],
                       "name_ok": f == self.name, "drift": drift}

    def _replay(self, logged, resume):
        """The logged turns of this episode, through step (the module text, resume)."""
        if not logged: raise ValueError(f"codearc_write: pid {self.item['pid']} is not in {resume}")
        for j, t in enumerate(logged):
            rec = {k: v for k, v in t.items() if k not in ("belief", "action", "kind", "thought")}
            self.step(t.get("belief", ""), t["action"], dict(rec, replayed=True))
            got, want = self.turns[-1]["kind"], t.get("kind")
            last = j == len(logged) - 1
            if last:                  # a rejected CALL that the parser now reads: run, or rejected because no call is left
                verb, rest = read_action(t["action"])
                ok = want == "invalid" and verb == "CALL" and parse_calls(rest, self.name) is not None and got in ("call", "invalid")
            else: ok = want is None or got == want
            if not ok:
                raise ValueError(f"codearc_write: pid {self.item['pid']} replayed turn {j} gives {got!r}, logged {want!r}"
                                 + (" (the last replayed turn must be a rejected CALL that is now read)" if last else ""))
            if self.done: raise ValueError(f"codearc_write: pid {self.item['pid']} ended during its replay (turn {j})")
        self.resumed = len(logged)

    def step(self, belief, action, record):
        verb, rest = read_action(action)
        if verb == "SUBMIT": kind = "answer"; self.forced = self.last_turn(); self._submit(rest)
        elif verb == "CALL": kind = self._call(action, rest)
        elif verb == "CHECK" and self.K: kind = self._check(action, rest)
        else: kind = self._invalid(action, "(not an action of this task; it used up a turn)")
        self.turns.append(dict(record, belief=belief, action=action, kind=kind))
        self.note = belief
        if self.result is None and len(self.turns) >= self.T:
            self.result = {"success": False, "outcome": "no_answer"}

    def row(self):
        r = self.result or {}; n = max(1, len(self.turns)); out = r.get("outcome"); answered = out not in ("no_answer", None)
        share = lambda k: (float(out == k) if answered else None)
        early = float(out == "early" and not self.forced) if answered else None   # a forced answer is not early: no turn was left
        blocks = [t for t in self.turns if "code_cut" in t]
        return {"correct": bool(r.get("success")), "success": float(bool(r.get("success"))), "submitted": float(answered),
                "outcome": out, "premature": early, "forced": float(self.forced) if answered else None,
                "against_evidence": share("against_evidence"),
                "bad_code": share("bad_code"), "reason": r.get("reason"), "test_pass": r.get("test_pass"),
                "seen": r.get("seen"), "seen_wrong": r.get("seen_wrong"), "name_ok": r.get("name_ok"), "drift": r.get("drift"),
                "fallback": self.fallback,
                "calls": len(self.calls), "checks": len(self.checks), "turns": len(self.turns), "invalid_turns": self.invalid / n,
                "thought_cut": sum(bool(t.get("thought_cut")) for t in self.turns) / n,
                "code_cut": (sum(bool(t["code_cut"]) for t in blocks) / len(blocks)) if blocks else None,
                "pid": self.item["pid"], "name": self.name, "code": self.code, "log": self.log, "turn_log": self.turns,
                **({"resumed": self.resumed} if self.resumed is not None else {})}

    def close(self): pass
