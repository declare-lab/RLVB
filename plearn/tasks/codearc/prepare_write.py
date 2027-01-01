"""Build the items of codearc_write (write_env.py): CodeARC as in the original, where the agent writes the hidden function
(Wei et al., COLM 2025; Apache-2.0). The sources are the same two datasets as prepare.py: CodeARC-Problems and CodeARC-Invocations
(ten calls per problem).

One item per problem:
0. the screens: prepare.screen (the same problems are left out as for codearc_identify), and the function's own code must pass the
   agent's screen (write_env.screen_agent), so that the function as written would be a right answer;
1. the hidden function: the problem's function without its docstring (prepare.strip_docstring); its name is the one CodeARC's
   calls name ('annotated': the original names; 'anonymous': CodeARC's anonymized problems, where the function is 'solution');
2. the examples: CodeARC's ten calls with literal arguments (distinct), with the hidden function's results, written as repr(value)
   or 'error: <name>' (as the agent's own calls are shown). A problem with fewer than 3 such calls, whose function fails on all of
   them, or with an example that is slow or not stable (run_twice) is left out;
3. the hidden inputs: the inputs near the examples (prepare.input_pool: one argument changed) and FUZZ random inputs of the same
   shapes (fuzz_inputs: each argument drawn like the value an example has in that place), without the examples. run_twice: the
   hidden function runs twice on every input, as written and as the agent's code is run (write_env.run with the guard), with a
   time limit of SLOW seconds per call; an input is kept only when both runs give the same result, it is not a timeout or a
   dead process, and it prints no memory address. The test gives the hidden function 4 times SLOW per call, the agent's 8 times;
4. the hidden inputs are shuffled with the problem's seed and split: at most PROBES for the agent's checks (CHECK: the first input
   of this list on which the agent's function differs) and at most TESTS for the score. The agent never sees a test input;
5. a problem is left out when its tests have fewer than MIN_TESTS inputs with a result that is not an error, or fewer than 2
   different results (a test set that cannot tell two functions apart).

The item keeps the hidden code, its name, the examples, the probes and the tests, each input with the hidden function's result.

    python -m plearn.tasks.codearc.prepare_write --problems P.jsonl --invocations I.jsonl --out plearn/tasks/codearc/data/codearc_write.jsonl.gz
    python -m plearn.tasks.codearc.prepare_write --fixture          # the hand-written problems in fixture/ -> data/fixture_write.jsonl

The run executes the dataset's code, after the screens, in processes with time and CPU limits (write_env.run).
"""
from __future__ import annotations
import argparse, ast, gzip, json, random, re, string
from pathlib import Path

from plearn.tasks.codearc import prepare as P
from plearn.tasks.codearc import write_env as W

HERE = Path(__file__).resolve().parent
FUZZ, PROBES, TESTS, MIN_TESTS = 300, 100, 200, 20
SLOW = 0.25                                  # seconds: an input on which the hidden function takes longer is not used (the test
                                             # gives it write_env.HIDDEN_SECONDS, the agent's function AGENT_SECONDS)
ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")  # a result that prints a memory address changes from run to run
MAX_ARG_CHARS = 1000                         # a drawn input longer than this is not used
TEXT = string.ascii_letters + string.digits + " "


# --------------------------------------------------------------------- random inputs of the examples' shapes
def _draw(t, r, pool, depth=0):
    """A value drawn like t (one example's value in this place); pool: every example value in this place."""
    if t is None: return None
    if isinstance(t, bool): return r.random() < 0.5
    if isinstance(t, int):
        ints = [v for v in pool if type(v) is int] or [0]; c = r.random()
        if c < 0.4: return r.randint(-10, 10)
        if c < 0.7: return r.choice(ints) + r.randint(-3, 3)
        if c < 0.9: return r.randint(-1000, 1000)
        return r.randint(-10 ** 6, 10 ** 6)
    if isinstance(t, float):
        fl = [v for v in pool if type(v) is float] or [0.0]
        x = r.choice(fl) + r.uniform(-3, 3) if r.random() < 0.5 else r.uniform(-100, 100)
        return round(x, r.choice((0, 1, 2, 3)))
    if isinstance(t, str):
        strs = [v for v in pool if isinstance(v, str)]; chars = sorted(set("".join(strs)))
        alphabet = chars if chars and r.random() < 0.7 else sorted(set(TEXT) | set(chars))
        n = r.randint(0, max(12, max((len(v) for v in strs), default=0) + 3))
        return "".join(r.choice(alphabet) for _ in range(n))
    if isinstance(t, tuple):                                          # a tuple keeps its length: often a fixed structure
        same = [v for v in pool if isinstance(v, tuple) and len(v) == len(t)] or [t]
        return tuple(_draw(x, r, [v[j] for v in same], depth + 1) for j, x in enumerate(t))
    if isinstance(t, (list, set, frozenset)):
        kind = type(t); lists = [v for v in pool if isinstance(v, kind)]
        elems = [x for v in lists for x in v] or [0]
        if depth > 3: return kind()
        n = r.randint(0, max(8, max((len(v) for v in lists), default=0) + 2))
        out = [_draw(r.choice(elems), r, elems, depth + 1) for _ in range(n)]
        try: return kind(out)
        except TypeError: return kind()                               # unhashable elements in a set
    if isinstance(t, dict):
        ds = [v for v in pool if isinstance(v, dict)]; ks = [k for d in ds for k in d] or [0]; vs = [x for d in ds for x in d.values()] or [0]
        if depth > 3: return {}
        n = r.randint(0, max(5, max((len(d) for d in ds), default=0) + 2)); out = {}
        for _ in range(n):
            k = _draw(r.choice(ks), r, ks, depth + 1)
            try: out[k] = _draw(r.choice(vs), r, vs, depth + 1)
            except TypeError: pass                                    # an unhashable key
        return out
    return t                                                          # any other literal: the example's own value


def fuzz_inputs(base, n, rng):
    """n random inputs (argument source strings, distinct, not in base) of the shapes of the example inputs base: an example is
    drawn, and each of its arguments is replaced by a value drawn like it (_draw), from the values the examples have in that place."""
    vals = [P.args_value(b) for b in base]
    pools = {}
    for v in vals:
        for i, x in enumerate(v): pools.setdefault(i, []).append(x)
    out, seen = [], set(base)
    for _ in range(n * 3):
        if len(out) >= n: break
        ex = rng.choice(vals)
        args = tuple(_draw(x, rng, pools[i]) for i, x in enumerate(ex))
        src = P.args_src(args)
        if src in seen or len(src) > MAX_ARG_CHARS: continue
        try:
            if ast.literal_eval(f"({src},)") != args: continue       # the source must give the same value back
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError): continue
        seen.add(src); out.append(src)
    return out


def run_twice(code, name, inputs):
    """The hidden function's results on the inputs, run twice with the time limit SLOW: as written (unguarded) and as the agent's
    code is run (write_env.run guard). An input keeps its result only when both runs give the same stable result; else None."""
    a = W.run(code, name, inputs, guard=False, max_timeouts=len(inputs), sec=SLOW)
    b = W.run(code, name, inputs, guard=True, max_timeouts=len(inputs), sec=SLOW)
    return [x if x == y and not P.unstable(x) and not ADDRESS.search(x) else None for x, y in zip(a, b)]


# --------------------------------------------------------------------- one item
def build_item(pid, code, invocations, log=print, kind="annotated"):
    """One codearc_write item from a CodeARC problem, or None (the reason goes to log)."""
    rng = random.Random(f"codearc_write:{pid}")
    why = P.screen(code)
    if why: log(f"{pid}: screened out, {why}"); return None
    target = P.strip_docstring(code)
    why = W.screen_agent(target)
    if why: log(f"{pid}: the function's own code does not pass the agent's screen ({why})"); return None
    names = [n for n in (P.call_name(s) for s in invocations) if n]; name = max(set(names), key=names.count) if names else None
    if name not in {n.name for n in ast.parse(target).body if isinstance(n, ast.FunctionDef)}:
        log(f"{pid}: the calls name {name!r}, not a function of the code"); return None
    base = list(dict.fromkeys(a for a in (P.call_args(s) for s in invocations) if a is not None))
    if len(base) < 3: log(f"{pid}: {len(base)} distinct literal inputs"); return None
    ex_out = run_twice(target, name, base)
    if any(r is None for r in ex_out): log(f"{pid}: an example is slow or its result differs between runs"); return None
    if all(r.startswith("error:") for r in ex_out): log(f"{pid}: the function fails on the examples"); return None
    hidden = [s for s in P.input_pool(base) if s not in base]
    hidden += [s for s in fuzz_inputs(base, FUZZ, rng) if s not in set(hidden)]
    pairs = [(s, r) for s, r in zip(hidden, run_twice(target, name, hidden)) if r is not None]
    rng.shuffle(pairs)
    tests, probes = pairs[:TESTS], pairs[TESTS:TESTS + PROBES]
    if len(tests) < TESTS and len(pairs) > 1:                        # few inputs: a third of them for the checks, the rest for the score
        cut = max(1, len(pairs) // 3); probes, tests = pairs[:cut], pairs[cut:]
    ok = [r for _, r in tests if not r.startswith("error:")]
    if len(ok) < MIN_TESTS: log(f"{pid}: {len(ok)} tests with a result that is not an error"); return None
    if len({r for _, r in tests}) < 2: log(f"{pid}: the function returns one result on every test"); return None
    return {"pid": pid, "type": kind, "name": name, "code": target,
            "examples": [{"args": a, "out": o} for a, o in zip(base, ex_out)],
            "probes": [{"args": a, "out": o} for a, o in probes], "tests": [{"args": a, "out": o} for a, o in tests]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--problems"); ap.add_argument("--invocations"); ap.add_argument("--out")
    ap.add_argument("--type", default="annotated", help="CodeARC's 'type': annotated or anonymous")
    ap.add_argument("--limit", type=int, default=0, help="the first N problems only")
    ap.add_argument("--fixture", action="store_true", help="the hand-written problems in fixture/")
    ap.add_argument("--workers", type=int, default=1, help="problems built at the same time")
    a = ap.parse_args(argv)
    if a.fixture:
        a.problems, a.invocations = HERE / "fixture/problems.jsonl", HERE / "fixture/invocations.jsonl"
        a.out = a.out or HERE / "data/fixture_write.jsonl"
    rows = P.load_rows(a.problems, a.invocations, a.type)[: a.limit or None]
    from concurrent.futures import ThreadPoolExecutor
    notes = []
    def one(row):
        pid, code, calls = row; msgs = []
        try: it = build_item(pid, code, calls, log=msgs.append, kind=a.type)
        except Exception as ex: it = None; msgs.append(f"{pid}: build failed, {type(ex).__name__}: {ex}")
        notes.extend(msgs); return it
    with ThreadPoolExecutor(max(1, a.workers)) as pool: built = list(pool.map(one, rows))
    items = [dict(it, split="all" if a.fixture else "test") for it in built if it]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(it) + "\n" for it in items)
    if str(a.out).endswith(".gz"): Path(a.out).write_bytes(gzip.compress(body.encode(), 9, mtime=0))   # the same bytes for the same items
    else: Path(a.out).write_text(body)
    log = Path(str(a.out)[:-len(".jsonl.gz")] + ".log") if str(a.out).endswith(".jsonl.gz") else Path(a.out).with_suffix(".log")
    log.write_text("".join(n + "\n" for n in sorted(notes, key=lambda n: int(n.split(":")[0]))))
    print(f"{len(items)} of {len(rows)} problems -> {a.out} (reasons for the others: {log})")


if __name__ == "__main__":
    main()
