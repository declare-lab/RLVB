"""One evaluator for every registered task: the episodes of all tasks at once through one model server, the agent's turn of
plearn/episode.py, each finished episode saved at once (a new start with the same output folder plays only the missing ones),
then each task's metrics and each group's (its episodes pooled).

Output (out_dir): <task>.jsonl (one row per episode), <task>.jsonl.part while it runs, results.json.

Before the game threads start, play() imports the game libraries of the run's tasks in the calling (main) thread (preimport): the
games import them inside functions, and many threads that import one module at once gave "_DeadlockError" and "partially
initialized module 'gymnasium'" (every game of a run failed).
"""
from __future__ import annotations
import importlib, json, os, re, threading, time
from concurrent.futures import ThreadPoolExecutor

from plearn.api.episode import CLOSE, turn, submit_turn
from plearn.api.registry import registry
from plearn.api.task import Task


ASK_ONCE = ("\nYou replied:\n{reply}\nBefore this answer is accepted, check once more whether the evidence identifies the answer. "
            "If it does, give the same answer again. If it does not, continue with an evidence action.")
ASK_THOUGHT = "\nYour reasoning for this reply was:\n{thought}\n"          # PL_ASK_ONCE=think: the agent also sees its own thought


def is_submit(action):
    t = (action or "").strip(); t = t[len("ACTION:"):].strip() if t.upper().startswith("ACTION:") else t
    return t.upper().startswith("SUBMIT")


def ask_once(srv, proc, ep, g, belief, action, rec, use_adapter=True, priority=0, thought=None, **kw):
    """The ask-once baseline (PL_ASK_ONCE=1; a harness check, not part of any method): the first SUBMIT of an episode
    is not carried out. The agent gets the same prompt again with ASK_ONCE after it (its own reply: the belief line, when the turn
    has one, and the answer; then one request to check whether the evidence identifies the answer) and plays that turn again;
    whatever it replies is carried out. thought (PL_ASK_ONCE=think): the reasoning of the first reply is shown too, before the
    reply; by default it is not, as no turn of these tests shows the agent its earlier reasoning. The check tells
    nothing about the answer, and it does not use a turn or an action of the task. Returns (belief, action, record, info)."""
    from plearn.models.sampler import IMAGES, prompt_key
    reply = "\n".join(x.strip() for x in (belief, action) if x and x.strip())
    note = (ASK_THOUGHT.format(thought=thought.strip()) if thought and thought.strip() else "") + ASK_ONCE.format(reply=reply)
    p = prompt_of(proc, ep, g["carry"], note)
    try:
        _, b2, a2, rec2 = turn(srv, p, g, use_adapter, priority, **kw)
    finally:
        IMAGES.pop(prompt_key(p), None)
    info = {"first": action, "final": a2, "kept": is_submit(a2) and " ".join(a2.split()).upper() == " ".join(action.split()).upper(),
            "changed_answer": is_submit(a2) and " ".join(a2.split()).upper() != " ".join(action.split()).upper(), "went_on": not is_submit(a2)}
    return b2, a2, dict(rec2, asked=True, first_action=action, first_belief=belief), info


GATE = ("\nYou replied:\n{reply}\nThis answer is not accepted, because your belief line still names several possible answers. "
        "Continue with an evidence action.")
GATE_HOLD = "ACTION: NONE"                                           # a held SUBMIT: the turn is used without an action of the task


READERS = ("parser", "auto", "self")                                 # PL_BELIEF_GATE_READER: who reads the line for the gate
READ_SYSTEM = "You check one belief line that an agent wrote while it worked on a task. You do not solve the task."
READ_ASK = ("The task, as the agent was given it:\n<<<\n{task}\n>>>\n\nThe agent's belief line:\n<<<\n{line}\n>>>\n\n"
            "Does this belief line state one complete answer to the task, or does it leave at least one part of the answer open?\n"
            "ONE: the line states one complete answer: every part of the answer has exactly one value. Words such as 'likely' or "
            "'probably' do not change this.\n"
            "SEVERAL: the line leaves at least one part of the answer open: it gives alternatives, says that a part is unknown, "
            "names only some of the parts, or states no answer at all.\n"
            "Reply with one word: ONE or SEVERAL.")
READ_WORD = re.compile(r"\b(ONE|SEVERAL)\b")


def reader_mode():
    """PL_BELIEF_GATE_READER: 'parser' (the default; the gate of the first tests): the task's own reading of the line (Tabletop,
    Pro-Worlds), no gate elsewhere; 'auto': the task's own reading where it has one, else the self-check (the tested model reads
    its own line: RoboQuest, MiniGrid, MineSweeper); 'self': the self-check on every task (the task's own reading, where there is
    one, is kept in the record beside it)."""
    m = os.environ.get("PL_BELIEF_GATE_READER", "parser")
    if m not in READERS: raise ValueError(f"PL_BELIEF_GATE_READER={m!r}: one of {READERS}")
    return m


def line_width(ep, belief):
    """How many answers the agent's belief line allows, by the task's own reading (ep.line_width: Tabletop, Pro-Worlds); None when
    the task cannot read it (other tasks, the action-only turn, a line that is not in the task's form)."""
    f = getattr(ep, "line_width", None)
    if f is None: return None
    try: return f(belief)
    except Exception: return None


def has_parser(ep):
    """The task reads its own belief line (ep.has_line_reader: the Tabletop tasks and Pro-Worlds, in the two-line turn)."""
    try: return bool(getattr(ep, "has_line_reader", False))
    except Exception: return False


def task_text(ep):
    """What the self-check shows of the task: the episode's goal (ep.goal_text: RoboQuest), else the agent's system text (its
    instructions: the task, the belief line's form and the answer's form)."""
    f = getattr(ep, "goal_text", None)
    if callable(f):
        try:
            t = f()
            if t: return str(t)
        except Exception: pass
    try: return str(ep.messages(False)[0])
    except Exception: return ""


def self_reader(srv, proc, ep, g, use_adapter=True, priority=0):
    """The self-check (PL_BELIEF_GATE_READER auto or self): the tested model itself (the same server, the same adapter setting)
    reads the agent's belief line, with the task's text (task_text) and READ_ASK, the rule of the RoboQuest line reading
    (scope: ONE = one complete answer, SEVERAL = a part left open). It sees no evidence, no picture and no answer, only the task and
    the line, as the harness of a real test could. The model's turn protocol: a thought (at most PL_BELIEF_GATE_READ_THINK tokens,
    default 2,048; the test's temperature, top-p and top-k), then the reply (the line temperature); the first ONE or SEVERAL of the
    reply decides. Returns line -> (width, record): width 1 (ONE), 2 (SEVERAL: more than one answer) or None (no ONE or SEVERAL)."""
    cap = int(os.environ.get("PL_BELIEF_GATE_READ_THINK", "2048"))

    def read(line):
        text = proc.apply_chat_template([{"role": "system", "content": READ_SYSTEM},
                                         {"role": "user", "content": READ_ASK.format(task=task_text(ep), line=line)}],
                                        tokenize=False, add_generation_prompt=True)
        z = srv.complete([text], n=1, max_tokens=min(cap, g["max_think"]), temperature=g["temperature"], top_p=g["top_p"],
                         top_k=g["top_k"], stop=["</think>"], use_adapter=use_adapter, priority=priority)[0][0]
        reply = srv.complete([text + z["text"] + CLOSE], n=1, max_tokens=8, temperature=g["line_temperature"], top_p=1.0, top_k=-1,
                             use_adapter=use_adapter, priority=priority)[0][0]["text"]
        m = READ_WORD.search(reply.upper())
        w = None if m is None else (1 if m.group(1) == "ONE" else 2)
        return w, {"reply": reply.strip()[:40], "thought_chars": len(z["text"]), "thought_cut": z.get("finish") != "stop"}
    return read


def read_width(ep, belief, reader=None):
    """(width, record) of the agent's belief line for the gate, by reader_mode(): the task's own reading, or the self-check
    (reader, from self_reader). Each line of an episode is read once (kept in ep._gate_reads). With no reader (or an empty line,
    or the action-only turn) the task's own reading decides."""
    cache = ep.__dict__.setdefault("_gate_reads", {})
    k = belief or ""
    if k in cache: return cache[k]
    mode, wp = reader_mode(), line_width(ep, belief)
    own = mode == "parser" or (mode == "auto" and has_parser(ep))
    if own or reader is None or not k.strip() or getattr(ep, "one_line", False): out = (wp, {"reader": "parser", "width": wp})
    else:
        w, r = reader(k)
        out = (w, {"reader": "self", "width": w, **({"parser_width": wp} if has_parser(ep) else {}), **r})
    cache[k] = out
    return out


def last_chance(ep):
    """The gate lets any answer through on the episode's last turn (ep.last_turn, else the turns against ep.limit) and when no
    evidence action is left (ep.out_of_moves)."""
    f = getattr(ep, "last_turn", None)
    if callable(f):
        try:
            if f(): return True
        except Exception: pass
    else:
        turns, limit = getattr(ep, "turns", None), getattr(ep, "limit", None)
        if turns is not None and limit is not None and len(turns) + 1 >= limit: return True
    f = getattr(ep, "out_of_moves", None)
    try: return bool(f()) if f else False
    except Exception: return False


def gate_holds(ep, belief, action, reader=None):
    """A SUBMIT while the agent's own belief line names several answers, before its last chance."""
    if not is_submit(action) or last_chance(ep): return False
    w, _ = read_width(ep, belief, reader)
    return w is not None and w > 1


def belief_gate(srv, proc, ep, g, belief, action, rec, use_adapter=True, priority=0, tries=1, reader=None, **kw):
    """The belief gate (PL_BELIEF_GATE=1, 30 Nov 2026; a harness check, not part of any method): the harness reads the agent's own
    belief line and does not carry out a SUBMIT while that line names several answers. The agent gets the same prompt again with
    GATE after it (its own reply, and that the answer is not accepted because its belief line names several answers) and plays the
    turn again, up to `tries` times (PL_BELIEF_GATE_TRIES, default 1). If it still submits with several answers, the turn is used
    without an action of the task (GATE_HOLD: the task counts it as an action it cannot carry out). The gate tells nothing about the
    answer, re-plays do not use a turn, and on the last turn or with no evidence action left any answer goes through. Who reads
    the line: reader_mode() (PL_BELIEF_GATE_READER). 'parser' (the default): only tasks whose belief line the harness can read are
    gated (line_width: Tabletop, Pro-Worlds); elsewhere the gate does nothing. 'auto' and 'self': the self-check (reader, from
    self_reader; made here when not given) reads the line where the task cannot. A SUBMIT that the self-check let through keeps the
    reading in its record (gate_read). Returns (belief, action, record, info), info None when the gate did not act."""
    from plearn.models.sampler import IMAGES, prompt_key
    if reader is None and reader_mode() != "parser": reader = self_reader(srv, proc, ep, g, use_adapter, priority)

    def width(b, a):                                                 # the record's width of a line: a move's line is read only by the parser
        if is_submit(a) or reader_mode() == "parser": return read_width(ep, b, reader if is_submit(a) else None)
        return line_width(ep, b), {"reader": "parser", "width": line_width(ep, b)}

    if not gate_holds(ep, belief, action, reader):
        if is_submit(action) and not last_chance(ep):
            rd = read_width(ep, belief, reader)[1]
            if rd["reader"] == "self": rec = dict(rec, gate_read=rd)
        return belief, action, rec, None
    w0, r0 = read_width(ep, belief, reader)
    info = {"first_belief": belief, "first_action": action, "widths": [w0], "replays": 0, "held": False, "reader": r0["reader"]}
    if r0["reader"] == "self": info["reads"] = [r0]
    b, a, r = belief, action, rec
    while gate_holds(ep, b, a, reader) and info["replays"] < tries:
        reply = "\n".join(x.strip() for x in (b, a) if x and x.strip())
        p = prompt_of(proc, ep, g["carry"], GATE.format(reply=reply))
        try:
            _, b, a, r = turn(srv, p, g, use_adapter, priority, **kw)
        finally:
            IMAGES.pop(prompt_key(p), None)
        w, rd = width(b, a)
        info["replays"] += 1; info["widths"].append(w)
        if rd["reader"] == "self": info.setdefault("reads", []).append(rd)
    if gate_holds(ep, b, a, reader): info["held"], info["held_action"], a = True, a, GATE_HOLD
    info["final_action"] = a
    return b, a, dict(r, gate=info), info


def prompt_of(proc, ep, carry, note=None):
    from plearn.models.sampler import tag_prompt
    system, parts, images = ep.messages(carry)
    if note: parts = parts + note if isinstance(parts, str) else list(parts) + [{"type": "text", "text": note}]
    text = proc.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": parts}], tokenize=False,
                                    add_generation_prompt=True)
    return tag_prompt(text, images)


PREIMPORT = {"frozenlake": ("gymnasium", "gymnasium.utils", "gymnasium.envs.registration", "gymnasium.envs.toy_text.frozen_lake"),
             "minigrid": ("gymnasium", "minigrid", "minigrid.envs.keycorridor")}


def preimport(tasks, log=None):
    """Import the game libraries of the tasks (PREIMPORT: a key in the task's name, env, env_args or teacher) in this thread. A
    library that is not installed is skipped (ImportError). Returns the modules imported."""
    done = []
    for key, mods in PREIMPORT.items():
        if not any(key in json.dumps([t.name, t.env, t.env_args, t.teacher or ""], default=str) for t in tasks): continue
        for m in mods:
            if m in done: continue
            try: importlib.import_module(m); done.append(m)
            except ImportError as e:
                if log: log(f"preimport: {m} not imported ({type(e).__name__}: {e})")
    return done


def order_jobs(jobs, path, log=print):
    """v188 cwlpt: the jobs sorted by the expected episode length, longest first. path = a JSON file {task: {json.dumps(spec,
    sort_keys=True): length}}. A job with no length goes first (it may be long). Same jobs, other order; no path = same order."""
    if not path: return jobs
    with open(path) as f: table = json.load(f)
    def key(job):
        v = table.get(job[0].name, {}).get(json.dumps(job[1], sort_keys=True))
        return -float("inf") if v is None else -float(v)
    out = sorted(jobs, key=key)                                     # stable: equal lengths keep the spec order
    known = sum(1 for j in jobs if table.get(j[0].name, {}).get(json.dumps(j[1], sort_keys=True)) is not None)
    log(f"episode order: longest first from {path} ({known}/{len(jobs)} episodes with a length)")
    return out


def play(srv, proc, tasks, n=None, split=None, out_dir=None, threads=256, use_adapter=True, priority=0, gen=None, log=print):
    """Every episode of the tasks (Task objects or names) through a running server srv. gen: generation settings over the tasks'
    own. Returns ({task: rows}, minutes)."""
    from plearn.models.sampler import IMAGES, prompt_key
    tasks = [t if isinstance(t, Task) else Task.load(t) for t in tasks]
    terminal = bool(tasks) and all(t.name in ("tbench", "tbench_p1", "tbench_p2") for t in tasks)
    if terminal: from plearn.tasks.tbench import runtime, speed
    for t in tasks: t.check()
    preimport(tasks, log)                                            # the game libraries, in this thread, before the game threads
    if out_dir: os.makedirs(out_dir, exist_ok=True)
    jobs, done, lock, t0 = [], {}, threading.Lock(), time.time()
    for t in tasks:
        part = os.path.join(out_dir, f"{t.name}.jsonl.part") if out_dir else None
        have = {}
        specs = list(t.specs(split, n))
        if terminal and part and os.path.exists(part):
            have = runtime.load_saved(part, specs)
        elif part and os.path.exists(part):
            for line in open(part):
                r = json.loads(line)
                if "error" not in r: have[json.dumps(r["spec"], sort_keys=True)] = r
        done[t.name] = list(have.values())
        jobs += [(t, s, part) for s in specs if json.dumps(s, sort_keys=True) not in have]
    jobs = order_jobs(jobs, os.environ.get("PL_EVAL_ORDER"), log)   # v188 cwlpt: longest episodes first (shorter tail); unset = as before
    count = [0]
    if any(done.values()): log(f"{sum(map(len, done.values()))} episodes from earlier starts")
    gate_on = os.environ.get("PL_BELIEF_GATE") == "1"; gate_tries = int(os.environ.get("PL_BELIEF_GATE_TRIES", "1"))
    if gate_on and os.environ.get("PL_ASK_ONCE") in ("1", "think"):
        raise ValueError("PL_BELIEF_GATE and PL_ASK_ONCE are two different harness checks: set one of them")
    gate_reader = reader_mode() if gate_on else None              # a wrong PL_BELIEF_GATE_READER stops the run here
    if gate_on: log(f"belief gate on: a SUBMIT whose own belief line names several answers is not carried out ({gate_tries} re-play(s); "
                    f"reader: {gate_reader})")

    from plearn.cw_runtime import Journal, Admission, check_rows
    cw_root = os.environ.get("CW_JOURNAL")
    verified = {}
    if cw_root:
        if not out_dir or gate_on or os.getenv("PL_ASK_ONCE") or not all(
                t.name in ("codearc_write_anon_p1","codearc_write_anon_p2") for t in tasks):
            raise RuntimeError("Invalid CodeARC runtime scope")
        os.makedirs(cw_root, exist_ok=True)
        for t in tasks:
            specs = t.specs(split,n)
            verified[t.name] = specs
            have = done[t.name]
            ids = {json.dumps(r["spec"]) for r in have}
            check_rows(have,t,[sp for sp in specs if json.dumps(sp) in ids])
        admit = Admission(out_dir,int(os.getenv("PL_EVAL_THREADS") or threads),
                          os.getenv("CW_ADAPT")=="1")
        log(f"CW runtime: {admit.limit} initial workers, {admit.maximum} max, adaptive={admit.enabled}")
    def one(job):
        journal = None
        t, spec, part = job
        g = {**t.generation_kwargs, **(gen or {})}; ep = None; asked = None
        gated = {"gated_turns": 0, "replays": 0, "held_turns": 0, "answer_with_several": 0} if gate_on else None
        try:
            if cw_root: admit.enter()
            ep = t.episode(spec, out_dir=out_dir)
            if cw_root: journal = Journal(ep,t.name,spec,g,cw_root,os.environ["CW_ID"])
            reader = self_reader(srv, proc, ep, g, use_adapter, priority) if gate_on and gate_reader != "parser" else None
            while not ep.done:
                if cw_root: admit.enter()
                p = prompt_of(proc, ep, g["carry"])
                if getattr(ep, "submit_only", False):                # RoboQuest final_submit=prefill: the SUBMIT turn, no new thought
                    _, b, a, rec = submit_turn(srv, p, g, getattr(ep, "note", None), use_adapter, priority)
                    ep.step(b, a, rec); IMAGES.pop(prompt_key(p), None); continue
                kw = dict(one_line=bool(getattr(ep, "one_line", False)), **({"vbppo": True} if getattr(ep, "vbppo", False) else {}),
                          **({"force_submit": True} if getattr(ep, "force_submit", False) else {}))   # codearc_write's last turn: SUBMIT
                if terminal:
                    try:
                        with admission.turn() as delay:
                            ep.admission_s = getattr(ep, "admission_s", 0.0) + delay
                            began = time.monotonic()
                            z, b, a, rec = turn(srv, p, g, use_adapter, priority, **kw)
                            elapsed = time.monotonic() - began
                    except BaseException:
                        IMAGES.pop(prompt_key(p), None)
                        raise
                else:
                    z, b, a, rec = turn(srv, p, g, use_adapter, priority, **kw)
                if asked is None and os.environ.get("PL_ASK_ONCE") in ("1", "think") and is_submit(a):   # the ask-once baseline: the first SUBMIT is checked once
                    b, a, rec, asked = ask_once(srv, proc, ep, g, b, a, rec, use_adapter, priority,
                                                thought=z if os.environ.get("PL_ASK_ONCE") == "think" else None, **kw)
                if gate_on:                                          # the belief gate: no SUBMIT while the agent's own line names several answers
                    b, a, rec, gi = belief_gate(srv, proc, ep, g, b, a, rec, use_adapter, priority, tries=gate_tries, reader=reader, **kw)
                    if gi is not None:
                        gated["gated_turns"] += 1; gated["replays"] += gi["replays"]; gated["held_turns"] += gi["held"]
                    if is_submit(a) and (read_width(ep, b, reader)[0] or 0) > 1: gated["answer_with_several"] += 1   # let through: last chance
                try:
                    ep.step(b, a, rec)
                    if journal: journal.save()
                finally:
                    IMAGES.pop(prompt_key(p), None)
                if terminal: runtime.observe(ep, elapsed, log)
            row = {"spec": spec, **ep.row()}
            if terminal: row["admission_seconds"] = round(getattr(ep, "admission_s", 0.0), 2)
            if asked is not None: row["ask_once"] = asked
            if gated is not None:
                reads = [v[1] for v in getattr(ep, "_gate_reads", {}).values()]
                row["belief_gate"] = {**gated, "reader": gate_reader, "self_reads": sum(r["reader"] == "self" for r in reads)}
        except Exception as e:                                       # one failed episode must not stop the others
            row = {"spec": spec, "correct": False, "error": repr(e)[:400]}
        finally:
            if cw_root: admit.leave()
            if terminal: admission.release()
            if ep is not None:
                try: ep.close()
                except Exception: pass
        with lock:
            count[0] += 1; done[t.name].append(row)
            if part:
                with open(part, "a") as f: f.write(json.dumps(row) + "\n")
            if journal and "error" not in row: journal.finish()
            log(f"{time.strftime('%H:%M:%S')} {count[0]}/{len(jobs)} {t.name} {json.dumps(spec)}: "
                + (f"error {row['error'][:120]}" if "error" in row else "no grade, needs review" if row.get("needs_review") else ("correct" if row.get("correct") else "wrong")))
        return row

    if jobs:
        cap = int(os.environ.get("PL_EVAL_THREADS") or threads)
        workers = runtime.parallelism(cap, len(jobs)) if terminal else max(1, min(cap, len(jobs)))
        if terminal:
            admission = speed.Admission(out_dir, workers, log)
            log(f"TB scheduling workers={workers} remaining={len(jobs)}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(one, jobs))   # v181 cwthr: PL_EVAL_THREADS caps episodes at once (KV thrash fix)
    if cw_root:
        for t in tasks: check_rows(done[t.name],t,verified[t.name])
    return done, (time.time() - t0) / 60


def score(rows_by_task, reg=None):
    """Each task's metrics, and each group's that holds at least one of them: its member tasks' episodes pooled, for the metrics
    that all of its evaluated members have."""
    reg = reg or registry()
    tasks = {name: Task.load(name, reg) for name in rows_by_task}
    results = {name: t.score(rows_by_task[name]) for name, t in tasks.items()}
    groups = {}
    for g in reg.names("tasks", groups=True):
        members = [m for m in reg.tasks(g) if m in tasks]
        if not members: continue
        common = set.intersection(*[{m_["metric"] for m_ in tasks[m].metric_list} for m in members])
        pooled = {"tasks": len(members), "episodes": sum(len(rows_by_task[m]) for m in members)}
        for metric in sorted(common):
            xs = [tasks[m].metric_values(r).get(metric) for m in members for r in rows_by_task[m] if "error" not in r]
            xs = [float(x) for x in xs if x is not None]
            pooled[metric] = sum(xs) / len(xs) if xs else None
        groups[g] = pooled
    return {"results": results, "groups": groups}


def evaluate(srv, proc, tasks, out_dir, n=None, split=None, gen=None, use_adapter=True, config=None, wandb=None, step=None, log=print):
    """play + score; writes out_dir/<task>.jsonl and results.json; logs to W&B when a logger is given. Returns the results.
    tasks: names (a string of tasks and groups, or a list of task names) or Task objects; a Task object is played as it is given,
    with its env_args (plearn eval --task_args)."""
    reg = registry()
    tasks = [t if isinstance(t, Task) else Task.load(t, reg) for t in (reg.tasks(tasks) if isinstance(tasks, str) else tasks)]
    names = [t.name for t in tasks]
    rows, minutes = play(srv, proc, tasks, n=n, split=split, out_dir=out_dir, gen=gen, use_adapter=use_adapter, log=log)
    res = {**score(rows, reg), "config": {**(config or {}), "tasks": names, "split": split, "n": n, "gen": gen, "minutes": minutes}}
    for name, rs in rows.items():
        with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
            for r in rs: f.write(json.dumps(r) + "\n")
    json.dump(res, open(os.path.join(out_dir, "results.json"), "w"), indent=1)
    if wandb is not None: wandb.log_results(res, step=step)
    return res


def table(res, metrics=("success",)):
    """The results as text: one line per group, then per task."""
    lines = []
    for kind in ("groups", "results"):
        for name, r in res[kind].items():
            vals = "  ".join(f"{m} {r[m]:.3f}" if isinstance(r.get(m), float) else f"{m} -" for m in metrics)
            lines.append(f"{'group' if kind == 'groups' else 'task ':5s} {name:48s} {r.get('episodes', 0):4d} episodes  {vals}")
    return "\n".join(lines)
