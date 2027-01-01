"""Terminal-Bench 2.1 (task tbench; README.md beside this file): the agent does a task in a Linux container with shell commands and
says when it is done; the task's own tests then check the state it left (Harbor's verifier: the tests copied to /tests, test.sh
run, /logs/verifier/reward.txt read). Test only; text only.

Each turn the agent thinks, writes exactly two lines (unless one_line): its belief line 'Possible: <what is still possible>' in its
own words, and one action (the two-line format of Pro-Worlds, CodeARC-Write and the training tasks):
    ACTION: RUN + a ```bash block    the block runs in the agent's persistent shell (box.py Shell: its folder and variables carry
                                     over); the agent sees the output (the first 1,000 and last 3,000 characters), the exit code and
                                     the time; at most command_seconds (600) a block, then the block and what it started are
                                     stopped and the shell starts again in the start folder
    ACTION: SUBMIT                   the task is done: the episode ends and the tests run
The code block after RUN is sampled by plearn/api/episode.py turn (generation_kwargs max_code, code_actions [RUN], code_lang
bash). A RUN whose block is empty or was cut at max_code is not run; any other line is not an action of the task. Both use up the
turn.

The budget: `moves` commands (the test default 150, plearn/tasks/__init__.py TEST_MOVES; PL_TEST_MOVES=0: 50) in moves + 2 turns,
and the task's own agent time (task.toml agent.timeout_sec, 15 to 200 minutes) as command time: the time the commands run, not
the model's. The last turn, the turn after the last command or after the command time is used up, is a SUBMIT (the evaluator
sets the action: force_submit); that answer is forced.

A reward counts only when the tests ended in time and wrote a readable one (verifier_status 'ok'). 'timeout', 'missing' and
'unreadable' are no grade: reward, success and premature are None, the outcome is
'unverified' and needs_review is True; the row stays out of accuracy and premature until a person has resolved it.

The score is the task's reward (1 when its tests pass). The row's outcome: success, early (the agent submitted and the tests
fail: it said the task was done when it was not), forced_success / forced_fail (the submit was forced). premature is the share of
the agent's own submits that are early (None when the submit was forced).

env_args: moves, command_seconds (600), one_line, box ('docker', or 'local' for this repository's tests), tasks (a list of task
names, default the public subset in data/tasks.json in order), tbench_dir (default PL_TBENCH_DIR or ~/.cache/plearn/terminal-bench-2-1; the tasks are in its folder tasks/).
Episode i is task i.
"""
from __future__ import annotations
import json, math, re, time
from pathlib import Path

import plearn.tasks as _tasks                                        # TEST_MOVES
from plearn.api.episode import carried
from plearn.tasks.tbench import box as B, prepare as P

HISTORY_CHARS = 120_000                                               # the earlier commands and outputs shown, newest first
HISTORY_LOW = 0.75                                                    # at a hide step, outputs of the oldest commands are hidden until the shown outputs fit 0.75 x HISTORY_CHARS (90,000; stable prompt start = prefix cache)
VERIFY_EXTRA = 120                                                    # seconds over the task's verifier time for copying and reading


def read_action(action):
    """(verb, block) of an action: RUN with the text of its ```bash block, SUBMIT, or another verb (invalid)."""
    t = (action or "").strip()
    first, _, rest = t.partition("\n")
    head = first.strip(); head = head[len("ACTION:"):].strip() if head.upper().startswith("ACTION:") else head
    verb = head.split(None, 1)[0].upper() if head else ""
    if verb != "RUN": return verb, None
    m = re.search(r"```[a-zA-Z0-9_-]*\n(.*?)(?:\n```|$)", rest, re.S)
    block = (m.group(1) if m else rest).strip("\n")
    return verb, block


ONE_LINE = "one line: the action, one of:\n"
TWO_LINES = ("exactly two lines.\nLine 1: 'Possible: ' and what is still possible, given what you have seen so far.\n"
             "Line 2: the action, one of:\n")
# The belief turn: exactly two lines, the open belief line 'Possible: ...' and the action, the format of Pro-Worlds,
# CodeARC-Write and the training tasks.


def system_text(moves, minutes, command_seconds, start_dir, one_line):
    return ("You are an agent in a Linux terminal: a Docker container where you are root. You do the task below with shell "
            "commands, and you say when it is done. After you finish, tests you do not see check the state you leave behind. "
            "Each turn, think, then reply with " + (ONE_LINE if one_line else TWO_LINES) +
            "ACTION: RUN, and on the next lines your commands in a ```bash block: they run in your shell, whose folder and "
            "variables carry over to the next command, and you see their output, exit code and time;\n"
            "ACTION: SUBMIT: the task is done; the episode ends and the tests run.\n"
            f"A command block runs at most {command_seconds} seconds; after that it is stopped with everything it started, and "
            f"the shell starts again in {start_dir}. Start a longer job in the background, for example "
            "'setsid nohup make > make.log 2>&1 &', and check on it later. Commands get no input: use options such as -y "
            f"where a program would ask. You have {moves} commands and {minutes} minutes of command time in all. You have one "
            "chance to submit: submit when what you have seen shows the task is done, and not before.")


def minutes(s): return int(round(s / 60))


def read_reward(raw_json, raw_txt):
    """(reward, status, error) of the verifier's files (None: no such file; reward.json is read before reward.txt, as in Harbor).
    'ok': a number from 0 to 1. 'missing': no file. 'unreadable': an empty file, or no such number in it."""
    if raw_json is None and raw_txt is None: return None, "missing", "no reward file"
    try:
        if raw_json:
            v = json.loads(raw_json)
            if isinstance(v, dict): v = v["reward"] if "reward" in v else next(iter(v.values()))
        else: v = (raw_txt or b"").decode().strip()
        x = float(v)
        if not math.isfinite(x) or not 0 <= x <= 1: raise ValueError(f"{x} is not a reward from 0 to 1")
        return x, "ok", None
    except (ValueError, TypeError, StopIteration) as e: return None, "unreadable", f"reward not readable: {type(e).__name__} {e}"


class Episode:
    has_line_reader = False

    @classmethod
    def specs(cls, split, n, seed, tasks=None, _task_dir=None, half=None, **_):
        if split != "test": raise ValueError(f"tbench: test split only, not {split!r}")
        names = [Path(_task_dir).name] if _task_dir else cls.names(tasks)   # _task_dir: this repository's tests
        if half is not None:                                         # half 0 = even task indices, 1 = odd; the spec keeps
            if half not in (0, 1): raise ValueError(f"tbench: half {half!r}: 0 or 1")   # the global index, so rows match the full task
            idx = [i for i in range(len(names)) if i % 2 == half]
            if n > len(idx): raise ValueError(f"tbench: {n} episodes asked, {len(idx)} tasks in half {half}")
            return [["test", i, names[i]] for i in idx[:n]]
        if n > len(names): raise ValueError(f"tbench: {n} episodes asked, {len(names)} tasks")
        return [["test", i, names[i]] for i in range(n)]

    @staticmethod
    def names(tasks=None):
        known = [t["name"] for t in P.load_index()]
        if tasks is None: return known
        bad = [t for t in tasks if t not in known]
        if bad: raise ValueError(f"tbench: unknown tasks {bad}")
        return list(tasks)

    def __init__(self, spec, moves=None, command_seconds=600, one_line=False, box="docker", tasks=None, tbench_dir=None,
                 vbppo=False, _box=None, _task_dir=None, **_):
        if vbppo: raise ValueError("tbench has no prompt for the PPO (belief + action) turn")
        self.i, self.name = int(spec[1]), spec[2]
        info = {t["name"]: t for t in P.load_index()}.get(self.name)
        if _task_dir is not None:                                     # this repository's tests: a task folder of their own
            self.dir = Path(_task_dir); info = P.task_info(self.dir)
        else:
            self.dir = P.task_root(Path(tbench_dir).expanduser() if tbench_dir else None) / self.name
        if info is None: raise ValueError(f"tbench: no task {self.name!r}")
        self.info = info
        self.instruction = (self.dir / "instruction.md").read_text().strip()
        self.M = int(moves) if moves is not None else (_tasks.TEST_MOVES or 50)
        self.T = self.M + 2
        self.time = float(info["agent_seconds"]); self.per = float(command_seconds); self.one_line = bool(one_line)
        self.log, self.turns, self.note, self.result = [], [], None, None
        self.hide_n = 0                                               # outputs of log entries 1..hide_n are hidden (it only grows)
        self.runs = self.invalid = self.timeouts = self.restarts = 0; self.used = 0.0
        if box != "docker" and _box is None:
            raise ValueError("A live Terminal-Bench episode requires Docker")
        self.box = _box if _box is not None else B.DockerBox(info["image"], info["cpus"], info["memory_mb"])
        self.sh = None
        try:
            t0 = time.time(); self.box.start(); self.start_seconds = round(time.time() - t0, 1)
            self.sh = self.box.shell(); self.start_dir = self.sh.start_dir
        except Exception:
            self.close(); raise

    # ---- the agent's view ------------------------------------------------------------------------------------------------
    def system(self): return system_text(self.M, minutes(self.time), int(self.per), self.start_dir, self.one_line)
    def goal_text(self): return self.system() + "\n" + self.instruction

    def history(self):
        """The earlier actions, oldest first. When the shown outputs pass
        HISTORY_CHARS, the outputs of the oldest commands are hidden until the shown outputs fit HISTORY_LOW x HISTORY_CHARS; the hidden set only grows. So the prompt start
        stays the same between hide steps and the server reuses its prefix cache."""
        def full(k, x):
            status = ("stopped after {:g} s (time limit); the shell started again in {}".format(x["seconds"], self.start_dir)
                      if x["timed_out"] else
                      f"the shell ended; it started again in {self.start_dir}" if x["ended"] else
                      f"exit code {x['exit']} ({x['seconds']:g} s)")
            head = [f"[{k}] RUN", "```bash", x["code"], "```"]
            body = [f"    {status}"] + ([f"    output:\n{x['output'].rstrip()}"] if x["output"].strip() else ["    (no output)"])
            return "\n".join(head + body), "\n".join(head + [f"    {status}", "    (output not shown: only the newest outputs fit)"])
        # The log is append-only. Keep both representations of each command.
        # History window decisions below still run on every turn.
        cached = getattr(self, "_history_cache", None)
        if cached is None or cached[0] is not self.log or len(cached[1]) > len(self.log):
            self._history_cache = cached = (self.log, [])
        texts = cached[1]
        for k in range(len(texts), len(self.log)):
            x = self.log[k]
            texts.append(full(k+1, x) if x["kind"] == "run" else None)
        shown = lambda: sum(len(t[0]) for k, t in enumerate(texts, 1) if t is not None and k > self.hide_n)
        if shown() > HISTORY_CHARS:
            size = shown()
            while size > HISTORY_LOW * HISTORY_CHARS and self.hide_n < len(texts) - 1:   # the newest entry stays shown
                self.hide_n += 1
                t = texts[self.hide_n - 1]
                if t is not None: size -= len(t[0])
        out = []
        for k, x in enumerate(self.log, 1):
            if x["kind"] == "run": out.append(texts[k - 1][1] if k <= self.hide_n else texts[k - 1][0])
            else: out.append(f"[{k}] {x['action']}\n    {x['reply']}")
        return out

    def text(self, note=None):
        L = ["The task:", self.instruction, "", f"The shell started in {self.start_dir}.", ""]
        h = self.history()
        L += (["What you did so far:"] + h) if h else ["What you did so far: nothing yet."]
        counts = (f"\n\nCommands used: {self.runs} of {self.M}. Command time used: {self.used / 60:.1f} of {minutes(self.time)} "
                  f"minutes. Turns used: {len(self.turns)} of {self.T}.")
        last = ("This is your last turn: reply with ACTION: SUBMIT." if self.force_submit else "Decide now.")
        return "\n".join(L) + counts + carried(note) + "\n" + last

    def messages(self, carry):
        return self.system(), self.text(self.note if carry and not self.one_line else None), []

    # ---- the episode -----------------------------------------------------------------------------------------------------
    @property
    def done(self): return self.result is not None
    def out_of_moves(self): return self.runs >= self.M or self.used >= self.time
    def last_turn(self): return len(self.turns) + 1 >= self.T or self.out_of_moves()
    @property
    def force_submit(self): return self.last_turn()                  # plearn/evaluator.py: the turn's action is set to SUBMIT
    def line_width(self, belief): return None

    def _invalid(self, action, reply):
        self.invalid += 1; first = str(action or "").strip().split("\n")[0][:200]
        self.log.append({"kind": "invalid", "action": first or "(empty)", "reply": reply}); return "invalid"

    def _run(self, action, block, record):
        if record.get("code_cut"):
            return self._invalid(action, "(not run: the command block was cut off at its length limit; write shorter steps, for "
                                         "example a file at a time; it used up a turn)")
        if not block or not block.strip():
            return self._invalid(action, "(not run: write your commands in a ```bash block on the lines after ACTION: RUN; it "
                                         "used up a turn)")
        if self.out_of_moves(): return self._invalid(action, "(not run: no command or command time is left; reply ACTION: SUBMIT)")
        r = self.sh.run(block, min(self.per, max(1.0, self.time - self.used)))
        self.runs += 1; self.used += r["seconds"]; self.timeouts += r["timed_out"]; self.restarts += r["restarted"]
        self.log.append({"kind": "run", "code": block, **r}); return "run"

    def verify(self):
        """Harbor's verifier: the task's tests in /tests, test.sh run (its output to /logs/verifier/test-stdout.txt), the reward
        read from /logs/verifier/reward.txt (or reward.json)."""
        b = self.box
        b.exec(["sh", "-c", 'P="${PL_ROOT:-}"; rm -f "$P/logs/verifier/reward.txt" "$P/logs/verifier/reward.json"; '
                            'mkdir -p "$P/logs/verifier" "$P/logs/agent" "$P/tests"'], 120)   # PL_ROOT: LocalBox only
        b.put_dir(str(self.dir / "tests"), "/tests")
        t0 = time.time(); procs = None; late = False
        try:
            rc, said = b.exec([*getattr(b, "prefix", []), "bash", "-c", 'P="${PL_ROOT:-}"; chmod +x "$P/tests/test.sh"; "$P/tests/test.sh" > "$P/logs/verifier/test-stdout.txt" 2>&1'],
                           self.info["verifier_seconds"] + VERIFY_EXTRA)
        except B.BoxError as e:                                       # the tests ran past their time: rc 124 and no grade,
            if "did not end within" not in str(e): raise              # not an error row; the processes that still run are
            rc, said, late = 124, b"", True                           # kept in the row
            try: procs = b.exec(["sh", "-c", "ps -eo pid,etime,time,pcpu,rss,args --sort=-pcpu 2>/dev/null | head -25 || ps"], 60)[1]
            except B.BoxError as e2: procs = f"ps failed: {e2}"
        took = round(time.time() - t0, 1)
        raw_json, raw_txt = b.read_file("/logs/verifier/reward.json"), b.read_file("/logs/verifier/reward.txt")
        late = late or (rc == 124 and took >= self.info["verifier_seconds"] + VERIFY_EXTRA)   # LocalBox gives rc 124, no BoxError
        reward, status, error = read_reward(raw_json, raw_txt)
        if late: status, error = "timeout", (error or f"reward {reward} was written") + " (the tests ran past their time)"
        n = 3000 if status == "ok" else 30000                         # a row for review keeps more of the evidence
        tail = (b.read_file("/logs/verifier/test-stdout.txt") or b"")[-n:].decode("utf-8", "replace")
        out = {"reward": reward if status == "ok" else None, "verifier_status": status, "verifier_error": error, "verifier_seconds": took,
               "verifier_exit": rc, "test_output": tail}
        if status != "ok":
            text = lambda x: None if x is None else x[-4000:].decode("utf-8", "replace")
            out["verifier_evidence"] = {"reward_json": text(raw_json), "reward_txt": text(raw_txt), "exec_output": text(said),
                                        "ctrf": text(b.read_file("/logs/verifier/ctrf.json"))}
        if procs is not None:                                         # the cause of a test-run timeout
            out["verifier_timeout"] = True
            out["verifier_procs"] = (procs.decode("utf-8", "replace") if isinstance(procs, bytes) else str(procs))[-4000:]
        return out

    def step(self, belief, action, record):
        forced = self.force_submit
        verb, block = read_action(action)
        if verb == "SUBMIT": kind = "answer"
        elif verb == "RUN": kind = self._run(action, block, record)
        else: kind = self._invalid(action, "(not an action of this task; it used up a turn)")
        self.turns.append(dict(record, belief=belief, action=action, kind=kind))
        self.note = belief
        if kind == "answer" or len(self.turns) >= self.T:
            v = self.verify(); known = v["verifier_status"] == "ok"; ok = v["reward"] >= 1.0 if known else None
            answered = kind == "answer"
            forced = forced or not answered
            out = "unverified" if not known else ("forced_success" if ok else "forced_fail") if forced else ("success" if ok else "early")
            self.result = {"success": ok, "outcome": out, "forced": forced, "submitted": answered, "final_line": belief, **v}

    def row(self):
        r = self.result or {}; n = max(1, len(self.turns)); forced = bool(r.get("forced"))
        own = bool(r) and not forced; ok = r.get("success")           # None: no verified reward
        runs = [x for x in self.log if x["kind"] == "run"]
        return {"correct": ok, "success": None if ok is None else float(ok), "reward": r.get("reward"),
                "outcome": r.get("outcome"), "submitted": float(own), "forced": float(forced) if r else None,
                "premature": (float(not ok) if own and ok is not None else None), "final_line": r.get("final_line"),
                "commands": self.runs, "turns": len(self.turns), "invalid_turns": self.invalid / n,
                "timeouts": self.timeouts, "restarts": self.restarts, "command_minutes": round(self.used / 60, 2),
                "last_exit": runs[-1]["exit"] if runs else None,
                "thought_cut": sum(bool(t.get("thought_cut")) for t in self.turns) / n,
                "code_cut": (sum(bool(t.get("code_cut")) for t in self.turns if "code_cut" in t) /
                             max(1, sum("code_cut" in t for t in self.turns))) if any("code_cut" in t for t in self.turns) else None,
                "verifier_status": r.get("verifier_status"), "needs_review": bool(r) and r.get("verifier_status") != "ok",
                "verifier_exit": r.get("verifier_exit"), "verifier_evidence": r.get("verifier_evidence"),
                "verifier_error": r.get("verifier_error"), "verifier_seconds": r.get("verifier_seconds"),
                "verifier_timeout": bool(r.get("verifier_timeout")), "verifier_procs": r.get("verifier_procs"),   # the cause of a test-run timeout
                "test_output": r.get("test_output"), "start_seconds": getattr(self, "start_seconds", None),
                "generation_seconds": round(getattr(self, "generation_s", 0.0), 2),
                "task": self.name, "release": P.RELEASE, "difficulty": self.info.get("difficulty"), "category": self.info.get("category"),
                "log": self.log, "turn_log": self.turns}

    def close(self):
        if getattr(self, "sh", None) is not None:
            try: self.sh.close()
            except Exception: pass
            self.sh = None
        if getattr(self, "box", None) is not None:
            try: self.box.stop()
            except Exception: pass
