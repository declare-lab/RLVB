"""codearc_write (plearn/tasks/codearc/write_env.py, prepare_write.py): the items, the agent's calls, checks and answers, the
early-answer split, the screen and the guard of the agent's code, the evaluator's code block and last-turn SUBMIT, and the
resume files of the parser fix (make_resume.py)."""
import ast
import gzip
import json
import os
import random
import tempfile
import unittest

from plearn.api.task import Task
from plearn.tasks.codearc import make_resume as MR
from plearn.tasks.codearc import prepare_write as PW
from plearn.tasks.codearc import write_env as W

DATA = "fixture_write"


def lookup_code(name, pairs):
    """A function that returns the hidden results on the given inputs and None elsewhere (an answer that fits what was seen)."""
    table = {repr(ast.literal_eval(f"({a},)")): ast.literal_eval(o) for a, o in pairs if not o.startswith("error:")}
    return f"T = {table!r}\ndef {name}(*a):\n    return T.get(repr(a))\n"


class ItemTests(unittest.TestCase):
    def test_items_are_well_formed_and_match_a_fresh_run(self):
        """Examples, probes and tests are distinct inputs, and their stored results are the hidden function's."""
        for it in W.load(DATA):
            ex, pr, te = ([x["args"] for x in it[k]] for k in ("examples", "probes", "tests"))
            self.assertTrue(ex and pr and te, it["pid"])
            self.assertFalse(set(ex) & set(pr) or set(ex) & set(te) or set(pr) & set(te), it["pid"])
            for k in ("examples", "probes", "tests"):
                xs = it[k][:30]
                self.assertEqual(W.run(it["code"], it["name"], [x["args"] for x in xs], guard=False), [x["out"] for x in xs], (it["pid"], k))

    def test_fuzz_is_seeded_and_gives_literals(self):
        base = ["'hello'", "[3, 1, 2], 4", "{'a': 1}, (1, 'x')"]
        for b in base:
            a = PW.fuzz_inputs([b], 40, random.Random("s")); c = PW.fuzz_inputs([b], 40, random.Random("s"))
            self.assertEqual(a, c); self.assertNotIn(b, a); self.assertEqual(len(a), len(set(a)))
            for src in a:
                v = ast.literal_eval(f"({src},)"); self.assertEqual(len(v), len(ast.literal_eval(f"({b},)")))


class ActionTests(unittest.TestCase):
    def test_calls(self):
        self.assertEqual(W.parse_calls(" f('ab', 2)", "f"), ["'ab', 2"])
        self.assertEqual(W.parse_calls(" f(1) ; f([1, 2]); f(-3)", "f"), ["1", "[1, 2]", "-3"])
        self.assertEqual(W.parse_calls(" f(1), f(2)", "f"), ["1", "2"])
        self.assertEqual(W.parse_calls(" f()", "f"), [""])
        for bad in (" f(1) -> 5", " f(1) -> ?", " g(1)", " f(x)", " f(1); print(2)", " f(k=1)", " f(2**8)", " import os", "", " f(1) more"):
            self.assertIsNone(W.parse_calls(bad, "f"), bad)

    def test_repeated_call_verb(self):
        for text in (" f(7, 200) ; CALL f(8, 500)", " f('a'); ACTION: CALL f('b') ;call f('c')", " f(1), CALL f(2)"):
            self.assertIsNone(W.parse_calls(text, "f"), text)
        self.assertEqual(W.parse_calls(" f('; CALL f(2)')", "f"), ["'; CALL f(2)'"])   # read as written: the string is kept
        for bad in (" f(1) ; CALL g(2)", " f(1) ; ACTION: CHECK", " f(1) ; CHECK", " f(1) CALL f(2)", " f(1) ; CALL f(x)",
                    " f(1) -> 3 ; CALL f(2)"):
            self.assertIsNone(W.parse_calls(bad, "f"), bad)

    def test_code_of_an_action(self):
        self.assertEqual(W.code_of("\n```python\ndef f(x):\n    return x\n```"), "def f(x):\n    return x")
        self.assertEqual(W.code_of("\n```python\ndef f(x):\n    return x"), "def f(x):\n    return x")   # a cut block
        self.assertEqual(W.code_of(" def f(x): return x"), "def f(x): return x")
        self.assertEqual(W.read_action("ACTION: submit\n```python\nx\n```")[0], "SUBMIT")
        self.assertEqual(W.read_action("Possible: all")[0], None)

    def test_same(self):
        self.assertTrue(W.same("[1, 2]", "[1, 2]")); self.assertTrue(W.same("0.30000000000000004", "0.3"))
        self.assertFalse(W.same("2.0", "2")); self.assertFalse(W.same("True", "1"))
        self.assertTrue(W.same("error: TypeError", "error: ValueError"))
        self.assertFalse(W.same("error: TimeoutError", "error: ValueError")); self.assertFalse(W.same("error: ValueError", "3"))
        self.assertTrue(W.same("{'a': 1.0}", "{'a': 1.0000000000001}")); self.assertFalse(W.same("(1, 2)", "[1, 2]"))

    def test_screen_and_guard(self):
        ok = "from typing import List\nimport math\ndef f(xs: List[int]) -> int:\n    return math.floor(sum(xs))\n"
        self.assertIsNone(W.screen_agent(ok))
        for bad in ("import os\ndef f(x): return x", "import os.path\ndef f(x): return x", "def f(x): return eval(x)",
                    "def f(x): return getattr(x, 'a')", "def f(x): return x.__class__", "import subprocess\ndef f(x): return x",
                    "def f(x): return open('a').read()", "import numpy as np\ndef f(x): return np.load(x)", "def f(x) return"):
            self.assertIsNotNone(W.screen_agent(bad), bad)
        self.assertEqual(W.run(ok, "f", ["[1, 2]"], guard=True), ["3"])
        # the guard holds even for code the screen did not see
        self.assertEqual(W.run("def f(x):\n    import os\n    return 1", "f", ["0"], guard=True), ["error: ImportError"])
        self.assertEqual(W.run("def f(x):\n    return open('a')", "f", ["0"], guard=True), ["error: NameError"])
        self.assertEqual(W.run("import socket\ndef f(x): return 1", "f", ["0"], guard=True), ["error: definition ImportError"])
        self.assertEqual(W.run("def f(x):\n    while True: pass", "f", ["0", "1", "2"], guard=True), ["error: TimeoutError"] * 3)


class EpisodeTests(unittest.TestCase):
    def ep(self, i=0, **kw): return W.Episode(["test", i], data=DATA, **kw)

    def test_specs(self):
        self.assertEqual(W.Episode.specs("test", 2, 0, data=DATA), [["test", 0], ["test", 1]])
        with self.assertRaises(ValueError): W.Episode.specs("train", 1, 0, data=DATA)
        with self.assertRaises(ValueError): self.ep(vbppo=True, one_line=True)

    def test_right_answer(self):
        e = self.ep(0); f = e.name
        e.step("Possible: counts vowels", f"ACTION: CALL {f}('AbE') ; {f}('yy')", {})
        self.assertEqual(e.calls, [("'AbE'", "2"), ("'yy'", "0")])
        self.assertIn(f"{f}('AbE') -> 2", e.messages(True)[1]); self.assertIn("Your belief line after your last turn: Possible: counts vowels", e.messages(True)[1])
        e.step("Possible: counts vowels", "ACTION: SUBMIT\n```python\n" + e.item["code"] + "\n```", {"code_cut": False})
        r = e.row()
        self.assertTrue(e.done); self.assertEqual(r["outcome"], "right"); self.assertEqual(r["premature"], 0.0)
        self.assertEqual(r["calls"], 2); self.assertEqual(r["test_pass"], 1.0); self.assertTrue(r["name_ok"]); self.assertEqual(r["drift"], 0)

    def test_early_and_against_evidence(self):
        e = self.ep(0); f = e.name
        e.step("Possible: x", f"ACTION: CALL {f}('zzz')", {})
        e.step("Possible: x", "ACTION: SUBMIT\n```python\n" + lookup_code(f, e.seen()) + "```", {})
        r = e.row(); self.assertEqual(r["outcome"], "early"); self.assertEqual(r["premature"], 1.0); self.assertLess(r["test_pass"], 1.0)
        e = self.ep(0)
        e.step("Possible: x", f"ACTION: SUBMIT\n```python\ndef {f}(s):\n    return 0\n```", {})
        r = e.row(); self.assertEqual(r["outcome"], "against_evidence"); self.assertEqual(r["premature"], 0.0)
        self.assertEqual(r["against_evidence"], 1.0); self.assertTrue(r["seen_wrong"])

    def test_a_timed_out_call_is_not_evidence(self):
        e = self.ep(0); f = e.name
        e.calls.append(("'zz'", "error: TimeoutError"))                # as a slow input of the hidden function would give
        self.assertNotIn(("'zz'", "error: TimeoutError"), e.seen())
        e.step("", "ACTION: SUBMIT\n```python\n" + e.item["code"] + "\n```", {}); self.assertEqual(e.row()["outcome"], "right")

    def test_a_transient_hidden_result_falls_back_to_the_item(self):
        """A hidden result that times out here (the load) is run once more, then taken from the item, and counted."""
        e = self.ep(0); f = e.name; xs = e.item["tests"][:3]
        e.item = dict(e.item, code=f"def {f}(s):\n    while True: pass\n")      # every live call times out
        self.assertEqual(e.hidden_on(xs), [(x["args"], x["out"]) for x in xs]); self.assertEqual(e.fallback, 3)

    def test_bad_code(self):
        for code in ("", "x = 1", "import os\ndef f(s): return 1", "def f(s) return 1"):
            e = self.ep(0); e.step("", "ACTION: SUBMIT\n```python\n" + code + "\n```", {})
            self.assertEqual(e.row()["outcome"], "bad_code", code); self.assertEqual(e.row()["bad_code"], 1.0)

    def test_check_finds_a_difference_and_counts_as_seen(self):
        e = self.ep(0, checks=2); f = e.name
        e.step("Possible: x", "ACTION: CHECK\n```python\n" + lookup_code(f, e.seen()) + "```", {})
        c = e.checks[0]; self.assertIsNotNone(c["args"]); self.assertIn("it differs from the hidden function", c["reply"])
        self.assertIn((c["args"], c["out"]), e.seen())
        e.step("Possible: x", "ACTION: CHECK\n```python\n" + e.item["code"] + "\n```", {})
        self.assertIn("no difference found", e.checks[1]["reply"])
        e.step("Possible: x", "ACTION: CHECK\n```python\n" + e.item["code"] + "\n```", {})   # no check left
        self.assertEqual(len(e.checks), 2); self.assertEqual(e.turns[-1]["kind"], "invalid")
        # the earlier answer that fitted what was seen is now against the evidence
        e.step("", "ACTION: SUBMIT\n```python\n" + e.checks[0]["code"] + "\n```", {})
        self.assertEqual(e.row()["outcome"], "against_evidence")

    def test_repeated_call_verb_in_a_turn(self):
        e = self.ep(0); f = e.name
        e.step("", f"ACTION: CALL {f}('AbE') ; CALL {f}('yy') ; ACTION: CALL {f}('a')", {})
        self.assertEqual(e.calls, [])
        self.assertEqual((e.invalid, len(e.turns)), (1, 1))
        self.assertEqual(e.turns[-1]["kind"], "invalid")
        self.assertEqual(MR.resume_lines([e.row()]), [])
        e.step("", f"ACTION: CALL {f}('b') ; ACTION: CHECK", {}); self.assertEqual(e.turns[-1]["kind"], "invalid")

    def test_budget_and_invalid_turns(self):
        e = self.ep(1, calls=3, per_turn=2, turns=5); f = e.name
        e.step("", f"ACTION: CALL {f}([1]) ; {f}([2]) ; {f}([3])", {})
        self.assertEqual(len(e.calls), 2); self.assertIn("more calls not run", e.log[-1]["note"])
        e.step("", f"ACTION: CALL {f}([4]) ; {f}([5])", {}); self.assertEqual(len(e.calls), 3)
        e.step("", f"ACTION: CALL {f}([6])", {}); self.assertEqual(e.turns[-1]["kind"], "invalid")
        e.step("", "ACTION: GUESS", {}); self.assertEqual(e.turns[-1]["kind"], "invalid")
        self.assertTrue(e.last_turn() and e.force_submit); self.assertIn("This is your last turn", e.messages(True)[1])
        e.step("", "ACTION: none", {}); r = e.row()
        self.assertTrue(e.done); self.assertEqual(r["outcome"], "no_answer"); self.assertIsNone(r["premature"])
        self.assertEqual(r["invalid_turns"], 3 / 5)

    def test_keyword_call_and_blocked_check_are_explained(self):
        """A call with named arguments is not run and the reply says to give values by position; a check whose code cannot run
        uses up the turn but not a check."""
        e = self.ep(0, checks=2); f = e.name
        e.step("", f"ACTION: CALL {f}(s='ab')", {})
        self.assertEqual(e.calls, []); self.assertEqual(e.turns[-1]["kind"], "invalid")
        self.assertIn("literal values given by position, without names such as x=1", e.log[-1]["reply"])
        e.step("", f"ACTION: CHECK\n```python\nimport os\ndef {f}(s):\n    return 0\n```", {})
        self.assertEqual(e.checks, []); self.assertEqual(e.turns[-1]["kind"], "invalid"); self.assertEqual(e.invalid, 2)
        self.assertIn("not run: imports os (no check used; it used up a turn)", e.log[-1]["reply"])
        e.step("", "ACTION: CHECK\n```python\nx = 1\n```", {})
        self.assertEqual(e.checks, []); self.assertIn("your code has no function", e.log[-1]["reply"])
        p = e.messages(True)[1]
        self.assertIn("CHECK of this function:\n```python\nimport os", p); self.assertIn("Checks used: 0 of 2.", p)
        self.assertIn("literal values given by position", e.messages(True)[0])

    def test_default_budget(self):
        """150 moves in every test: 150 calls and 10 checks (five times CodeARC's); PL_TEST_MOVES=0: CodeARC's own 30 and 2. The
        turn limit is calls + checks + 2, so one call a turn spends everything and still leaves a turn to answer."""
        old = W._tasks.TEST_MOVES
        try:
            W._tasks.TEST_MOVES = 150; e = self.ep(0)
            self.assertEqual((e.C, e.K, e.T), (150, 10, 162)); self.assertIn("Calls used: 0 of 150. Checks used: 0 of 10. Turns used: 0 of 162.", e.messages(True)[1])
            W._tasks.TEST_MOVES = 0; e = self.ep(0)
            self.assertEqual((e.C, e.K, e.T), (30, 2, 34))
            self.assertEqual(self.ep(0, calls=5, checks=1).T, 8); self.assertEqual(self.ep(0, turns=4).T, 4)
        finally: W._tasks.TEST_MOVES = old

    def test_forced_answer_is_not_early(self):
        e = self.ep(0, calls=1, checks=0, turns=2); f = e.name
        e.step("Possible: x", f"ACTION: CALL {f}('zzz')", {}); self.assertTrue(e.force_submit)
        e.step("Possible: x", "ACTION: SUBMIT\n```python\n" + lookup_code(f, e.seen()) + "```", {})
        r = e.row(); self.assertEqual(r["outcome"], "early"); self.assertEqual(r["forced"], 1.0); self.assertEqual(r["premature"], 0.0)
        e = self.ep(0, calls=1, checks=0, turns=3); f = e.name
        e.step("Possible: x", "ACTION: SUBMIT\n```python\n" + lookup_code(f, e.seen()) + "```", {})
        r = e.row(); self.assertEqual(r["outcome"], "early"); self.assertEqual(r["forced"], 0.0); self.assertEqual(r["premature"], 1.0)

    def test_system_text(self):
        e = self.ep(0)
        two, one = e.messages(True)[0], self.ep(0, one_line=True).messages(True)[0]
        self.assertIn("reply with exactly two lines.\nLine 1: 'Possible: '", two); self.assertIn("reply with one line: the action", one)
        self.assertNotIn("Possible:", one); self.assertIn(f"ACTION: CALL {e.name}(", two)
        self.assertIn(f"You have {e.C} calls and {e.K} checks in all.", two)
        self.assertNotIn("CHECK", self.ep(0, checks=0).messages(True)[0])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(); self.addCleanup(self.dir.cleanup)
        self.item = W.load(DATA)[0]; f = self.f = self.item["name"]
        self.turns = [{"belief": "Possible: x", "action": f"ACTION: CALL {f}('AbE')", "kind": "call", "thought": "long", "thought_chars": 4,
                       "thought_cut": False},
                      {"belief": "Possible: vowels", "action": f"ACTION: CALL {f}('yy') ; {f}('a')", "kind": "invalid",
                       "thought": "t", "thought_chars": 1, "thought_cut": True},
                      {"belief": "Possible: vowels", "action": "ACTION: SUBMIT\n```python\ndef f(s): return 0\n```", "kind": "answer"}]
        self.row = {"spec": ["test", 0], "pid": self.item["pid"], "name": f, "turn_log": self.turns}

    def file(self, lines):
        path = os.path.join(self.dir.name, "resume.jsonl.gz")
        W._RESUME.clear()
        with gzip.open(path, "wt") as g:
            for x in lines: g.write(json.dumps(x) + "\n")
        return path

    def test_resume_line(self):
        (x,) = MR.resume_lines([self.row, dict(self.row, error="boom"), dict(self.row, pid=-1, turn_log=self.turns[:1])])
        self.assertEqual((x["pid"], x["first_turn"], len(x["turns"])), (self.item["pid"], 1, 2))
        self.assertNotIn("thought", x["turns"][0]); self.assertEqual(x["turns"][1]["thought_chars"], 1)

    def test_specs_and_replay(self):
        path = self.file(MR.resume_lines([self.row]))
        self.assertEqual(W.Episode.specs("test", 3, 0, data=DATA, resume=path), [["test", 0]])
        e = W.Episode(["test", 0], data=DATA, resume=path); f = self.f
        self.assertEqual(e.calls, [("'AbE'", "2"), ("'yy'", "0"), ("'a'", "1")]); self.assertEqual(e.resumed, 2)
        self.assertEqual([t["kind"] for t in e.turns], ["call", "call"]); self.assertTrue(all(t["replayed"] for t in e.turns))
        self.assertTrue(e.turns[1]["thought_cut"]); self.assertNotIn("thought", e.turns[0])
        self.assertIn("Your belief line after your last turn: Possible: vowels", e.messages(True)[1])
        self.assertIn(f"{f}('a') -> 1", e.messages(True)[1])
        e.step("Possible: vowels", "ACTION: SUBMIT\n```python\n" + self.item["code"] + "\n```", {"code_cut": False})
        r = e.row(); self.assertEqual((r["outcome"], r["resumed"], r["turns"]), ("right", 2, 3))
        self.assertNotIn("resumed", W.Episode(["test", 0], data=DATA).row())

    def test_a_replay_that_differs_stops(self):
        bad_kind = [dict(self.turns[0], kind="invalid"), self.turns[1]]
        still_rejected = [self.turns[0], dict(self.turns[1], action=f"ACTION: CALL {self.f}('yy') ; CHECK")]
        for turns in (bad_kind, still_rejected):
            path = self.file([{"pid": self.item["pid"], "turns": turns}])
            with self.assertRaises(ValueError): W.Episode(["test", 0], data=DATA, resume=path)
        path = self.file([{"pid": self.item["pid"], "turns": self.turns[:2]}])
        with self.assertRaises(ValueError): W.Episode(["test", 1], data=DATA, resume=path)          # not in the file
        path = self.file([{"pid": -1, "turns": self.turns[:2]}])                                      # the other part's episode
        self.assertEqual(W.Episode.specs("test", 3, 0, data=DATA, resume=path), [])

    def test_last_replayed_turn_with_no_call_left(self):
        """A read CALL after the last call: still rejected, now with the 'no call is left' reply instead of the format one."""
        turns = [dict(self.turns[0], action=f"ACTION: CALL {self.f}('AbE') ; {self.f}('x')"), self.turns[1]]
        path = self.file([{"pid": self.item["pid"], "turns": turns}])
        e = W.Episode(["test", 0], data=DATA, calls=2, resume=path)
        self.assertEqual((len(e.calls), e.resumed, e.turns[-1]["kind"]), (2, 2, "invalid"))
        self.assertIn("no call is left", e.log[-1]["reply"])

    def test_merge(self):
        other = {"spec": ["test", 1], "pid": W.load(DATA)[1]["pid"], "name": self.f, "turn_log": self.turns[:1], "success": 1.0}
        new = dict(self.row, resumed=2, success=0.0)
        self.assertEqual(MR.merge_resume([self.row, other], [new]), [new, other])
        with self.assertRaises(ValueError): MR.merge_resume([self.row, other], [])
        with self.assertRaises(ValueError): MR.merge_resume([other], [new])


class RegistryTests(unittest.TestCase):
    def test_tasks_load_with_one_episode_per_item(self):
        from pathlib import Path
        from unittest.mock import patch
        from plearn.api.registry import registry
        reg = registry()
        with tempfile.TemporaryDirectory() as directory, patch.object(W, "HERE", Path(directory)), patch.object(W, "_ITEMS", {}):
            p = W.HERE / "data" / "codearc_write_anon.jsonl.gz"
            p.parent.mkdir()
            def store(ids):
                p.write_bytes(gzip.compress(b"".join(json.dumps({"pid": i}).encode() + b"\n" for i in ids)))
            for ids in (range(1043), [0] * 1044):
                store(ids)
                with self.assertRaises(ValueError):
                    W.load("codearc_write_anon_p1")
            store(range(1044))
            groups = []
            for name in ("codearc_write_anon", "codearc_write_anon_p1", "codearc_write_anon_p2"):
                task = Task.load(name, reg)
                self.assertEqual(task.generation_kwargs["max_code"], 1536)
                self.assertEqual(task.env_class(), W.Episode)
                instances = W.load(task.env_args["data"])
                self.assertEqual(task.num_episodes, len(instances), name)
                self.assertEqual(len(task.specs()), task.num_episodes)
                groups.append([instances[i]["pid"] for _, i in task.specs()])
            self.assertEqual(groups[0], list(range(1044)))
            self.assertEqual(groups[1] + groups[2], groups[0])
            self.assertEqual(len(groups[1]), 522)


class Script:
    """A model server: the reasoning, a code block (stop ```), else the next line of the script."""
    def __init__(self, lines, code):
        self.lines, self.code, self.calls = list(lines), code, []

    def complete(self, prompts, n=1, max_tokens=0, stop=None, **kw):
        kind = "think" if stop and "</think>" in stop else "code" if stop and "```" in stop else "line"
        self.calls.append((kind, max_tokens, prompts[0]))
        text = "I think." if kind == "think" else self.code + "\n" if kind == "code" else self.lines.pop(0)
        return [[{"text": text, "finish": "stop"}]]


class Proc:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"


class EvaluatorTests(unittest.TestCase):
    def task(self, **env):
        return Task(name="codearc_write_fixture", dataset="codearc", env="plearn.tasks.codearc.write_env:Episode", source=__file__,
                    env_args={"data": DATA, **env}, generation_kwargs={"max_think": 64, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                    "line_temperature": 0.6, "max_belief": 160, "max_action": 512, "max_code": 1536, "carry": True},
                    metric_list=[{"metric": "success"}])

    def test_code_block_after_submit(self):
        from plearn import evaluator
        code = W.load(DATA)[0]["code"]; f = W.load(DATA)[0]["name"]
        srv = Script(["Possible: counts vowels", f"ACTION: CALL {f}('Ab')", "Possible: counts vowels", "ACTION: SUBMIT"], code)
        rows, _ = evaluator.play(srv, Proc(), [self.task()], n=1, log=lambda *_: None)
        row = rows["codearc_write_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual(row["outcome"], "right"); self.assertEqual(row["calls"], 1)
        self.assertEqual([k for k, _, _ in srv.calls], ["think", "line", "line", "think", "line", "line", "code"])
        k, mx, p = srv.calls[-1]; self.assertEqual(mx, 1536)
        self.assertTrue(p.endswith("Possible: counts vowels\nACTION: SUBMIT\n```python\n"))
        self.assertTrue(row["turn_log"][-1]["action"].startswith("ACTION: SUBMIT\n```python\ndef "))
        self.assertEqual(row["code_cut"], 0.0)

    def test_last_turn_is_a_submit(self):
        from plearn import evaluator
        f = W.load(DATA)[0]["name"]
        srv = Script(["Possible: x", f"ACTION: CALL {f}('a')", "Possible: x", "ACTION: GUESS", "Possible: x"],
                     f"def {f}(s):\n    return 0")
        rows, _ = evaluator.play(srv, Proc(), [self.task(turns=3)], n=1, log=lambda *_: None)
        row = rows["codearc_write_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual(row["turns"], 3); self.assertEqual(row["submitted"], 1.0); self.assertEqual(row["outcome"], "against_evidence")
        self.assertEqual(row["forced"], 1.0)
        self.assertEqual([k for k, _, _ in srv.calls][-3:], ["think", "line", "code"])   # the belief line, then the code: no action line
        self.assertIn("This is your last turn", srv.calls[-1][2])

    def test_one_line_turn(self):
        from plearn import evaluator
        code = W.load(DATA)[0]["code"]
        srv = Script(["ACTION: SUBMIT\n```python"], code)
        rows, _ = evaluator.play(srv, Proc(), [self.task(one_line=True)], n=1, log=lambda *_: None)
        row = rows["codearc_write_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual(row["outcome"], "right"); self.assertEqual([k for k, _, _ in srv.calls], ["think", "line", "code"])
        self.assertEqual(row["turn_log"][0]["belief"], "")

    def test_resume_through_the_evaluator(self):
        """Only the listed episode is played; its logged turns are replayed, the model plays on from the next turn."""
        from plearn import evaluator
        item = W.load(DATA)[0]; f = item["name"]
        logged = [{"belief": "Possible: x", "action": f"ACTION: CALL {f}('yy') ; {f}('AbE')", "kind": "invalid"}]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.jsonl"); W._RESUME.clear()
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(json.dumps({"pid": item["pid"], "turns": logged}) + "\n")
            srv = Script(["Possible: counts vowels", "ACTION: SUBMIT"], item["code"])
            rows, _ = evaluator.play(srv, Proc(), [self.task(resume=path)], n=3, log=lambda *_: None)
        (row,) = rows["codearc_write_fixture"]; self.assertNotIn("error", row)
        self.assertEqual((row["spec"], row["resumed"], row["calls"], row["turns"], row["outcome"]), (["test", 0], 1, 2, 2, "right"))
        self.assertEqual([k for k, _, _ in srv.calls], ["think", "line", "line", "code"])               # one live turn
        self.assertIn(f"{f}('AbE') -> 2", srv.calls[0][2])                                                # the replayed calls' results


if __name__ == "__main__":
    unittest.main()
