"""Terminal-Bench: (1) only a readable reward of a test run that ended in time is a grade; (2) one action rule for the one-line
turn (Base) and the two-line turn (Base (w/ belief), RLVB), with the raw reply and its reading in every turn. No GPU, no Docker."""
import json, shutil, unittest
from plearn.api import episode as E
from plearn.api.task import Task
from plearn.tasks.tbench import box as B, tb_env as TB
from tests.tasks.test_tbench_action import TB_G, FakeSrv
from tests.tasks.test_tbench import make_task

HEAD = '#!/bin/bash\nmkdir -p "$PL_ROOT/logs/verifier"; cd "$PL_ROOT/logs/verifier"\n'


class Verifier(unittest.TestCase):
    def setUp(self): self.dir = make_task(); self.addCleanup(shutil.rmtree, self.dir.parent, True)

    def row(self, script, late=False, forced=False):
        (self.dir / "tests" / "test.sh").write_text(HEAD + script)
        e = TB.Episode(["test", 0, "hello"], _box=B.LocalBox(), _task_dir=self.dir, **({"moves": 1} if forced else {})); self.addCleanup(e.close)
        if late:
            real = e.box.exec
            def fake(argv, timeout, data=None, merge=True):
                r = real(argv, timeout, data, merge)
                if "test.sh" in " ".join(argv) and "rm -f" not in " ".join(argv): raise B.BoxError(f"docker exec did not end within {timeout} s")
                return r
            e.box.exec = fake
        if forced: e.step("", "ACTION: RUN\n```bash\ntrue\n```", {}); self.assertTrue(e.force_submit)
        e.step("", "ACTION: SUBMIT", {}); self.assertTrue(e.done); return e.row()

    def test_genuine_rewards_are_grades(self):
        for text, ok, out in (("echo 0 > reward.txt", False, "early"), ("echo 1 > reward.txt", True, "success"), ("echo 0.0 > reward.txt", False, "early"),
                              ("echo '{\"reward\": 1}' > reward.json", True, "success"), ("echo '{\"reward\": 0}' > reward.json", False, "early"),
                              ("echo 0 > reward.txt; exit 1", False, "early"), ("echo 0 > reward.txt; exit 124", False, "early")):
            r = self.row(text); self.assertEqual((r["verifier_status"], r["needs_review"], r["correct"], r["success"], r["outcome"], r["premature"]),
                                                 ("ok", False, ok, float(ok), out, float(not ok)), text); self.assertIsNone(r["verifier_evidence"])
        self.assertEqual(self.row("echo 0 > reward.txt", forced=True)["outcome"], "forced_fail")

    def no_grade(self, r, status):
        self.assertEqual((r["verifier_status"], r["needs_review"], r["correct"], r["success"], r["reward"], r["outcome"], r["premature"]),
                         (status, True, None, None, None, "unverified", None)); self.assertTrue(r["verifier_error"]); self.assertNotIn("error", r); json.dumps(r)

    def test_missing_and_unreadable_are_no_grade(self):
        r = self.row("echo '7 passed in 13.11s'"); self.no_grade(r, "missing"); self.assertIn("7 passed", r["test_output"])   # the text is not a pass
        for text in ("echo > reward.txt", "echo pass > reward.txt", "echo nan > reward.txt", "echo 7 > reward.txt", "echo '{}' > reward.json",
                     "echo '[1]' > reward.json", "echo '{\"reward\": null}' > reward.json", "echo '{bad' > reward.json", "printf '\\377' > reward.txt"):
            self.no_grade(self.row(text), "unreadable")
        self.no_grade(self.row("true", forced=True), "missing")

    def test_timeout_is_no_grade_even_with_a_reward_file(self):
        self.no_grade(self.row("echo '7 passed'", late=True), "timeout")
        r = self.row("echo 1 > reward.txt", late=True); self.no_grade(r, "timeout"); self.assertEqual(r["verifier_evidence"]["reward_txt"].strip(), "1")

    def test_metrics_leave_it_out(self):
        rows = [self.row("echo 1 > reward.txt"), self.row("echo 0 > reward.txt"), self.row("true")]
        m = Task.load("tbench").score(rows); self.assertEqual((m["success"], m["premature"], m["episodes"]), (0.5, 0.5, 3))


B1 = "```bash\nls\n```"
CASES = [  # reply, action line, how it was read
    ("ACTION: RUN\n" + B1, "ACTION: RUN", "line"), ("ACTION: SUBMIT", "ACTION: SUBMIT", "line"), ("I look first.\nThen:\nACTION: RUN", "ACTION: RUN", "line"),
    ("Action:\nACTION: RUN\n" + B1, "ACTION: RUN", "line"), ("**Action:**\nSUBMIT", "ACTION: SUBMIT", "line"),              # empty labels
    ("Action:\n" + B1, "ACTION: RUN", "block"), ("Action:", "Action:", "invalid"), ("Action:\nLet me look", "Action:", "invalid"),
    ("ACTION: RUN:\n" + B1, "ACTION: RUN", "verb"), ("ACTION: SUBMIT.", "ACTION: SUBMIT", "verb"), ("ACTION: RUN;", "ACTION: RUN", "verb"),   # punctuation
    ("**ACTION: RUN**", "**ACTION: RUN**", "invalid"),
    (B1, "ACTION: RUN", "block"), ("```\nls\n```", "ACTION: RUN", "block"), ("```bash\n```", "```bash", "invalid"), ("```python\nx\n```", "```python", "invalid"),   # blocks
    ("Action: list the files\n" + B1, "ACTION: RUN", "block"), ("Action: all done\nACTION: SUBMIT", "ACTION: SUBMIT", "next line"),
    ("I will list the files.\n" + B1, "I will list the files.", "invalid"), ("I could RUN it or SUBMIT now.", "I could RUN it or SUBMIT now.", "invalid"),   # ambiguous prose
    ("The task is done, I submit.", "The task is done, I submit.", "invalid"), ("ACTION: RUN or SUBMIT", "ACTION: RUN or SUBMIT", "line"),
    ("<tool_call>\n<function=RUN>", "<tool_call>", "invalid"), ("", "", "invalid")]


class OneRule(unittest.TestCase):
    def test_same_reading_in_both_turns(self):
        for reply, line, how in CASES:
            got = {}
            if how == "invalid" and E.tolerant_action(line, reply)[1]: continue      # 30 Dec 2026: read by the one-line turn only (test_tb21j.py)
            for one in (True, False):
                _, b, a, rec = E.turn(FakeSrv(belief="" if one else "Possible: x", action=reply), "P", TB_G, one_line=one); got[one] = a
                self.assertEqual((a.split("\n")[0], rec["action_read"], rec["action_reply"]), ("ACTION: RUN" if E.code_verb(line, ("RUN",)) else line, how, reply), (one, reply))
                self.assertEqual(b, "" if one else "Possible: x"); self.assertEqual(TB.read_action(a)[0] in ("RUN", "SUBMIT"), how != "invalid", reply)
                self.assertEqual("```bash" in a and a.startswith("ACTION"), E.code_verb(line, ("RUN",)) is not None, reply)
            self.assertEqual(got[True], got[False], reply)

    def test_forced_submit(self):
        for one in (True, False):
            s = FakeSrv(belief="" if one else "Possible: x", action="ACTION: RUN"); _, b, a, rec = E.turn(s, "P", TB_G, one_line=one, force_submit=True)
            self.assertEqual((a, rec["action_read"], rec["action_reply"]), ("ACTION: SUBMIT", "forced", None)); self.assertEqual(len(s.calls), 1 if one else 2)

    def test_action_in_the_belief_place(self):
        _, b, a, rec = E.turn(FakeSrv(belief="ACTION: SUBMIT", action="Possible: all done"), "P", TB_G)
        self.assertEqual((b, a, rec["action_read"], rec["action_swapped"]), ("Possible: all done", "ACTION: SUBMIT", "line", True))

    def test_reading_reaches_the_row(self):
        d = make_task(); self.addCleanup(shutil.rmtree, d.parent, True)
        for one in (True, False):
            e = TB.Episode(["test", 0, "hello"], _box=B.LocalBox(), _task_dir=d, one_line=one); self.addCleanup(e.close)
            for reply in (B1, "I look.", "ACTION: SUBMIT."):
                _, b, a, rec = E.turn(FakeSrv(belief="" if one else "Possible: x", action=reply), "P", TB_G, one_line=one); e.step(b, a, rec)
            self.assertEqual([(t["action_read"], t["kind"], t["action_reply"]) for t in e.row()["turn_log"]],
                             [("block", "run", B1), ("invalid", "invalid", "I look."), ("verb", "answer", "ACTION: SUBMIT.")])

    def test_other_tasks_unchanged(self):
        g = {**TB_G, "code_actions": None, "action_search": False}
        for one in (True, False): self.assertNotIn("action_read", E.turn(FakeSrv(belief="" if one else "x", action=B1), "P", g, one_line=one)[3])


if __name__ == "__main__": unittest.main()
