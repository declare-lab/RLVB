"""Terminal-Bench action reading: the one-line turn reads its action reply with episode.shell_line (max_action 1024); with
action_search the two-line turn reads its action reply with the same rule. No prefill, no markdown allowance, no stop at a code fence. Fake model server: no GPU, no Docker."""
import unittest

from plearn.api import episode as E
from plearn.api.task import Task
from plearn.tasks.tbench import tb_env as TB

TB_G = {"max_think": 8192, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "line_temperature": 1.0, "max_belief": 128,
        "max_action": 1024, "max_code": 4096, "code_actions": ["RUN"], "code_lang": "bash", "action_search": True}
OLD_G = {k: v for k, v in TB_G.items() if k != "action_search"}


class FakeSrv:
    """Answers each complete() call by the prompt's ending; records (prompt end, max_tokens, stop) of each call."""
    def __init__(self, belief="Status: not confirmed: x", action="ACTION: RUN", code="ls -la"):
        self.belief, self.action, self.code = belief, action, code
        self.calls = []

    def complete(self, prompts, n=1, max_tokens=0, stop=None, **kw):
        p = prompts[0]; self.calls.append((p[-40:], max_tokens, stop))
        if E.CLOSE not in p: t = "thinking"
        elif p.endswith("```bash\n"): t = self.code
        elif p.endswith(E.CLOSE): t = (self.belief + "\n" + self.action) if self.belief else self.action
        else: t = self.action
        return [[{"text": t, "finish": "stop"}]]


class TwoLine(unittest.TestCase):
    def test_prose_then_action(self):
        s = FakeSrv(action="I need to check the filter first.\nIt drops on* attributes.\nACTION: RUN")
        _, b, a, rec = E.turn(s, "P", TB_G)
        self.assertEqual(b, "Status: not confirmed: x"); self.assertEqual(a, "ACTION: RUN\n```bash\nls -la\n```")
        self.assertIn((1024, None), [(c[1], c[2]) for c in s.calls])   # the full reply, no stop
        self.assertNotIn(8, [c[1] for c in s.calls])                     # no prefill call

    def test_submit(self):
        s = FakeSrv(belief="Status: done: tests pass", action="All checks passed.\nACTION: SUBMIT")
        self.assertEqual(E.turn(s, "P", TB_G)[2], "ACTION: SUBMIT")

    def test_markdown_not_accepted(self):
        a = E.turn(FakeSrv(action="Next step.\n**ACTION: RUN**"), "P", TB_G)[2]
        self.assertEqual(a, "Next step."); self.assertEqual(TB.read_action(a)[0], "NEXT")   # invalid, as in the one-line turn

    def test_prose_only_invalid(self):
        a = E.turn(FakeSrv(action="Let me verify the case-sensitive check"), "P", TB_G)[2]
        self.assertEqual(a, "Let me verify the case-sensitive check"); self.assertNotEqual(TB.read_action(a)[0], "RUN")

    def test_same_as_one_line(self):
        for text in ["prose\nACTION: RUN", "ACTION: SUBMIT", "a\nb\n  action: run  ", "**ACTION: RUN**", "Let me verify", "x ACTION: RUN"]:
            two = E.turn(FakeSrv(action=text), "P", TB_G)[2]
            one = E.turn(FakeSrv(belief="", action=text), "P", TB_G, one_line=True)[2]
            self.assertEqual(two, one, text)

    def test_label_line(self):
        """An empty label is not the action: the line after it is read when it is an action; else the turn stays invalid."""
        B = "\n```bash\nls\n```"
        for text, want in (("Action:\nACTION: RUN" + B, "ACTION: RUN"), ("Action:\nRUN" + B, "ACTION: RUN"), ("The action:\n\nRUN" + B, "ACTION: RUN"),
                           ("**Action:**\nACTION: SUBMIT", "ACTION: SUBMIT"), ("ACTION:\nSUBMIT", "ACTION: SUBMIT"), ("Action:", "Action:"),
                           ("Action:" + B, "Action:"), ("Action:" + B + "\nACTION: SUBMIT", "Action:"), ("Action:\nLet me look", "Action:")):
            self.assertEqual(E.shell_line(text), want, text)
        _, b, a, rec = E.turn(FakeSrv(belief="Possible: x", action="Action:\nRUN" + B), "P", TB_G)
        self.assertEqual((b, a), ("Possible: x", "ACTION: RUN\n```bash\nls -la\n```")); self.assertEqual(TB.read_action(a)[0], "RUN")
        a = E.turn(FakeSrv(action="Action:"), "P", TB_G)[2]; self.assertNotIn(TB.read_action(a)[0], ("RUN", "SUBMIT"))

    def test_clear_action(self):
        """A clear reply without a valid action line is read; a valid action line and an unclear reply never change."""
        B = "```bash\nls\n```"
        for reply, want, how in ((B, "ACTION: RUN", "block"), ("Action:\n" + B, "ACTION: RUN", "block"), ("Action:\n\n```sh\nls\n```", "ACTION: RUN", "block"),
                                 ("Action: fix the port\n" + B, "ACTION: RUN", "block"), ("Action:\n" + B + "\nACTION: SUBMIT", "ACTION: RUN", "block"),
                                 ("Action: all done\nACTION: SUBMIT", "ACTION: SUBMIT", "next line"), ("ACTION: RUN:\n" + B, "ACTION: RUN", "verb"),
                                 ("ACTION: RUN: a test\n" + B, "ACTION: RUN", "verb"),
                                 ("ACTION: RUN\n" + B, "ACTION: RUN", None), ("ACTION: SUBMIT", "ACTION: SUBMIT", None), ("RUN\n" + B, "RUN", None),
                                 (B + "\nACTION: SUBMIT", "ACTION: SUBMIT", None), ("Next step.\n" + B, "Next step.", None), ("```bash\n```", "```bash", None),
                                 ("<tool_call>\n<function=RUN>", "<tool_call>", None), ("Action:", "Action:", None), ("```json\n{}\n```", "```json", None), ("", "", None)):
            self.assertEqual(E.clear_action(E.shell_line(reply), reply), (want, how), reply)
        for reply, how in ((B, "block"), ("Action:\n" + B, "block"), ("ACTION: RUN\n" + B, None)):
            _, b, a, rec = E.turn(FakeSrv(belief="Possible: x", action=reply), "P", TB_G)
            self.assertEqual((b, a, rec.get("action_read")), ("Possible: x", "ACTION: RUN\n```bash\nls -la\n```", how or "line")); self.assertEqual(TB.read_action(a), ("RUN", "ls -la"))
        self.assertEqual(E.turn(FakeSrv(belief="Action:", action=B), "P", TB_G)[1:3], ("", "ACTION: RUN\n```bash\nls -la\n```"))   # the label is not a belief
        one = E.turn(FakeSrv(belief="", action=B), "P", TB_G, one_line=True); self.assertEqual((one[2], one[3]["action_read"]), ("ACTION: RUN\n```bash\nls -la\n```", "block"))   # Base: the same rule (29 Dec 2026)
        old = E.turn(FakeSrv(action=B), "P", OLD_G); self.assertEqual(old[2], "```bash")   # other tasks as before

    def test_action_reply_is_saved(self):
        from unittest import mock
        with mock.patch.dict("os.environ", {"PL_SAVE_THOUGHTS": "1"}):
            self.assertEqual(E.turn(FakeSrv(action="Action:\nRUN"), "P", TB_G)[3]["action_reply"], "Action:\nRUN")
        with mock.patch.dict("os.environ", {"PL_SAVE_THOUGHTS": "0"}):   # tbench: saved for every method in every setting (29 Dec 2026)
            for one in (False, True): self.assertEqual(E.turn(FakeSrv(belief="" if one else "Possible: x"), "P", TB_G, one_line=one)[3]["action_reply"], "ACTION: RUN")

    def test_force_submit(self):
        self.assertEqual(E.turn(FakeSrv(action="prose"), "P", TB_G, force_submit=True)[2], "ACTION: SUBMIT")


class FlagsOff(unittest.TestCase):
    def test_old_two_line_first_line(self):
        """Without action_search (codearc_write, other tasks): the two-line turn reads only the first line, as before."""
        self.assertEqual(E.turn(FakeSrv(action="I need to analyze\nACTION: RUN"), "P", OLD_G)[2], "I need to analyze")

    def test_one_line_unchanged(self):
        self.assertTrue(E.turn(FakeSrv(belief="", action="prose\nACTION: RUN"), "P", OLD_G, one_line=True)[2].startswith("ACTION: RUN"))


class Yaml(unittest.TestCase):
    def test_tbench_yaml(self):
        g = Task.load("tbench").generation_kwargs
        self.assertEqual(g["max_action"], 1024); self.assertTrue(g["action_search"]); self.assertNotIn("action_prefill", g)


if __name__ == "__main__":
    unittest.main()
