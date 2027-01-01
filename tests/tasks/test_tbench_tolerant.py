"""Terminal-Bench: the tolerant reading of the one-line turn (Base) on top of the common rule; the two-line turn (Base (w/ belief),
RLVB) is unchanged. No GPU, no Docker."""
import unittest
from plearn.api import episode as E
from tests.tasks.test_tbench_action import TB_G, FakeSrv

B1 = "```bash\nls\n```"
RUN, SUB = "ACTION: RUN", "ACTION: SUBMIT"
NEW = [("I will list the files.\n" + B1, RUN, "text block"), ("I write it.\n\n```bash\ncat > a.py <<'EOF'\nimport os", RUN, "text block"),       # sentences, then a block (whole, cut)
       ("I look.\n```\nls\n```", RUN, "text block"), ("<tool_call>\n<function=RUN\n</function>\n</tool_call>", RUN, "tool call"),               # a RUN call with no command
       ("Next step.\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>", RUN, "tool call"),
       ("<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"ls\"}}\n</tool_call>", RUN, "tool call"),
       ("<tool_call>\n</think>\n\n<tool_call>\n</function>", RUN, "tool call"), ("<tool_call>\n" + B1, RUN, "tool call"),
       ("<tool_call>\n<function=RUN>\n<parameter=command>\necho SUBMIT\n</parameter>\n</function>", RUN, "tool call"),
       ("Done.\n<tool_call>\n<function=SUBMIT>\n</function>\n</tool_call>", SUB, "tool submit"), ("<tool_call>\n<function=action>\n<parameter=action>\nSUBMIT\n</parameter>\n</function>", SUB, "tool submit"),
       ("<tool_call>\n<function=RUN>\n<parameter=action>\nSUBMIT\n</parameter>", RUN, "tool call")]                                              # both named: never a SUBMIT by guess
OLD = ["Let me look at the files.", "", "The task is done, I submit.", "I could RUN it or SUBMIT now.", "Text.\n```bash\n```", "Text.\n```python\nx = 1\n```", "```bash\n```",
       "std::function<int()> f; #include <functional>"]


class Tolerant(unittest.TestCase):
    def test_one_line(self):
        for reply, line, how in NEW:
            s = FakeSrv(belief="", action=reply); _, b, a, rec = E.turn(s, "P", TB_G, one_line=True)
            self.assertEqual((b, a.split("\n")[0], rec["action_read"], rec["action_reply"]), ("", line, how, reply), reply)
            self.assertEqual(a, RUN + "\n```bash\nls -la\n```" if line == RUN else SUB, reply); self.assertEqual(len(s.calls), 3 if line == RUN else 2)

    def test_two_lines_unchanged(self):
        for reply, _, _ in NEW: self.assertEqual(E.turn(FakeSrv(belief="Possible: x", action=reply), "P", TB_G)[3]["action_read"], "invalid", reply)

    def test_still_invalid(self):
        for reply in OLD:
            _, _, a, rec = E.turn(FakeSrv(belief="", action=reply), "P", TB_G, one_line=True); self.assertEqual(rec["action_read"], "invalid", reply); self.assertNotIn(RUN, a)

    def test_valid_replies_same(self):
        for reply in (RUN + "\n" + B1, SUB, "I look.\nThen:\n" + RUN, B1, "Text\n<tool_call>\n" + SUB):
            got = [E.turn(FakeSrv(belief=b, action=reply), "P", TB_G, one_line=not b) for b in ("", "Possible: x")]
            self.assertEqual((got[0][2], got[0][3]["action_read"]), (got[1][2], got[1][3]["action_read"]), reply)


if __name__ == "__main__": unittest.main()
