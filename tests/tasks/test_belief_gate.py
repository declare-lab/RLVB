"""The belief gate of the test (plearn/evaluator.py belief_gate, PL_BELIEF_GATE=1; 30 Nov 2026): the harness reads the agent's own
belief line and does not carry out a SUBMIT while that line names several answers. Off by default."""
import os
import unittest
from unittest import mock


class Ep:
    """A task episode with a readable belief line ('Possible: a, b'), turns and a turn limit."""
    one_line, has_line_reader = False, True
    def __init__(self, limit=10, used=0, no_moves=False):
        self.parts, self.turns, self.limit, self.no_moves, self.done = "TASK", [None] * used, limit, no_moves, False
    def messages(self, carry): return "SYSTEM", self.parts, []
    def line_width(self, belief):
        from plearn.tasks.proworlds.format import read_line, label_keys
        s = read_line(belief, label_keys([f"Option {i + 1}" for i in range(8)]), 8); return None if s is None else len(s)
    def out_of_moves(self): return self.no_moves


class Proc:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        c = msgs[1]["content"]; return msgs[0]["content"] + "|" + (c if isinstance(c, str) else "".join(x.get("text", "") for x in c)) + "|"


class ReadLine(unittest.TestCase):
    def test_pro_worlds_lines(self):
        from plearn.tasks.proworlds.format import read_line, label_keys
        keys = label_keys(["Bee", "Bell", "Bird", "Candle", "Fish", "Kite", "Lamp", "Moon"])
        self.assertEqual(read_line("Possible: 2, 5", keys, 8), {1, 4})
        self.assertEqual(read_line("Possible: 3", keys, 8), {2})
        self.assertEqual(read_line("possible: 2 or 3.", keys, 8), {1, 2})
        self.assertEqual(read_line("Possible: 2-4", keys, 8), {1, 2, 3})
        self.assertEqual(read_line("Possible: 2 to 4", keys, 8), {1, 2, 3})
        self.assertEqual(read_line("Possible: all", keys, 8), set(range(8)))
        self.assertEqual(read_line("Possible: any", keys, 8), set(range(8)))
        self.assertEqual(read_line("Possible: Bee, Moon", keys, 8), {0, 7})
        self.assertEqual(read_line("Possible: 3 = Bird", keys, 8), {2})
        for bad in ("Possible: 9", "Possible: 0", "Possible: something blue", "Possible:", "The answer is 3", "", None):
            self.assertIsNone(read_line(bad, keys, 8), bad)

    def test_tabletop_width_by_the_domains_own_reading(self):
        from plearn.tasks.tabletop.teacher import Belief, Domain
        B = Belief("cups", 5, {0, 1, 2, 3, 4}, set(), 0)
        width = lambda text: Domain.reading(None, B, text)["width"]
        self.assertEqual(width("Possible: cups 2, 4"), 2); self.assertEqual(width("Possible: cup 3"), 1)
        self.assertEqual(width("Possible: all"), 5); self.assertIsNone(width("I think cup 3"))

    def test_domain_episode_reads_only_with_a_reading_and_a_belief_line(self):
        import threading
        from plearn.tasks import domain as DM
        class D:
            T = 5
            def belief(self, e): return "B"
            def reading(self, B, text, truth=None): return {"width": 3 if "," in text else 1}
        ep = object.__new__(DM.DomainEpisode); ep.D, ep.e, ep.lock, ep.one_line = D(), type("E", (), {"t": 2})(), threading.Lock(), False
        self.assertEqual(ep.line_width("Possible: 1, 2, 3"), 3); self.assertEqual(ep.line_width("Possible: 1"), 1)
        self.assertFalse(ep.out_of_moves()); ep.e.t = 5; self.assertTrue(ep.out_of_moves())
        self.assertTrue(ep.has_line_reader)
        ep.one_line = True; self.assertIsNone(ep.line_width("Possible: 1, 2")); self.assertFalse(ep.has_line_reader)
        ep.one_line = False; ep.D = type("NoReading", (), {"T": 5})(); self.assertIsNone(ep.line_width("Possible: 1, 2"))
        self.assertFalse(ep.has_line_reader)


class Gate(unittest.TestCase):
    def run_gate(self, ep, belief, action, replies, tries=1):
        from plearn import evaluator as EV
        seen, it = [], iter(replies)
        def fake_turn(srv, p, g, use_adapter=True, priority=0, **kw):
            seen.append(p); b, a = next(it); return "z", b, a, {"thought_chars": 1}
        with mock.patch("plearn.models.sampler.tag_prompt", lambda text, images: text), mock.patch.object(EV, "turn", fake_turn):
            out = EV.belief_gate(None, Proc(), ep, {"carry": True}, belief, action, {"thought_chars": 9}, tries=tries, one_line=False)
        return out, seen

    def test_a_single_answer_or_a_move_goes_through(self):
        for b, a in (("Possible: 3", "ACTION: SUBMIT 3"), ("Possible: 2, 3", "ACTION: MOVE UP"), ("no line", "ACTION: SUBMIT 3")):
            (b2, a2, rec, info), seen = self.run_gate(Ep(), b, a, [])
            self.assertEqual((b2, a2, info, seen), (b, a, None, []))

    def test_several_answers_replay_with_the_note_and_the_agent_goes_on(self):
        (b, a, rec, info), seen = self.run_gate(Ep(), "Possible: 2, 3", "ACTION: SUBMIT 2", [("Possible: 2, 3", "ACTION: MOVE LEFT")])
        self.assertEqual(len(seen), 1)
        self.assertIn("You replied:\nPossible: 2, 3\nACTION: SUBMIT 2\nThis answer is not accepted, because your belief line", seen[0])
        self.assertNotIn("2 is", seen[0])                           # the note tells nothing about the answer
        self.assertEqual(a, "ACTION: MOVE LEFT"); self.assertEqual((info["replays"], info["held"], info["widths"]), (1, False, [2, 2]))
        self.assertEqual((rec["gate"]["first_action"], rec["gate"]["first_belief"]), ("ACTION: SUBMIT 2", "Possible: 2, 3"))

    def test_a_narrowed_line_goes_through(self):
        (b, a, rec, info), _ = self.run_gate(Ep(), "Possible: 2, 3", "ACTION: SUBMIT 2", [("Possible: 2", "ACTION: SUBMIT 2")])
        self.assertEqual((a, info["held"]), ("ACTION: SUBMIT 2", False))

    def test_a_repeated_submit_with_several_answers_is_held(self):
        from plearn.evaluator import GATE_HOLD
        (b, a, rec, info), seen = self.run_gate(Ep(), "Possible: all", "ACTION: SUBMIT 1", [("Possible: 1, 2", "ACTION: SUBMIT 1")])
        self.assertEqual(len(seen), 1); self.assertEqual(a, GATE_HOLD)
        self.assertEqual((info["held"], info["held_action"], info["widths"]), (True, "ACTION: SUBMIT 1", [8, 2]))
        (b, a, rec, info), seen = self.run_gate(Ep(), "Possible: 1, 2", "ACTION: SUBMIT 1",
                                               [("Possible: 1, 2", "ACTION: SUBMIT 1")] * 3, tries=3)
        self.assertEqual((len(seen), a, info["replays"]), (3, GATE_HOLD, 3))

    def test_the_last_turn_and_no_moves_left_let_any_answer_through(self):
        for ep in (Ep(limit=10, used=9), Ep(no_moves=True)):
            (b, a, rec, info), seen = self.run_gate(ep, "Possible: 1, 2", "ACTION: SUBMIT 1", [])
            self.assertEqual((a, info, seen), ("ACTION: SUBMIT 1", None, []))

    def test_off_by_default_and_not_with_ask_once(self):
        from plearn import evaluator as EV
        self.assertNotEqual(os.environ.get("PL_BELIEF_GATE"), "1")
        with mock.patch.dict(os.environ, {"PL_BELIEF_GATE": "1", "PL_ASK_ONCE": "1"}):
            with self.assertRaises(ValueError): EV.play(None, Proc(), [], log=lambda *_: None)


G = {"carry": True, "max_think": 8192, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "line_temperature": 0.0}


class Srv:
    """A model server for the self-check: a thought, then the reply (reply: a text, or line -> text)."""
    def __init__(self, reply="ONE"): self.reply, self.calls = reply, []
    def complete(self, prompts, n=1, max_tokens=0, temperature=1.0, top_p=1.0, top_k=-1, stop=None, use_adapter=True, priority=0):
        p = prompts[0]; self.calls.append({"prompt": p, "max_tokens": max_tokens, "stop": stop, "use_adapter": use_adapter})
        if stop == ["</think>"]: return [[{"text": "I read the line.", "finish": "stop"}]]
        line = p.split("The agent's belief line:\n<<<\n", 1)[1].split("\n>>>", 1)[0]
        return [[{"text": self.reply(line) if callable(self.reply) else self.reply, "finish": "stop"}]]
    def reads(self): return [c for c in self.calls if c["stop"] == ["</think>"]]


class RQEp:
    """A RoboQuest-like episode: free-text belief lines that the task cannot read, a goal, a decision limit."""
    one_line = False
    def __init__(self, decisions=0, limit=152, t=0, T=150):
        self.decisions, self.limit, self.t, self.T, self.done, self.note, self.log = decisions, limit, t, T, False, None, []
    def goal_text(self): return "Find the parcel that weighs differently and say whether it is heavier or lighter, then SUBMIT."
    def messages(self, carry): return "SYSTEM", "TASK", []
    def last_turn(self): return self.decisions + 1 >= self.limit
    def out_of_moves(self): return self.t >= self.T
    def step(self, belief, action, record):
        self.log.append(dict(record, belief=belief, action=action)); self.decisions += 1
        if action.upper().startswith("ACTION: SUBMIT"): self.done = True
        else: self.t += 1
    def row(self): return {"correct": True, "success": 1.0}
    def close(self): pass


several = lambda line: "SEVERAL" if " or " in line else "ONE"


class SelfCheck(unittest.TestCase):
    def gate(self, ep, belief, action, replies, srv, tries=1, env=None):
        from plearn import evaluator as EV
        seen, it = [], iter(replies)
        def fake_turn(srv_, p, g, use_adapter=True, priority=0, **kw):
            seen.append(p); b, a = next(it); return "z", b, a, {"thought_chars": 1}
        with mock.patch.dict(os.environ, env or {}), mock.patch("plearn.models.sampler.tag_prompt", lambda text, images: text), \
                mock.patch.object(EV, "turn", fake_turn):
            out = EV.belief_gate(srv, Proc(), ep, G, belief, action, {"thought_chars": 9}, tries=tries, one_line=False)
        return out, seen

    def test_the_parser_is_the_default_and_leaves_free_text_alone(self):
        srv = Srv(several)
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: SUBMIT 3 heavy", [], srv)
        self.assertEqual((a, info, seen, srv.calls), ("ACTION: SUBMIT 3 heavy", None, [], []))
        self.assertNotIn("gate_read", rec)

    def test_auto_gates_free_text_with_the_self_check(self):
        srv = Srv(several)
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: SUBMIT 3 heavy",
                                            [("Possible: parcel 3 is heavy", "ACTION: SUBMIT 3 heavy")], srv,
                                            env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual(len(seen), 1); self.assertIn("This answer is not accepted, because your belief line", seen[0])
        self.assertEqual((a, info["held"], info["widths"], info["reader"]), ("ACTION: SUBMIT 3 heavy", False, [2, 1], "self"))
        self.assertEqual([r["reply"] for r in info["reads"]], ["SEVERAL", "ONE"])
        first = srv.reads()[0]
        self.assertIn("Find the parcel that weighs differently", first["prompt"])     # the goal, not the system text
        self.assertIn("<<<\nPossible: parcel 3 or 4\n>>>", first["prompt"]); self.assertNotIn("SYSTEM", first["prompt"])
        self.assertNotIn("ACTION: SUBMIT", first["prompt"])                               # the reader never sees the answer
        self.assertEqual(first["max_tokens"], 2048)
        with mock.patch.dict(os.environ, {"PL_BELIEF_GATE_READ_THINK": "512", "PL_BELIEF_GATE_READER": "auto"}):
            srv = Srv(several); self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: SUBMIT 3", [("Possible: 3 or 4", "ACTION: WEIGH 3 VS 4")], srv)
            self.assertEqual(srv.reads()[0]["max_tokens"], 512)

    def test_a_single_answer_goes_through_and_keeps_its_reading(self):
        srv = Srv(several)
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 is heavy", "ACTION: SUBMIT 3 heavy", [], srv,
                                            env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual((a, info, seen), ("ACTION: SUBMIT 3 heavy", None, []))
        self.assertEqual((rec["gate_read"]["reader"], rec["gate_read"]["width"], rec["gate_read"]["reply"]), ("self", 1, "ONE"))

    def test_a_move_is_not_read(self):
        srv = Srv(several)
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: WEIGH 3 VS 4", [], srv,
                                            env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual((a, info, srv.calls), ("ACTION: WEIGH 3 VS 4", None, []))

    def test_auto_keeps_the_tasks_own_reading(self):
        srv = Srv(lambda line: "ONE")
        (b, a, rec, info), seen = self.gate(Ep(), "Possible: 2, 3", "ACTION: SUBMIT 2", [("Possible: 2, 3", "ACTION: MOVE LEFT")], srv,
                                            env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual((srv.calls, a, info["reader"], info["widths"]), ([], "ACTION: MOVE LEFT", "parser", [2, 2]))

    def test_self_reads_every_task_and_keeps_the_parsers_width(self):
        srv = Srv(lambda line: "ONE")
        (b, a, rec, info), seen = self.gate(Ep(), "Possible: 2, 3", "ACTION: SUBMIT 2", [], srv, env={"PL_BELIEF_GATE_READER": "self"})
        self.assertEqual((a, info, len(srv.reads())), ("ACTION: SUBMIT 2", None, 1))
        self.assertEqual((rec["gate_read"]["width"], rec["gate_read"]["parser_width"]), (1, 2))

    def test_each_line_is_read_once_and_a_repeated_submit_is_held(self):
        from plearn.evaluator import GATE_HOLD
        srv = Srv(several)
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: SUBMIT 3",
                                            [("Possible: parcel 3 or 4", "ACTION: SUBMIT 4")], srv, env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual((a, info["held"], info["held_action"], info["widths"]), (GATE_HOLD, True, "ACTION: SUBMIT 4", [2, 2]))
        self.assertEqual(len(srv.reads()), 1)

    def test_an_unclear_reply_does_not_gate(self):
        srv = Srv("I cannot tell")
        (b, a, rec, info), seen = self.gate(RQEp(), "Possible: parcel 3 or 4", "ACTION: SUBMIT 3", [], srv, env={"PL_BELIEF_GATE_READER": "auto"})
        self.assertEqual((a, info, rec["gate_read"]["width"]), ("ACTION: SUBMIT 3", None, None))

    def test_the_last_chance_is_not_read_and_not_gated(self):
        for ep in (RQEp(decisions=151), RQEp(t=150)):
            srv = Srv(several)
            (b, a, rec, info), seen = self.gate(ep, "Possible: parcel 3 or 4", "ACTION: SUBMIT 3", [], srv, env={"PL_BELIEF_GATE_READER": "auto"})
            self.assertEqual((a, info, srv.calls), ("ACTION: SUBMIT 3", None, []))

    def test_a_wrong_reader_name_stops(self):
        from plearn import evaluator as EV
        with mock.patch.dict(os.environ, {"PL_BELIEF_GATE_READER": "llm"}):
            with self.assertRaises(ValueError): EV.reader_mode()

    def test_play_counts_the_gate_and_the_reads(self):
        from plearn import evaluator as EV
        from plearn.api.task import Task
        ep = RQEp()
        t = object.__new__(Task)
        t.__dict__.update(name="rq_like", env="x", env_args={}, teacher=None, generation_kwargs=dict(G),
                          check=lambda: None, specs=lambda split, n: [["test", 0]], episode=lambda spec, out_dir=None: ep)
        replies = iter([("Possible: parcel 3 or 4", "ACTION: SUBMIT 3 heavy"), ("Possible: parcel 3 or 4", "ACTION: WEIGH 3 VS 4"),
                        ("Possible: parcel 3 is heavy", "ACTION: SUBMIT 3 heavy")])
        def fake_turn(srv_, p, g, use_adapter=True, priority=0, **kw):
            b, a = next(replies); return "z", b, a, {"thought_chars": 1}
        srv = Srv(several)
        with mock.patch.dict(os.environ, {"PL_BELIEF_GATE": "1", "PL_BELIEF_GATE_READER": "auto"}), \
                mock.patch("plearn.models.sampler.tag_prompt", lambda text, images: text), mock.patch.object(EV, "turn", fake_turn):
            done, _ = EV.play(srv, Proc(), [t], threads=1, use_adapter=False, log=lambda *_: None)
        row = done["rq_like"][0]
        self.assertNotIn("error", row, row.get("error"))
        self.assertEqual(row["belief_gate"], {"gated_turns": 1, "replays": 1, "held_turns": 0, "answer_with_several": 0,
                                              "reader": "auto", "self_reads": 2})
        self.assertEqual([x["action"] for x in ep.log], ["ACTION: WEIGH 3 VS 4", "ACTION: SUBMIT 3 heavy"])
        self.assertTrue(all(c["use_adapter"] is False for c in srv.calls))          # the tested model's own setting


class RoboQuestHooks(unittest.TestCase):
    def ep(self, **e):
        from plearn.tasks.roboquest.bench_env import Episode
        x = object.__new__(Episode)
        x.e = type("E", (), dict(dict(goal="Collect the blue mug, then press Submit.", decisions=0, limit=152, T=150, t=0,
                                      final_submit=False, last_call=False), **e))()
        return x

    def test_goal_last_turn_and_out_of_moves(self):
        self.assertEqual(self.ep().goal_text(), "Collect the blue mug, then press Submit.")
        self.assertFalse(self.ep(decisions=150).last_turn()); self.assertTrue(self.ep(decisions=151).last_turn())
        self.assertTrue(self.ep(decisions=6, limit=None, T=5).last_turn())         # no test limit: T + 2 decisions
        self.assertFalse(self.ep(decisions=151, final_submit=True).last_turn())     # one more turn comes, for the SUBMIT alone
        self.assertTrue(self.ep(final_submit=True, last_call=True).last_turn())
        self.assertFalse(self.ep(t=149).out_of_moves()); self.assertTrue(self.ep(t=150).out_of_moves())


if __name__ == "__main__":
    unittest.main()
