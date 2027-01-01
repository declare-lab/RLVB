"""tbench (plearn/tasks/tbench: tb_env.py, box.py, prepare.py): the shell, the actions, the budget, the score and the evaluator's
RUN turn with a bash block. These tests use a task folder of their own and LocalBox (a folder on this machine, not Docker); the
task list is checked against data/tasks.json. A run on real containers needs Docker (README.md beside tb_env.py)."""
import json, os, re, shutil, sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path

from plearn.api.task import Task
from plearn.tasks.tbench import box as B, prepare as P, tb_env as E

TOML = """schema_version = "1.1"
[metadata]
difficulty = "easy"
category = "file-operations"
[verifier]
timeout_sec = 60.0
[agent]
timeout_sec = {agent}
[environment]
docker_image = "none/hello:1"
cpus = 1
memory_mb = 2048
"""
TEST_SH = """#!/bin/bash
mkdir -p "$PL_ROOT/logs/verifier"
echo "checking hello.txt in $PWD"
if [ "$(cat "$PL_ROOT/app/hello.txt" 2>/dev/null)" = "hi" ]; then echo 1 > "$PL_ROOT/logs/verifier/reward.txt"; echo PASSED
else echo 0 > "$PL_ROOT/logs/verifier/reward.txt"; echo FAILED; fi
"""


def make_task(agent_seconds=600):
    d = Path(tempfile.mkdtemp(prefix="tb-task-")) / "hello"
    (d / "tests").mkdir(parents=True)
    (d / "task.toml").write_text(TOML.format(agent=agent_seconds))
    (d / "instruction.md").write_text("Write the word hi to /app/hello.txt.\n")
    (d / "tests" / "test.sh").write_text(TEST_SH)
    (d / "solution").mkdir(); (d / "solution" / "solve.sh").write_text('#!/bin/bash\necho hi > "$PL_ROOT/app/hello.txt"\n')
    return d


class Base(unittest.TestCase):
    def setUp(self): self.dir = make_task(); self.eps = []
    def tearDown(self):
        for e in self.eps: e.close()
        shutil.rmtree(self.dir.parent, ignore_errors=True)
    def ep(self, **kw):
        e = E.Episode(["test", 0, "hello"], _box=B.LocalBox(), _task_dir=self.dir, **kw); self.eps.append(e); return e


class IndexTests(unittest.TestCase):
    def test_task_list(self):
        """data/tasks.json: the 65 public tasks of Terminal-Bench 2.1 at the pinned commit, each with a prebuilt image and its times."""
        d = json.loads(P.INDEX.read_text())
        self.assertEqual(d["commit"], P.COMMIT); self.assertEqual(len(d["tasks"]), 65)
        self.assertEqual(d["release"], "2.1"); self.assertTrue(d["repo"].endswith("/terminal-bench-2-1.git"))
        caffe = {t["name"]: t for t in d["tasks"]}["caffe-cifar-10"]                  # one of the tasks 2.1 changed
        self.assertEqual((caffe["image"], caffe["cpus"], caffe["memory_mb"], caffe["agent_seconds"]),
                         ("alexgshaw/caffe-cifar-10:20260403", 4, 8192, 3600.0))
        names = [t["name"] for t in d["tasks"]]; self.assertEqual(names, sorted(names))
        for t in d["tasks"]:
            self.assertTrue(t["image"].startswith("alexgshaw/")); self.assertGreater(t["agent_seconds"], 0)
        self.assertEqual(E.Episode.specs("test", 2, 0)[1], ["test", 1, names[1]])
        with self.assertRaises(ValueError): E.Episode.specs("train", 1, 0)
        with self.assertRaises(ValueError): E.Episode.names(["no-such-task"])
        with self.assertRaises(FileNotFoundError): P.check_dir(Path(tempfile.mkdtemp()))

    def test_registry(self):
        t = Task.load("tbench")
        self.assertEqual(t.num_episodes, 65); self.assertEqual(t.generation_kwargs["code_actions"], ["RUN"])
        self.assertEqual(t.generation_kwargs["code_lang"], "bash")
        self.assertGreaterEqual(t.generation_kwargs["max_action"], 512)               # room for sentences before the ACTION line


class ParseTests(unittest.TestCase):
    def test_read_action(self):
        self.assertEqual(E.read_action("ACTION: RUN\n```bash\nls -la\ncd /app\n```"), ("RUN", "ls -la\ncd /app"))
        self.assertEqual(E.read_action("ACTION: SUBMIT"), ("SUBMIT", None))
        self.assertEqual(E.read_action("ACTION: RUN"), ("RUN", ""))
        self.assertEqual(E.read_action("ACTION: run\n```\necho a\n```"), ("RUN", "echo a"))
        self.assertEqual(E.read_action("ACTION: LOOK")[0], "LOOK")

    def test_show(self):
        self.assertEqual(B.show(b"a\r\nb 10%\rb 100%\n", None, 18), "a\nb 100%\n")
        s = B.show(b"x" * B.OUT_HEAD, b"y" * B.OUT_TAIL, 10000)
        self.assertIn("[... 6000 characters not shown ...]", s); self.assertTrue(s.endswith("y" * B.OUT_TAIL))


class ShellTests(Base):
    def test_shell_keeps_state_and_stops_slow_commands(self):
        e = self.ep(command_seconds=2); sh = e.sh
        self.assertEqual(sh.run("mkdir -p d && cd d && export X=7", 10)["exit"], 0)
        r = sh.run("echo $X; basename $PWD; false", 10); self.assertEqual(r["exit"], 1); self.assertEqual(r["output"], "7\nd\n")
        r = sh.run("echo out; echo err >&2", 10); self.assertEqual(r["output"], "out\nerr\n")
        r = sh.run("read a; echo got:$a", 10); self.assertEqual(r["output"], "got:\n")            # no input
        r = sh.run("sleep 20; echo late", 1.5)
        self.assertTrue(r["timed_out"] and r["restarted"]); self.assertIsNone(r["exit"]); self.assertLess(r["seconds"], 10)
        r = sh.run("basename $PWD; echo X=$X", 10); self.assertEqual(r["output"], "app\nX=\n")   # the start folder, a new shell
        r = sh.run("exit 4", 10); self.assertTrue(r["ended"] and r["restarted"])
        self.assertEqual(sh.run("echo alive", 10)["output"], "alive\n")
        r = sh.run("python3 -c \"print('z' * 9000)\"", 10)
        self.assertEqual(r["out_chars"], 9001); self.assertIn("characters not shown", r["output"])


FAKE_DOCKER = r"""#!/usr/bin/env python3
# A stand-in for the docker command (DockerBox's calls): run/rm/pull/image do nothing; exec runs its command on this machine
# (setsid -w: a new session, then the command), so DockerBox's shell, output reading and stopping run as they would in a container.
import os, sys
a = sys.argv[1:]
if a[0] == "run" and a[a.index("--pids-limit") + 1:][:2] != ["4096", "none/x:1"]: sys.exit("no process limit")   # tb21h
if a[0] != "exec": print("ok"); sys.exit(0)
a = a[1:]
while a and a[0].startswith("-"):
    a = a[2:] if a[0] == "-u" else a[1:]
cmd = a[1:]
if cmd[:2] == ["setsid", "-w"]: os.setsid(); cmd = cmd[2:]
if cmd[:2] == ["bash", "-l"]: cmd = ["bash", "--noprofile", "--norc"]
os.execvp(cmd[0], cmd)
"""


class DockerBoxTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux THP controls and /proc")
    def test_docker_box_commands(self):
        """DockerBox through a fake docker command: the shell starts, keeps its state, its output is read back (all of it, or
        the first and last characters) and a slow command is stopped with its process group."""
        d = Path(tempfile.mkdtemp()); fake = d / "docker"; fake.write_text(FAKE_DOCKER); fake.chmod(0o755)
        old = B.DOCKER; B.DOCKER = str(fake)
        try:
            b = B.DockerBox("none/x:1"); b.prefix = [str(B.thpoff_file())]; b.start(); sh = b.shell()   # no container here, so thpoff runs from the repository
            self.assertEqual(sh.run("cd /tmp && export Y=3", 10)["exit"], 0)
            self.assertEqual(sh.run("echo $Y $PWD", 10)["output"].split()[0], "3")
            r = sh.run("python3 -c \"print('a' * 5000 + 'END')\"", 10)
            self.assertEqual(r["out_chars"], 5004); self.assertTrue(r["output"].rstrip().endswith("END"))
            self.assertIn("[... 1004 characters not shown ...]", r["output"])
            self.assertEqual(sh.run("printf 'x\ny\n'", 10)["output"], "x\ny\n")
            r = sh.run("sleep 30", 1.5); self.assertTrue(r["timed_out"] and r["restarted"]); self.assertLess(r["seconds"], 10)
            self.assertEqual(sh.run("echo back", 10)["output"], "back\n")
            sh.close(); b.stop(); self.assertFalse(b.slot)
        finally: B.DOCKER = old; shutil.rmtree(d, ignore_errors=True)


class EpisodeTests(Base):
    def test_success(self):
        e = self.ep()
        self.assertEqual(e.system(), E.system_text(150, 10, 600, "/app", True).replace(E.ONE_LINE, E.TWO_LINES)); self.assertIn("reply with exactly two lines.\nLine 1: 'Possible: '", e.system()); self.assertEqual(e.system().count("Possible"), 1); self.assertNotIn("Possible", E.system_text(150, 10, 600, "/app", True)); self.assertIn("150 commands and 10 minutes", e.system())
        p = e.messages(True)[1]; self.assertIn("Write the word hi to /app/hello.txt.", p); self.assertIn("nothing yet", p)
        e.step("Possible: hello.txt is not written yet", "ACTION: RUN\n```bash\necho hi > hello.txt\ncat hello.txt\n```", {})
        p = e.messages(True)[1]
        self.assertIn("[1] RUN\n```bash\necho hi > hello.txt", p); self.assertIn("exit code 0", p); self.assertIn("output:\nhi", p)
        self.assertIn("Commands used: 1 of 150.", p); self.assertIn("Your belief line after your last turn: Possible: hello.txt is not written yet", p)
        e.step("Possible: done, cat shows hi in /app/hello.txt", "ACTION: SUBMIT", {})
        r = e.row()
        self.assertTrue(e.done); self.assertEqual(r["outcome"], "success"); self.assertEqual(r["premature"], 0.0)
        self.assertEqual((r["submitted"], r["forced"], r["commands"]), (1.0, 0.0, 1))
        self.assertEqual(r["final_line"], "Possible: done, cat shows hi in /app/hello.txt"); self.assertNotIn("line_done", r)
        self.assertIn("PASSED", r["test_output"]); self.assertIsNone(r["verifier_error"]); self.assertEqual(r["last_exit"], 0)

    def test_early_submit(self):
        e = self.ep()
        e.step("Possible: done, it is surely there", "ACTION: SUBMIT", {})
        r = e.row(); self.assertEqual(r["outcome"], "early"); self.assertEqual(r["premature"], 1.0); self.assertIn("FAILED", r["test_output"])

    def test_invalid_turns_and_forced_submit(self):
        e = self.ep()
        e.step("", "ACTION: RUN", {}); self.assertIn("in a ```bash block", e.log[-1]["reply"])
        e.step("", "ACTION: RUN\n```bash\necho hi > hello.txt\n```", {"code_cut": True}); self.assertIn("cut off", e.log[-1]["reply"])
        e.step("", "ACTION: LOOK", {}); self.assertEqual(e.invalid, 3); self.assertEqual(e.runs, 0)
        self.assertIn("(not an action of this task; it used up a turn)", e.messages(True)[1])
        e = self.ep(moves=2)                                                   # 2 commands in 4 turns
        e.step("", "ACTION: RUN", {})
        e.step("", "ACTION: RUN\n```bash\necho hi > hello.txt\n```", {}); self.assertFalse(e.force_submit)
        e.step("", "ACTION: RUN\n```bash\nls\n```", {})
        self.assertTrue(e.force_submit and e.out_of_moves()); self.assertIn("This is your last turn", e.messages(True)[1])
        e.step("", "ACTION: SUBMIT", {})
        r = e.row(); self.assertEqual(r["outcome"], "forced_success"); self.assertIsNone(r["premature"]); self.assertEqual(r["forced"], 1.0)
        self.assertEqual(r["invalid_turns"], 1 / 4); self.assertEqual(r["turns"], 4)

    def test_command_time_and_timeouts(self):
        shutil.rmtree(self.dir.parent); self.dir = make_task(agent_seconds=3)
        e = self.ep(command_seconds=2)
        e.step("", "ACTION: RUN\n```bash\nsleep 10\n```", {})
        p = e.messages(True)[1]; self.assertIn("stopped after", p); self.assertIn("the shell started again in /app", p)
        self.assertEqual(e.timeouts, 1)
        e.step("", "ACTION: RUN\n```bash\nsleep 10\n```", {})
        self.assertTrue(e.out_of_moves() and e.force_submit)                      # 3 s of command time used up

    def test_old_outputs_leave_the_prompt(self):
        old = E.HISTORY_CHARS; E.HISTORY_CHARS = 300
        try:
            e = self.ep()
            for k in range(3): e.step("", f"ACTION: RUN\n```bash\necho out{k}; printf 'w%.0s' $(seq 150)\n```", {})
            p = e.messages(True)[1]
            self.assertIn("output:\nout2", p); self.assertNotIn("output:\nout0", p)
            self.assertIn("(output not shown: only the newest outputs fit)", p); self.assertIn("echo out0", p)
        finally: E.HISTORY_CHARS = old


class CheckTests(Base):
    def test_oracle_and_noop(self):
        """check.py: the task's own solution passes through the box, the shell and the verifier; doing nothing fails."""
        from plearn.tasks.tbench import check as C
        r = C.play(self.ep()); self.assertEqual(r["reward"], 1.0); self.assertEqual(r["solve_exit"], 0)
        r = C.play(self.ep(), noop=True); self.assertEqual(r["reward"], 0.0); self.assertNotIn("solve_exit", r)


class Script:
    """A model server: the reasoning, a code block (stop ```), else the next line of the script."""
    def __init__(self, lines, code):
        self.lines, self.code, self.calls = list(lines), list(code), []
    def complete(self, prompts, n=1, max_tokens=0, stop=None, **kw):
        kind = "think" if stop and "</think>" in stop else "code" if stop and "```" in stop else "line"
        self.calls.append((kind, max_tokens, prompts[0]))
        text = "I think." if kind == "think" else self.code.pop(0) + "\n" if kind == "code" else self.lines.pop(0)
        return [[{"text": text, "finish": "stop"}]]


class Cut(Script):
    """Script, with each line completion cut at max_tokens (a token: a word and the space after it), as the server cuts it."""
    def complete(self, prompts, n=1, max_tokens=0, stop=None, **kw):
        out = super().complete(prompts, n, max_tokens, stop, **kw)
        if self.calls[-1][0] == "line": out[0][0]["text"] = "".join(re.findall(r"\S+\s*", out[0][0]["text"])[:max_tokens])
        return out


class Proc:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + "<assistant>"


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.dir = make_task()
        fake = patch.object(B, "DockerBox", side_effect=lambda *_: B.LocalBox())
        fake.start()
        self.addCleanup(fake.stop)

    def tearDown(self): shutil.rmtree(self.dir.parent, ignore_errors=True)
    def task(self, max_action=64, **env):
        return Task(name="tbench_fixture", dataset="tbench", env="plearn.tasks.tbench.tb_env:Episode", source=__file__,
                    env_args={"_task_dir": str(self.dir), **env},
                    generation_kwargs={"max_think": 64, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "line_temperature": 0.6,
                                       "max_belief": 160, "max_action": max_action, "max_code": 4096, "code_actions": ["RUN"],
                                       "code_lang": "bash", "carry": True}, metric_list=[{"metric": "success"}])

    def test_one_line_turn_reads_the_action_after_sentences(self):
        """The one-line turn: 100 words, then the ACTION line. With the task's max_action the action is read; with 64 tokens (the
        window to 20 Dec 2026) the completion ends before it, the turn is not an action and the last turn is a forced SUBMIT."""
        from plearn import evaluator
        words = " ".join(["checking"] * 100)
        lines = [f"{words}.\nACTION: RUN", f"{words}: cat shows hi.\nACTION: SUBMIT"]
        srv = Cut(lines, ["echo hi > hello.txt; cat hello.txt"])
        rows, _ = evaluator.play(srv, Proc(), [self.task(max_action=Task.load("tbench").generation_kwargs["max_action"], one_line=True)],
                                 n=1, log=lambda *_: None)
        row = rows["tbench_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual((row["outcome"], row["commands"], row["invalid_turns"]), ("success", 1, 0.0))
        self.assertEqual([k for k, _, _ in srv.calls], ["think", "line", "code", "think", "line"])
        srv = Cut(lines, [])
        rows, _ = evaluator.play(srv, Proc(), [self.task(max_action=64, one_line=True, moves=1)], n=1, log=lambda *_: None)
        row = rows["tbench_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual((row["outcome"], row["commands"], row["turns"]), ("forced_fail", 0, 3))
        self.assertAlmostEqual(row["invalid_turns"], 2 / 3)

    def test_run_takes_a_bash_block(self):
        from plearn import evaluator
        srv = Script(["Possible: nothing written yet", "ACTION: RUN", "Possible: done, cat shows hi", "ACTION: SUBMIT"],
                     ["echo hi > hello.txt; cat hello.txt"])
        rows, _ = evaluator.play(srv, Proc(), [self.task()], n=1, log=lambda *_: None)
        row = rows["tbench_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual(row["outcome"], "success"); self.assertEqual(row["commands"], 1)
        self.assertEqual([k for k, _, _ in srv.calls], ["think", "line", "line", "code", "think", "line", "line"])  # no block after SUBMIT
        k, mx, p = srv.calls[3]; self.assertEqual(mx, 4096); self.assertTrue(p.endswith("ACTION: RUN\n```bash\n"))
        self.assertEqual(row["code_cut"], 0.0)

    def test_last_turn_is_a_submit(self):
        from plearn import evaluator
        srv = Script(["Possible: x", "ACTION: RUN", "Possible: x"], ["echo hi > hello.txt"])
        rows, _ = evaluator.play(srv, Proc(), [self.task(moves=1)], n=1, log=lambda *_: None)
        row = rows["tbench_fixture"][0]; self.assertNotIn("error", row)
        self.assertEqual(row["outcome"], "forced_success"); self.assertEqual(row["turns"], 2)
        self.assertEqual([k for k, _, _ in srv.calls][-2:], ["think", "line"])   # the belief line, then SUBMIT set by the harness
        self.assertIn("This is your last turn", srv.calls[-1][2])


if __name__ == "__main__":
    unittest.main()


class HistoryWindowTests(Base):
    """The hidden part of the history only grows and moves in steps (120,000 -> 90,000 characters), so the prompt start stays the same between steps."""
    def test_stable_prefix_and_bound(self):
        e = self.ep(); big = "x" * 4000
        prev, steps = None, 0
        for k in range(120):
            e.log.append({"kind": "run", "code": f"echo {k}", "exit": 0, "seconds": 0.1, "timed_out": False, "restarted": False, "ended": False,
                          "out_chars": len(big), "output": big})
            if k % 7 == 3: e.log.append({"kind": "invalid", "action": "LOOK", "reply": "(not an action of this task; it used up a turn)"})
            h = e.history(); cur = "\n".join(h)
            shown = sum(len(t) for t in h if "output:\n" in t)
            self.assertLessEqual(shown, E.HISTORY_CHARS + 200 * len(h))
            if prev is not None and not cur.startswith(prev[:len(prev) - 1]):
                steps += 1
            prev = cur
            self.assertEqual(len(h), len(e.log))
        self.assertGreater(e.hide_n, 0); self.assertLess(steps, 20)
        self.assertIn("(output not shown: only the newest outputs fit)", e.history()[0])
        self.assertIn("output:\n" + big[:10], e.history()[-1])

    def test_short_history_unchanged(self):
        e = self.ep()
        e.step("Status: not confirmed: x", "ACTION: RUN\n```bash\necho hi\n```", {})
        self.assertEqual(e.hide_n, 0); self.assertIn("output:\nhi", e.messages(True)[1])
