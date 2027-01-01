"""Offline checks for the model evaluation entry points."""
import os
from pathlib import Path
import shlex
import subprocess
import unittest

from plearn.api.registry import registry


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("35_4b", "3vl_4b_thinking", "3vl_8b_thinking", "38_27b")


def launch(model, bench, turn="two_line", **options):
    script = ROOT / "scripts" / f"eval_qwen{model}.sh"
    env = dict(PATH=os.environ["PATH"], HOME=str(Path.home()), DRY="1",
               BENCH=bench, TURN=turn, **options)
    result = subprocess.check_output(["bash", str(script)], env=env, text=True)
    return [shlex.split(line) for line in result.splitlines() if "python -m plearn eval" in line]


class EvaluationScripts(unittest.TestCase):
    def test_agentclinic_modes(self):
        reg = registry()
        for model in MODELS:
            for bench, pair in [
                ("agentclinic", ["agentclinic_medqa", "agentclinic_nejm"]),
                ("agentclinic_hard", ["agentclinic_medqa_hard2", "agentclinic_nejm_hard"]),
            ]:
                for turn in ("one_line", "two_line", "vbppo"):
                    with self.subTest(model=model, bench=bench, turn=turn):
                        commands = launch(model, bench, turn)
                        self.assertEqual(len(commands), 3)
                        for seed, cmd in enumerate(commands):
                            tasks = cmd[cmd.index("--tasks") + 1]
                            self.assertEqual(list(reg.tasks(tasks)), pair)
                            self.assertIn(f"PL_VLLM_SEED={seed}", cmd)
                            self.assertIn("PL_MAX_MODEL_LEN=81920", cmd)
                            self.assertIn("PL_MAX_IMAGES=128", cmd)
                            self.assertEqual(cmd[cmd.index("--max_think") + 1], "8192")
                            for key in ("one_line", "vbppo"):
                                self.assertEqual(f"agentclinic.{key}=1" in cmd, key == turn)

    def test_27b_terminal_bench(self):
        for turn in ("one_line", "two_line"):
            commands = launch("38_27b", "tbench", turn)
            self.assertEqual(len(commands), 5)
            for seed, cmd in enumerate(commands):
                self.assertEqual(cmd[cmd.index("--tasks") + 1], "tbench")
                self.assertEqual("tbench.one_line=1" in cmd, turn == "one_line")
                for flag in (f"PL_VLLM_SEED={seed}", "PL_PRESENCE_PENALTY=0.0", "PL_TEST_T=1.0", "PL_MAX_MODEL_LEN=163840", "PL_TBENCH_CONTAINERS=16"):
                    self.assertIn(flag, cmd)
                self.assertIn(f"PL_DOCKER={ROOT}/plearn/tasks/tbench/docker/docker.sh", cmd)

    def test_27b_task_selection(self):
        for turn in ("one_line", "two_line"):
            cmd = launch("38_27b", "codearc_write_anon", turn)[0]
            self.assertEqual(cmd[cmd.index("--tasks") + 1], "codearc_write_anon_p1,codearc_write_anon_p2")
            self.assertEqual("codearc.one_line=1" in cmd, turn == "one_line")
            self.assertIn("PL_PRESENCE_PENALTY=0.0", cmd)
        cmd = launch("38_27b", "roboquest")[0]
        for flag in ("RQ_SIM_FULL=1", "PL_MAX_IMAGES=604", "roboquest.dial_zoom=true", "roboquest.version=sim"):
            self.assertIn(flag, cmd)
        cmd = launch("38_27b", "proworlds", PROWORLDS_BOARD="extended")[0]
        self.assertIn("test_suite/proworlds_extended", cmd)
        self.assertNotIn("RQ_SIM_FULL=1", cmd)

    def test_27b_baselines_and_rlvb(self):
        for method in ("base", "belief", "rlvb"):
            turn = "one_line" if method == "base" else "two_line"
            with self.subTest(method=method):
                cmd, = launch("38_27b", "codearc", turn, METHOD=method, SEEDS="2")
                self.assertIn("PL_VLLM_SEED=2", cmd)
                self.assertEqual("codearc.one_line=1" in cmd, method == "base")
                self.assertEqual("Qwen3.8-27B-RLVB" in cmd[cmd.index("--model") + 1], method == "rlvb")
                self.assertNotIn("--adapter", cmd)
        cmd, = launch("38_27b", "proworlds", "two_line", METHOD="rlvb", SEEDS="0", ADAPTER="/local/adapter")
        self.assertEqual(cmd[cmd.index("--model") + 1], "qwen3.8-27b")
        self.assertEqual(cmd[cmd.index("--adapter") + 1], "/local/adapter")

    def test_reject_mixed_settings(self):
        for env in [dict(METHOD="base", TURN="two_line"), dict(METHOD="rlvb", TURN="one_line"),
                    dict(METHOD="rlvb", ADAPTER="adir", MODEL_REPO="other"),
                    dict(METHOD="belief", ADAPTER="adir"), dict(SEEDS="0 1 --extra"),
                    dict(BENCH="androidworld", METHOD="rlvb", TURN="one_line")]:
            with self.subTest(env=env):
                p = subprocess.run(["bash", str(ROOT / "scripts/eval_qwen38_27b.sh")],
                                   env=dict(PATH=os.environ["PATH"], DRY="1", **env),
                                   capture_output=True, text=True)
                self.assertEqual(p.returncode, 2)
                self.assertNotIn("python -m plearn eval", p.stdout)

    def test_training_27b_dry_run(self):
        text = subprocess.check_output(["bash", str(ROOT / "scripts/train_rlvb_qwen38_27b.sh")],
                                       cwd=ROOT.parent, env=dict(PATH=os.environ["PATH"], DRY="1",
                                       RUN_EVAL="1", PL_RUNS="runs", RQ_GPU="1"), text=True)
        self.assertIn("python -m plearn train --config rlvb_qwen38_27b", text)
        self.assertEqual(text.count("python -m plearn eval "), 3)
        self.assertEqual(text.count("--adapter runs/rlvb_qwen38_27b/queue-rlvb_qwen38_27b/adapter_50"), 3)
        self.assertEqual(text.count("RQ_GPU=1"), 3)
        self.assertNotIn("snapshot_download", text)
