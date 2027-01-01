"""Validate the local Terminal-Bench 2.1 tasks against the pinned release and public index."""
from __future__ import annotations
import json, os, subprocess, tomllib
from pathlib import Path

REPO = "https://github.com/harbor-framework/terminal-bench-2-1.git"
COMMIT = "12b7565679ce5006230b820666353673a133db93"                 # main of 5 Nov 2026: 89 tasks (2.0's, 28 of them fixed)
RELEASE = "2.1"
TASKS = "tasks"                                                       # the task folders in the checkout
HERE = Path(__file__).resolve().parent
INDEX = HERE / "data" / "tasks.json"


def tbench_dir() -> Path:
    return Path(os.environ.get("PL_TBENCH_DIR") or Path.home() / ".cache" / "plearn" / "terminal-bench-2-1").expanduser()


def check_dir(d: Path | None = None) -> Path:
    """The checkout, at the pinned commit; an error that says how to fetch it otherwise."""
    d = d or tbench_dir()
    if not (d / ".git").exists():
        raise FileNotFoundError(f"no Terminal-Bench checkout at {d}: see plearn/tasks/tbench/README.md "
                                f"(or set PL_TBENCH_DIR)")
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT: raise RuntimeError(f"{d} is at {head[:12]}, not the pinned {COMMIT[:12]}")
    return d


def task_root(d: Path | None = None) -> Path:
    """The folder of the task folders in the checkout (checked as check_dir checks it)."""
    return check_dir(d) / TASKS


def task_info(task_dir: Path) -> dict:
    t = tomllib.loads((task_dir / "task.toml").read_text())
    env, md = t.get("environment", {}), t.get("metadata", {})
    return {"name": task_dir.name, "image": env["docker_image"], "cpus": env.get("cpus", 1), "memory_mb": env.get("memory_mb", 2048),
            "difficulty": md.get("difficulty"), "category": md.get("category"),
            "agent_seconds": float(t.get("agent", {}).get("timeout_sec", 900)),
            "verifier_seconds": float(t.get("verifier", {}).get("timeout_sec", 900))}


def load_index() -> list[dict]:
    return json.loads(INDEX.read_text())["tasks"]


def validate():
    root = task_root()
    tasks = load_index()
    for task in tasks:
        directory = root / task["name"]
        if not (directory / "instruction.md").is_file() or not (directory / "tests/test.sh").is_file():
            raise FileNotFoundError(f"Incomplete task directory: {directory}")
        if task_info(directory) != task:
            raise ValueError(f"Task metadata differs from the index: {directory.name}")
    print(f"Terminal-Bench {RELEASE}: {len(tasks)} tasks verified")


if __name__ == "__main__":
    validate()
