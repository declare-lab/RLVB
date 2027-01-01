"""Terminal-Bench 2.1 for plearn (tb_env.py; README.md beside this file): fetch the task repository at the pinned commit and write
the task list data/tasks.json.

    python -m plearn.tasks.tbench.prepare --fetch          # clone github.com/harbor-framework/terminal-bench-2-1 into TBENCH_DIR, and uv 0.9.5
    python -m plearn.tasks.tbench.prepare --index          # data/tasks.json from TBENCH_DIR (the list in this repository)

TBENCH_DIR is PL_TBENCH_DIR, default ~/.cache/plearn/terminal-bench-2-1; the tasks are its folder tasks/ (task_root). The tasks'
instructions and tests stay in that checkout (the benchmark asks that its data stay out of training corpora): this repository
keeps only their names and settings. Terminal-Bench 2.1 is 2.0's 89 tasks with 28 of them fixed (tests, instructions, solutions,
images, CPUs, memory or agent time).
"""
from __future__ import annotations
import argparse, hashlib, io, json, os, subprocess, sys, tarfile, tomllib, urllib.request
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
        raise FileNotFoundError(f"no Terminal-Bench checkout at {d}: run python -m plearn.tasks.tbench.prepare --fetch "
                                f"(or set PL_TBENCH_DIR)")
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT: raise RuntimeError(f"{d} is at {head[:12]}, not the pinned {COMMIT[:12]}: git -C {d} checkout {COMMIT}")
    return d


def task_root(d: Path | None = None) -> Path:
    """The folder of the task folders in the checkout (checked as check_dir checks it)."""
    return check_dir(d) / TASKS


def fetch(d: Path | None = None) -> Path:
    d = d or tbench_dir()
    if not (d / ".git").exists():
        d.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", REPO, str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "checkout", "-q", COMMIT], check=True)
    return check_dir(d)


UV_URL = "https://github.com/astral-sh/uv/releases/download/0.9.5/uv-x86_64-unknown-linux-musl.tar.gz"   # the version test.sh installs
UV_SHA256 = "3665ffb6c429c31ad6c778ac0489b7746e691acf025cf530b3510b2f9b1660ff"


def fetch_uv() -> Path:
    """uv and uvx in PL_TB_UV (default ~/.cache/plearn/uv-0.9.5): docker/docker.sh puts them into a container before its tests."""
    d = Path(os.environ.get("PL_TB_UV") or Path.home() / ".cache" / "plearn" / "uv-0.9.5").expanduser()
    if (d / "uvx").exists(): return d
    data = urllib.request.urlopen(UV_URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != UV_SHA256: raise RuntimeError(f"{UV_URL}: not the expected file")
    d.mkdir(parents=True, exist_ok=True); (d / "env").write_text('export PATH="$HOME/.local/bin:$PATH"\n')   # test.sh sources it
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for n in ("uv", "uvx"): (d / n).write_bytes(t.extractfile(f"uv-x86_64-unknown-linux-musl/{n}").read()); (d / n).chmod(0o755)
    return d


def task_info(task_dir: Path) -> dict:
    t = tomllib.loads((task_dir / "task.toml").read_text())
    env, md = t.get("environment", {}), t.get("metadata", {})
    return {"name": task_dir.name, "image": env["docker_image"], "cpus": env.get("cpus", 1), "memory_mb": env.get("memory_mb", 2048),
            "difficulty": md.get("difficulty"), "category": md.get("category"),
            "agent_seconds": float(t.get("agent", {}).get("timeout_sec", 900)),
            "verifier_seconds": float(t.get("verifier", {}).get("timeout_sec", 900))}


def index(d: Path | None = None) -> list[dict]:
    root = task_root(d)
    tasks = [task_info(p) for p in sorted(root.iterdir()) if (p / "task.toml").exists() and (p / "tests" / "test.sh").exists()]
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps({"repo": REPO, "commit": COMMIT, "release": RELEASE, "tasks": tasks}, indent=1) + "\n")
    return tasks


def load_index() -> list[dict]:
    return json.loads(INDEX.read_text())["tasks"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true"); ap.add_argument("--index", action="store_true")
    a = ap.parse_args()
    if not (a.fetch or a.index): ap.print_help(); sys.exit(2)
    if a.fetch: print("checkout:", fetch()); print("uv:", fetch_uv())
    if a.index: print(len(index()), "tasks ->", INDEX)
