"""Validate and summarize five ordered Terminal-Bench 2.1 grade files without executing tasks."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .prepare import RELEASE, load_index


def _grade(row):
    if not isinstance(row, dict) or str(row.get("release")) != RELEASE:
        raise ValueError("Expected a Terminal-Bench 2.1 row")
    name = row.get("task")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("Missing or invalid task name")
    if row.get("verifier_status") != "ok" or any(row.get(k) for k in
            ("error", "needs_review", "verifier_error", "verifier_timeout")):
        raise ValueError(f"Unverified result for {name}")
    reward = row.get("reward")
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise ValueError(f"Missing or invalid reward for {name}")
    if row.get("correct") != reward or row.get("success") != reward:
        raise ValueError(f"Conflicting or incomplete grade for {name}")
    return name, int(reward)


def summarize(paths, *, subset=False):
    paths = [Path(p) for p in paths]
    if len(paths) != 5 or len({p.resolve() for p in paths}) != 5:
        raise ValueError("Supply five distinct files in seed order 0–4")
    expected = {t["name"] for t in load_index()} if subset else None
    count = len(expected) if subset else 89
    solved = []
    method = None
    for seed, path in enumerate(paths):
        grades = {}
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    name, grade = _grade(row)
                    if name in grades:
                        raise ValueError(f"Duplicate task {name}")
                    if "seed" in row and str(row["seed"]) != str(seed):
                        raise ValueError(f"Expected seed {seed}")
                    if "method" in row:
                        if method is None:
                            method = row["method"]
                        elif row["method"] != method:
                            raise ValueError("Mixed methods")
                except ValueError as e:
                    raise ValueError(f"{path}:{n}: {e}") from e
                grades[name] = grade
        if len(grades) != count:
            raise ValueError(f"{path}: {len(grades)} unique tasks, expected {count}")
        if expected is None:
            expected = set(grades)
        if set(grades) != expected:
            raise ValueError(f"{path}: task names differ from the expected set")
        solved.append(sum(grades.values()))
    return {"release": RELEASE, "tasks_per_seed": count, "solved_by_seed": solved,
            "solved": sum(solved), "attempts": count * len(solved),
            "accuracy_percent": 100 * sum(solved) / (count * len(solved))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs=5, type=Path, metavar="FILE", help="JSONL or JSONL.GZ files, seeds 0–4")
    ap.add_argument("--subset", action="store_true", help="Require the public subset instead of 89 tasks")
    args = ap.parse_args()
    try:
        report = summarize(args.files, subset=args.subset)
    except (ValueError, OSError, EOFError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
