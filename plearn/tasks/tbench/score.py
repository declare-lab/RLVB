"""Validate Terminal-Bench 2.1 grade files offline, without executing tasks."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .prepare import RELEASE, load_index
from .published import PUBLISHED


def _grade(row, *, allow_absent_status=False):
    if not isinstance(row, dict) or str(row.get("release")) != RELEASE:
        raise ValueError("Expected a Terminal-Bench 2.1 row")
    name = row.get("task")
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ValueError("Missing or invalid task name")
    legacy = allow_absent_status and "verifier_status" not in row
    if not (legacy or row.get("verifier_status") == "ok") or any(
        row.get(k) for k in ("error", "needs_review", "verifier_error", "verifier_timeout")
    ):
        raise ValueError(f"Unverified result for {name}")
    reward = row.get("reward")
    if type(reward) not in (int, float) or reward not in (0, 1):
        raise ValueError(f"Missing or invalid reward for {name}")
    if row.get("correct") != reward or row.get("success") != reward:
        raise ValueError(f"Conflicting or incomplete grade for {name}")
    return name, int(reward)


def read_grades(paths, *, published=None):
    """Return one task-to-grade mapping per seed. Only named published runs allow legacy rows."""
    paths = [Path(p) for p in paths]
    if len(paths) != 5 or len({p.resolve() for p in paths}) != 5:
        raise ValueError("Supply five distinct files in seed order 0–4")
    if published is not None and published not in PUBLISHED:
        raise ValueError("Unknown published method")
    expected = {t["name"] for t in load_index()}
    if len(expected) != 89:
        raise ValueError("Expected a complete 89-task index")
    results = []
    method = None
    for seed, path in enumerate(paths):
        grades = {}
        missing = allowed = 0
        with path.open("rb") as stream:
            if published is not None:
                digest, allowed = PUBLISHED[published][seed]
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"{path}: checksum mismatch for published {published} seed {seed}")
                stream.seek(0)
            compressed = published is not None or path.suffix == ".gz"
            rows = gzip.GzipFile(fileobj=stream) if compressed else stream
            with rows:
                for n, line in enumerate(rows, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        name, grade = _grade(row, allow_absent_status=allowed > 0)
                        missing += "verifier_status" not in row
                        if name in grades:
                            raise ValueError(f"Duplicate task {name}")
                        if "seed" in row and str(row["seed"]) != str(seed):
                            raise ValueError(f"Expected seed {seed}")
                        if "method" in row:
                            if not isinstance(row["method"], str) or not row["method"].strip():
                                raise ValueError("Invalid method")
                            if method is None:
                                method = row["method"]
                            elif row["method"] != method:
                                raise ValueError("Mixed methods")
                        grades[name] = grade
                    except ValueError as e:
                        raise ValueError(f"{path}:{n}: {e}") from e
        if missing != allowed:
            raise ValueError(f"{path}: unexpected number of missing verifier statuses")
        if len(grades) != len(expected):
            raise ValueError(f"{path}: {len(grades)} unique tasks, expected {len(expected)}")
        if set(grades) != expected:
            raise ValueError(f"{path}: task names differ from the expected set")
        results.append(grades)
    return results


def summarize(paths, *, published=None):
    results = read_grades(paths, published=published)
    count = len(results[0])
    solved = [sum(grades.values()) for grades in results]
    total = count * len(solved)
    report = {"release": RELEASE, "tasks_per_seed": count, "solved_by_seed": solved,
              "solved": sum(solved), "attempts": total, "accuracy_percent": 100 * sum(solved) / total}
    if published is not None:
        report.update(published=published, rows_without_status=sum(n for _, n in PUBLISHED[published]))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--published", choices=sorted(PUBLISHED), help="Match the published compressed files by SHA-256")
    ap.add_argument("files", nargs=5, type=Path, metavar="FILE", help="JSONL or JSONL.GZ files, seeds 0–4")
    args = ap.parse_args()
    try:
        report = summarize(args.files, published=args.published)
    except (ValueError, OSError, EOFError) as e:
        ap.error(str(e))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
