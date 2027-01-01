"""Resume files for codearc_write (write_env.py, env_arg resume; 20 Dec 2026).

Select episodes through the first logged invalid CALL that the active parser accepts.

    python -m plearn.tasks.codearc.make_resume OUT.jsonl.gz ROWS.jsonl[.gz] ...   the rows of one test (plearn eval <task>.jsonl),
                                                                                  both parts in one file: plearn eval passes one
                                                                                  resume to every task of a run

The rows' turn_log must hold each turn's action as the agent wrote it (codearc_write rows do). Rows with an error are left out.
The thought text is not kept (the agent's prompt holds no past thoughts); its size and cut flags are.
"""
from __future__ import annotations
import gzip, json, sys
from plearn.tasks.codearc.write_env import parse_calls, read_action

KEEP = ("belief", "action", "kind", "thought_chars", "thought_cut", "code_cut", "code_chars")


def rows_of(path):
    raw = open(path, "rb").read()
    text = gzip.decompress(raw).decode() if str(path).endswith(".gz") else raw.decode()
    return [json.loads(l) for l in text.split("\n") if l.strip()]


def first_read(row):
    """The index of the first turn that the earlier parser rejected and the fixed one reads as calls, or None."""
    for i, t in enumerate(row.get("turn_log") or []):
        verb, rest = read_action(t.get("action") or "")
        if t.get("kind") == "invalid" and verb == "CALL" and parse_calls(rest, row["name"]) is not None: return i
    return None


def resume_lines(rows):
    out = []
    for r in rows:
        if "error" in r: continue
        k = first_read(r)
        if k is None: continue
        out.append({"pid": r["pid"], "first_turn": k,
                    "turns": [{key: t[key] for key in KEEP if key in t} for t in r["turn_log"][:k + 1]]})
    return out


def merge_resume(old_rows, new_rows):
    """The rows of a full test with the fixed parser: the earlier test's rows, each episode that was resumed replaced by its new
    row (matched by pid). Every resumed episode must have a new row without an error."""
    new = {r["pid"]: r for r in new_rows if "error" not in r and r.get("resumed")}
    want = {r["pid"] for r in old_rows if "error" not in r and first_read(r) is not None}
    if want - set(new): raise ValueError(f"{len(want - set(new))} resumed episodes have no new row, e.g. {sorted(want - set(new))[:5]}")
    if set(new) - want: raise ValueError(f"{len(set(new) - want)} new rows are not resumed episodes of these rows")
    return [new.get(r["pid"], r) for r in old_rows]


def main(argv):
    if len(argv) < 2: print(__doc__); return 2
    rows = [r for path in argv[1:] for r in rows_of(path)]; lines = resume_lines(rows)
    pids = [x["pid"] for x in lines]
    if len(pids) != len(set(pids)): raise ValueError("a pid is in two of these row files")
    with gzip.open(argv[0], "wt") as f:
        for x in lines: f.write(json.dumps(x) + "\n")
    print(f"{len(lines)} of {len(rows)} episodes to resume -> {argv[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
