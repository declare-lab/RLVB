#!/usr/bin/env python3
"""The cells of one column of a results table (a Markdown README with one table per benchmark and model) from the test folders of a
model: one folder per test seed (`python -m plearn eval`: <folder>/results.json), as scripts/eval_<model>.sh writes them
($PL_RUNS/eval/<TAG>...-seed<k>).

    python tools/results_cells.py $PL_RUNS/eval/<TAG>-games-seed0 $PL_RUNS/eval/<TAG>-games-seed1 $PL_RUNS/eval/<TAG>-games-seed2
    python tools/results_cells.py --group test_suite/hidden_games 0=<folder> 0=<folder of the tabletop units of seed 0> 1=<folder> 2=<folder>
    python tools/results_cells.py --tasks minesweeper_easy,minigrid_keycorridor <folders>

A folder's seed is the number after "seed" at the end of its name, or `<k>=<folder>`. Several folders of one seed are joined (a
seed whose tabletop units ran on another host); a task in two folders of one seed is an error. The rows are the tasks of --group
(default test_suite/hidden_games, the 7 HiddenGames test tasks, in the registry's order) or of --tasks.

The rules of a cell:
  - a value is the accuracy in percent with one decimal (the task's `success`);
  - a cell is `**mean**<br><sub>s0 · s1 · s2</sub>`: the mean of the done seeds in bold (of the exact values, then rounded), then
    the seed values; a seed that is not done is "–"; a cell with no done seed is "–";
  - a seed is done when every task of the rows is there with 0 error rows (`errors` of results.json);
  - Overall: for each seed, all games of the rows together (correct games / games), then the mean of the done seeds.
The tool prints the rows `| task | cell |` and the Overall row for the column, then the checks of each seed (games, errors).

With --readme it also writes the cells into a results table of that file (a Markdown file with such tables):
    python tools/results_cells.py <folders> --readme <file>.md --section "HiddenGames" \
        --model "Qwen3-VL-8B-Thinking" --column "RLVB"
Match the benchmark and model names exactly. Parenthesized settings and log links in model headings are optional.
Use --standard for the standard-budget tables. The published benchmark tables require complete coverage.
Standalone draft tables can include unfinished columns. No Git commands are run."""
from __future__ import annotations
import argparse
from fractions import Fraction
import json
import math
import os
import re
import sys

DASH = "–"
EPISODES = {"HiddenGames": 756, "Pro-Worlds": 300, "RoboQuest": 500, "AgentClinic": 335,
            "AgentClinic HARD": 335, "CodeARC": 1044, "AndroidWorld": 116, "Terminal-Bench 2.1": 89}
FIVE_SEEDS = {"AndroidWorld", "Terminal-Bench 2.1"}
GROUP_A = {"face", "fish", "turtle", "balloon", "rocket", "sailboat", "barn", "lantern"}


def read_seed(folders):
    """Read exactly one result per task across all shards for one seed."""
    out = {}
    for d in folders:
        with open(os.path.join(d, "results.json"), encoding="utf-8") as f:
            res = json.load(f)["results"]
        for task, r in res.items():
            if task in out:
                raise SystemExit(f"{task}: in two folders of one seed ({d})")
            n, errors, value = r.get("episodes"), r.get("errors", 0), r.get("success")
            if type(n) is not int or n < 0 or type(errors) is not int or not 0 <= errors <= n:
                raise SystemExit(f"{task}: invalid episode or error count")
            if value is not None:
                if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise SystemExit(f"{task}: invalid success rate")
                # Restore exact binary win fractions before pooling and rounding.
                wins = round(n * value)
                value = Fraction(wins, n) if n and abs(n * value - wins) < 1e-6 else Fraction(str(value))
            out[task] = {"episodes": n, "errors": errors, "success": value}
    return out


def seed_done(rows, tasks):
    why = [f"{t}: no result" for t in tasks if t not in rows or not rows[t]["episodes"] or rows[t]["success"] is None]
    why += [f"{t}: {rows[t]['errors']} error rows" for t in tasks if t in rows and rows[t]["errors"]]
    return not why, why


def overall(rows, tasks):
    n = sum(rows[t]["episodes"] for t in tasks)
    return sum(rows[t]["success"] * rows[t]["episodes"] for t in tasks) / n if n else None


def _percent(value):
    # Success is nonnegative. Round halfway values up, as in the release tables.
    tenths = int(Fraction(value) * 1000 + Fraction(1, 2))
    return f"{tenths // 10}.{tenths % 10}"


def cell(values):
    done = [v for v in values if v is not None]
    if not done:
        return DASH
    mean = sum(done, Fraction()) / len(done)
    parts = " · ".join(DASH if v is None else _percent(v) for v in values)
    return f"**{_percent(mean)}**<br><sub>{parts}</sub>"


def column(seeds, tasks, n_seeds=3):
    """seeds: {seed number: {task: row}}. Returns ([(row name, cell)], {seed: (done, reasons, games)})."""
    state = {}
    for k in range(n_seeds):
        rows = seeds.get(k)
        if rows is None: state[k] = (False, ["no folder"], 0); continue
        ok, why = seed_done(rows, tasks)
        state[k] = (ok, why, sum(rows[t]["episodes"] for t in tasks if t in rows))
    val = lambda k, t: seeds[k][t]["success"] if state[k][0] else None
    out = [(t, cell([val(k, t) for k in range(n_seeds)])) for t in tasks]
    out.append(("**Overall**", cell([overall(seeds[k], tasks) if state[k][0] else None for k in range(n_seeds)])))
    return out, state


def _cells(line): return [c.strip() for c in line.strip().strip("|").split("|")]


def _task_key(label):
    key = re.sub(r" \([\d,]+(?: games)?\)$", "", label.replace("*", "").lower()).replace(" ", "_")
    key = re.sub(r"^(?:proworlds_|roboquest_(?:sim|text)_|agentclinic_)", "", key)
    key = re.sub(r"^mb150_", "", key)
    return key.replace("kaleidoscope", "kaleido").replace("medqa_hard_2", "medqa_hard2")


def _choose(items, what):
    if len(items) != 1:
        raise SystemExit(f"Expected one {what}, found {len(items)}")
    return items[0]


def _table(lines, section, model, standard):
    if standard:
        start = _choose([i for i, line in enumerate(lines) if line == "## Standard budgets"], "standard budgets section")
        stop = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
        matches = [i for i in range(start, stop) if lines[i].startswith("<summary>") and
                   lines[i].removeprefix("<summary>").removesuffix("</summary>").split(" · ")[0] == section]
        i = _choose(matches, f"standard-budget section {section!r}")
        end = next((k for k in range(i + 1, stop) if lines[k] == "</details>"), stop)
        prefix = "### "
    else:
        stop = next((j for j, l in enumerate(lines) if l == "## Standard budgets"), len(lines))
        headings = [(i, l[4:]) for i, l in enumerate(lines[:stop]) if l.startswith("### ")]
        exact = [i for i, h in headings if h == section]
        i = _choose(exact or [i for i, h in headings if h.startswith(section + " (")], f"section {section!r}")
        end = next((k for k in range(i + 1, stop) if re.match(r"^#{1,3} ", lines[k])), stop)
        prefix = "#### "
    candidates = []
    for j in range(i + 1, end):
        if lines[j].startswith(prefix):
            heading = lines[j][len(prefix):].split(" · ")[0].strip()
            if heading == model or re.sub(r" \([^()]*\)$", "", heading) == model:
                candidates.append(j)
    j = _choose(candidates, f"model {model!r} in {section!r}")
    stop = next((k for k in range(j + 1, end) if lines[k].startswith("#")), end)
    h = next((k for k in range(j + 1, stop) if lines[k].startswith("|")), None)
    if h is None or h + 1 >= stop or not re.fullmatch(r"\|[ |:\-]+\|", lines[h + 1]):
        raise SystemExit(f"No score table under {model!r}")
    return h, stop


def put_column(text, section, model, column, rows, *, standard=False):
    """Edit a single table, leaving every other model and benchmark untouched."""
    lines = text.split("\n")
    h, end = _table(lines, section, model, standard)
    head = _cells(lines[h])
    if head[0] != "Subtask" or column == head[0] or len(set(head)) != len(head):
        raise SystemExit("Invalid subtask table or column")
    added = column not in head
    if added:
        head.append(column)
        lines[h] = "| " + " | ".join(head) + " |"
        lines[h + 1] = lines[h + 1].rstrip().rstrip("|") + "|---:|"
    c = head.index(column)
    lookup = {_task_key(k): v for k, v in rows.items()}
    if len(lookup) != len(rows):
        raise SystemExit("Multiple tasks map to the same row")
    written = []
    for k in range(h + 2, end):
        if not lines[k].startswith("|"):
            break
        cells = _cells(lines[k])
        if added:
            cells.append(DASH)
        if len(cells) != len(head):
            raise SystemExit(f"Unexpected row width on line {k + 1}")
        name = _task_key(cells[0])
        if name in lookup:
            if name in written:
                raise SystemExit(f"Duplicate row: {cells[0]}")
            cells[c] = lookup[name]
            written.append(name)
        elif section in EPISODES and "## Benchmarks" in lines:
            raise SystemExit(f"No value for {cells[0]}")
        if added or name in lookup:
            lines[k] = "| " + " | ".join(cells) + " |"
    if set(lookup) != set(written):
        raise SystemExit(f"Rows not in {model!r}: {sorted(set(lookup) - set(written))}")
    return "\n".join(lines), added, written


def published_rows(section, model, tasks, seeds, state, rows):
    """Reject partial or mismatched data before editing the release tables."""
    if len(state) != (5 if section in FIVE_SEEDS else 3):
        raise SystemExit("Wrong number of seeds for the published benchmark")
    if not all(done and n == EPISODES[section] for done, _, n in state.values()):
        raise SystemExit(f"Expected {EPISODES[section]} error-free episodes per seed for {section}")
    if section in ("AndroidWorld", "Terminal-Bench 2.1", "CodeARC"):
        allowed = {"AndroidWorld": [{"androidworld_exploration": 116}],
                   "Terminal-Bench 2.1": [{"terminal_bench": 89}, {"tbench": 89}],
                   "CodeARC": [{"codearc_write_anon_p1": 522, "codearc_write_anon_p2": 522},
                               {"codearc_write_anon": 1044}]}
        for seed in seeds.values():
            if {t: seed[t]["episodes"] for t in tasks} not in allowed[section]:
                raise SystemExit(f"Unexpected tasks or split sizes for {section}")
        return {"**Overall**": rows["**Overall**"]}
    if section == "RoboQuest":
        kind = "sim" if "27B" in model else "text"
        if not all(t.startswith(f"roboquest_{kind}_") for t in tasks):
            raise SystemExit(f"Expected RoboQuest {kind} for {model}")
    if section == "Pro-Worlds":
        for name, in_group in [("Group A", True), ("Group B", False)]:
            group = [t for t in tasks if (_task_key(t) in GROUP_A) == in_group]
            rows[name] = cell([overall(seeds[k], group) for k in range(len(state))])
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", help="test folders: <folder ending in seed<k>> or <k>=<folder>")
    ap.add_argument("--group", default="test_suite/hidden_games", help="the rows: the tasks of this registered group (default test_suite/hidden_games, the 7 games)")
    ap.add_argument("--tasks", default="", help="the rows as a comma list of tasks (in place of --group)")
    ap.add_argument("--seeds", type=int, help="defaults to 5 for AndroidWorld and Terminal-Bench 2.1, 3 otherwise")
    ap.add_argument("--standard", action="store_true", help="target the standard budgets table for --section")
    ap.add_argument("--readme", default="", help="write the cells into this results README (with --section, --model, --column)")
    ap.add_argument("--section", default="", help="the benchmark heading after '### ', for example 'HiddenGames'")
    ap.add_argument("--model", default="", help="the table heading after '#### ', for example 'Qwen3-VL-8B-Thinking'")
    ap.add_argument("--column", default="", help="the column header, for example 'RLVB'")
    a = ap.parse_args(argv)
    if a.readme and not (a.section and a.model and a.column): raise SystemExit("--readme needs --section, --model and --column")
    if a.seeds is None:
        a.seeds = 5 if a.section in FIVE_SEEDS else 3
    if a.seeds <= 0:
        raise SystemExit("Seed count must be positive")
    by = {}
    for f in a.folders:
        m = re.fullmatch(r"(\d+)=(.+)", f)
        if m: k, d = int(m.group(1)), m.group(2)
        else:
            m = re.search(r"seed(\d+)/?$", f)
            if not m: raise SystemExit(f"{f}: no seed in the name; write <k>={f}")
            k, d = int(m.group(1)), f
        if not os.path.isfile(os.path.join(d, "results.json")): raise SystemExit(f"{d}: no results.json (the test of this seed is not complete)")
        if k >= a.seeds:
            raise SystemExit(f"Seed {k} is outside 0–{a.seeds - 1}")
        by.setdefault(k, []).append(d)
    if a.tasks: tasks = [t for t in a.tasks.split(",") if t]
    else:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from plearn.api.registry import registry
        tasks = list(registry().tasks(a.group))
    if not tasks or len(set(tasks)) != len(tasks):
        raise SystemExit("Expected a nonempty list of distinct tasks")
    seeds = {k: read_seed(ds) for k, ds in by.items()}
    rows, state = column(seeds, tasks, a.seeds)
    for name, c in rows: print(f"| {name} | {c} |")
    print()
    for k in range(a.seeds):
        ok, why, games = state[k]
        print(f"seed {k}: {'done' if ok else 'NOT done'}, {games} games" + ("" if ok else ": " + "; ".join(why)) + (f"  ({', '.join(by[k])})" if k in by else ""))
    if a.readme:
        with open(a.readme) as f: text = f.read()
        cells = dict(rows)
        if a.section in EPISODES and "## Benchmarks" in text.splitlines():
            cells = published_rows(a.section, a.model, tasks, seeds, state, cells)
        text, added, written = put_column(text, a.section, a.model, a.column, cells, standard=a.standard)
        with open(a.readme, "w") as f: f.write(text)
        print(f"\n{a.readme}: column '{a.column}' {'added to' if added else 'updated in'} the table '{a.model}' of section '{a.section}': {len(written)} rows")
    return 0 if all(s[0] for s in state.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
