"""Verify native grades, full-credit counts and action histories without a model."""
import argparse
import gzip
import json
from pathlib import Path
from android import score_file, verify_seen
from metrics import aggregate, summary, by_seed, full_tests
from study import ORDER, METHODS, read, inventory, planned, sha, exp, digest, fingerprint
from phone.response import parsed, prompt, remembered
import think


def verify_log(row):
    m, s, key = row["method"], row["study_seed"], row["case"]
    assert all(row[k] == v for k, v in planned(s, key).items())
    assert len(row["trajectory"]) == row["turns"] <= row["budget"]
    assert row["turns"] > 0 and 0 <= row["score"] <= 1
    last = None
    history, views = [], []
    invalid = tokens = cuts = answer_cuts = beliefs = 0
    for i, step in enumerate(row["trajectory"]):
        assert i == step["i"]
        user = prompt(row["goal"], history, step["ui"], m, last, row["budget"])
        assert digest(user.encode()) == step["user"]
        decision = parsed(step["reply"], step["n"])
        assert decision == step["action"]
        last = step["executed"]
        if decision != last:
            assert last["invalid"].startswith("environment:") and last["action"] == decision["action"]
        history.append(remembered(i, step["view"], last))
        views.append(step["view"])
        invalid += bool(last["invalid"])
        beliefs += bool(last["belief"])
        tokens += step["thinking"]["tokens"]
        cuts += think.verify(step)
        answer_cuts += step["finish"] == "length"
    assert fingerprint(history) == row["hist"]
    verify_seen(row, views)
    assert (invalid, beliefs, tokens, cuts, answer_cuts) == (
        row["invalid"], row["beliefs"], row["thinking_tokens"], row["thinking_cuts"], row["cuts"])
    if row["stop"] == "limit":
        assert row["score"] == 0 and row["turns"] == row["budget"]
    else:
        assert last["action"] == dict(action_type="status", goal_status=row["stop"])
    assert row["premature"] == (row["score"] < 1 and row["stop"] == "complete"
                               and row["turns"] < row["budget"])


def load(root, logs=False):
    rows = {}
    if logs:
        for p in sorted(root.glob("*/androidworld_exploration.jsonl.gz")):
            with gzip.open(p, "rt", encoding="utf8") as stream:
                for line in stream:
                    row = json.loads(line)
                    verify_log(row)
                    key = row["method"], row["study_seed"], row["case"]
                    assert key not in rows
                    del row["trajectory"]
                    rows[key] = row
    else:
        for m in METHODS:
            folder = root / m
            program = read(folder / "config.json")["program"]
            for p in folder.glob("seed-*/*/attempt-*/scored.json"):
                row = score_file(p, program)
                key = m, row["study_seed"], row["case"]
                assert m == row["method"] and key not in rows
                rows[key] = row
    assert set(rows) == {(m, s, k) for m in METHODS for s in ORDER for k in inventory(s)}
    for s in ORDER:
        for k in inventory(s):
            group = [rows[m, s, k] for m in METHODS]
            for field in ("goal", "seed", "order_hash", "page_ids", "budget"):
                assert all(v[field] == group[0][field] for v in group)
            assert len({v["exploration"]["desk"] for v in group}) == 1
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--logs", action="store_true", help="Read standardized compressed logs")
    parser.add_argument("--grouped-tests", action="store_true", help="Compute paired group tests for a fixed prospective cohort")
    args = parser.parse_args()
    rows = load(args.root, args.logs)
    result = dict(per_seed={s: summary(by_seed(rows, s))["matched"] for s in sorted(ORDER)},
                  total={m: aggregate([v for (name, s, k), v in rows.items() if name == m]) for m in METHODS})
    if args.grouped_tests:
        result["tests"] = full_tests(rows, inventory(), sorted(ORDER), exp.FAMILIES)
    print(json.dumps(result, indent=2, sort_keys=True))
