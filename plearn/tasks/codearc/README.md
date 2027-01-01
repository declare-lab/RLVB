# CodeARC

The Qwen3.8-27B experiment uses the anonymous function-writing task. The agent probes a hidden Python function, checks a candidate and submits an implementation. Each of the 1,044 items has a budget of 150 calls, ten checks and 162 turns. Up to ten calls fit into one action. A correct function matches both the observed examples and the held-out tests. The first and second halves contain 522 distinct items each.

## Prepare the items

Run from the repository root. [NOTICE](data/NOTICE) lists the source datasets and revisions. The download step verifies both files against the pinned versions.

```bash
python scripts/prepare_benchmark_data.py codearc
python scripts/prepare_benchmark_data.py codearc --check
```

Preparation and evaluation execute Python code. Use a disposable, isolated environment with no user secrets, unnecessary network access or private mounts. Make local weights and data available there. The Python checks and process limits alone do not isolate the host.

```bash
dir=plearn/tasks/codearc/data
python -m plearn.tasks.codearc.prepare_write \
  --problems "$dir/problems.jsonl" \
  --invocations "$dir/invocations.jsonl" \
  --type anonymous --workers 8 \
  --out "$dir/codearc_write_anon.jsonl.gz"
```

The builder checks for unstable outputs, timeouts and invalid inputs. Inspect the adjacent build log if the count differs. The loader requires 1,044 unique problem IDs before splitting the data. The small hand-written fixtures are for offline tests only.

## Evaluate

```bash
METHOD=rlvb BENCH=codearc scripts/eval_qwen38_27b.sh
```

Run the same command with `METHOD=base` and `METHOD=belief` for the baselines. The launcher selects `codearc_write_anon_p1` and `codearc_write_anon_p2` together. Seeds default to 0–2. Pool both halves before computing each seed's success rate. Use a distinct `TAG` for each custom checkpoint. The launcher keeps a turn journal alongside each run for recovery.

[write_env.py](write_env.py) defines the action parser and grading rules. [The tests](../../../tests/tasks/test_codearc_write.py) cover call parsing, code blocks, grading and resumption.
