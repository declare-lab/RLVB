# Terminal-Bench 2.1

The evaluation runs the full [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1) suite of 89 tasks. The [published results](../../../docs/results.md#terminal-bench-21) use seeds 0–4, which gives 445 task attempts per method.

## Run the evaluation

Use a dedicated Linux Docker host with network access and storage for the 89 task images. Keep personal credentials and private mounts out of the task environments. A C compiler with a static libc builds a small helper at the first container start.

```bash
python -m plearn.tasks.tbench.prepare --fetch   # the tasks at the pinned commit, and uv for the tests
python -m plearn.tasks.tbench.check             # optional: each task's own solution must pass its tests
METHOD=base BENCH=tbench scripts/eval_qwen38_27b.sh
METHOD=belief BENCH=tbench scripts/eval_qwen38_27b.sh
METHOD=rlvb BENCH=tbench ADAPTER=richmondsin/Qwen3.8-27B-RLVB ADAPTER_SUBDIR=adapter \
  scripts/eval_qwen38_27b.sh
```

Add `DRY=1` to preview a run. `SEEDS` defaults to `0 1 2 3 4`. The tasks go to `~/.cache/plearn/terminal-bench-2-1`, or to `PL_TBENCH_DIR`. [data/tasks.json](data/tasks.json) records the release, the commit and the settings of each task. `PL_TBENCH_CONTAINERS` sets how many containers run at once and defaults to 16. Choose a number that fits the available CPU, memory and local disk.

The published RLVB scores load the adapter on top of the base model, as in the command above. Without `ADAPTER`, `METHOD=rlvb` loads the merged model.

## Protocol

`METHOD=base` uses an action line. `METHOD=belief` and `METHOD=rlvb` also use a belief line. Each task has its own time budget for commands, a limit of 150 command blocks and a final submission. The task's verifier assigns reward 0 or 1. A voluntary submission that fails this check counts as premature. A forced submission is excluded from that measure.

A reward counts only if the verifier ends in time and leaves a readable grade. Other results are ungraded and marked for review.

For Base, a reply that calls a command as a tool call or in a shell block after some text is also read as a command. The belief-line methods do not have this extra rule.

[docker/docker.sh](docker/docker.sh) passes every call on to Docker and repairs faults of the test setup in the same way for every method. It does not change the test files, time limits or memory limits.

## Offline scoring

Supply the five verifier grade files for one method in seed order (0–4). The scorer checks task coverage against [the 89-task index](data/tasks.json), rejects duplicate or inconsistent grades, and checks seed and method tags when present. It needs no GPU, Docker or API key.

```bash
python -m plearn.tasks.tbench.score seed{0,1,2,3,4}.jsonl.gz
```

For new JSONL or gzip-compressed JSONL files, every row must have `task`, `release`, `verifier_status` set to `ok`, and matching binary `reward`, `correct` and `success`. For untagged files, the caller supplies the method grouping and seed order.

For the original published gzip files only, add `--published base`, `--published belief` or `--published rlvb`. This verifies each file against its [SHA-256 checksum](published.py) before reading grades. The 257 Base (w/ belief) rows and one RLVB row without a recorded verifier status have matching binary grades. The scorer reports their count. Any explicit error, timeout, review flag or conflicting grade still fails validation.
