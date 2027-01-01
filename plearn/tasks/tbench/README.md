# Terminal-Bench 2.1

The [published results](../../../docs/results.md#terminal-bench-21) use 89 tasks across seeds 0–4. The public evaluation script supports a 65-task subset, with its own output tag and denominator. An aggregate over these 65 tasks cannot reproduce the published score.

## Offline scoring

The scorer reads verifier grades only. It never executes commands from the logs and requires neither Docker nor a GPU. Supply five distinct files for one method, in order from seed 0 through seed 4.

```bash
python -m plearn.tasks.tbench.score seed{0,1,2,3,4}.jsonl.gz
```

Use `--subset` for results produced by this release. Each JSONL or gzip-compressed JSONL row needs `task`, `release`, `verifier_status`, `reward`, `correct` and `success`. The scorer checks that every seed has the same task names, verifies the task count and rejects duplicate tasks, missing or conflicting grades, timeouts and rows awaiting review. It checks method and seed tags when recorded. With untagged files, the caller is responsible for the method and seed order. In 89-task mode it checks consistency across files, not membership against an independent roster.

## Public subset

Use a dedicated Linux Docker host with storage for the task images. Keep personal credentials and private mounts out of the task environments. Point `PL_TBENCH_DIR` at a local checkout matching the release recorded in [data/tasks.json](data/tasks.json). The preparation command checks the commit and task metadata locally. Use a concurrency limit that fits the available CPU, memory and local disk.

```bash
python -m plearn.tasks.tbench.prepare
DRY=1 METHOD=rlvb BENCH=tbench scripts/eval_qwen38_27b.sh
```

After verifying the plan and preparing the listed images, remove `DRY=1` to run. `PL_TBENCH_CONTAINERS` defaults to 16. `METHOD=base` uses an action line. `METHOD=belief` and `METHOD=rlvb` also use a belief line. Each task has an independent time budget, a limit of 150 command blocks and a final submission. The task's verifier assigns reward 0 or 1. A voluntary submission that fails this check counts as premature. A forced submission is excluded from that measure.
