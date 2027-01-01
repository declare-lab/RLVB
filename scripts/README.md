# Launchers

Use the [installation guide](../docs/install.md) from the repository root. `DRY=1` prints a training or evaluation plan before loading the model.

## Evaluation

| Model | Script | Benchmarks |
| --- | --- | --- |
| Qwen3.8-27B | [eval_qwen38_27b.sh](eval_qwen38_27b.sh) | Core suite, AgentClinic and HARD, CodeARC, AndroidWorld and Terminal-Bench 2.1 (89 tasks) |
| Qwen3-VL-8B-Thinking | [eval_qwen3vl_8b_thinking.sh](eval_qwen3vl_8b_thinking.sh) | Core suite, AgentClinic and HARD |
| Qwen3-VL-4B-Thinking | [eval_qwen3vl_4b_thinking.sh](eval_qwen3vl_4b_thinking.sh) | Core suite, AgentClinic and HARD |
| Qwen3.5-4B | [eval_qwen35_4b.sh](eval_qwen35_4b.sh) | Core suite, AgentClinic and HARD |

The core suite (`BENCH=all`) includes HiddenGames, Pro-Worlds and RoboQuest. See [evaluation](../docs/evaluation.md) for method selection, all benchmark IDs, seeds and restart settings.

```bash
DRY=1 METHOD=rlvb BENCH=proworlds scripts/eval_qwen38_27b.sh
DRY=1 SEEDS=0 BENCH=agentclinic_hard MODEL_REPO=richmondsin/Qwen3.5-4B-RLVB scripts/eval_qwen35_4b.sh
```

- [prepare_benchmark_data.py](prepare_benchmark_data.py) fetches and verifies pinned files for [AgentClinic](../plearn/tasks/agentclinic/README.md) or [CodeARC](../plearn/tasks/codearc/README.md). Use `--check` to verify local copies.
- [androidworld_phone.sh](androidworld_phone.sh) manages a local phone on the KVM host. [eval_androidworld_exploration.sh](eval_androidworld_exploration.sh) runs the exploration variant and is also available via `BENCH=androidworld`. See [phone setup](../benchmarks/androidworld_exploration/README.md).
- [Terminal-Bench](../plearn/tasks/tbench/README.md) includes offline scoring for the five saved seed files.

## Training

- **RLVB** uses [train_rlvb_qwen38_27b.sh](train_rlvb_qwen38_27b.sh) for 27B, `ablation_scripts/pool_nobelief_qwen3vl_*` for the two VL sizes and two Qwen3.5-4B recipes. Use [update 25](ablation_scripts/phase5_nobelief_nolen_qwen35_4b.sh) for standard limits and [update 50](ablation_scripts/phase5_nobelief_trow_stall_qwen35_4b.sh) for 150 moves.
- **RLVB (EM)** uses the `pl_*` launchers for 4B and 8B.
- The `grpo_posterior_*` experiments add a belief score. See the [training recipes](../docs/training.md) and [ablation index](ablation_scripts/README.md).

```bash
DRY=1 RUN_EVAL=1 scripts/train_rlvb_qwen38_27b.sh
DRY=1 scripts/ablation_scripts/pool_nobelief_qwen3vl_8b_thinking.sh
DRY=1 scripts/pl_qwen3vl_8b_thinking.sh
```
