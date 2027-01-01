# Training

RLVB and RLVB (EM) train on `train_suite`, the training split of seven HiddenGames tasks plus Mastermind. Both use rank-16 LoRA with alpha 32. Their teacher calculates a posterior over hidden states at each step. [Method details](../plearn/method/README.md) explain how the scores become training weights.

## RLVB

The reported policy writes a belief before each action. Only the teacher's action score enters the reward. The learner compares candidates at the same history and clips updates against the phase prior. The internal flag `update: grpo` selects this optimizer. The GRPO (action-only) baseline in the tables instead uses the episode outcome.

| Model | Training script | Checkpoint |
| --- | --- | --- |
| Qwen3.8-27B | [train_rlvb_qwen38_27b.sh](../scripts/train_rlvb_qwen38_27b.sh) | 50 |
| Qwen3-VL-8B-Thinking | [pool_nobelief_qwen3vl_8b_thinking.sh](../scripts/ablation_scripts/pool_nobelief_qwen3vl_8b_thinking.sh) | 50 |
| Qwen3-VL-4B-Thinking | [pool_nobelief_qwen3vl_4b_thinking.sh](../scripts/ablation_scripts/pool_nobelief_qwen3vl_4b_thinking.sh) | 50 |
| Qwen3.5-4B, standard limits | [phase5_nobelief_nolen_qwen35_4b.sh](../scripts/ablation_scripts/phase5_nobelief_nolen_qwen35_4b.sh) | 25 |
| Qwen3.5-4B, 150 moves | [phase5_nobelief_trow_stall_qwen35_4b.sh](../scripts/ablation_scripts/phase5_nobelief_trow_stall_qwen35_4b.sh) | 50 |

The older filenames use `nobelief` for removal of the belief **score**. The distinct `nobeliefline` ablation removes the belief **line**. The `grpo_posterior_*` scripts retain the auxiliary belief reward for experiments. See the [ablation index](../scripts/ablation_scripts/README.md).

### Qwen3.8-27B

The [27B configuration](../configs/train/rlvb_qwen38_27b.yaml) runs 50 updates, regenerating samples every five updates. It uses 240 histories per phase, retains 160, caps thinking at 8,192 tokens and sets the length reward and presence penalty to zero. The original training used four GPUs on each of two hosts. This launcher colocates actors and learners on one host with four GPUs by default. It preserves the learning settings, but hardware and sampling can affect the exact trajectory.

```bash
export QWEN38_27B_PATH="$PL_MODELS/Qwen3.8-27B"
export PL_GPUS=0,1,2,3
DRY=1 RUN_EVAL=1 scripts/train_rlvb_qwen38_27b.sh
python -m plearn train --config rlvb_qwen38_27b --dry_run
scripts/train_rlvb_qwen38_27b.sh
```

The first two commands after the exports print the planned runs and the resolved trainer arguments. The last starts training. Add `RUN_EVAL=1` to run the three core benchmarks on the final adapter after training. Set `EVAL_GPUS` and `RQ_GPU` for model serving and RoboQuest rendering. To continue from update 25, use `python -m plearn train --config rlvb_qwen38_27b --resume_step 25` with the original run directory.

### 4B and 8B

```bash
PL_GPUS=0,1,2,3 scripts/ablation_scripts/pool_nobelief_qwen3vl_8b_thinking.sh
PL_GPUS=0,1,2,3 SKIP_TESTS=1 scripts/ablation_scripts/phase5_nobelief_nolen_qwen35_4b.sh
# Separate Qwen3.5-4B recipe for 150 moves, update 50
PL_GPUS=0,1,2,3 scripts/ablation_scripts/phase5_nobelief_trow_stall_qwen35_4b.sh
```

The smaller-model launchers evaluate update 50 by default. Set `SKIP_TESTS=1` to train only. Use `PL_TEST_MOVES=0` and the appropriate checkpoint for [standard-limit evaluation](evaluation.md).

## RLVB (EM)

The E-step weights turns by the teacher's action and belief scores. The M-step fits the weighted turns. Use `scripts/pl_<model>.sh` for `qwen3vl_8b_thinking`, `qwen3vl_4b_thinking` or `qwen35_4b`. These recipes use `suite_<model>.yaml`, with `suite_qwen35_4b_presence_8k.yaml` for Qwen3.5-4B.

```bash
DRY=1 scripts/pl_qwen3vl_8b_thinking.sh
PL_GPUS=0,1,2,3 scripts/pl_qwen3vl_8b_thinking.sh
```

## Outputs

The launcher saves adapters under `$PL_RUNS/<run>/queue-<run>/adapter_<k>`. `PL_RUNS` defaults to `runs`. Keep the training directory and optimizer state for resumption. The released Hugging Face checkpoints merge the adapters into their base models. Use `python tools/full_model.py merge --help` for a local merge.

Logging to Weights & Biases is optional. Set `WANDB_PROJECT` and `WANDB_ENTITY` to enable it, and authenticate outside the repository.
