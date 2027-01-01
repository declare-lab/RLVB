# Evaluation

Run these commands from the repository root after [installation](install.md). The [results tables](results.md) give the episode counts and scores for each seed.

## Qwen3.8-27B

```bash
export QWEN38_27B_PATH="$PL_MODELS/Qwen3.8-27B"
for method in base belief rlvb; do
  DRY=1 METHOD="$method" BENCH=proworlds EVAL_GPUS=0 scripts/eval_qwen38_27b.sh
done
```

Remove `DRY=1` to run. `METHOD=base` uses the base weights and an action line. `METHOD=belief` uses the same weights and adds a belief line. `METHOD=rlvb` keeps the belief and action lines and loads `richmondsin/Qwen3.8-27B-RLVB`. Set `RLVB_27B_PATH` to a local merged model to avoid downloading it. The default without a method or weights is Base (w/ belief).

| `BENCH` | Episodes per seed | Seeds | Requirements |
| --- | ---: | --- | --- |
| `all` | 1,556 | 0–2 | All three core benchmarks below |
| `hidden_games` | 756 | 0–2 | Game packages and a Vulkan renderer |
| `proworlds` | 300 | 0–2 | Node.js 22 or newer, standard board |
| `roboquest` | 500 | 0–2 | [RoboQuest runtime](install.md#roboquest) with assets and a rendering GPU |
| `agentclinic` | 335 | 0–2 | [Case files, NEJM images and side model](../plearn/tasks/agentclinic/README.md#run) |
| `agentclinic_hard` | 335 | 0–2 | Same cases and server with [HARD prompts](../plearn/tasks/agentclinic/README.md#agentclinic-hard) |
| `codearc` | 1,044 | 0–2 | [Anonymous functions and isolated execution](../plearn/tasks/codearc/README.md) |
| `androidworld` | 116 | 0–4 | [Exploration variant](../benchmarks/androidworld_exploration/README.md), KVM phone, local full weights |
| `tbench` | 89 | 0–4 | [Terminal-Bench 2.1](../plearn/tasks/tbench/README.md) and a dedicated Docker host |

`BENCH=all` selects the core suite only. Each other setting runs independently.

### RoboQuest

27B uses the simulator with the full image history, up to four images per observation, two simulator bridges and a 604-image limit. For example, with GPU 0 serving the model and GPU 1 rendering the kitchen, run

```bash
source ~/roboquest-runtime/env.sh
METHOD=rlvb BENCH=roboquest EVAL_GPUS=0 RQ_GPU=1 scripts/eval_qwen38_27b.sh
```

The 4B and 8B results use the text version. `RQ_VERSION=text` selects that mode on 27B for a separate experiment.

### AndroidWorld

Follow the [phone setup](../benchmarks/androidworld_exploration/README.md) first. The AndroidWorld launcher requires the corresponding local model directory in `QWEN38_27B_PATH` or `RLVB_27B_PATH`. It records the current screen pair and action history, uses temperature 0, a 65,536-token context and a fixed generation seed of 1. Seeds 0–4 vary the assignment and task state. The selected results use a 50–150 turn limit, depending on the task.

```bash
export RLVB_27B_PATH="$PL_MODELS/Qwen3.8-27B-RLVB"
METHOD=rlvb BENCH=androidworld AW_SLOT=0 EVAL_GPUS=0 scripts/eval_qwen38_27b.sh
```

## 4B and 8B models

Use `scripts/eval_qwen35_4b.sh`, `scripts/eval_qwen3vl_4b_thinking.sh` or `scripts/eval_qwen3vl_8b_thinking.sh`. These scripts support the core suite and both AgentClinic settings. Choose the turn format and checkpoint directly.

```bash
eval_script=scripts/eval_qwen3vl_8b_thinking.sh
TURN=one_line "$eval_script"                                              # Base
TURN=two_line "$eval_script"                                              # Base (w/ belief)
MODEL_REPO=richmondsin/Qwen3-VL-8B-Thinking-RLVB "$eval_script"           # RLVB
MODEL_REPO=richmondsin/Qwen3-VL-8B-Thinking-RLVB-EM "$eval_script"        # RLVB (EM)
PL_TEST_MOVES=0 MODEL_REPO=richmondsin/Qwen3.5-4B-RLVB-Standard-Move-Limits \
  TAG=q35-standard scripts/eval_qwen35_4b.sh
```

The Qwen3.5-4B standard-limit checkpoint is update 25. The 150-move checkpoint is update 50. Use `TURN=vbppo` only with the PPO (belief + action) baseline.

## Protocol and run folders

- **Budget.** The core suite defaults to 150 moves. `PL_TEST_MOVES=0` restores the original limits, including 35 moves for the standard Pro-Worlds board. `PROWORLDS_BOARD=extended` changes the board itself. Keep the default board for the reported comparisons. Leave `PL_TEST_MOVES` unset for the transfer benchmarks.
- **Generation.** The thinking limit is 8,192 tokens. Except for AndroidWorld, the scripts set temperature 1.0 and use the evaluation seed as `PL_VLLM_SEED`. The presence penalty is 0 for 27B and 1.5 for the smaller models. The default context is 163,840 tokens, or 81,920 for AgentClinic.
- **Weights.** For a local adapter, set `ADAPTER` to its folder and use the matching base model. `MODEL_REPO` selects a full checkpoint by path or Hugging Face ID. Keep the two separate. AndroidWorld requires merged weights.
- **Resources.** `EVAL_GPUS` selects the model devices, default `0`. `SEEDS="0 1 2"` selects a subset of seeds. `DRY=1` previews the assignment. `PL_SAVE_THOUGHTS=0` omits saved thought text in the general evaluator.
- **Resume.** The general evaluator writes `results.json` and a JSONL file per task under `$PL_RUNS/eval/`. Restart with the same settings to resume. Use a new `TAG` for a new budget, model, prompt or checkpoint to avoid mixing rows. AndroidWorld uses `AW_OUT`.

## Checks

```bash
python -m plearn tasks --groups
python -m plearn show test_suite
python -m plearn show agentclinic_hard
python -m plearn eval --help
```

Check the number of unique grades and the error count before averaging. Missing verifier rewards are ungraded. An early answer has a benchmark-specific meaning, detailed in [Environments](environments.md). Pool episodes within each benchmark and seed, then take the mean across seeds. `tools/results_cells.py` formats three core seed folders. AndroidWorld and Terminal-Bench have their own offline scoring tools.

## Result cells

`tools/results_cells.py` builds Markdown columns from `results.json` files. Use `--tasks` for a list of task keys and `--group` for a registered suite.

Use `--section` with the benchmark name, `--model` with the model name, and `--column` with the table header. With `--readme`, the updater checks the seed and episode counts before editing a release table. Add `--standard` to target the standard-budget table. Keep standard and HARD AgentClinic results in separate folders. Use the scoring guides for benchmarks with dedicated verifiers.
