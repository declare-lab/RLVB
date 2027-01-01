<div align="center">
<h1>RLVB: Reinforcement Learning with Verifiable Beliefs</h1>

<a href="https://declare-lab.github.io/RLVB/"><img src="assets/rlvb_cover.gif" alt="A lazy agent answers while two cups are still possible. The simulator computes the exact posterior, RLVB rewards each action from it, and after training the agent commits once the evidence identifies the answer." width="100%"></a>
</div>

<div align="center">
<h2>Lazy Agents Answer Too Early: Reinforcement Learning with Verifiable Beliefs Teaches Them to Gather Evidence First</h2>
</div>
<div align="center">

[Richmond Sin Jing Xuan](https://richmondsin.github.io/)<sup>1*</sup>,
[Peilin Feng](https://peilin-ff.github.io/)<sup>1*</sup>,
[Wenbin Wang](https://wenbinwang12.github.io/)<sup>2</sup>,
[Soujanya Poria](https://soujanyaporia.github.io/)<sup>1</sup>

<sup>1</sup>[DeCLaRe Lab](https://declare-lab.github.io/), Nanyang Technological University &nbsp;&nbsp; <sup>2</sup>Independent &nbsp;&nbsp; <sup>*</sup>Equal contribution

[![Website](https://img.shields.io/badge/Website-RLVB-blue)](https://declare-lab.github.io/RLVB/)
[![arXiv](https://img.shields.io/badge/arXiv-2611.32884-b31b1b)](https://arxiv.org/abs/2611.32884)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/collections/richmondsin/rlvb)

</div>

An agent can name two plausible answers and still commit to one too soon. **Reinforcement Learning with Verifiable Beliefs (RLVB)** trains it to take another look when the evidence is ambiguous and answer when the evidence is sufficient.

During training, a simulator computes the exact posterior after each observation. It rewards the next action using that posterior. At test time, the agent decides from its own history without access to the posterior.

## 🧩 Benchmarks

RLVB trains on seven HiddenGames tasks and Mastermind. The first three benchmarks form the core suite of 32 tasks and 1,556 episodes per seed. The other four test how the policy transfers to new settings. AgentClinic uses the same 335 cases at both difficulty levels.

| Benchmark | Episodes per seed | What the agent does |
| --- | ---: | --- |
| HiddenGames | 756 | Uncover hidden goals, obstacles and object properties in seven games |
| Pro-Worlds | 300 | Explore 15 worlds through a small window and infer their rules |
| RoboQuest | 500 | Inspect a simulated kitchen to solve ten search and manipulation tasks |
| AgentClinic | 335 | Interview a patient and request tests or images across 215 MedQA and 120 NEJM cases |
| AgentClinic HARD | 335 | Diagnose the same cases with shorter MedQA replies and no NEJM choices |
| CodeARC | 1,044 | Probe an anonymous function and implement its behavior |
| AndroidWorld | 116 | Trace an assignment through the Desk app and complete it on an Android phone |
| Terminal-Bench 2.1 | 89 | Complete a terminal task and verify the result in its environment |

The [environments guide](docs/environments.md) covers each setting. Core tests default to 150 moves. Set `PL_TEST_MOVES=0` to use the original limits, including 35 moves on Pro-Worlds. The transfer benchmarks have their own budgets.

## 🧠 Method

At each turn, the agent states its current belief (`Possible: …`) and chooses an action (`ACTION: …`). During training, the simulator updates the exact posterior over hidden states after every observation. A teacher policy uses that posterior to score each candidate action, including the choice to answer.

- **RLVB** compares turns sampled from the same history and uses their relative scores in a clipped policy update. Only the action score enters the reward. The agent still writes the belief line.
- **RLVB (EM)** weights sampled turns by their scores and fits the weighted examples. Its reward includes both the belief and action terms.

At test time the agent sees only its observations and action history. On RoboQuest, for example, it describes its belief in free text because the set of possible states is open-ended.

The equations, the algorithm and the code map are in [plearn/method/README.md](plearn/method/README.md).

## 📊 Results

### Qwen3.8-27B

Mean success rate (%) across seeds. See [all results by task and seed](docs/results.md). **Base** acts without a belief line. **Base (w/ belief)** states a belief before each action. **RLVB** uses the same format after training with verifiable beliefs.

| Benchmark | Episodes/seed | Seeds | Base | Base (w/ belief) | RLVB |
| --- | ---: | ---: | ---: | ---: | ---: |
| HiddenGames | 756 | 3 | 72.0 | 72.0 | **75.1** |
| Pro-Worlds | 300 | 3 | 67.0 | 79.1 | **85.7** |
| RoboQuest | 500 | 3 | 66.9 | 65.9 | **70.8** |
| AgentClinic | 335 | 3 | 64.7 | 63.9 | **68.6** |
| AgentClinic HARD | 335 | 3 | 40.8 | 40.8 | **45.3** |
| CodeARC | 1,044 | 3 | 66.3 | 74.3 | **82.9** |
| AndroidWorld | 116 | 5 | 45.2 | 46.0 | **54.7** |
| Terminal-Bench 2.1 | 89 | 5 | 62.0 | 64.7 | **70.1** |

HiddenGames, Pro-Worlds and RoboQuest allow 150 moves. RoboQuest uses the simulator for 27B and the text version for 4B and 8B. CodeARC uses the anonymous function-writing task. AndroidWorld reports selected runs of the exploration variant (50–150 turns).

On Terminal-Bench 2.1, RLVB solved **312 of 445** task attempts, compared with 288 for Base with belief and 276 for Base. The [evaluation script](plearn/tasks/tbench/README.md) runs the full suite of 89 tasks.

Base also accepts commands embedded in a tool call or shell block after explanatory text. The belief-line methods use the stricter action format.

### 4B and 8B models

At standard move limits, RLVB improves on Base in all nine model and benchmark combinations. The mean gain over Base is **17.1 percentage points** for RLVB and **11.0 points** for RLVB (EM). Each table shows mean success rates (%) over seeds 0–2. Bold marks the highest score for each model and benchmark, including ties.

<details>
<summary>Standard move limits · HiddenGames, Pro-Worlds and RoboQuest</summary>

**Qwen3.5-4B**

| Method | HiddenGames | Pro-Worlds | RoboQuest |
| --- | ---: | ---: | ---: |
| Base | 25.9 | 21.7 | 40.5 |
| Base (w/ belief) | 38.1 | 23.9 | 41.3 |
| SFT (action-only) | 26.9 | 13.6 | 38.3 |
| PPO (action-only) | 22.9 | 11.6 | 12.6 |
| GRPO (action-only) | 32.5 | 15.1 | 36.9 |
| PPO (belief + action) | 40.6 | 29.1 | **57.1** |
| RLVB (EM) | 44.5 | 30.8 | 46.9 |
| RLVB | **48.5** | **32.1** | 54.0 |

**Qwen3-VL-4B-Thinking**

| Method | HiddenGames | Pro-Worlds | RoboQuest |
| --- | ---: | ---: | ---: |
| Base | 25.0 | 17.1 | 27.9 |
| Base (w/ belief) | 25.0 | 19.7 | 33.7 |
| SFT (action-only) | 30.6 | 19.4 | 34.5 |
| PPO (action-only) | 26.5 | 14.4 | 20.9 |
| GRPO (action-only) | 25.0 | 15.1 | 22.8 |
| PPO (belief + action) | 25.9 | 15.1 | 38.7 |
| RLVB (EM) | 32.9 | 23.1 | 42.6 |
| RLVB | **36.2** | **28.7** | **61.2** |

**Qwen3-VL-8B-Thinking**

| Method | HiddenGames | Pro-Worlds | RoboQuest |
| --- | ---: | ---: | ---: |
| Base | 23.0 | 13.9 | 35.5 |
| Base (w/ belief) | 23.9 | 20.4 | 39.8 |
| SFT (action-only) | 27.0 | 19.3 | 42.5 |
| PPO (action-only) | 24.1 | 17.0 | 40.7 |
| GRPO (action-only) | 22.9 | 14.4 | 35.1 |
| PPO (belief + action) | 26.4 | 16.9 | 51.4 |
| RLVB (EM) | 29.0 | **32.4** | 46.9 |
| RLVB | **31.1** | 29.9 | **62.7** |

</details>

<details>
<summary>150 moves · HiddenGames, Pro-Worlds and RoboQuest</summary>

| Model | Benchmark | Base (w/ belief) | PPO (belief + action) | DAgger, update 50 | RLVB |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | HiddenGames | 43.7 | 46.3 | 46.1 | **50.7** |
| Qwen3.5-4B | Pro-Worlds | 26.1 | 39.2 | 29.2 | **54.0** |
| Qwen3.5-4B | RoboQuest | 43.5 | 58.0 | 39.0 | **63.1** |
| Qwen3-VL-4B-Thinking | HiddenGames | 27.1 | 27.2 | 36.0 | **39.9** |
| Qwen3-VL-4B-Thinking | Pro-Worlds | 18.3 | 14.0 | 29.4 | **44.6** |
| Qwen3-VL-4B-Thinking | RoboQuest | 34.0 | 39.0 | 49.2 | **63.9** |
| Qwen3-VL-8B-Thinking | HiddenGames | 27.5 | 31.0 | 34.2 | **34.7** |
| Qwen3-VL-8B-Thinking | Pro-Worlds | 17.7 | 14.7 | 32.3 | **53.1** |
| Qwen3-VL-8B-Thinking | RoboQuest | 39.0 | 51.4 | 38.9 | **65.5** |

</details>

<details>
<summary>AgentClinic · standard and HARD</summary>

| Model | Benchmark | Base | Base (w/ belief) | PPO (belief + action) | DAgger | RLVB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | AgentClinic | 42.1 | 37.3 | **50.4** | 42.6 | 49.2 |
| Qwen3.5-4B | AgentClinic HARD | 22.9 | 18.5 | **35.3** | 25.6 | 30.0 |
| Qwen3-VL-4B-Thinking | AgentClinic | 42.0 | 43.5 | 38.2 | **52.7** | 47.6 |
| Qwen3-VL-4B-Thinking | AgentClinic HARD | 20.2 | 16.6 | 14.8 | **24.1** | **24.1** |
| Qwen3-VL-8B-Thinking | AgentClinic | 49.8 | 51.2 | 49.5 | **54.6** | 53.8 |
| Qwen3-VL-8B-Thinking | AgentClinic HARD | 25.6 | 26.8 | 29.9 | 32.6 | **33.5** |

</details>

## 🛠️ Installation

### Requirements

- Linux with NVIDIA GPUs. The tested environment: Python 3.12, PyTorch 2.13 (CUDA 13.0), transformers 5.17, vLLM 0.32 and
  peft 0.19.
- Attention: flash-attention 3 on Hopper GPUs. On A100 GPUs, install flash-attention 2 and set
  `PL_ATTN=flash_attention_2`.
- Node.js 22 or later for the Pro-Worlds engine (`node` on `PATH`, or `NODE_BIN`).
- A GPU with a Vulkan driver for the tabletop tasks (ManiSkill3, Vulkan / EGL).
- The RoboQuest runtime (RoboCasa simulator; `ROBOQUEST_RUNTIME`). You download the RoboCasa assets yourself.

The full steps are in [docs/install.md](docs/install.md).

### Install

```bash
git clone https://github.com/declare-lab/RLVB && cd RLVB
# install PyTorch and vLLM for your CUDA version first; then plearn from the checkout, editable (plearn reads its tasks,
# configs/ and benchmarks/ from the checkout), with the game simulators and ManiSkill3 for the tabletop tasks
pip install -e ".[games,tabletop,test]"
# RoboQuest: build its simulator runtime once (RoboCasa's kitchen assets: you download them)
(cd benchmarks/roboquest && scripts/bootstrap_simulator.sh --runtime ~/roboquest-runtime --assets download)
# in every new shell: sets ROBOQUEST_RUNTIME
source ~/roboquest-runtime/env.sh
# the base models: one folder per model under $PL_MODELS
export PL_MODELS=$HOME/models
hf download Qwen/Qwen3-VL-8B-Thinking --local-dir $PL_MODELS/Qwen3-VL-8B-Thinking
hf download Qwen/Qwen3-VL-4B-Thinking --local-dir $PL_MODELS/Qwen3-VL-4B-Thinking
hf download Qwen/Qwen3.5-4B           --local-dir $PL_MODELS/Qwen3.5-4B
hf download Qwen/Qwen3.8-27B          --local-dir "$PL_MODELS/Qwen3.8-27B"
```

### Check the installation

```bash
# the unit tests that need no GPU; each command ends with "OK" (some tests skip without a GPU, Node.js or PL_MODELS)
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests/method -t .
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests/tools -t .
# List task groups, including train_suite (8 tasks) and test_suite (32 tasks).
python -m plearn tasks --groups
# the Pro-Worlds engine is unchanged and its rule fixtures pass
(cd benchmarks/proworlds/games/expansion-6.1 && sha256sum -c SHA256SUMS && node test.mjs --fixtures)
# a training script with DRY=1: prints the training command and the test commands, runs nothing
DRY=1 scripts/pl_qwen3vl_8b_thinking.sh
```

## 🧑‍💻 Usage

### Qwen3.8-27B

`DRY=1` prints the commands. Remove it after checking the model and GPU paths.

```bash
# Train RLVB for 50 updates. Add RUN_EVAL=1 to evaluate the resulting adapter.
DRY=1 PL_GPUS=0,1,2,3 scripts/train_rlvb_qwen38_27b.sh

# Compare all three methods on Pro-Worlds.
for method in base belief rlvb; do
  DRY=1 METHOD="$method" BENCH=proworlds EVAL_GPUS=0 scripts/eval_qwen38_27b.sh
done
```

The evaluation launcher uses the registered base model for `base` and `belief`. For `rlvb` it loads the released merged model unless you supply your own weights. Set `BENCH` to `all` for the three core benchmarks or choose `hidden_games`, `proworlds`, `roboquest`, `agentclinic`, `agentclinic_hard`, `codearc`, `androidworld` or `tbench`. See [evaluation setup](docs/evaluation.md) for the simulator, data, phone and container requirements.

### 4B and 8B training

The smaller training scripts run 50 updates with rank-16 LoRA and then evaluate `adapter_50` on the core suite for seeds 0–2. Use `SKIP_TESTS=1` to train only. The Qwen3.5-4B standard-limit result uses update 25.

#### RLVB (EM)

```bash
# RLVB (EM) with Qwen3-VL-8B-Thinking on GPUs 0-3 (the run file configs/train/suite_qwen3vl_8b_thinking.yaml),
# then the tests of adapter_50
PL_GPUS=0,1,2,3 scripts/pl_qwen3vl_8b_thinking.sh
# continue a stopped run from the end of update 25
python -m plearn train --config suite_qwen3vl_8b_thinking --resume_step 25
```

#### RLVB

```bash
# RLVB as in the tables: no belief score (the belief line stays in the turn), on GPUs 0-3, then the tests.
# Qwen3-VL-8B-Thinking and Qwen3-VL-4B-Thinking: the pooled sample set (phase_set 1200, set_keep 800), tests of adapter_50
PL_GPUS=0,1,2,3 scripts/ablation_scripts/pool_nobelief_qwen3vl_8b_thinking.sh
PL_GPUS=0,1,2,3 scripts/ablation_scripts/pool_nobelief_qwen3vl_4b_thinking.sh
# Qwen3.5-4B standard limits, phase 5 (phase_set 240, set_keep 160), no length term, update 25
PL_GPUS=0,1,2,3 SKIP_TESTS=1 scripts/ablation_scripts/phase5_nobelief_nolen_qwen35_4b.sh
PL_TEST_MOVES=0 ADAPTER=runs/phase5_nobelief_nolen_qwen35_4b/queue-phase5_nobelief_nolen_qwen35_4b/adapter_25 scripts/eval_qwen35_4b.sh
# Separate Qwen3.5-4B recipe for 150 moves, update 50
PL_GPUS=0,1,2,3 scripts/ablation_scripts/phase5_nobelief_trow_stall_qwen35_4b.sh
```

### Test a model

```bash
# a released model on test_suite, seed 0, one GPU; TURN=two_line (the default): the belief line and the action line
MODEL_REPO=richmondsin/Qwen3-VL-8B-Thinking-RLVB SEEDS=0 EVAL_GPUS=0 scripts/eval_qwen3vl_8b_thinking.sh
# your own adapter, at the seeds 0, 1 and 2
ADAPTER=runs/suite_qwen3vl_8b_thinking/queue-suite_qwen3vl_8b_thinking/adapter_50 scripts/eval_qwen3vl_8b_thinking.sh
# the base model with the belief line ("Base (w/ belief)"), and with the action line only ("Base", TURN=one_line)
scripts/eval_qwen3vl_8b_thinking.sh
TURN=one_line scripts/eval_qwen3vl_8b_thinking.sh
# Choose just one benchmark. The reported Pro-Worlds tests use the standard board.
BENCH=proworlds scripts/eval_qwen3vl_8b_thinking.sh
```

All settings and variables of the tests are in [docs/evaluation.md](docs/evaluation.md). The training settings are in
[docs/training.md](docs/training.md).

### What a run saves

| Path | Contents |
|---|---|
| `$PL_RUNS/<run>/queue-<run>/adapter_<k>` | the LoRA adapter after update k (25 and 50) |
| `$PL_RUNS/<run>/logs/` | the logs of the learner and the actor |
| `$PL_RUNS/<run>/case-<run>/` | the rollouts and the evaluations of the training |
| `$PL_RUNS/<run>/config-<run>.json` | the run's settings and command lines |
| `$PL_RUNS/eval/<tag>...-seed<k>/results.json` | the metrics of each task and of each group, pooled over its episodes |
| `$PL_RUNS/eval/<tag>...-seed<k>/<task>.jsonl` | one row per episode, with its turns |

`PL_RUNS` defaults to `runs`. Resume an unchanged setup in the same folder. Give a new protocol or checkpoint a distinct `TAG`. [AndroidWorld](benchmarks/androidworld_exploration/README.md) has its own output layout.

## 📦 Released models

The Hugging Face collection contains the models with their adapters merged into the base weights. The move limits below apply to HiddenGames, Pro-Worlds and RoboQuest.

| Base model | RLVB | RLVB (EM) |
| --- | --- | --- |
| Qwen3-VL-4B-Thinking | [RLVB](https://huggingface.co/richmondsin/Qwen3-VL-4B-Thinking-RLVB) (standard limits and 150 moves) | [RLVB (EM)](https://huggingface.co/richmondsin/Qwen3-VL-4B-Thinking-RLVB-EM) (standard limits) |
| Qwen3-VL-8B-Thinking | [RLVB](https://huggingface.co/richmondsin/Qwen3-VL-8B-Thinking-RLVB) (standard limits and 150 moves) | [RLVB (EM)](https://huggingface.co/richmondsin/Qwen3-VL-8B-Thinking-RLVB-EM) (standard limits) |
| Qwen3.5-4B | [RLVB](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB-Standard-Move-Limits) (standard limits)<br>[RLVB](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB) (150 moves) | [RLVB (EM)](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB-EM) (standard limits) |
| Qwen3.8-27B | [RLVB](https://huggingface.co/richmondsin/Qwen3.8-27B-RLVB) (150 moves) | — |

Each Qwen3-VL model uses one RLVB checkpoint for both limits. Qwen3.5-4B uses update 25 at standard limits and update 50 at 150 moves. Set `MODEL_REPO` to the Hugging Face repository ID, as in [Test a model](#test-a-model).

## 📏 Scoring

Each seed’s success rate is the share of episodes solved. We pool all episodes within a benchmark for that seed, then average the seed rates. AndroidWorld and Terminal-Bench 2.1 use seeds 0–4. The other results use seeds 0–2.

For the core suite, `errors` counts infrastructure failures. A complete seed has zero errors. Where the task supports it, `premature` counts answers given before the evidence identifies a solution.

`python tools/results_cells.py --group test_suite/hidden_games runs/eval/example-seed{0,1,2}` formats the HiddenGames scores. See [the evaluation guide](docs/evaluation.md#result-cells) for other tables.

## 📁 Repository layout

```text
plearn/api/              task registry, episode contract and turn parsing
plearn/tasks/            environments, teachers and evaluation protocols
plearn/method/           RLVB and RLVB (EM) training
plearn/models/           model registry, image serving and sampling
plearn/evaluator.py      evaluation and resumption
plearn/train.py          training launcher
configs/                 model definitions and training recipes
scripts/                 training, evaluation and dataset preparation
benchmarks/              AndroidWorld and vendored environment code
tools/                   model merging and result summaries
tests/                   unit and integration tests
docs/                    installation, evaluation, training and results
```

## 📝 Citation

```bibtex
@misc{rlvb2026,
  title  = {Lazy Agents Answer Too Early: Reinforcement Learning with Verifiable Beliefs Teaches Them to Gather Evidence First},
  author = {{Richmond Sin Jing Xuan} and Peilin Feng and Wenbin Wang and Soujanya Poria},
  year   = {2026},
  eprint = {2611.32884},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url    = {https://arxiv.org/abs/2611.32884}
}
```

## 📜 License

MIT ([LICENSE](LICENSE)). The vendored RoboQuest, VAGEN and TextArena code retains its MIT licenses. See the [AgentClinic license](plearn/tasks/agentclinic/data/LICENSE.AgentClinic.txt) and [CodeARC notice](plearn/tasks/codearc/data/NOTICE) for the additional benchmarks. Downloaded datasets, images and applications retain their respective licenses.

## 🙏 Acknowledgements

We build on [vLLM](https://github.com/vllm-project/vllm) (serving). Some settings of the trainer follow
[verl](https://github.com/verl-project/verl). The environments use code from [VAGEN](https://github.com/mll-lab-nu/VAGEN) and
RAGEN (FrozenLake, Sokoban), [TextArena](https://github.com/TextArena/TextArena) (the training-only task),
[POPGym Arcade](https://pypi.org/project/popgym-arcade/) (MineSweeper), [MiniGrid](https://github.com/Farama-Foundation/Minigrid)
(KeyCorridor), [ManiSkill](https://github.com/mani-skill/ManiSkill) (the tabletop scene) and [RoboCasa](https://github.com/robocasa/robocasa)
(the RoboQuest assets, which you download yourself).

The transfer experiments also build on [AgentClinic](https://github.com/SamuelSchmidgall/AgentClinic), [CodeARC](https://github.com/Anjiang-Wei/CodeARC), [AndroidWorld](https://github.com/google-research/android_world) and [Terminal-Bench](https://www.tbench.ai/).
