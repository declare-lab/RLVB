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

[Benchmark results](#qwen38-27b) · [Explore an episode](https://declare-lab.github.io/RLVB/?case=tabletop_cups&m=rlvb_grpo&s=0#cases) · [Released models](https://huggingface.co/collections/richmondsin/rlvb)

## 🧩 Benchmarks

The training suite contains seven HiddenGames tasks and Mastermind. The core test suite in this repository covers 32 tasks and 1,556 episodes per seed.

| Benchmark | Tasks | Episodes/seed | What the agent needs to discover |
| --- | ---: | ---: | --- |
| HiddenGames | 7 | 756 | Hidden goals, obstacles and object properties from partial observations |
| Pro-Worlds | 15 | 300 | The layout and rules of a world seen through a small window |
| RoboQuest | 10 | 500 | Object locations, labels and other clues in a simulated kitchen |

The [environments guide](docs/environments.md) describes the tasks. The evaluation scripts default to 150 moves. Set `PL_TEST_MOVES=0` to use each task’s standard limit, including 35 moves on Pro-Worlds.

## 🧠 Method

- **The turn**: the agent writes its reasoning, then two lines. The belief line (`Possible: <answers>`) gives the answers
  that are still possible. The action line (`ACTION: ...`) looks for more evidence or gives the answer.
- **The teacher**: each training task has an exact teacher. The teacher does the Bayes update of the hidden state after each
  observation. It gives the correct belief line and a teacher policy for the next action (look again or answer).
- **The reward**: the teacher scores the action of each turn against the teacher policy, which acts on the exact posterior.
  A variant also scores the belief line against the exact posterior (the belief term). The reported RLVB (GRPO) uses the
  action score alone.
- **The update**: the trainer samples the agent's own turns at each history. RLVB (EM) weights the turns by their scores
  (the E-step) and fits the weighted turns (the M-step). RLVB (GRPO) uses the same samples and scores. It gives each turn its
  group-relative advantage over the other turns of the same history, with a PPO clip against the phase prior.
- **At test time**: the trained agent acts alone, from its history of actions and observations. Only training uses the exact posterior and the teacher to compute rewards. On RoboQuest, the possible states cannot be listed. The belief is open-ended free text, and no exact posterior
  exists, even for the analysis.

The equations, the algorithm and the code map are in [plearn/method/README.md](plearn/method/README.md).

## 📊 Results

### Qwen3.8-27B

Mean success rate (%) across seeds. **Base** acts without a belief line. **Base (w/ belief)** states a belief before each action. **RLVB (GRPO)** uses the same format after training with verifiable beliefs.

| Benchmark | Episodes/seed | Seeds | Base | Base (w/ belief) | RLVB (GRPO) |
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

On Terminal-Bench 2.1, RLVB solved **312 of 445** task attempts, compared with 288 for Base with belief and 276 for Base. [Compare the results on the project page](https://declare-lab.github.io/RLVB/#results).

### 4B and 8B models

At standard move limits, RLVB improves on Base in all nine model and benchmark combinations. The mean gain is **17.1 percentage points** with GRPO and **11.0 points** with EM. Each table shows mean success rates (%) over seeds 0–2. Bold marks the highest score for each model and benchmark, including ties.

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
| RLVB (GRPO) | **48.5** | **32.1** | 54.0 |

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
| RLVB (GRPO) | **36.2** | **28.7** | **61.2** |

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
| RLVB (GRPO) | **31.1** | 29.9 | **62.7** |

</details>

<details>
<summary>150 moves · HiddenGames, Pro-Worlds and RoboQuest</summary>

| Model | Benchmark | Base (w/ belief) | PPO (belief + action) | DAgger, update 50 | RLVB (GRPO) |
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

| Model | Benchmark | Base | Base (w/ belief) | PPO (belief + action) | DAgger | RLVB (GRPO) |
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
```

### Check the installation

```bash
# the unit tests that need no GPU; each command ends with "OK" (some tests skip without a GPU, Node.js or PL_MODELS)
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests/method -t .
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests/tools -t .
# the registered suites; prints train_suite (8 tasks), test_suite (32 tasks) and test_suite_long (32 tasks)
python -m plearn tasks --groups
# the Pro-Worlds engine is unchanged and its rule fixtures pass
(cd benchmarks/proworlds/games/expansion-6.1 && sha256sum -c SHA256SUMS && node test.mjs --fixtures)
# a training script with DRY=1: prints the training command and the test commands, runs nothing
DRY=1 scripts/pl_qwen3vl_8b_thinking.sh
```

## 🧑‍💻 Usage

Each training script trains once on `train_suite` (50 updates, LoRA r 16), then tests `adapter_50` on `test_suite` at the
seeds 0, 1 and 2 with the test script of its model. `DRY=1` prints the commands only. `SKIP_TESTS=1` trains only. The same
scripts exist for `qwen3vl_8b_thinking` (Qwen3-VL-8B-Thinking), `qwen3vl_4b_thinking` (Qwen3-VL-4B-Thinking) and `qwen35_4b`
(Qwen3.5-4B).

### Train: RLVB (EM)

```bash
# RLVB (EM) with Qwen3-VL-8B-Thinking on GPUs 0-3 (the run file configs/train/suite_qwen3vl_8b_thinking.yaml),
# then the tests of adapter_50
PL_GPUS=0,1,2,3 scripts/pl_qwen3vl_8b_thinking.sh
# continue a stopped run from the end of update 25
python -m plearn train --config suite_qwen3vl_8b_thinking --resume_step 25
```

### Train: RLVB (GRPO)

```bash
# RLVB (GRPO) as in the tables: no belief score (the belief line stays in the turn), on GPUs 0-3, then the tests.
# Qwen3-VL-8B-Thinking and Qwen3-VL-4B-Thinking: the pooled sample set (phase_set 1200, set_keep 800), tests of adapter_50
PL_GPUS=0,1,2,3 scripts/ablation_scripts/pool_nobelief_qwen3vl_8b_thinking.sh
PL_GPUS=0,1,2,3 scripts/ablation_scripts/pool_nobelief_qwen3vl_4b_thinking.sh
# Qwen3.5-4B standard limits, phase 5 (phase_set 240, set_keep 160), no length term, update 25
PL_GPUS=0,1,2,3 SKIP_TESTS=1 scripts/ablation_scripts/phase5_nobelief_nolen_qwen35_4b.sh
PL_TEST_MOVES=0 ADAPTER=runs/phase5_nobelief_nolen_qwen35_4b/queue-phase5_nobelief_nolen_qwen35_4b/adapter_25 scripts/eval_qwen35_4b.sh
# the first RLVB (GRPO) version (belief line + belief score): the RLVB (EM) run file with --update grpo
PL_GPUS=0,1,2,3 scripts/grpo_posterior_qwen3vl_8b_thinking.sh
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
# one benchmark only (roboquest, proworlds or hidden_games); EXPANSION=long tests the Pro-Worlds long board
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
| `$PL_RUNS/eval/<tag>[-<bench>][-long][-one_line]-seed<k>/results.json` | the metrics of each task and of each group, pooled over its episodes |
| `$PL_RUNS/eval/<tag>...-seed<k>/<task>.jsonl` | one row per episode, with its turns |

`PL_RUNS` defaults to `runs`. A new start of a test with the same output folder plays only the missing episodes.

## 📦 Released models

The [Hugging Face collection](https://huggingface.co/collections/richmondsin/rlvb) contains the models with their adapters merged into the base weights.

| Base model | RLVB (GRPO) | RLVB (EM) |
| --- | --- | --- |
| Qwen3.5-4B | [150 moves](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB) · [Standard limits](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB-Standard-Move-Limits) | [EM](https://huggingface.co/richmondsin/Qwen3.5-4B-RLVB-EM) |
| Qwen3-VL-4B-Thinking | [GRPO](https://huggingface.co/richmondsin/Qwen3-VL-4B-Thinking-RLVB) | [EM](https://huggingface.co/richmondsin/Qwen3-VL-4B-Thinking-RLVB-EM) |
| Qwen3-VL-8B-Thinking | [GRPO](https://huggingface.co/richmondsin/Qwen3-VL-8B-Thinking-RLVB) | [EM](https://huggingface.co/richmondsin/Qwen3-VL-8B-Thinking-RLVB-EM) |
| Qwen3.8-27B | [GRPO](https://huggingface.co/richmondsin/Qwen3.8-27B-RLVB) | — |

The scripts in this checkout cover the 4B and 8B models. Set `MODEL_REPO` to the Hugging Face repository ID, as in [Test a model](#test-a-model). For Qwen3.5-4B, match the GRPO checkpoint to the move limit.

## 📏 Scoring

Each seed’s success rate is the share of episodes solved. We pool all episodes within a benchmark for that seed, then average the seed rates. AndroidWorld and Terminal-Bench 2.1 use seeds 0–4. The other results use seeds 0–2.

For the core suite, `errors` counts infrastructure failures. A complete seed has zero errors. Where the task supports it, `premature` counts answers given before the evidence identifies a solution.

`python tools/results_cells.py <seed 0 folder> <seed 1 folder> <seed 2 folder>` formats the core suite scores.

## 📁 Repository layout

```text
plearn/api/              the task registry, the task, the episode contract and the agent's turn
plearn/tasks/            the tasks: their episodes, turn format and exact teachers; suites/ has train_suite and test_suite
plearn/method/           the RLVB trainer (RLVB (EM) and RLVB (GRPO)), the teacher and the estimator
plearn/models/           the model registry's resolver, the picture server and the samplers (vLLM)
plearn/evaluator.py      the evaluator (python -m plearn eval)
plearn/train.py          the training launcher (python -m plearn train)
configs/models/          the base models
configs/train/           the run files: RLVB (EM) suite_*.yaml; RLVB (GRPO) of the tables pool_nobelief_qwen3vl_*.yaml and
                         phase5_nobelief_nolen_qwen35_4b.yaml; the first RLVB (GRPO) version grpo_posterior_*.yaml; ablations
                         abl_pl_4b*.yaml and the RLVB (GRPO) ablations (scripts/ablation_scripts/README.md)
scripts/                 one training script for each learner and base model, one test script for each base model;
                         ablation_scripts/: one script for each RLVB (GRPO) ablation run
benchmarks/              the environments' own code: roboquest/, proworlds/games/expansion-6.1/, vagen/, textarena/
tools/                   merge an adapter into a full model, result cells, a KL gate, the teacher's own play
tests/                   unit tests (most run on a CPU)
docs/                    install, evaluation, training, environments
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

MIT ([LICENSE](LICENSE)). The vendored code keeps its own license: `benchmarks/roboquest` (MIT), `benchmarks/vagen` (MIT),
`benchmarks/textarena` (MIT).

## 🙏 Acknowledgements

We build on [vLLM](https://github.com/vllm-project/vllm) (serving). Some settings of the trainer follow
[verl](https://github.com/verl-project/verl). The environments use code from [VAGEN](https://github.com/mll-lab-nu/VAGEN) and
RAGEN (FrozenLake, Sokoban), [TextArena](https://github.com/TextArena/TextArena) (the training-only task),
[POPGym Arcade](https://pypi.org/project/popgym-arcade/) (MineSweeper), [MiniGrid](https://github.com/Farama-Foundation/Minigrid)
(KeyCorridor), [ManiSkill](https://github.com/haosulab/ManiSkill) (the tabletop scene) and [RoboCasa](https://github.com/robocasa/robocasa)
(the RoboQuest assets, which you download yourself).
