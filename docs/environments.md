# Environments

`train_suite` contains the seven HiddenGames tasks on their training splits plus Mastermind. No other benchmark supplies training episodes. `test_suite` contains the first three benchmarks below. Each transfer benchmark runs separately.

| Benchmark | Episodes per seed | `BENCH` | Protocol |
| --- | ---: | --- | --- |
| HiddenGames | 756 | `hidden_games` | Seven held-out task splits |
| Pro-Worlds | 300 | `proworlds` | 15 games on the standard board |
| RoboQuest | 500 | `roboquest` | Ten tasks, with text for 4B and 8B or full simulator images for 27B |
| AgentClinic | 335 | `agentclinic` | 215 MedQA visits and 120 NEJM cases |
| AgentClinic HARD | 335 | `agentclinic_hard` | Same cases with shorter patient replies and hidden NEJM choices |
| CodeARC | 1,044 | `codearc` | Anonymous Python function writing |
| AndroidWorld | 116 | `androidworld` | Exploration variant with a Desk assignment and native phone task |
| Terminal-Bench 2.1 | 89 in the results, 65 in the launcher | `tbench` | Task-specific verification in Docker |

The [evaluation guide](evaluation.md) lists model coverage, seeds and settings. In the core suite the default turn includes `Possible: …` followed by `ACTION: …`. Base omits the belief line.

## RoboQuest

Ten mobile-manipulation tasks in RoboCasa kitchens (`benchmarks/roboquest`, MIT). Every task hides what the agent needs
(where the targets are, a label under a vessel, which parcel is odd, ...). The suites play the 50 eval50 instances of each task
at the decision level: the agent acts through helper actions with exact control, and the text version replaces each action's
pictures with one sentence. Score: `success` and the benchmark's progress `P`. The simulator runs in its own runtime
(`ROBOQUEST_RUNTIME`, [install.md](install.md)). Details: [plearn/tasks/roboquest/README.md](../plearn/tasks/roboquest/README.md).

Tasks: Odd Parcel, Painted Cubes, Marked Mugs, Unfamiliar Containers, Search Room, Blackout Search, Locked Storage, Puzzle Box,
Stamps, Wobbly Stand.

## Pro-Worlds

Find the member of a hidden world from pictures of a moving window. The 15 visual games come from the frozen engine v6.1
(`benchmarks/proworlds/games/expansion-6.1`; `SHA256SUMS` lists the sha256 of every file, and no file is changed). The window
shows one site of the board; a move goes to the next site; the answer is one member name. Each game has 20 test plays (seeds
50,101,300 + 10,000 (k - 1) + j for game k, j = 0 .. 19).

| Board | Budget | Tasks | Group |
|---|---|---|---|
| standard | 150 moves (35 with `PL_TEST_MOVES=0`) | `proworlds_expansion_<game>` | `proworlds_expansion` = `test_suite/proworlds` |
| extended | 150 moves (65 with `PL_TEST_MOVES=0`) | `proworlds_expansion_long_<game>` | `proworlds_expansion_long` = `test_suite/proworlds_extended` |

The games (kind): face (relative), jigsaw (assemble), kaleido (symmetry), bird (assemble), fish (assemble), recipe (join),
turtle (relative), balloon (assemble), rocket (relative), bell (relative), bee (relative), candle (relative), sailboat
(assemble), barn (assemble), lantern (assemble).

The launcher accepts `PROWORLDS_BOARD=standard` or `extended`. The engine calls them normal and long.

The engine's README reports its own design checks. All normal-board rules pass for all 15 games. On the long board four games
(bell, candle, sailboat, barn) do not give at least 3 informative looks in every seed. Details:
[plearn/tasks/proworlds/README.md](../plearn/tasks/proworlds/README.md) and the engine's `README.md`.

## HiddenGames

Seven test tasks, each with an exact teacher (the posterior over the hidden target at every history). Test split: 100 games
each, FrozenLake and Sokoban 128 each (756). Validation seeds and training seeds are apart from the test seeds.

| Task | Source (license) | Hidden target | Our changes |
|---|---|---|---|
| `minesweeper_easy` | POPGym Arcade MineSweeper, pip `popgym-arcade==0.0.7` (MIT), full observation (`partial_obs=False`) | the mine cells (4 x 4, 2 mines) | the `SUBMIT` answer line, the splits, the teacher, the belief line. The game, the picture, the actions and the budget are upstream's |
| `minigrid_keycorridor` | Farama MiniGrid KeyCorridor, layout S4R3, pip `minigrid==3.2.0` (Apache-2.0) | the room of the key | the task (name the key's row, not the game's mission), the splits, the teacher, the belief line |
| `frozenlake_hidden_goal` | VAGEN FrozenLake, copy in `benchmarks/vagen` (MIT), on gymnasium 1.4.0 (MIT) | the goal cell and the holes that are not next to the agent | the goal and the holes are hidden (fog), one action a turn (25), the training and validation seeds, the teacher |
| `sokoban_hidden_target` | VAGEN Sokoban, copy in `benchmarks/vagen` (MIT), on gym_sokoban 0.0.6 (MIT) | the target square | the target is hidden, one action a turn (15), the training and validation seeds, the teacher |
| `tabletop_lamps`, `tabletop_cups`, `tabletop_blocks` | our own 3 tasks on the ManiSkill3 table scene, pip `mani-skill==3.0.1` (Apache-2.0) | which button lights which lamp; which cup hides the object; which block stands on a slippery base | everything except the table scene: the objects, the helpers, the tasks and the teacher |

Each task folder has a README with the full protocol (budget, observations, actions, splits, teacher):
`plearn/tasks/<dataset>/README.md`. MiniGrid's Apache-2.0 license comes from its LICENSE file.

`train_suite` also has 1 training-only task (see `plearn/tasks/suites/train_suite.yaml`). It is not in `test_suite`. It uses
the copy of TextArena in `benchmarks/textarena` (MIT).

`minesweeper_medium` and `minesweeper_hard` stay registered (larger boards), but no suite holds them.

## AgentClinic

The agent asks a simulated patient questions and requests tests or images. A local side model plays the patient and the measurement reader. In the standard setting it also judges the MedQA diagnosis, while NEJM has five answer options. HARD uses one-sentence MedQA replies, one test per request and free-text NEJM diagnoses. Submitting before a test returns case data or before seeing the NEJM image is a proxy for early commitment. See [AgentClinic](../plearn/tasks/agentclinic/README.md).

## CodeARC

The agent probes an anonymous function and writes an implementation. Checks provide feedback before the final submission. The grader tests the implementation on both visible and hidden inputs. See [CodeARC](../plearn/tasks/codearc/README.md) for the task split, isolation and budgets.

## AndroidWorld

Each assignment begins in Desk. The agent compares clues, reads the active work order and performs it on the phone. AndroidWorld checks the device state. Each task allows 50–150 turns. The reported results use selected runs. See [AndroidWorld](../benchmarks/androidworld_exploration/README.md) for the phone environment and scorer.

## Terminal-Bench 2.1

Each task runs in its own container. A voluntary submission is premature if the verifier returns zero. Missing, unreadable and timed-out verifier results are ungraded. See [Terminal-Bench 2.1](../plearn/tasks/tbench/README.md) for the scope of the public subset and offline scoring.
