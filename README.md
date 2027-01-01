---
title: RLVB
emoji: 🧭
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
short_description: Lazy agents answer too early
---

# Lazy Agents Answer Too Early: Reinforcement Learning with Verifiable Beliefs Teaches Them to Gather Evidence First

[Richmond Sin Jing Xuan](https://richmondsin.github.io/) and Peilin Feng contributed equally. Wenbin Wang and Soujanya Poria are coauthors.

[Project page](https://declare-lab.github.io/RLVB/) · [Results](https://declare-lab.github.io/RLVB/#results) · [Paper](https://arxiv.org/abs/2611.32884) · [Code](https://github.com/declare-lab/RLVB)

The results cover four models and seven benchmarks, with standard and HARD settings for AgentClinic.
The episode explorer shows 82 examples. The standard AgentClinic NEJM (seed 1) replay uses seed 1. The other 81 examples use seed 0. The 32 examples from HiddenGames, Pro-Worlds and RoboQuest compare eight methods on Qwen3-VL-4B-Thinking.
AgentClinic, AgentClinic HARD, CodeARC, AndroidWorld and Terminal-Bench 2.1 have ten examples each. These 50 examples compare Base, Base (w/ belief) and RLVB on Qwen3.8-27B. They are the earlier examples, including those in the paper, and others spread evenly over the task list without regard to the outcome.
Their visuals reconstruct the recorded actions. AndroidWorld uses accessibility labels and tap indices to show the phone controls.
The [standard NEJM visit](https://declare-lab.github.io/RLVB/?case=agentclinic-nejm&m=rlvb_grpo&s=0#cases) and the [hard MedQA visit](https://declare-lab.github.io/RLVB/?case=agentclinic_hard-medqa&m=rlvb_grpo&s=0#cases) match the Qwen3.8-27B episodes in the paper. The 27B examples omit private reasoning, case contents and benchmark answers.

`data/games.json` lists the benchmarks and examples. Each 4B example has one JSON file in `data/`, and `data/episodes/` holds one file per 27B setting.
The 4B examples use `frames/`, `thumbs/` and `boards/`. The viewer, charts and animations
are in `static/`. A link with `?case=log-summary-date-ranges&m=rlvb_grpo&s=0#cases` opens the first
turn of the RLVB log example. The method key is stable for previously shared links.

From the root of `gh-pages`, run `python3 -m http.server 8765` and open http://localhost:8765.
