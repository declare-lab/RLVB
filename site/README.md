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
The episode explorer shows 44 seed 0 examples. The 32 examples from HiddenGames, Pro-Worlds and RoboQuest compare eight methods on Qwen3-VL-4B-Thinking.
The 12 examples from AgentClinic, CodeARC, AndroidWorld and Terminal-Bench 2.1 compare Base, Base (w/ belief) and RLVB on Qwen3.8-27B.
Their visuals reconstruct the recorded actions. AndroidWorld uses accessibility labels and tap indices to show the phone controls.
The 27B examples omit private reasoning, case contents and benchmark answers.

`data/games.json` lists the benchmarks and examples. Each example has one JSON file in `data/`.
The 4B examples use `frames/`, `thumbs/` and `boards/`. The viewer, charts and animations
are in `static/`. A link with `?case=log-summary-date-ranges&m=rlvb_grpo&s=0#cases` opens the first
turn of the RLVB log example. The method key is stable for previously shared links.

From the root of `gh-pages`, run `python3 -m http.server 8765` and open http://localhost:8765.
