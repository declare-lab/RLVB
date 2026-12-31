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

[Richmond Sin Jing Xuan](https://richmondsin.github.io/), Peilin Feng, Wenbin Wang and Soujanya Poria. DeCLaRe Lab, Nanyang Technological University.

[Project page](https://declare-lab.github.io/RLVB/) · [Results](https://declare-lab.github.io/RLVB/#results) · [Paper](https://arxiv.org/abs/2611.32884) · [Code](https://github.com/declare-lab/RLVB)

The project page compares four models across the core and transfer benchmarks. Its episode explorer replays one seed-0 example per core task with eight methods on Qwen3-VL-4B-Thinking.

Static site: `index.html`, `static/` (the style, the explorer in `explorer.js`, the result charts and the hero animation of the idea in
`page.js`, the animation of the three rewards in `credit.js`, the figures), `data/` (one JSON per game, plus `games.json`), `frames/`
(the rendered steps), `thumbs/` (the small pictures of the games), `boards/` (the whole board of each Pro-Worlds case).

From the root of `gh-pages`, run `python3 -m http.server 8765` and open http://localhost:8765.

For a static Hugging Face Space, run the following from the parent of a clean `site/` export.

```python
from huggingface_hub import HfApi   # pip install -U huggingface_hub; then log in with: hf auth login
api = HfApi()
api.create_repo("posterior-learning/RLVB", repo_type="space", space_sdk="static", exist_ok=True)
api.upload_folder(folder_path="site", repo_id="posterior-learning/RLVB", repo_type="space")
```
