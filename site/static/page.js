// The parts of the page around the episode explorer: the hero animation, the turn example, the charts and the benchmark cards.
(() => {
  const q = id => document.getElementById(id);
  const h = s => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const PLAY = '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z"/></svg>', PAUSE = '<svg viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></svg>';

  // Model order follows the visible selector.
  const MODELS = Object.fromEntries([...q("model-seg").querySelectorAll("button")].map(b => [b.dataset.k, b.textContent.trim()]));
  const MODEL_KEYS = Object.keys(MODELS);
  const shortName = k => MODELS[k].replace(/-Thinking$/, "");
  // Each row is [reported mean, seed 0, seed 1, ...] in percent.
  // The first three benchmarks list standard limits, when evaluated, then 150 moves.
  const RESULTS = {
    vl4: [
      ["HiddenGames", "Standard", {
        "Base": [25, 24.9, 24.5, 25.7],
        "Base (w/ belief)": [25, 24.7, 25.9, 24.3],
        "SFT (action-only)": [30.6, 29.9, 30.3, 31.6],
        "PPO (action-only)": [26.5, 26.3, 26.1, 27],
        "GRPO (action-only)": [25, 27, 24.2, 23.7],
        "PPO (belief + action)": [25.9, 26.9, 24.3, 26.5],
        "RLVB (EM)": [32.9, 34.1, 31.7, 32.8],
        "RLVB": [36.2, 36.5, 36.1, 36.1],
        "RLVB, no belief line": [36.1, 37.3, 35.4, 35.4],
      }],
      ["HiddenGames", "150 moves", {
        "Base (w/ belief)": [27.1, 28.7, 25.5, 27.1],
        "PPO (belief + action)": [27.2, 28.3, 27.6, 25.8],
        "DAgger, update 50": [36, 35.4, 36.1, 36.4],
        "RLVB": [39.9, 40.3, 39.2, 40.2],
      }],
      ["Pro-Worlds", "Standard", {
        "Base": [17.1, 16.3, 19.3, 15.7],
        "Base (w/ belief)": [19.7, 17.3, 22.7, 19],
        "SFT (action-only)": [19.4, 18.7, 20.7, 19],
        "PPO (action-only)": [14.4, 13.3, 15.3, 14.7],
        "GRPO (action-only)": [15.1, 13.7, 13.3, 18.3],
        "PPO (belief + action)": [15.1, 16.7, 12.7, 16],
        "RLVB (EM)": [23.1, 23, 22.7, 23.7],
        "RLVB": [28.7, 27.3, 30, 28.7],
        "RLVB, no belief line": [27.7, 28.0, 26.7, 28.3],
      }],
      ["Pro-Worlds", "150 moves", {
        "Base (w/ belief)": [18.3, 18, 20, 17],
        "PPO (belief + action)": [14, 13.7, 13.7, 14.7],
        "DAgger, update 50": [29.4, 28.7, 30, 29.7],
        "RLVB": [44.6, 45, 47.3, 41.3],
      }],
      ["RoboQuest", "Standard", {
        "Base": [27.9, 28.4, 26.4, 28.8],
        "Base (w/ belief)": [33.7, 33.4, 32.6, 35],
        "SFT (action-only)": [34.5, 35.2, 35, 33.4],
        "PPO (action-only)": [20.9, 21.2, 19.8, 21.6],
        "GRPO (action-only)": [22.8, 23.8, 22.4, 22.2],
        "PPO (belief + action)": [38.7, 39, 38.6, 38.6],
        "RLVB (EM)": [42.6, 45.6, 39.8, 42.4],
        "RLVB": [61.2, 60.4, 63, 60.2],
        "RLVB, no belief line": [46.7, 47.8, 44.8, 47.4],
      }],
      ["RoboQuest", "150 moves", {
        "Base (w/ belief)": [34, 32.6, 36.2, 33.2],
        "PPO (belief + action)": [39, 40, 39.4, 37.6],
        "DAgger, update 50": [49.2, 49.6, 48.4, 49.6],
        "RLVB": [63.9, 64.8, 64.2, 62.6],
      }],
      ["AgentClinic", "Standard", {
        "Base": [42, 40.6, 44.5, 40.9],
        "Base (w/ belief)": [43.5, 44.2, 43.6, 42.7],
        "PPO (belief + action)": [38.2, 37.9, 39.1, 37.6],
        "DAgger": [52.7, 51.3, 51.3, 55.5],
        "RLVB": [47.6, 45.1, 49, 48.7],
      }],
      ["AgentClinic", "Hard", {
        "Base": [20.2, 23, 17.9, 19.7],
        "Base (w/ belief)": [16.6, 17, 17.3, 15.5],
        "PPO (belief + action)": [14.8, 14, 15.2, 15.2],
        "DAgger": [24.1, 22.1, 25.1, 25.1],
        "RLVB": [24.1, 22.7, 28.4, 21.2],
      }],
    ],
    vl8: [
      ["HiddenGames", "Standard", {
        "Base": [23, 24.6, 22, 22.5],
        "Base (w/ belief)": [23.9, 24.6, 24.1, 23],
        "SFT (action-only)": [27, 27.9, 25.5, 27.5],
        "PPO (action-only)": [24.1, 23.5, 23.5, 25.1],
        "GRPO (action-only)": [22.9, 23.3, 22.6, 22.9],
        "PPO (belief + action)": [26.4, 26.7, 27.4, 25.1],
        "RLVB (EM)": [29, 29.5, 27.9, 29.6],
        "RLVB": [31.1, 31.6, 30, 31.7],
        "RLVB, no belief line": [32.2, 30.8, 32.4, 33.5],
      }],
      ["HiddenGames", "150 moves", {
        "Base (w/ belief)": [27.5, 26.3, 29, 27.1],
        "PPO (belief + action)": [31, 31.5, 31, 30.4],
        "DAgger, update 50": [34.2, 34.3, 35.4, 32.9],
        "RLVB": [34.7, 36.5, 34.1, 33.5],
      }],
      ["Pro-Worlds", "Standard", {
        "Base": [13.9, 14.3, 15, 12.3],
        "Base (w/ belief)": [20.4, 21, 19.7, 20.7],
        "SFT (action-only)": [19.3, 18, 19.7, 20.3],
        "PPO (action-only)": [17, 14.3, 16.3, 20.3],
        "GRPO (action-only)": [14.4, 16.7, 12.7, 14],
        "PPO (belief + action)": [16.9, 18.3, 16.7, 15.7],
        "RLVB (EM)": [32.4, 36.3, 30.7, 30.3],
        "RLVB": [29.9, 28, 32.3, 29.3],
        "RLVB, no belief line": [25.4, 26.7, 24.3, 25.3],
      }],
      ["Pro-Worlds", "150 moves", {
        "Base (w/ belief)": [17.7, 17, 18, 18],
        "PPO (belief + action)": [14.7, 16.7, 12.3, 15],
        "DAgger, update 50": [32.3, 33.7, 32, 31.3],
        "RLVB": [53.1, 56.3, 50, 53],
      }],
      ["RoboQuest", "Standard", {
        "Base": [35.5, 34.8, 36.6, 35],
        "Base (w/ belief)": [39.8, 40.6, 39.4, 39.4],
        "SFT (action-only)": [42.5, 43, 42.8, 41.6],
        "PPO (action-only)": [40.7, 37.8, 41.8, 42.4],
        "GRPO (action-only)": [35.1, 35.8, 35.4, 34.2],
        "PPO (belief + action)": [51.4, 51.4, 50, 52.8],
        "RLVB (EM)": [46.9, 43.6, 49, 48.2],
        "RLVB": [62.7, 61.4, 63.8, 63],
        "RLVB, no belief line": [56.2, 54.6, 55.6, 58.4],
      }],
      ["RoboQuest", "150 moves", {
        "Base (w/ belief)": [39, 39.2, 38, 39.8],
        "PPO (belief + action)": [51.4, 50.6, 51.8, 51.8],
        "DAgger, update 50": [38.9, 41.4, 36.8, 38.6],
        "RLVB": [65.5, 64.6, 65.4, 66.6],
      }],
      ["AgentClinic", "Standard", {
        "Base": [49.8, 50.4, 49, 49.9],
        "Base (w/ belief)": [51.2, 54.3, 51.6, 47.8],
        "PPO (belief + action)": [49.5, 47.5, 49.9, 51],
        "DAgger": [54.6, 55.5, 55.8, 52.5],
        "RLVB": [53.8, 55.8, 54, 51.6],
      }],
      ["AgentClinic", "Hard", {
        "Base": [25.6, 25.1, 26.3, 25.4],
        "Base (w/ belief)": [26.8, 25.7, 26, 28.7],
        "PPO (belief + action)": [29.9, 28.4, 30.1, 31],
        "DAgger": [32.6, 31.9, 33.4, 32.5],
        "RLVB": [33.5, 35.5, 33.4, 31.6],
      }],
    ],
    q35: [
      ["HiddenGames", "Standard", {
        "Base": [25.9, 27.1, 25.5, 25],
        "Base (w/ belief)": [38.1, 37.2, 37.2, 39.9],
        "SFT (action-only)": [26.9, 27.6, 27.2, 25.8],
        "PPO (action-only)": [22.9, 20, 24.2, 24.6],
        "GRPO (action-only)": [32.5, 33.5, 31.2, 32.9],
        "PPO (belief + action)": [40.6, 39.9, 41, 40.7],
        "RLVB (EM)": [44.5, 44.8, 44, 44.6],
        "RLVB": [48.5, 47.8, 47.9, 49.7],
        "RLVB, no belief line": [41.8, 41.9, 42.2, 41.3],
      }],
      ["HiddenGames", "150 moves", {
        "Base (w/ belief)": [43.7, 43.7, 43.8, 43.7],
        "PPO (belief + action)": [46.3, 44.3, 46.3, 48.1],
        "DAgger, update 50": [46.1, 48.3, 48.1, 41.9],
        "RLVB": [50.7, 51.6, 50.8, 49.6],
      }],
      ["Pro-Worlds", "Standard", {
        "Base": [21.7, 22.3, 24.3, 18.3],
        "Base (w/ belief)": [23.9, 23, 24, 24.7],
        "SFT (action-only)": [13.6, 13.7, 13, 14],
        "PPO (action-only)": [11.6, 12, 7.7, 15],
        "GRPO (action-only)": [15.1, 14, 13.7, 17.7],
        "PPO (belief + action)": [29.1, 29.3, 29.3, 28.7],
        "RLVB (EM)": [30.8, 27, 31.3, 34],
        "RLVB": [32.1, 32.7, 31.3, 32.3],
        "RLVB, no belief line": [20.1, 18.0, 20.3, 22.0],
      }],
      ["Pro-Worlds", "150 moves", {
        "Base (w/ belief)": [26.1, 26.7, 27.3, 24.3],
        "PPO (belief + action)": [39.2, 41, 38.7, 38],
        "DAgger, update 50": [29.2, 29.7, 28.3, 29.7],
        "RLVB": [54, 51.3, 56, 54.7],
      }],
      ["RoboQuest", "Standard", {
        "Base": [40.5, 39, 42.2, 40.4],
        "Base (w/ belief)": [41.3, 41, 39.4, 43.4],
        "SFT (action-only)": [38.3, 40.2, 36.4, 38.4],
        "PPO (action-only)": [12.6, 12.8, 11.6, 13.4],
        "GRPO (action-only)": [36.9, 37, 36.2, 37.6],
        "PPO (belief + action)": [57.1, 55.4, 58.4, 57.4],
        "RLVB (EM)": [46.9, 45.8, 47.4, 47.4],
        "RLVB": [54, 52.6, 53.6, 55.8],
        "RLVB, no belief line": [56.3, 56.2, 57.2, 55.6],
      }],
      ["RoboQuest", "150 moves", {
        "Base (w/ belief)": [43.5, 45, 42.6, 42.8],
        "PPO (belief + action)": [58, 59.8, 57.6, 56.6],
        "DAgger, update 50": [39, 40, 37.4, 39.6],
        "RLVB": [63.1, 63.4, 63.6, 62.2],
      }],
      ["AgentClinic", "Standard", {
        "Base": [42.1, 43.3, 43.3, 39.7],
        "Base (w/ belief)": [37.3, 39.1, 34.6, 38.2],
        "PPO (belief + action)": [50.4, 47.5, 53.7, 50.1],
        "DAgger": [42.6, 42.4, 42.4, 43],
        "RLVB": [49.2, 46.9, 51, 49.6],
      }],
      ["AgentClinic", "Hard", {
        "Base": [22.9, 22.1, 21.8, 24.8],
        "Base (w/ belief)": [18.5, 19.4, 19.4, 16.7],
        "PPO (belief + action)": [35.3, 32.5, 36.1, 37.3],
        "DAgger": [25.6, 27.5, 24.5, 24.8],
        "RLVB": [30, 29.6, 29, 31.6],
      }],
    ],
    q27: [
      ["HiddenGames", "150 moves", {
        "Base": [72, 71.4, 71.4, 73.1],
        "Base (w/ belief)": [72, 73.4, 72.5, 70],
        "RLVB": [75.1, 73.9, 76.9, 74.5],
      }],
      ["Pro-Worlds", "150 moves", {
        "Base": [67, 66.7, 72, 62.3],
        "Base (w/ belief)": [79.1, 77.3, 77.3, 82.7],
        "RLVB": [85.7, 87.7, 84.3, 85],
      }],
      ["RoboQuest", "150 moves", {
        "Base": [66.9, 68, 66, 66.6],
        "Base (w/ belief)": [65.9, 66.4, 66.4, 64.8],
        "RLVB": [70.8, 70.6, 71, 70.8],
      }],
      ["AgentClinic", "Standard", {
        "Base": [64.7, 63, 65.7, 65.4],
        "Base (w/ belief)": [63.9, 61.2, 66, 64.5],
        "RLVB": [68.6, 69.9, 64.2, 71.6],
      }],
      ["AgentClinic", "Hard", {
        "Base": [40.8, 40.6, 42.4, 39.4],
        "Base (w/ belief)": [40.8, 40.3, 40, 42.1],
        "RLVB": [45.3, 46.9, 45.4, 43.6],
      }],
      ["CodeARC", "Function writing", {
        "Base": [66.3, 66.4, 65.8, 66.7],
        "Base (w/ belief)": [74.3, 74, 74.8, 74],
        "RLVB": [82.9, 81.9, 83.9, 82.8],
      }],
      ["AndroidWorld", "Exploration", {
        "Base": [45.2, 41.4, 44, 44.8, 50, 45.7],
        "Base (w/ belief)": [46, 50, 44.8, 47.4, 46.6, 41.4],
        "RLVB": [54.7, 55.2, 51.7, 56.9, 56.9, 52.6],
      }],
      ["Terminal-Bench 2.1", "Full suite", {
        "Base": [62, 62.9, 64, 62.9, 59.6, 60.7],
        "Base (w/ belief)": [64.7, 62.9, 65.2, 65.2, 65.2, 65.2],
        "RLVB": [70.1, 68.5, 69.7, 71.9, 70.8, 69.7],
      }],
    ],
  };
  // Early answers (%) and steps per episode, at 150 moves. Columns follow the first three benchmarks.
  const PROC = {
    // Five HiddenGames tasks with answer actions and all 15 Pro-Worlds games.
    q27: [["Base", [30.0, 4.3, 42.8, 39.3]], ["Base (w/ belief)", [26.8, 4.9, 28.7, 40.6]], ["RLVB", [25.2, 17.9, 14.3, 45.7]]],
    q35: [["Base (w/ belief)", [64.8, 16.8, 94.7, 19.9, 46.0, 6.0]],
          ["PPO (belief + action)", [59.8, 16.3, 76.3, 30.2, 26.1, 7.7]],
          ["RLVB", [16.7, 51.4, 46.0, 70.7, 21.6, 9.7]]],
    vl4: [["Base (w/ belief)", [96.8, 18.9, 100.0, 9.3, 61.6, 4.2]],
          ["PPO (belief + action)", [97.6, 18.5, 100.0, 3.7, 60.1, 4.6]],
          ["RLVB", [38.7, 25.4, 57.0, 70.3, 17.9, 15.0]]],
    vl8: [["Base (w/ belief)", [87.4, 18.2, 100.0, 10.2, 55.8, 5.3]],
          ["PPO (belief + action)", [79.8, 18.2, 99.7, 7.6, 37.8, 7.6]],
          ["RLVB", [44.6, 35.6, 48.9, 88.1, 16.4, 18.5]]],
  };
  const COST = [["PPO (belief + action)", 120.1, ""], ["RLVB", 74.2, "ours main"], ["RLVB (EM)", 29.7, "ours"]];
  // Answer rate on turns where the belief names possibilities but reaches no conclusion.
  const COMMIT = [
    ["Tabletop", {vl4: [79.2, 2.9], vl8: [28.4, 0.3], q35: [10.8, 8.7], q27: [100*7/2352, 100*5/2431]}],
    ["Pro-Worlds", {vl4: [9.2, 0.2], vl8: [8.1, 0.2], q35: [2.8, 0.1], q27: [100*115/37060, 100*32/41025]}],
    ["RoboQuest", {vl4: [9.3, 1.7], vl8: [3.2, 0.9], q35: [4.1, 1.8], q27: [null, null]}],
  ];
  // Pro-Worlds at 150 moves. The 27B comparison includes Base in place of PPO.
  const SUFF = {vl4: [0, 0, 43.1], vl8: [0, 0.3, 50.6], q35: [5.3, 23.7, 52.2], q27: [57.2, 71.3, 85.7]};
  const modelRows = values => MODEL_KEYS.map(k => [shortName(k), ...values[k]]);
  // Evidence analysis at 150 moves. Points over Base with belief at different vs. equal evidence.
  // Group by evidence at submission. No-answer episodes count as failures.
  const SPLIT27 = [["HiddenGames", 1.7, 1.4], ["Pro-Worlds", 8.3, -1.8]];
  const SPLIT = [["HiddenGames", 21.5, -8.6], ["Pro-Worlds", 34.8, -5.0], ["RoboQuest", 28.0, 2.0]];

  const sign = d => (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(1);
  const casesPerSeed = {
    HiddenGames: "756", "Pro-Worlds": "300", RoboQuest: "500", AgentClinic: "335",
    CodeARC: "1,044", AndroidWorld: "116", "Terminal-Bench 2.1": "89",
  };

  function displayResults(model) {
    const name = MODELS[model], is27 = model === "q27";
    const rows = RESULTS[model], groups = new Map();
    for (const [benchmark, setting, scores] of rows) {
      if (!groups.has(benchmark)) groups.set(benchmark, []);
      groups.get(benchmark).push({setting, scores});
    }
    q("coverage").textContent = `${groups.size} benchmarks`;
    const body = [];
    for (const [bench, settings] of groups) {
      const count = casesPerSeed[bench], seeds = settings[0].scores.RLVB.length - 1;
      if (bench === "CodeARC") body.push(`<tbody class="only27"><tr><th colspan="6">Qwen3.8-27B only</th></tr></tbody>`);
      const lines = settings.map(({setting, scores}, i) => {
        const baseline = scores["Base (w/ belief)"][0], ours = scores.RLVB[0];
        const gain = ours - baseline;
        const base = scores.Base ? scores.Base[0].toFixed(1) : '<span aria-label="Not evaluated" class="no-value">–</span>';
        return `<tr>
          ${i === 0 ? `<th class="benchmark-name" scope="rowgroup" rowspan="${settings.length}">
            ${bench}<small>${count} × ${seeds} seeds</small></th>` : ""}
          <th scope="row" class="setting-name">${setting}</th>
          <td>${base}</td><td>${baseline.toFixed(1)}</td>
          <td class="highlight">${ours.toFixed(1)}</td>
          <td class="delta"><div><span class="gain-track" aria-hidden="true"><i style="width:${Math.min(100, Math.abs(gain) * 2.5)}%"></i></span>${sign(gain)}</div></td>
        </tr>`;
      });
      body.push(`<tbody class="family">${lines.join("")}</tbody>`);
    }
    q("performance").innerHTML = `<table class="matrix" aria-label="${name} benchmark success rates in percent" aria-describedby="result-notes">
      <thead><tr><th scope="col">Benchmark</th><th scope="col">Setting</th><th scope="col">Base</th>
      <th scope="col">Base <span>(w/ belief)</span></th><th scope="col" class="highlight">RLVB</th>
      <th scope="col" class="delta-head">Gain <span>(pp)</span></th></tr></thead>
      ${body.join("")}</table>`;
    q("result-notes").innerHTML = `Mean success rate (%) across seeds. <b>Gain</b> compares RLVB with Base (w/ belief) in percentage points. ${is27
      ? "RoboQuest uses the simulator. AndroidWorld uses selected runs of the exploration variant (50–150 turns)."
      : "A dash means the method was not evaluated in that setting. RoboQuest uses the text version."}`;
    q("score-story").innerHTML = is27
      ? "On <b>Terminal-Bench 2.1</b>, Qwen3.8-27B with RLVB succeeded on <b>312 of 445</b> attempts across five seeds. Base with a belief prompt solved 288 and Base solved 276."
      : "At standard move limits, RLVB improves on Base in all nine comparisons across the three smaller models on HiddenGames, Pro-Worlds and RoboQuest. RLVB gains <b>17.1 percentage points</b> on average and RLVB (EM) gains <b>11.0 points</b>.";
    const extra = q("method-scores");
    extra.open = false;
    q("results-detail").innerHTML = `<p>${name}. Each score is a percentage. Means use unrounded seed scores. ${is27
      ? "In CodeARC, the model probes a function and writes code that reproduces its behavior."
      : "The no-belief-line variant omits the belief line during training and evaluation."}${model === "q35"
      ? " Qwen3.5-4B uses RLVB update 25 at standard limits and update 50 at 150 moves. The no-belief-line variant uses update 50."
      : ""}</p>` + rows.map(([bench, setting, scores]) => {
      const seedHead = scores.RLVB.slice(1).map((_, i) => `<th scope="col"><span>Seed </span>${i}</th>`).join("");
      const methods = Object.entries(scores).map(([label, [mean, ...seeds]]) =>
        `<tr${label === "RLVB" ? ' class="our-row"' : ""}><th scope="row">${label}</th><td>${mean.toFixed(1)}</td>${seeds.map(s => `<td>${s.toFixed(1)}</td>`).join("")}</tr>`
      ).join("");
      return `<table class="seed-detail"><caption>${bench} <span>· ${setting}</span></caption>
        <thead><tr><th scope="col">Method</th><th scope="col">Mean</th>${seedHead}</tr></thead>
        <tbody>${methods}</tbody></table>`;
    }).join("");
    drawBehavior(model);
  }

  function drawBehavior(model) {
    const names = ["HiddenGames", "Pro-Worlds", "RoboQuest"], methods = PROC[model];
    const n = methods[0][1].length / 2;
    q("process-coverage").textContent = `${MODELS[model]}. Early answers are the share of submissions made before the evidence was sufficient. Steps are the mean number of evidence-gathering actions per episode. HiddenGames covers five tasks with answer actions.${model === "q27" ? " RoboQuest simulator runs have no comparable evidence measure." : ""}`;
    const header = methods.map(([label]) => {
      const [method, qualifier] = label.replace(/\)$/, "").split(" (");
      return `<th scope="col"${label === "RLVB" ? ' class="highlight"' : ""}>${method}${qualifier ? ` <span>(${qualifier})</span>` : ""}</th>`;
    }).join("");
    const rows = names.slice(0,n).map((bench, i) => {
      const cells = (offset, suffix) => methods.map(([label, v]) =>
        `<td${label === "RLVB" ? ' class="highlight"' : ""}>${v[2*i+offset].toFixed(1)}${suffix}</td>`
      ).join("");
      return `<tbody class="family"><tr><th scope="rowgroup" class="benchmark-name" rowspan="2">${bench}</th>
          <th class="setting-name" scope="row">Early answers</th>${cells(0,"%")}</tr>
        <tr><th class="setting-name" scope="row">Steps</th>${cells(1,"")}</tr></tbody>`;
    }).join("");
    q("process").innerHTML = `<table class="matrix behavior-table" aria-label="Early answers and steps for ${MODELS[model]}">
      <thead><tr><th scope="col">Benchmark</th><th scope="col">Measure</th>${header}</tr></thead>${rows}</table>`;
  }

  function cost() {
    const max = 130;
    q("cost").innerHTML = COST.map(([name, x, cls]) => `<div class="bar-row ${cls}"><span class="bar-name">${h(name)}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${x / max * 100}%"></span>
      <span class="bar-val" style="left:${x / max * 100}%">${x.toFixed(1)} h</span></span></div>`).join("");
  }

  function commitChart() {
    const format = (model, v) => v.toFixed(model === "Qwen3.8-27B" ? 2 : 1);
    const max = 80, x = v => (v / max * 100).toFixed(2);
    const axis = `<div class="dumb-axis"><span></span><div>${[0, 20, 40, 60, 80].map(t => `<i style="left:${x(t)}%">${t}%</i>`).join("")}</div></div>`;
    q("commit-chart").innerHTML = axis + COMMIT.map(([grp, rows]) => `<div class="dumb-grp">${h(grp)}</div>` + modelRows(rows).map(([m, b, r]) =>
      b === null ? `<div class="dumb-row large-model"><span class="dumb-name">${h(m)}</span><span class="dumb-missing">Simulator · no belief labels</span></div>` :
      `<div class="dumb-row${m === "Qwen3.8-27B" ? " large-model" : ""}"><span class="dumb-name">${h(m)}</span><div class="dumb-track">
        <span class="dumb-line" style="left:${x(r)}%;width:${x(b - r)}%"></span>
        <span class="dumb-dot ours${Math.abs(b-r)<1.5 ? " near" : ""}" style="left:${x(r)}%"></span><span class="dumb-dot base" style="left:${x(b)}%"></span>
        <span class="dumb-val" style="left:${x(b)}%">${format(m,b)} <em>&rarr; ${format(m,r)}</em></span></div></div>`).join("")).join("");
  }

  function suff() {
    const labels = ["Base (w/ belief)", "PPO (belief + action)", "RLVB"];
    q("suff").innerHTML = modelRows(SUFF).map(([name, ...v]) => {
      const who = name === "Qwen3.8-27B" ? ["Base", "Base (w/ belief)", "RLVB"] : labels;
      return `<div class="suff-card"><h4>${name}</h4>
      <div class="suff-big"><b>${v[2]}%</b><span>vs ${v[who.indexOf("Base (w/ belief)")]}% for Base (w/ belief)</span></div>
      ${v.map((x, i) => `<div class="bar-row ${i === 2 ? "ours main" : ""}"><span class="bar-name">${who[i]}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${x}%"></span><span class="bar-val" style="left:${x}%">${x}</span></span></div>`).join("")}</div>`;
    }).join("");
  }

  function splitBars() {
    const render = rows => {
      const max = 40, neg = 16, w = v => (Math.abs(v) / (max + neg) * 100).toFixed(2), zero = (neg / (max + neg) * 100).toFixed(2);
      return rows.map(([name, more, same]) => `<div class="split-row"><span class="bar-name">${name}</span>
        <div class="split-track" style="--zero:${zero}%">
          <div class="split-line"><span class="sb more" style="left:${zero}%;width:${w(more)}%"></span><em style="left:calc(${zero}% + ${w(more)}% + 8px)">${sign(more)}</em></div>
          <div class="split-line"><span class="sb same" style="${same < 0 ? `right:${100 - zero}%` : `left:${zero}%`};width:${w(same)}%"></span>
            <em style="${same < 0 ? `right:calc(${100 - zero}% + ${w(same)}% + 8px)` : `left:calc(${zero}% + ${w(same)}% + 8px)`}">${sign(same)}</em></div>
        </div></div>`).join("");
    };
    q("splitbars").innerHTML = render(SPLIT);
    q("splitbars27").innerHTML = render(SPLIT27);
  }

  function results() {
    const buttons = q("model-seg").querySelectorAll("button");
    function select(button) {
      buttons.forEach(item => {
        item.classList.toggle("on", item === button);
        item.setAttribute("aria-pressed", String(item === button));
      });
      displayResults(button.dataset.k);
    }
    buttons.forEach(button => button.addEventListener("click", () => select(button)));
    select(q("model-seg").querySelector("[aria-pressed=true]"));
    cost(); commitChart(); suff(); splitBars();
  }

  // ---------- the turn example (the first figure of the paper). The reward of RLVB is the action term.
  const TURNS = [
    { b: "cups 2, 4", a: "LIFT 2", sb: "−0.07", sa: "0.00", judge: "1/2", out: "none yet",
      note: "The action lifts another cup while two cups are still possible, which is what the teacher does at this history. The reward is zero, the highest possible." },
    { b: "all", a: "LIFT 2", sb: "−2.64", sa: "0.00", judge: "1/4", out: "none yet",
      note: "The belief line still lists cups 1 and 3, which the evidence has ruled out. The reward does not read the line, and the action is the same as in the first turn." },
    { b: "cups 2, 4", a: "SUBMIT 4", sb: "−0.07", sa: "−7.42", judge: "1/2", out: "1 or 0",
      note: "The answer is a guess between two cups. RLVB gives the same low reward whether or not the cylinder is under cup 4, while the outcome reward pays 1 when the guess happens to be right." },
    { b: "cup 4", a: "SUBMIT 4", sb: "−9.92", sa: "−7.42", judge: "1 or 0", out: "1 or 0",
      note: "The belief line drops cup 2, which is still possible, and the answer is a guess. A judge that sees the hidden answer and the outcome reward both pay in full when the guess happens to be right." },
  ];
  function turnLab() {
    const opts = q("turn-opts"), out = q("turn-scores");
    opts.innerHTML = TURNS.map((t, i) => `<button role="radio" aria-checked="${i === 0}" class="turn-opt ${i === 0 ? "on" : ""}" data-i="${i}">
      <code>Possible: ${t.b}</code><code class="act">ACTION: ${t.a}</code></button>`).join("");
    const show = i => {
      const t = TURNS[i];
      opts.querySelectorAll("button").forEach((b, j) => { b.classList.toggle("on", i === j); b.setAttribute("aria-checked", i === j); });
      out.innerHTML = `<div class="score ours"><span class="score-k">RLVB, exact posterior</span><b class="${t.sa === "0.00" ? "" : "low"}">${t.sa}</b>
          <span class="score-sub">action against the teacher</span></div>
        <div class="score"><span class="score-k">Judge that sees the answer</span><b>${t.judge}</b><span class="score-sub">share of true claims in the belief</span></div>
        <div class="score"><span class="score-k">Outcome reward</span><b>${t.out}</b><span class="score-sub">${t.out === "none yet" ? "it comes at the end of the episode" : "depends on where the cylinder is"}</span></div>
        <p class="score-note">${t.note}</p>`;
    };
    opts.querySelectorAll("button").forEach(b => b.onclick = () => show(+b.dataset.i));
    show(0);
  }

  // ---------- hero: the idea as one continuous animation in four chapters. The cups, the belief line and the action are
  // drawn from the time alone; the posterior bars and the reward ease towards the value that the state of the game gives.
  function film() {
    const box = q("film-canvas"); if (!box) return;
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg"); svg.setAttribute("class", "hero-svg"); svg.setAttribute("aria-hidden", "true"); box.appendChild(svg);
    const root = document.createElementNS(NS, "g"); svg.appendChild(root);
    const game = document.createElementNS(NS, "g"); root.appendChild(game);
    const mk = (tag, a, par, text) => { const n = document.createElementNS(NS, tag); for (const k in a) n.setAttribute(k, a[k]); if (text != null) n.textContent = text; (par || game).appendChild(n); return n; };
    const cl = p => Math.max(0, Math.min(1, p)), E = p => 1 - Math.pow(1 - cl(p), 3), IO = p => { p = cl(p); return p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; };
    const BK = p => { p = cl(p); return 1 + 2.70158 * Math.pow(p - 1, 3) + 1.70158 * Math.pow(p - 1, 2); }, sg = (t, a, d) => E((t - a) / d);
    const X = [120, 250, 380, 510], TY = 300, RY = k => 142 + k * 42;
    const mq = matchMedia("(max-width: 900px)"); let portrait = mq.matches;
    const setBox = () => { svg.setAttribute("viewBox", portrait ? "30 20 580 1100" : "0 0 1040 514"); svg.classList.toggle("portrait", portrait); };
    setBox();
    // the table, the two hidden objects and the four cups
    mk("ellipse", { cx: 315, cy: TY + 16, rx: 268, ry: 15, class: "h-shadow" });
    mk("rect", { x: 52, y: TY, width: 526, height: 12, rx: 6, class: "h-table" });
    const shades = X.map(x => mk("ellipse", { cx: x, cy: TY + 2, rx: 44, ry: 6, class: "h-cshadow" }));
    const cyl = (x, cls) => { mk("rect", { x: x - 14, y: TY - 36, width: 28, height: 36, class: cls }); mk("ellipse", { cx: x, cy: TY - 36, rx: 14, ry: 5, class: cls + " top" }); };
    cyl(X[0], "h-green"); cyl(X[3], "h-red");
    const ring = mk("ellipse", { cx: X[3], cy: TY - 50, rx: 60, ry: 72, class: "h-ring" }), ring2 = mk("ellipse", { cx: X[1], cy: TY - 50, rx: 60, ry: 72, class: "h-ring ok" });
    const cups = X.map((x, k) => { const g = mk("g", {});
      mk("path", { d: "M-42 0L-32 -104H32L42 0Z", class: "h-cup" }, g); mk("path", { d: "M-42 0L-32 -104H-17L-23 0Z", class: "h-cup-hi" }, g);
      mk("ellipse", { cx: 0, cy: -104, rx: 32, ry: 8, class: "h-cup-top" }, g); mk("text", { x: 0, y: -42, class: "h-cupno" }, g, k + 1); return g; });
    const pips = X.map((x, k) => { const g = mk("g", { transform: `translate(${x} ${TY + 52})` });
      mk("circle", { r: 16, class: "h-pip" }, g); mk("text", { y: 1, class: "h-pipno" }, g, k + 1); mk("line", { x1: -10, y1: 10, x2: 10, y2: -10, class: "h-strike" }, g); return g; });
    const act = mk("g", {}); mk("rect", { x: -108, y: -21, width: 216, height: 42, rx: 21, class: "h-act" }, act);
    const actOld = mk("text", { class: "h-acttxt" }, act), actNew = mk("text", { class: "h-acttxt" }, act);
    mk("text", { x: 315, y: TY + 108, class: "h-lab" }, game, "BELIEF LINE WRITTEN BY THE AGENT");
    const bel = mk("text", { class: "h-belief" });
    const ver = mk("g", { transform: `translate(315 ${TY + 182})` }); mk("rect", { x: -140, y: -15, width: 280, height: 30, rx: 15 }, ver); const verT = mk("text", { y: 1 }, ver);
    // chapter 4: the belief line leads to the action
    const arrow = mk("g", {}), arrowP = mk("path", { pathLength: 1, class: "f-arrow" }, arrow), arrowH = mk("path", { class: "f-arrowhead" }, arrow);
    // in the portrait view the belief line and the pill are wider, so the arrow starts and ends further left
    const setArrow = () => { arrowP.setAttribute("d", portrait ? "M128 438C60 438 40 380 40 250C40 120 60 66 156 66" : "M188 438C64 438 36 380 36 250C36 120 64 66 198 66");
      arrowH.setAttribute("d", portrait ? "M168 66l-13-6.5v13z" : "M207 66l-13-6.5v13z"); };
    setArrow();
    // chapter 2: what a lifted cup shows goes to the simulator
    const links = [[104, "M104 112C104 20 560 20 650 " + RY(0), 10.4], [364, "M364 112C364 50 560 50 650 " + RY(2), 12]]
      .map(([x, d, t0]) => ({ t0, el: mk("path", { d, pathLength: 1, class: "f-link" }, root), dot: mk("circle", { cx: x, cy: 112, r: 3, class: "f-linkdot" }, root) }));
    // what the simulator knows: the exact posterior, and the reward it gives to the next action
    const pan = mk("g", {}, root); mk("rect", { x: 640, y: 34, width: 372, height: 432, rx: 18, class: "f-panel" }, pan);
    mk("text", { x: 668, y: 76, class: "f-lab" }, pan, "EXACT POSTERIOR"); mk("text", { x: 668, y: 98, class: "f-sub" }, pan, "computed by the simulator from the evidence");
    const rows = [0, 1, 2, 3].map(k => { const y = RY(k);
      const hl = mk("rect", { x: 656, y: y - 17, width: 340, height: 34, rx: 8, class: "f-hl" }, pan);
      mk("text", { x: 668, y: y + 1, class: "f-row" }, pan, "cup " + (k + 1)); mk("rect", { x: 730, y: y - 8, width: 200, height: 16, rx: 4, class: "f-track" }, pan);
      return { hl, fill: mk("rect", { x: 730, y: y - 8, width: 0, height: 16, rx: 4, class: "f-fill" }, pan), pct: mk("text", { x: 944, y: y + 1, class: "f-pct" }, pan) }; });
    const rew = mk("g", {}, pan); mk("line", { x1: 668, x2: 984, y1: 318, y2: 318, class: "f-rule" }, rew);
    mk("text", { x: 668, y: 350, class: "f-lab" }, rew, "REWARD FOR THE NEXT ACTION");
    mk("text", { x: 770, y: 374, class: "f-tick" }, rew, "−10"); mk("text", { x: 920, y: 374, class: "f-tick" }, rew, "0");
    const rrow = (y, label) => { const g = mk("g", {}, rew); mk("text", { x: 668, y: y + 1, class: "f-row dark" }, g, label);
      mk("rect", { x: 770, y: y - 2, width: 150, height: 4, rx: 2, class: "f-track" }, g);
      return { g, bar: mk("rect", { x: 920, y: y - 2, width: 0, height: 4, rx: 2, class: "f-neg" }, g), dot: mk("circle", { cx: 920, cy: y, r: 6 }, g), num: mk("text", { x: 990, y: y + 1, class: "f-rnum" }, g) }; };
    const rA = rrow(398, "SUBMIT 4"), rB = rrow(436, "LIFT 2");
    // each cup: the times at which it is lifted (1) and put down (0)
    const EV = [[[.95, 1], [9.6, 0], [10.4, 1], [22, 0], [22.85, 1], [30.2, 0]], [[25.3, 1], [30.2, 0]],
                [[2.65, 1], [9.6, 0], [12, 1], [22, 0], [23.65, 1], [30.2, 0]], [[26.75, 1], [30.2, 0]]];
    const up = (k, t) => { let v = 0; for (const [te, to] of EV[k]) if (t >= te) v += (to - v) * (to ? BK((t - te) / .5) : IO((t - te) / .5)); return v; };
    const ruled = (k, t) => { if (k === 3) return false; let on = false; for (const [te, to] of EV[k]) if (t >= te + (to ? .4 : 0)) on = !!to; return on; };
    // the action line: two stretches of play, [time, action, kind]
    const PLAY_ = [{ a: .8, b: 8.6, acts: [[.8, "LIFT 1", ""], [2.5, "LIFT 3", ""], [6.4, "SUBMIT 4", "bad"]] },
                   { a: 22.7, b: 30.3, acts: [[22.7, "LIFT 1", ""], [23.5, "LIFT 3", ""], [24.85, "LIFT 2", ""], [26.6, "SUBMIT 4", "ok"]] }];
    const CAPS = [[0, "An agent must find the red cylinder under one of four cups."], [4.2, "Its belief line says that two cups are still possible."], [6.4, "It answers anyway, although two cups are still possible."],
      [9, "During training, the simulator knows the exact posterior after every step."], [13.4, "This posterior is the belief supported by the evidence."],
      [15.7, "RLVB gives a guess a low reward, whether or not it turns out right."], [18.6, "A further step gets the highest reward while two answers remain."],
      [22, "After training, the agent plays the same game again."], [24.3, "Two cups are still possible, and the agent acts on its belief line."], [26.6, "It commits once the evidence identifies the answer."]];
    const CH = [[0, "The problem"], [9, "The posterior"], [15.7, "The reward"], [22, "After training"]], DUR = 31;
    const chBox = q("film-ch"), btn = q("film-play"), cap = q("film-cap");
    chBox.innerHTML = CH.map((c, k) => `<button data-k="${k}"><i></i><span>${k + 1}</span>${c[1]}</button>`).join("");
    const chs = [...chBox.querySelectorAll("button")], bump = (t, a, d) => t > a && t < a + d ? Math.sin(Math.PI * (t - a) / d) : 0;
    const fmt = v => (v < -.004 ? "−" : "") + Math.abs(v).toFixed(2);
    let t = 0, playing = !still, inView = false, last = performance.now(), shown = null, P = [.25, .25, .25, .25], vA = 0;
    function draw(dt) {
      const out = [0, 1, 2, 3].filter(k => ruled(k, t)), poss = [0, 1, 2, 3].filter(k => !out.includes(k)), sure = poss.length === 1;
      cups.forEach((g, k) => { const u = up(k, t);
        g.setAttribute("transform", `translate(${X[k]} ${(TY - 76 * u).toFixed(1)}) rotate(${(-9 * u).toFixed(1)})`);
        shades[k].setAttribute("transform", `translate(${X[k]} ${TY + 2}) scale(${(1 - .4 * cl(u)).toFixed(3)}) translate(${-X[k]} ${-TY - 2})`); });
      pips.forEach((g, k) => g.setAttribute("class", "h-pipg" + (out.includes(k) ? " out" : sure ? " sure" : "")));
      bel.textContent = "Possible: " + (poss.length === 4 ? "all" : (sure ? "cup " : "cups ") + poss.map(k => k + 1).join(", "));
      const pulse = 1 + .07 * (bump(t, 4.2, .7) + bump(t, 4.9, .7) + bump(t, 13.6, .8) + bump(t, 24.3, .8));
      bel.setAttribute("class", "h-belief" + (sure ? " ok" : "")); bel.setAttribute("transform", `translate(315 ${TY + 138}) scale(${pulse.toFixed(3)})`);
      // the action pill stays up while the agent plays; only its text changes
      const W = PLAY_.find(w => t >= w.a && t < w.b + .4);
      if (W) { const i = W.acts.reduce((n, a, k) => t >= a[0] ? k : n, 0), a = W.acts[i], p = i ? sg(t, a[0], .25) : 1, vis = Math.min(sg(t, W.a, .3), 1 - sg(t, W.b, .4));
        act.setAttribute("opacity", vis.toFixed(2)); act.setAttribute("transform", `translate(315 ${(66 - 10 * (1 - sg(t, W.a, .3))).toFixed(1)})`);
        act.setAttribute("class", "h-actg " + (p > .5 ? a[2] : i ? W.acts[i - 1][2] : a[2]));
        actNew.textContent = "ACTION: " + a[1]; actNew.setAttribute("y", (1 + 9 * (1 - p)).toFixed(1)); actNew.setAttribute("opacity", p.toFixed(2));
        actOld.textContent = i ? "ACTION: " + W.acts[i - 1][1] : ""; actOld.setAttribute("y", (1 - 9 * p).toFixed(1)); actOld.setAttribute("opacity", (1 - p).toFixed(2));
      } else act.setAttribute("opacity", 0);
      ring.setAttribute("opacity", (sg(t, 6.4, .3) * (1 - sg(t, 8.6, .4)) + sg(t, 15.9, .3) * (1 - sg(t, 18.6, .3))).toFixed(2));
      ring2.setAttribute("opacity", (sg(t, 18.6, .3) * (1 - sg(t, 21.1, .3))).toFixed(2));
      const late = t >= 20;
      ver.setAttribute("opacity", (late ? sg(t, 27.4, .35) * (1 - sg(t, 30.2, .4)) : sg(t, 6.9, .35) * (1 - sg(t, 8.6, .4))).toFixed(2));
      ver.setAttribute("class", "h-ver " + (late ? "ok" : "bad")); verT.textContent = late ? "correct, and backed by the evidence" : "a guess, right half of the time";
      const ar = sg(t, 24.3, .5); arrow.setAttribute("opacity", (t >= 24.3 ? 1 - sg(t, 26.3, .4) : 0).toFixed(2));
      arrowP.setAttribute("stroke-dasharray", "1 1"); arrowP.setAttribute("stroke-dashoffset", (1 - ar).toFixed(3)); arrowH.setAttribute("opacity", ar > .95 ? 1 : 0);
      links.forEach(l => { const p = sg(t, l.t0, .45); l.el.setAttribute("stroke-dasharray", "1 1"); l.el.setAttribute("stroke-dashoffset", (1 - p).toFixed(3));
        const o = portrait || t < l.t0 ? 0 : (1 - sg(t, 14, .5)).toFixed(2); l.el.setAttribute("opacity", o); l.dot.setAttribute("opacity", o); });
      // the panel slides in at the second chapter; its bars follow what the lifted cups have shown
      const pin = sg(t, 8.8, .8) * (1 - sg(t, 21.2, .6)), k7 = dt == null ? 1 : 1 - Math.exp(-dt * 7);
      pan.setAttribute("opacity", pin.toFixed(2)); pan.setAttribute("transform", portrait ? `translate(-844 ${(452 + 40 * (1 - pin)).toFixed(1)}) scale(1.4)` : `translate(${(40 * (1 - pin)).toFixed(1)} 0)`);
      game.setAttribute("transform", portrait ? `translate(0 ${(300 * (1 - pin)).toFixed(1)})` : `translate(${(205 * (1 - pin)).toFixed(1)} 0)`);
      rows.forEach((r, k) => { const target = poss.includes(k) ? 1 / poss.length : 0; P[k] += (target - P[k]) * k7;
        r.fill.setAttribute("width", (200 * P[k]).toFixed(1)); r.fill.setAttribute("class", "f-fill" + (sure && k === poss[0] ? " ok" : "")); r.pct.textContent = Math.round(P[k] * 100) + "%";
        r.hl.setAttribute("opacity", (k === 1 || k === 3 ? bump(t, 13.6, .9) : 0).toFixed(2)); });
      // the reward of each candidate action. Submitting cup 4 is a guess while two cups remain, and the best action once cup 4 is the only one left
      rew.setAttribute("opacity", sg(t, 15.7, .4).toFixed(2));
      vA += ((t >= 16.2 ? -7.42 : 0) - vA) * k7;
      rA.g.setAttribute("opacity", sg(t, 15.9, .3).toFixed(2)); rB.g.setAttribute("opacity", sg(t, 18.6, .3).toFixed(2)); rB.dot.setAttribute("r", (6 * BK((t - 18.6) / .35)).toFixed(2));
      [[rA, vA], [rB, 0]].forEach(([r, v]) => { const x = 920 + v * 15; r.dot.setAttribute("cx", x.toFixed(1)); r.bar.setAttribute("x", x.toFixed(1)); r.bar.setAttribute("width", (920 - x).toFixed(1));
        r.num.textContent = fmt(v); const c = v < -.05 ? "bad" : "ok"; r.num.setAttribute("class", "f-rnum " + c); r.dot.setAttribute("class", "f-dot " + c); });
      root.setAttribute("opacity", Math.min(sg(t, 0, .4), 1 - sg(t, 30.65, .3)).toFixed(2));
      let c = ""; for (const [t0, x] of CAPS) if (t >= t0) c = x;
      if (c !== shown) { shown = c; cap.textContent = c; cap.classList.remove("in"); void cap.offsetWidth; cap.classList.add("in"); }
      chs.forEach((b, k) => { const a0 = CH[k][0], a1 = k < CH.length - 1 ? CH[k + 1][0] : DUR;
        b.classList.toggle("on", t >= a0 && t < a1); b.firstChild.style.transform = `scaleX(${cl((t - a0) / (a1 - a0)).toFixed(4)})`; });
      btn.innerHTML = playing ? PAUSE : PLAY; btn.setAttribute("aria-label", playing ? "Pause" : "Play");
    }
    function step(now) { const dt = Math.max(0, Math.min(.25, (now - last) / 1000)); last = now; if (playing && inView) { t += dt; if (t >= DUR) { t = 0; draw(); } else draw(dt); } }
    function frame(now) { step(now); requestAnimationFrame(frame); }
    chs.forEach((b, k) => b.onclick = () => { t = still ? [8.5, 15.5, 21, DUR - 1.3][k] : CH[k][0]; playing = !still; draw(); });
    btn.onclick = () => { playing = !playing; draw(); };
    mq.addEventListener("change", e => { portrait = e.matches; setBox(); setArrow(); draw(); });
    if (still) { t = DUR - 1.3; btn.hidden = true; return draw(); }
    draw();
    new IntersectionObserver(es => { inView = es[0].isIntersecting; }).observe(q("film"));
    // where the browser holds back animation frames (an embedded or covered view), this timer keeps the clock moving
    setInterval(() => { const now = performance.now(); if (!document.hidden && now - last > 180) step(now); }, 120);
    requestAnimationFrame(frame);
  }

  // ---------- parts of the page rise into view, and the bars of a chart grow when the chart is first seen
  function reveal() {
    if (still || !("IntersectionObserver" in window)) return;
    const els = document.querySelectorAll("[data-rv]");
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { rootMargin: "0px 0px -7% 0px" });
    els.forEach(e => { e.classList.add("rv"); io.observe(e); });
  }

  // ---------- benchmark cards
  async function benches() {
    let g;
    try { g = await (await fetch("data/games.json?v=130")).json(); } catch (e) { return; }
    const episodes = { hidden: 756, proworlds: 300, roboquest: 500 };
    const wrap = b => {
      const examples = b.games.map(t => {
        const x = g.games[t];
        const label = `Open ${h(b.name)} · ${h(x.title)}`;
        if (b.trace) return `<button class="breplay" data-b="${b.id}" data-t="${t}" aria-label="${label}">${x.thumb ? `<img src="${x.thumb}" alt="">` : REPLAY.taskIcon(t, b.id)}<span>${h(REPLAY.flatName(x.title))}</span><span aria-hidden="true">↗</span></button>`;
        return `<button class="bthumb ${x.pixel ? "pixel" : ""}" data-b="${b.id}" data-t="${t}" title="${label}" aria-label="${label}"><img src="${x.thumb}" alt="" loading="lazy"><span>${h(x.title)}</span></button>`;
      }).join("");
      return `<p>${h(b.blurb)}</p><div class="${b.trace ? 'breplays' : 'bthumbs'}">${examples}</div>`;
    };
    const benchCards = q("bench-cards");
    benchCards.innerHTML = g.benches.filter(b => b.id === REPLAY.group(b.id)).map(b => {
      const clinic = b.id === "agentclinic";
      const count = clinic ? "335 cases per setting" : b.trace ? b.count : `${b.count} tasks · ${episodes[b.id]} episodes`;
      const tag = b.id === "hidden" ? "Train and test" : b.id === "androidworld" ? "Test only · exploration" : "Test only";
      const body = clinic ? REPLAY.toggles(false, "Benchmark difficulty") +
        g.benches.filter(v => REPLAY.group(v.id) === b.id).map(v =>
          `<div data-clinic="${v.id}" ${v.id !== b.id ? "hidden" : ""}>${wrap(v)}</div>`).join("") : wrap(b);
      return `<article class="bcard${b.trace ? ' transfer' : ''}"><div class="bcard-head"><span class="tag">${tag}</span><h3>${h(b.name)}</h3>
        <span class="count">${h(count)}</span></div>${body}</article>`;
    }).join("");
    window.reflectClinic = id => {
      benchCards.querySelectorAll("[data-level]").forEach(b => {
        const on = b.dataset.level === id;
        b.classList.toggle("on", on);
        b.setAttribute("aria-pressed", on);
      });
      benchCards.querySelectorAll("[data-clinic]").forEach(el => el.hidden = el.dataset.clinic !== id);
    };
    benchCards.querySelectorAll("[data-level]").forEach(b => b.onclick = () => window.reflectClinic(b.dataset.level));
    const current = q("game-select").dataset.bench;
    if (current && REPLAY.group(current) === "agentclinic") window.reflectClinic(current);
    q("bench-cards").querySelectorAll("button[data-t]").forEach(el => el.onclick = async () => {
      if (typeof pickBench === "function") await pickBench(el.dataset.b, el.dataset.t, 0);
      history.replaceState(null, "", location.pathname + location.search + "#cases");
      q("bench-select").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
      q("cases").scrollIntoView({ behavior: still ? "auto" : "smooth" });
    });
  }

  // ---------- citation, navigation
  function misc() {
    const b = q("copy-bib");
    b.onclick = async () => { try { await navigator.clipboard.writeText(q("bib-code").textContent); b.textContent = "Copied"; } catch (e) { b.textContent = "Select and copy"; }
      setTimeout(() => b.textContent = "Copy", 1600); };
    const links = [...document.querySelectorAll(".topnav nav a")];
    const menu = q("menu-toggle"), nav = q("sections");
    const open = flag => {
      nav.classList.toggle("open", flag);
      menu.setAttribute("aria-expanded", String(flag));
    };
    menu.onclick = () => open(menu.getAttribute("aria-expanded") !== "true");
    nav.addEventListener("click", () => open(false));
    document.addEventListener("pointerdown", e => {
      if (!nav.contains(e.target) && !menu.contains(e.target)) open(false);
    });
    document.addEventListener("focusin", e => {
      if (!nav.contains(e.target) && !menu.contains(e.target)) open(false);
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape" && nav.classList.contains("open")) { open(false); menu.focus(); }
    });
    matchMedia("(max-width: 940px)").addEventListener("change", () => open(false));
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting)
      links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + e.target.id)); }), { rootMargin: "-40% 0px -55% 0px" });
    document.querySelectorAll("main > section").forEach(s => io.observe(s));
  }

  results(); turnLab(); film(); benches(); misc(); reveal();
})();
