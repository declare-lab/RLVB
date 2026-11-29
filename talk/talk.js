/* RLVB talk: slide engine, charts and scenes. Numbers come from the paper (Table 1, tab:process, tab:exact_turns,
   tab:same_state, tab:open_beliefs, tab:stop_time, eq. split) and the two example episodes from the project site data. */
(() => {
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const NS = "http://www.w3.org/2000/svg";
  const svg = (tag, a, par, text) => { const n = document.createElementNS(NS, tag); for (const k in (a || {})) n.setAttribute(k, a[k]); if (text != null) n.textContent = text; if (par) par.appendChild(n); return n; };
  const h = (html) => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstChild; };
  const D = window.RLVB_DATA;
  const slides = $$(".slide"), frame = $("#frame"), stage = $("#stage"), app = $("#app");
  const MODELS = ["Qwen3.5-4B", "Qwen3-VL-4B", "Qwen3-VL-8B"];
  let cur = -1, step = 0, timers = [], auto = true, autoT = 0, gen = 0, entered = false, pendDir = 1;
  const STILL = /^#s\d+e$/.test(location.hash);
  const T = (fn, ms) => { const id = setTimeout(fn, ms); timers.push(id); return id; };
  const clearT = () => { timers.forEach(clearTimeout); timers = []; };
  const SC = {};

  /* ---------------- chart builders ---------------- */
  function bars(el, panels, max, opt = {}) {
    let k = 0;
    const grid = (opt.ticks || []).map(t => `<i class="grid-y" style="bottom:${t / max * 100}%">${opt.tickLab ? `<span>${t}</span>` : ""}</i>`).join("");
    el.innerHTML = panels.map((p, pi) => `<div class="panel">${p.name ? `<div class="pn">${p.name}</div>` : ""}<div class="gs">${p.groups.map((g, gi) => { const top = Math.max(...g.bars.map(b => b.v));
      return `<div class="g"><div class="cols">${gi === 0 ? grid.replace(/<span>.*?<\/span>/g, m => pi === 0 ? m : "") : grid.replace(/<span>.*?<\/span>/g, "")}${g.bars.map(b => { const v = b.v / max * 100, d = (opt.stagger ?? 35) * (k++), lv = (opt.liftLab ? top : b.v) / max * 100;
        return `<div class="bw" style="--c:${b.c}${b.c === P ? ";--lc:var(--ppo-ink)" : ""}"><div class="b an bar" data-s="${b.s || 0}" style="height:${v}%;--d:${d}"></div>${b.lab ? `<div class="bv an" data-s="${b.s || 0}" style="bottom:calc(${lv}% + 6px);${b.v < top && b.c === R && g.bars.length > 3 ? "left:calc(50% + 14px);" : ""}--d:${d + 700}">${b.t ?? b.v}</div>` : ""}</div>`; }).join("")}</div><div class="gn">${g.name}</div></div>`; }).join("")}</div></div>`).join("");
  }
  function pairs(el, groups, opt = {}) {
    let k = 0, out = "";
    groups.forEach((g, gi) => {
      if (gi) out += `<div class="sep"></div>`;
      out += `<div class="gl">${g.name}</div>`;
      g.rows.forEach(r => { const lo = Math.min(r.a, r.b), hi = Math.max(r.a, r.b), down = r.b < r.a, d = 90 * (k++);
        out += `<div class="ml">${r.m}</div><div class="pr" style="--d:${d}"><div class="in">
          <i class="ln" style="left:${lo}%;width:${hi - lo}%"></i>
          <i class="pt a" style="left:${r.a}%"></i><i class="pt b" style="--a:${r.a}%;--b:${r.b}%"></i>
          ${r.p != null ? `<i class="pt p" style="left:${r.p}%"></i>` : ""}
          <span class="v a" style="${down ? `left:calc(${r.a}% + ${r.p != null && r.p >= r.a - 0.5 && r.p - r.a < 3 ? 30 : 20}px)` : `right:calc(${100 - r.a}% + 20px)`}">${r.a.toFixed(1)}</span>
          <span class="v b" style="${down ? `right:calc(${100 - r.b}% + 20px)` : `left:calc(${r.b}% + 20px)`}">${r.b.toFixed(1)}</span></div></div>`; });
    });
    el.innerHTML = out + `<div class="ax"><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div>`;
  }
  const B = "var(--base)", B2 = "var(--base2)", P = "var(--ppo)", R = "var(--acc)", G = "#3aa6a0";

  /* ---------------- static charts ---------------- */
  // s5: moves used out of 150 on Pro-Worlds, base model stating its belief; accuracy with 35 and 150 moves
  $("#trk5").innerHTML = [["Qwen3.5-4B", 19.9, 28.2, 26.1], ["Qwen3-VL-4B", 9.3, 18.2, 18.3], ["Qwen3-VL-8B", 10.2, 17.9, 17.7]].map((r, i) =>
    `<div class="trk an" style="--d:${i * 150}"><div class="th"><span class="tm">${r[0]}</span><span class="tv"><b>${r[1]}</b> moves</span><span class="ta">${r[2]} → ${r[3]}%</span></div>
     <div class="rail"><i class="an hbar" style="--d:${400 + i * 200};width:${r[1] / 150 * 100}%"></i></div></div>`).join("");

  // s7: share of the base model's answers given while its line still names several answers (range over models)
  $("#rng7").innerHTML = [["Tabletop tasks", 22, 62], ["MiniGrid, MineSweeper", 25, 43], ["Pro-Worlds", 58, 94], ["RoboQuest", 18, 38]].map((r, i) =>
    `<div style="display:grid;grid-template-columns:300px 1fr 150px;gap:20px;align-items:center;height:88px"><span style="font:600 26px var(--sans)">${r[0]}</span>
     <div style="position:relative;height:38px;background:var(--soft);border-radius:8px"><i class="an hbar" style="--d:${200 + i * 180};position:absolute;left:${r[1]}%;width:${r[2] - r[1]}%;top:0;bottom:0;background:var(--open);border-radius:8px"></i></div>
     <b class="an fade mono" style="--d:${900 + i * 180};font-size:25px;color:var(--open);white-space:nowrap">${r[1]}–${r[2]}%</b></div>`).join("");

  // s10: two episodes with the same lifts; outcome credit on every step
  (() => { const g = $("#ep10"), X = [230, 540, 850], W = 230;
    [[110, "SUBMIT 4", true, "the cylinder was under cup 4"], [390, "SUBMIT 2", false, "the cylinder was under cup 4"]].forEach(([y, sub, ok, note], e) => {
      const d0 = e * 900;
      svg("text", { x: 0, y: y + 8, style: "font:600 26px var(--sans);fill:var(--ink)", class: "an", "data-s": 0 }, g, "Episode " + (e + 1)).style.setProperty("--d", d0);
      ["LIFT 1", "LIFT 3", sub].forEach((a, i) => {
        const n = svg("g", { class: "an pop", style: `--d:${d0 + 200 + i * 220}` }, g), last = i === 2;
        svg("rect", { x: X[i], y: y - 42, width: W, height: 84, rx: 14, style: last ? `fill:var(--chip);stroke:none` : "", class: last ? "" : "node" }, n);
        svg("text", { x: X[i] + W / 2, y, "text-anchor": "middle", "dominant-baseline": "central", style: `font:600 26px var(--mono);fill:${last ? "var(--chip-ink)" : "var(--ink)"}` }, n, a);
        if (i) svg("path", { d: `M${X[i] - 80} ${y} H${X[i]}`, class: "edge an draw", style: `--len:80;--d:${d0 + 200 + i * 220}` }, g);
        const c = svg("g", { class: "an", "data-s": 1, style: `--d:${e * 500 + i * 160}` }, g);
        svg("rect", { x: X[i] + W / 2 - 46, y: y + 62, width: 92, height: 48, rx: 24, style: `fill:${ok ? "var(--ok-soft)" : "var(--bad-soft)"};stroke:${ok ? "var(--ok)" : "var(--bad)"};stroke-width:1.5` }, c);
        svg("text", { x: X[i] + W / 2, y: y + 87, "text-anchor": "middle", "dominant-baseline": "central", style: `font:600 24px var(--mono);fill:${ok ? "var(--ok)" : "var(--bad)"}` }, c, ok ? "+" : "−").style.font = "600 32px var(--mono)";
      });
      const o = svg("g", { class: "an pop", style: `--d:${d0 + 950}` }, g);
      svg("path", { d: `M${X[2] + W} ${y} H${X[2] + W + 90}`, class: "edge" }, o);
      svg("circle", { cx: X[2] + W + 122, cy: y, r: 28, style: `fill:${ok ? "var(--ok)" : "var(--bad)"}` }, o);
      svg("path", { d: ok ? `M${X[2] + W + 110} ${y + 1} l9 9 l16 -18` : `M${X[2] + W + 112} ${y - 10} l20 20 m0 -20 l-20 20`, style: "fill:none;stroke:var(--bg);stroke-width:5;stroke-linecap:round;stroke-linejoin:round" }, o);
      svg("text", { x: X[2] + W + 176, y: y - 12, style: `font:600 28px var(--sans);fill:${ok ? "var(--ok)" : "var(--bad)"}` }, o, ok ? "a lucky guess" : "an unlucky guess");
      svg("text", { x: X[2] + W + 176, y: y + 24, style: "font:400 22px var(--sans);fill:var(--ink2)" }, o, note);
    });
    const b = svg("g", { class: "an", "data-s": 2 }, g);
    svg("rect", { x: X[0] - 22, y: 40, width: X[1] + W - X[0] + 44, height: 500, rx: 22, style: "fill:none;stroke:var(--open);stroke-width:2.5;stroke-dasharray:10 8" }, b);
    svg("text", { x: X[0] - 22, y: 592, style: "font:500 36px var(--serif);fill:var(--open)" }, b, "The same two lifts get opposite credit.");
    svg("text", { x: X[0] - 22, y: 632, style: "font:400 26px var(--sans);fill:var(--ink2)" }, b, "Their credit depends only on the final guess. GRPO gives every step the advantage of its episode.");
  })();

  // s11: one check at the end (RLVR) against a check after every step (RLVB)
  (() => { const g = $("#tl11"), N = 6, X0 = 420, DX = 185, cnt = [4, 4, 3, 2, 2, 1];
    [[100, "RLVR", "RL with verifiable rewards", false], [470, "RLVB", "RL with verifiable beliefs", true]].forEach(([y, nm, sub, rl]) => {
      svg("text", { x: 0, y: y - 6, style: `font:500 52px var(--serif);fill:${rl ? "var(--acc)" : "var(--ink)"}`, class: "an", "data-s": rl ? 1 : 0 }, g, nm);
      svg("text", { x: 0, y: y + 32, style: "font:500 22px var(--mono);fill:var(--ink3)", class: "an", "data-s": rl ? 1 : 0 }, g, sub);
      svg("path", { d: `M${X0} ${y} H${X0 + DX * (N - 1)}`, class: "edge an draw", "data-s": rl ? 1 : 0, style: "--len:1100" }, g);
      if (rl) svg("text", { x: 0, y: y - 100, style: "font:500 19px var(--mono);fill:var(--open);letter-spacing:.08em", class: "an", "data-s": 1 }, g, "ANSWERS STILL POSSIBLE");
      for (let i = 0; i < N; i++) { const x = X0 + DX * i, last = i === N - 1, s = rl ? 1 : 0, d = 250 + i * 170;
        const n = svg("g", { class: "an pop", "data-s": s, style: `--d:${d}` }, g);
        svg("circle", { cx: x, cy: y, r: last ? 22 : 14, style: `fill:${last ? "var(--ink)" : "var(--bg)"};stroke:var(--ink2);stroke-width:2.5` }, n);
        svg("text", { x, y: y + 62, "text-anchor": "middle", style: "font:500 21px var(--mono);fill:var(--ink3)" }, n, last ? "answer" : "step " + (i + 1));
        if (rl || last) { const c = svg("g", { class: "an pop", "data-s": s, style: `--d:${rl ? d + 350 : 1500}` }, g), cy = rl ? y - 205 : y - 70;
          if (rl) for (let j = 0; j < 4; j++) { const on = j < cnt[i], hh = on ? 110 / cnt[i] + 16 : 126;
            svg("rect", { x: x - 58 + j * 30, y: y - 40 - hh, width: 24, height: hh, rx: 4, style: on ? `fill:${cnt[i] === 1 ? "var(--ok)" : "var(--open)"}` : "fill:var(--soft);stroke:var(--ink3);stroke-width:1.5;stroke-dasharray:4 4;opacity:.75" }, c); }
          svg("circle", { cx: x, cy, r: 19, style: `fill:${rl ? "var(--acc)" : "var(--ink)"}` }, c);
          svg("path", { d: `M${x - 9} ${cy + 1} l7 7 l12 -14`, style: "fill:none;stroke:var(--bg);stroke-width:3.5;stroke-linecap:round;stroke-linejoin:round" }, c); }
      }
      svg("text", { x: X0 + DX * (N - 1) + 56, y: y + 9, style: `font:500 28px var(--sans);fill:${rl ? "var(--acc)" : "var(--ink2)"}`, class: "an", "data-s": rl ? 1 : 0, }, g, rl ? "checked at every step" : "checked once").style.setProperty("--d", 1700);
    });
  })();

  // s15: four turns sampled at the same history (cups 2 and 4 remain), action term of the reward
  (() => { const rows = [["Possible: cups 2, 4", "LIFT 2", 0, 4.95], ["Possible: all", "LIFT 2", 0, 4.95], ["Possible: cups 2, 4", "SUBMIT 4", -7.42, -4.95], ["Possible: cup 4", "SUBMIT 4", -7.42, -4.95]];
    $("#turns15").innerHTML = rows.map((r, i) => { const up = r[3] > 0;
      return `<div class="an" style="--d:${i * 140}"><div style="position:relative;border:1.5px solid var(--line2);border-radius:20px;padding:26px 26px 24px;background:var(--bg)">
        <div class="an fade" data-s="1" style="--d:${i * 100};position:absolute;inset:-2px;border-radius:21px;border:3px solid ${up ? "var(--acc)" : "transparent"};background:transparent"></div>
        <p class="lab">Turn ${i + 1} · thinking</p>
        <div style="margin-top:12px;display:grid;gap:8px"><i style="height:9px;border-radius:5px;background:var(--line);width:92%"></i><i style="height:9px;border-radius:5px;background:var(--line);width:${70 + i * 6}%"></i><i style="height:9px;border-radius:5px;background:var(--line);width:${48 + i * 9}%"></i></div>
        <p class="bl" style="margin-top:22px;font-size:23px">${r[0]}</p>
        <div style="margin-top:14px"><span class="chip">${r[1]}</span></div>
        <div style="margin-top:24px;padding-top:18px;border-top:1px solid var(--line);display:flex;justify-content:space-between;align-items:baseline;position:relative">
          <span class="lab">reward</span><b class="mono" style="font-size:30px;color:${r[2] ? "var(--bad)" : "var(--ok)"}">${r[2] ? "−7.42" : "0.00"}</b></div>
        <div class="an" data-s="1" style="--d:${200 + i * 100};display:flex;justify-content:space-between;align-items:baseline;margin-top:10px;position:relative">
          <span class="lab">weight</span><b class="mono" style="font-size:30px;color:${up ? "var(--acc)" : "var(--ink3)"}">${up ? "+4.95 ↑" : "−4.95 ↓"}</b></div>
      </div></div>`; }).join(""); })();

  // s18: Table 1, block "150 moves on every task". Order of benchmarks: HiddenGames, Pro-Worlds, RoboQuest.
  // Rows per model: Base (w/ belief), PPO (belief + action), RLVB. Other baselines have no 150-move test.
  (() => { const T150 = { "Qwen3.5-4B": [[43.7, 26.1, 43.5], [46.3, 39.2, 58.0], [50.7, 54.0, 63.1]],
      "Qwen3-VL-4B": [[27.1, 18.3, 34.0], [27.2, 14.0, 39.0], [39.9, 44.6, 63.9]],
      "Qwen3-VL-8B": [[27.5, 17.7, 39.0], [31.0, 14.7, 51.4], [34.7, 53.1, 65.5]] };
    const C = [B2, P, R];
    bars($("#bars18"), Object.keys(T150).map(m => ({ name: m, groups: ["HiddenGames", "Pro-Worlds", "RoboQuest"].map((bn, j) =>
      ({ name: bn, bars: T150[m].map((row, k) => ({ v: row[j], c: C[k], s: k, lab: true, t: row[j].toFixed(1) })) })) })), 70, { stagger: 30, ticks: [0, 20, 40, 60], tickLab: true });
  })();

  // s20: Pro-Worlds accuracy with 35 and 150 moves (tab:budget in the supplement, three seeds)
  (() => { const g = $("#slope20"), Y = v => 610 - v / 60 * 500, PW = { "Qwen3.5-4B": [[28.2, 26.1], [29.1, 39.2], [32.1, 54.0]], "Qwen3-VL-4B": [[18.2, 18.3], [15.1, 14.0], [28.7, 44.6]], "Qwen3-VL-8B": [[17.9, 17.7], [16.9, 14.7], [29.9, 53.1]] };
    const col = [B2, P, R], ink = [B2, "var(--ppo-ink)", R], nm = ["Base, stating its belief", "PPO, judged belief reward", "RLVB"];
    
    // spread labels at one end so that none sits closer than 26px to the next
    const spread = ys => { const o = ys.map((y, k) => ({ y, k })).sort((p, q) => p.y - q.y); for (let r = 0; r < 3; r++) for (let i = 1; i < o.length; i++) if (o[i].y - o[i - 1].y < 26) { const m = (o[i].y + o[i - 1].y) / 2; o[i - 1].y = m - 13; o[i].y = m + 13; } const out = []; o.forEach(p => out[p.k] = p.y); return out; };
    Object.keys(PW).forEach((m, pi) => { const x0 = pi * 385 + 150, x1 = x0 + 190;
      svg("text", { x: x0 + 95, y: 84, "text-anchor": "middle", style: "font:600 26px var(--sans);fill:var(--ink)" }, g, m);
      [0, 20, 40, 60].forEach(t => { svg("path", { d: `M${x0 - 90} ${Y(t)} H${x1 + 90}`, style: "stroke:var(--line);stroke-width:1" }, g); if (!pi) svg("text", { x: x0 - 104, y: Y(t) + 7, "text-anchor": "end", style: "font:500 19px var(--mono);fill:var(--ink3)" }, g, t); });
      ["35", "150 moves"].forEach((t, i) => svg("text", { x: i ? x1 : x0, y: 650, "text-anchor": "middle", style: "font:500 20px var(--mono);fill:var(--ink3)" }, g, t));
      const ya = spread(PW[m].map(v => Y(v[0]))), yb = spread(PW[m].map(v => Y(v[1])));
      PW[m].forEach(([a, b], k) => { const rl = k === 2, st = rl ? 1 : 0, d = rl ? pi * 150 : k * 250 + pi * 120, len = Math.hypot(190, Y(a) - Y(b)) + 2, halo = ";paint-order:stroke;stroke:var(--bg);stroke-width:6px";
        svg("path", { d: `M${x0} ${Y(a)} L${x1} ${Y(b)}`, class: "an draw", "data-s": st, style: `--len:${len};--d:${d + 200};fill:none;stroke:${col[k]};stroke-width:${rl ? 5 : 3};stroke-linecap:round` }, g);
        svg("circle", { cx: x0, cy: Y(a), r: rl ? 9 : 7, class: "an pop", "data-s": st, style: `--d:${d};fill:${col[k]}` }, g);
        svg("circle", { cx: x1, cy: Y(b), r: rl ? 9 : 7, class: "an pop", "data-s": st, style: `--d:${d + 1100};fill:${col[k]}` }, g);
        svg("text", { x: x0 - 16, y: ya[k] + 7, "text-anchor": "end", class: "an fade", "data-s": st, style: `--d:${d};font:${rl ? 600 : 500} 20px var(--mono);fill:${ink[k]}${halo}` }, g, a.toFixed(1));
        svg("text", { x: x1 + 16, y: yb[k] + 7, class: "an fade", "data-s": st, style: `--d:${d + 1200};font:${rl ? 600 : 500} ${rl ? 24 : 20}px var(--mono);fill:${ink[k]}${halo}` }, g, b.toFixed(1));
      });
    });
  })();

  // s21: answers given before the evidence is sufficient, 150 moves (tab:process); p = PPO with a judge
  const byBench = (rows) => ["HiddenGames", "Pro-Worlds", "RoboQuest"].map((bn, j) => ({ name: bn, rows: MODELS.map((m, i) => ({ m, a: rows[i][j][0], b: rows[i][j][1], p: rows[i][j][2] })) }));
  pairs($("#prem21"), byBench([[[64.8, 16.7, 59.8], [94.7, 46.0, 76.3], [46.0, 21.6, 26.1]], [[96.8, 38.7, 97.6], [100, 57.0, 100], [61.6, 17.9, 60.1]], [[87.4, 44.6, 79.8], [100, 48.9, 99.7], [55.8, 16.4, 37.8]]]));
  // s24: share of turns with an exact belief line (tab:exact_turns)
  pairs($("#exact24"), byBench([[[45.4, 68.3], [82.5, 57.7], [84.3, 86.4]], [[47.7, 28.3], [80.2, 57.5], [70.5, 75.9]], [[48.4, 24.8], [81.4, 59.3], [74.2, 85.0]]]));
  // s27: open beliefs, share of those turns on which the agent answers (tab:open_beliefs); a = PPO with a judge
  pairs($("#open27"), ["Tabletop", "Pro-Worlds", "RoboQuest"].map((bn, j) => ({ name: bn, rows: MODELS.map((m, i) => { const v = [[[8.3, 8.7], [82.5, 2.9], [30.7, 0.3]], [[1.5, 0.1], [20.7, 0.2], [12.7, 0.2]], [[2.8, 1.8], [10.8, 1.7], [5.9, 0.9]]][j][i]; return { m, a: v[0], b: v[1] }; }) })));

  // s23: gain = more evidence + same evidence (eq. split)
  $("#split23").innerHTML = `<div style="display:grid;grid-template-columns:260px 1fr;height:34px"><span></span><div style="position:relative;margin-left:220px"><span class="lab" style="position:absolute;right:0;top:0;white-space:nowrap">Total gain</span></div></div>` + [["HiddenGames", 21.5, -8.6, 12.9], ["Pro-Worlds", 34.8, -5.0, 29.8], ["RoboQuest", 28.0, 2.0, 30.0]].map((r, i) => { const K = 22, neg = r[2] < 0;
    return `<div style="display:grid;grid-template-columns:260px 1fr;align-items:center;height:170px"><span style="font:600 32px var(--sans)">${r[0]}</span>
      <div style="position:relative;height:170px;margin-left:220px;border-left:2px solid var(--ink2)">
        <i class="an hbar" style="--d:${i * 200};position:absolute;left:0;top:36px;bottom:36px;width:${r[1] * K}px;background:var(--acc);border-radius:0 8px 8px 0"></i>
        <b class="an fade mono" style="--d:${i * 200 + 600};position:absolute;left:${r[1] * K - 100}px;top:67px;font-size:27px;color:#fff">+${r[1].toFixed(1)}</b>
        <i class="an hbar ${neg ? "r" : ""}" data-s="1" style="--d:${i * 150};position:absolute;${neg ? `right:100%` : `left:${r[1] * K + 3}px`};top:36px;bottom:36px;width:${Math.abs(r[2]) * K}px;background:repeating-linear-gradient(45deg,#8f919d 0 5px,#c6c7cf 5px 10px);border-radius:${neg ? "8px 0 0 8px" : "0 8px 8px 0"}"></i>
        <b class="an fade mono" data-s="1" style="--d:${i * 150 + 500};position:absolute;${neg ? `right:calc(100% + 14px)` : `left:${(r[1] + r[2]) * K + 16}px`};top:67px;font-size:27px;color:${neg ? "#0c0c0e" : "var(--ink2)"};${neg ? "background:#fff;border-radius:4px;padding:0 6px;" : ""}">${neg ? "−" : "+"}${Math.abs(r[2]).toFixed(1)}</b>
        <b class="an fade" data-s="2" style="--d:${i * 150};position:absolute;right:0;top:52px;font:500 56px var(--serif);white-space:nowrap">+${r[3].toFixed(1)}</b>
      </div></div>`; }).join("");

  // s25: evidence added by the first step, same states
  bars($("#bars25"), [{ groups: [["HiddenGames", [17.7, 17.8, 17.6]], ["Pro-Worlds", [1.2, 1.4, 1.5]], ["RoboQuest", [18.0, 18.8, 18.8]]].map(([n, v]) => ({ name: n, bars: v.map((x, k) => ({ v: x, c: [B2, P, R][k], lab: true, t: x.toFixed(1) })) })) }], 22, { stagger: 110, ticks: [0, 5, 10, 15, 20], tickLab: true });
  // s26: commits at the same state with insufficient evidence (tab:same_state)
  bars($("#bars26"), [["Tabletop", [[20, 2], [84, 5], [57, 10]]], ["Pro-Worlds", [[7, 1], [22, 1], [24, 1]]], ["RoboQuest", [[26, 10], [38, 6], [31, 7]]]].map(([n, v]) => ({ name: n, groups: v.map((x, i) => ({ name: MODELS[i], bars: [{ v: x[0], c: B2, lab: true }, { v: x[1], c: R, lab: true }] })) })), 95, { stagger: 60 });
  // s30: submits the look-alike cup after lifting it
  bars($("#bars30"), [{ groups: [["Qwen3.5-4B", [50, 24]], ["Qwen3-VL-4B", [70, 33]], ["Qwen3-VL-8B", [74, 61]]].map(([n, v]) => ({ name: n, bars: [{ v: v[0], c: B2, lab: true }, { v: v[1], c: R, lab: true }] })) }], 90, { stagger: 90 });

  // s28: when the agent commits on the Tabletop tasks (tab:stop_time): early, on time, +1, +2 or more; steps
  (() => { const ST = [["Qwen3.5-4B", [[43.6, 52.6, 3.1, 0.8, 1.8], [39.1, 56.4, 3.6, 0.9, 1.8], [5.4, 49.1, 23.1, 22.3, 3.0]]], ["Qwen3-VL-4B", [[95.0, 5.0, 0, 0, 0.2], [96.3, 3.7, 0, 0, 0.2], [10.4, 43.7, 18.2, 27.7, 3.0]]], ["Qwen3-VL-8B", [[79.7, 18.6, 1.4, 0.3, 0.6], [68.1, 30.4, 1.1, 0.3, 0.9], [23.0, 38.2, 13.7, 25.1, 2.7]]]];
    const col = ["var(--bad)", "var(--ok)", "#7cc8a9", "#c3c5ce"]; let k = 0, out = "";
    ST.forEach(([m, rows], gi) => { if (gi) out += `<div class="sep"></div>`; out += `<div class="gl">${m}</div>`;
      rows.forEach((r, i) => { const d = 70 * (k++); out += `<div class="ml ${i === 2 ? "rl" : ""}">${["Base, belief", "PPO, judge", "RLVB"][i]}</div><div class="sb an hbar" data-s="${i === 2 ? 1 : 0}" style="--d:${i === 2 ? gi * 150 : d}">${r.slice(0, 4).map((v, j) => v ? `<i style="--c:${col[j]};flex:${v} 0 0;${j === 0 && v > 4 ? "display:flex;align-items:center;padding-left:10px;font:600 19px var(--mono);font-style:normal;color:#fff;box-sizing:border-box" : ""}">${j === 0 && v > 4 ? Math.round(v) + "%" : ""}</i>` : "").join("")}</div><div class="st an fade" data-s="${i === 2 ? 1 : 0}" style="--d:${i === 2 ? gi * 150 + 500 : d + 600}">${r[4].toFixed(1)}</div>`; }); });
    $("#stk28").innerHTML = `<div></div><div></div><div></div><div class="st" style="font:500 19px var(--mono);letter-spacing:.1em;color:var(--ink3)">STEPS</div>` + out; })();

  // s29: how often the evidence becomes sufficient for RLVB (lowest and highest of three models)
  $("#reach29").innerHTML = [["Tabletop tasks", 77, 95, "77–95%", "large gain", R], ["Pro-Worlds, 150 moves", 43, 52, "43–52%", "large gain", R], ["Pro-Worlds, 35 moves", 10, 14, "10–14%", "smaller gain", B2], ["MiniGrid, MineSweeper", 0, 6.3, "≤6.3%", "no gain", "var(--bad)"]].map((r, i) =>
    `<span>${r[0]}</span><div style="position:relative;height:30px;background:var(--line);border-radius:6px"><i class="an hbar" data-s="1" style="--d:${200 + i * 160};position:absolute;left:${r[1]}%;top:0;bottom:0;width:${Math.max(r[2] - r[1], 4)}%;background:${r[5]};border-radius:6px"></i></div><b class="mono" style="font-size:22px;white-space:nowrap">${r[3]}</b><span style="color:${r[5]};font-weight:600;white-space:nowrap">${r[4]}</span>`).join("");

  /* ---------------- cups ---------------- */
  function cups(el, withPost) {
    const X = [150, 383, 617, 850], TY = 330, api = { g: [], pb: [], pv: [] };
    svg("rect", { x: 30, y: TY, width: 940, height: 16, rx: 8, class: "tbl" }, el);
    const cyl = (x, c1, c2) => { svg("rect", { x: x - 24, y: TY - 62, width: 48, height: 62, style: `fill:${c1}` }, el); svg("ellipse", { cx: x, cy: TY - 62, rx: 24, ry: 8, style: `fill:${c2}` }, el); };
    cyl(X[0], "#2e9e5b", "#62c48b"); cyl(X[3], "#d0402f", "#ea8172");
    X.forEach((x, i) => { const g = svg("g", { class: "cupg" }, el);
      svg("path", { d: `M${x - 58} ${TY - 160} H${x + 58} L${x + 82} ${TY} H${x - 82} Z`, class: "cup" }, g);
      svg("ellipse", { cx: x, cy: TY - 160, rx: 58, ry: 11, class: "cuptop" }, g);
      svg("text", { x, y: TY - 72, class: "cupno" }, g, i + 1); api.g.push(g);
      if (withPost) { svg("rect", { x: x - 38, y: -200, width: 76, height: 150, rx: 8, class: "pbt" }, el);
        api.pb.push(svg("rect", { x: x - 38, y: -200, width: 76, height: 150, rx: 8, class: "pb" }, el));
        api.pv.push(svg("text", { x, y: -14, class: "pv" }, el, "")); } });
    if (withPost) svg("text", { x: 30, y: -222 + 12, class: "pvl" }, el, "");
    api.ring = svg("ellipse", { cx: X[3], cy: TY - 76, rx: 108, ry: 112, class: "ring" }, el);
    api.lift = a => api.g.forEach((g, i) => g.classList.toggle("up", a.includes(i + 1)));
    api.post = p => p.forEach((v, i) => { api.pb[i].style.transform = `scaleY(${Math.max(v, .012)})`; api.pb[i].classList.toggle("one", v === 1); api.pv[i].textContent = ({ 0: "0", 0.25: "¼", 0.5: "½", 1: "1" })[v] ?? "⅓"; api.pv[i].style.fill = v ? "" : "var(--ink3)"; });
    return api;
  }
  function type(el, text, ms = 28, done) { el.textContent = ""; let i = 0; (function t() { el.textContent = text.slice(0, ++i); if (i < text.length) T(t, ms); else if (done) done(); })(); }

  const c6 = cups($("#cups6"), false), c12 = cups($("#cups12"), true);
  SC.s6 = { enter() { const bl = $("#c6-bl"), act = $("#c6-act"), x = $("#c6-x");
    if (STILL) { c6.lift([1, 3]); bl.textContent = "Possible: cups 2, 4"; act.textContent = "SUBMIT 4"; act.className = "chip bad"; act.style.opacity = x.style.opacity = 1; c6.ring.classList.add("show"); return; }
    (function loop() { c6.lift([]); c6.ring.classList.remove("show"); bl.textContent = ""; act.style.opacity = 0; x.style.opacity = 0; act.className = "chip";
      T(() => { c6.lift([1]); type(bl, "Possible: cups 2, 3, 4"); }, 900);
      T(() => { c6.lift([1, 3]); type(bl, "Possible: cups 2, 4"); }, 2700);
      T(() => { act.textContent = "SUBMIT 4"; act.style.opacity = 1; act.classList.add("bad"); }, 4700);
      T(() => { c6.ring.classList.add("show"); x.style.opacity = 1; }, 5300);
      T(loop, 10500); })(); } };
  SC.s12 = { step(n) { c12.lift([[], [1], [1, 3], [1, 2, 3]][n]); c12.post([[.25, .25, .25, .25], [0, .33, .33, .33], [0, .5, 0, .5], [0, 0, 0, 1]][n]); c12.ring.classList.toggle("show", n === 3); c12.ring.classList.add("ok"); }, leave() { SC.s12.step(0); } };

  /* ---------------- s3: the kitchen episodes ---------------- */
  function lane(id, run, ms, okEnd) { const el = $(id), dots = $(".dots", el), act = $(".act", el), fb = $(".fb", el), bl = $(".bl", el), tn = $(".tn", el), res = $(".res", el), n = run.a.length;
    let lt = []; const LT = (f, ms) => { const id = setTimeout(f, ms); lt.push(id); return id; };
    const ltype = (el2, text, ms2, done) => { el2.textContent = ""; let i = 0; (function t() { el2.textContent = text.slice(0, ++i); if (i < text.length) LT(t, ms2); else if (done) done(); })(); };
    const reset = () => { lt.forEach(clearTimeout); lt = []; dots.innerHTML = "<i></i>".repeat(n); act.textContent = "…"; act.className = "chip act ghost"; fb.textContent = ""; bl.textContent = ""; tn.textContent = "turn 0"; res.classList.remove("show"); };
    reset();
    const finish = () => { reset(); const ds = [...dots.children], i = n - 1; ds.forEach((d, k) => { d.classList.add("on"); if (/blue mug|red can/.test(run.fb[k] || "") && !/start/.test(run.fb[k])) d.classList.add("hit"); });
      ds[i].classList.add("end", okEnd ? "okend" : "badend"); tn.textContent = "submits at turn " + n; act.textContent = run.a[i]; act.className = "chip act" + (okEnd ? " ok" : " bad"); bl.textContent = run.b[i]; res.classList.add("show"); };
    return { reset, finish, play() { reset(); const ds = [...dots.children];
      for (let i = 0; i < n; i++) LT(() => { ds[i].classList.add("on"); const last = i === n - 1; tn.textContent = (last ? "submits at turn " : "turn ") + (i + 1);
        act.textContent = run.a[i]; act.className = "chip act" + (last ? (okEnd ? " ok" : " bad") : " ghost");
        fb.textContent = last ? "" : run.fb[i].replace(/\.$/, ""); if (/blue mug|red can/.test(run.fb[i] || "") && !/start/.test(run.fb[i])) ds[i].classList.add("hit");
        if (last) { ds[i].classList.add("end", okEnd ? "okend" : "badend"); ltype(bl, run.b[i], 14, () => res.classList.add("show")); } else bl.textContent = run.b[i]; }, 500 + i * ms); } };
  }
  const kb = lane("#k-base", D.kitchen.base_b, 520, false), kr = lane("#k-rlvb", D.kitchen.rlvb_grpo, 400, true);
  SC.s3 = { enter(dir) { kr.reset(); if (dir === 1) kb.play(); else kb.finish(); }, step(n, dir) { if (n === 1 && dir === 1) kr.play(); else if (n === 1) { kb.finish(); kr.finish(); } else if (dir < 0) { kr.reset(); } }, leave() { kb.reset(); kr.reset(); } };

  /* ---------------- s4: the Pro-Worlds board ---------------- */
  (() => { const run = D.candle.base_b, fog = $("#pw-board .fog"), win = $("#pw-board .win"), cands = $("#pw-cands");
    fog.innerHTML = "<i></i>".repeat(100); cands.innerHTML = D.candle.members.map((m, i) => `<span>${i + 1} · ${m}</span>`).join("");
    const cells = [...fog.children], cs = [...cands.children], truth = D.candle.members.indexOf(D.candle.rlvb_grpo.ans);
    const at = i => { const [x, y] = run.sites[i]; win.style.left = x * 10 + "%"; win.style.top = y * 10 + "%"; cells[y * 10 + x].classList.add("seen"); };
    const paint = (i, last) => { at(i); const b = run.b[i]; $("#pw-mv").textContent = "MOVE " + i; $("#pw-fill").style.width = i / 35 * 100 + "%"; $("#pw-bl").textContent = b;
      const keep = /all/.test(b) ? [1, 2, 3, 4, 5, 6, 7, 8] : (b.match(/\d+/g) || []).map(Number); cs.forEach((c, k) => c.classList.toggle("out", !keep.includes(k + 1)));
      const act = $("#pw-act"); act.textContent = run.a[i]; if (last) act.className = "chip bad"; };
    const verdict = () => { const pick = +run.a[run.a.length - 1].match(/\d+/)[0] - 1; cs[pick].classList.add("pick"); cs[truth].classList.add("truth"); $("#pw-end").classList.add("show"); };
    const clear = () => { cells.forEach(c => c.classList.remove("seen")); cs.forEach(c => c.className = ""); $("#pw-end").classList.remove("show"); const act = $("#pw-act"); act.className = "chip ghost"; act.textContent = "…"; $("#pw-bl").textContent = ""; $("#pw-fill").style.width = 0; $("#pw-mv").textContent = "MOVE 0"; at(0); };
    SC.s4 = { enter(dir) { clear(); const n = run.sites.length;
      if (dir !== 1) { for (let i = 0; i < n; i++) paint(i, i === n - 1); verdict(); return; }
      run.sites.forEach((s, i) => T(() => { paint(i, i === n - 1); if (i === n - 1) T(verdict, 600); }, 900 + i * 420)); }, leave() { clear(); } };
  })();

  /* ---------------- s33: one sequence against several turns at one state ---------------- */
  (() => { const g = $("#tl33"); let els = [];
    const E = (tag, a, from, to, text, cls) => { const n = svg(tag, a, g, text); n.classList.add("e"); if (cls) cls.split(" ").forEach(c => n.classList.add(c)); els.push([n, from, to ?? 99]); return n; };
    const chip = (x, y, w, label, from, to, st) => { const c = svg("g", {}, g); c.classList.add("e", "pop"); els.push([c, from, to ?? 99]);
      svg("rect", { x: x - w / 2, y: y - 26, width: w, height: 52, rx: 12, class: "chipr", style: st || "" }, c); svg("text", { x, y, class: "chipt" }, c, label); return c; };
    svg("path", { d: "M864 0 V690", style: "stroke:var(--line2);stroke-width:1.5;stroke-dasharray:6 8" }, g);
    // ---- left: one sampled sequence
    svg("text", { x: 0, y: 34, class: "hd" }, g, "RLVR and process rewards");
    svg("text", { x: 0, y: 72, class: "sb" }, g, "ONE SAMPLED SEQUENCE");
    const LX = [20, 190, 360, 530, 700], LY = 230, acts = ["LIFT 1", "LIFT 3", "LIFT 2", "SUBMIT 4"];
    svg("path", { d: `M${LX[0]} ${LY} H${LX[4]}`, style: "stroke:var(--line2);stroke-width:2.5" }, g);
    LX.forEach((x, i) => svg("circle", { cx: x, cy: LY, r: i === 4 ? 0 : 13, class: "st" }, g));
    acts.forEach((a, i) => chip((LX[i] + LX[i + 1]) / 2, LY - 62, 150, a, i + 1));
    const tok = svg("circle", { cx: LX[0], cy: LY, r: 9, class: "tok", style: "fill:var(--open)" }, g);
    const oc = svg("g", {}, g); oc.classList.add("e", "pop"); els.push([oc, 5, 99]);
    svg("circle", { cx: LX[4], cy: LY, r: 26, style: "fill:var(--ok)" }, oc); svg("path", { d: `M${LX[4] - 11} ${LY + 1} l8 8 l15 -17`, style: "fill:none;stroke:#fff;stroke-width:4.5;stroke-linecap:round;stroke-linejoin:round" }, oc);
    E("text", { x: LX[4] + 38, y: LY + 7, style: "font:500 20px var(--mono);fill:var(--ok)" }, 5, 99, "outcome 1");
    // GRPO: one outcome credits every step
    acts.forEach((a, i) => { const x = (LX[i] + LX[i + 1]) / 2; const c = svg("g", {}, g); c.classList.add("e", "pop"); els.push([c, 6, 9]);
      svg("rect", { x: x - 44, y: LY + 44, width: 88, height: 44, rx: 22, style: "fill:var(--ok-soft);stroke:var(--ok);stroke-width:1.5" }, c); svg("text", { x, y: LY + 66, "text-anchor": "middle", "dominant-baseline": "central", style: "font:600 26px var(--mono);fill:var(--ok)" }, c, "+"); });
    E("path", { d: `M${LX[4] - 30} ${LY + 120} H${LX[0] + 60}`, style: "fill:none;stroke:var(--ok);stroke-width:2.5;stroke-dasharray:7 7" }, 6, 9);
    E("text", { x: 0, y: LY + 232, class: "capn" }, 6, 9, "GRPO: one outcome credits every step of the sequence.");
    // PPO: a judge and a critic give each step its own reward
    [34, 62, 22, 78].forEach((hh, i) => { const x = (LX[i] + LX[i + 1]) / 2; E("rect", { x: x - 30, y: LY + 170 - hh, width: 60, height: hh, rx: 6, style: "fill:var(--ppo)" }, 9, 99, null, "pop"); });
    E("path", { d: `M${LX[0] + 40} ${LY + 172} H${LX[4] - 40}`, style: "stroke:var(--line2);stroke-width:1.5" }, 9, 99);
    E("text", { x: 0, y: LY + 232, class: "capn" }, 9, 99, "PPO: a judge and a critic give each step its own reward.");
    svg("text", { x: 0, y: 640, style: "font:500 30px var(--serif);fill:var(--ink)" }, g, "The steps are credited along one sequence.");
    svg("text", { x: 0, y: 680, class: "capn" }, g, "A step is never compared with another choice at the same state.");
    // ---- right: several turns at one state
    const RX = 928;
    svg("text", { x: RX, y: 34, class: "hd rl" }, g, "RLVB");
    svg("text", { x: RX, y: 72, class: "sb" }, g, "SEVERAL TURNS AT ONE STATE");
    const SX = RX + 270, SY = 300, BY = [150, 250, 350, 450], CX = RX + 500;
    svg("path", { d: `M${RX + 20} ${SY} H${SX}`, style: "stroke:var(--line2);stroke-width:2.5" }, g);
    svg("circle", { cx: RX + 20, cy: SY, r: 11, class: "st" }, g); svg("circle", { cx: RX + 135, cy: SY, r: 11, class: "st" }, g);
    svg("circle", { cx: SX, cy: SY, r: 17, class: "st cur" }, g);
    E("text", { x: RX + 8, y: SY + 64, class: "sb" }, 1, 7, "after LIFT 1, 3");
    E("text", { x: RX + 8, y: SY + 64, class: "sb" }, 7, 99, "then after LIFT 2");
    E("text", { x: RX + 8, y: SY + 100, style: "font:500 22px var(--mono);fill:var(--open)" }, 1, 7, "cups 2, 4 remain");
    E("text", { x: RX + 8, y: SY + 100, style: "font:500 22px var(--mono);fill:var(--ok)" }, 7, 99, "cup 4 remains");
    const round = (opts, f0, t0, nums) => opts.forEach(([lab, good, val], i) => { const y = BY[i];
      E("path", { d: `M${SX + 17} ${SY} C ${SX + 90} ${SY}, ${SX + 70} ${y}, ${CX - 80} ${y}`, style: `fill:none;stroke:${good ? "var(--acc)" : "var(--line2)"};stroke-width:${good ? 3.5 : 2.5}` }, f0 + 1, t0);
      chip(CX, y, 160, lab, f0 + 1, t0, good ? "" : "");
      E("text", { x: CX + 104, y, class: "val", style: `fill:${good ? "var(--ok)" : "var(--bad)"}` }, f0 + 2, t0, val);
      const m = svg("g", {}, g); m.classList.add("e", "pop"); els.push([m, f0 + 3, t0]);
      svg("circle", { cx: CX + 250, cy: y, r: 22, style: `fill:${good ? "var(--acc)" : "var(--soft)"};stroke:${good ? "var(--acc)" : "var(--line2)"};stroke-width:1.5` }, m);
      svg("path", { d: good ? `M${CX + 250} ${y + 10} V${y - 9} m-8 8 l8 -9 l8 9` : `M${CX + 250} ${y - 10} V${y + 9} m-8 -8 l8 9 l8 -9`, style: `fill:none;stroke:${good ? "#fff" : "var(--ink3)"};stroke-width:3.5;stroke-linecap:round;stroke-linejoin:round` }, m); });
    round([["LIFT 2", 1, "0.00"], ["LIFT 2", 1, "0.00"], ["SUBMIT 4", 0, "−7.42"], ["SUBMIT 4", 0, "−7.42"]], 1, 7);
    round([["SUBMIT 4", 1, "best"], ["SUBMIT 4", 1, "best"], ["LIFT 4", 0, "lower"], ["SUBMIT 2", 0, "lowest"]], 7, 99);
    E("text", { x: CX + 104, y: 96, class: "sb" }, 3, 99, "REWARD");
    E("text", { x: CX + 250, y: 96, class: "sb", "text-anchor": "middle" }, 4, 99, "WEIGHT");
    svg("text", { x: RX, y: 640, style: "font:500 30px var(--serif);fill:var(--acc)" }, g, "Sample several turns, score each, compare, raise the better ones.");
    svg("text", { x: RX, y: 680, class: "capn" }, g, "Every turn is compared with other choices under the same evidence.");
    const set = n => { els.forEach(([el, f, t]) => el.classList.toggle("v", n >= f && n < t)); tok.style.transform = `translateX(${LX[Math.min(n, 4)] - LX[0]}px)`; tok.style.opacity = n >= 5 ? 0 : 1; };
    set(0);
    SC.s33 = { enter() { if (STILL) { set(12); return; } let n = 0; set(0); (function tick() { n = n >= 15 ? 0 : n + 1; set(n); T(tick, n === 0 ? 700 : n === 6 || n === 12 ? 1900 : 950); })(); }, leave() { set(0); } };
  })();

  /* ---------------- s34: time spent sampling and updating ---------------- */
  (() => { const K = 100 / (21 * 60), el = $("#time34"), seg = (min, c, d, r) => `<i class="an hbar" style="--d:${d};width:${min * K}%;background:${c}${r ? ";border-radius:" + r : ""}"></i>`;
    let a = "", t = 0; [[47, "var(--open)"], ...Array(25).fill([5, "var(--acc)"]), [74, "var(--open)"], ...Array(25).fill([5, "var(--acc)"])].forEach(([m, c], i) => { a += seg(m - (m === 5 ? 0.35 : 0), c, 200 + i * 45); });
    let b = ""; const sc = 1248 / Array.from({ length: 46 }, (_, i) => 20 + 19 * i / 45).reduce((x, y) => x + y, 0);
    for (let i = 0; i < 46; i++) { const m = (20 + 19 * i / 45) * sc; b += seg(m * 0.56 - 0.3, "var(--open)", 200 + i * 95) + seg(m * 0.44 - 0.3, "var(--acc)", 240 + i * 95); }
    el.className = "t34";
    el.innerHTML = `<div class="nm">RLVB, in phases<small>2 sampling passes · 50 updates</small></div><div class="trk34">${a}</div><div class="tot c-acc an fade" style="--d:2700">6.4 h</div>
      <div class="nm">On-policy variant<small>new games before every update</small></div><div class="trk34">${b}</div><div class="tot an fade" style="--d:4700">20.8 h</div>
      <div></div><div style="display:flex;justify-content:space-between;font:500 19px var(--mono);color:var(--ink3);margin-top:-14px"><span>0 h</span><span>7 h</span><span>14 h</span><span>21 h</span></div><div></div>
      <div></div><div class="key" style="margin-top:-8px"><span><i style="--c:var(--open)"></i>playing games to sample turns</span><span><i style="--c:var(--acc)"></i>updating the model</span></div><div></div>`;
  })();

  // s35: evidence at the answer. Left: tab:process, column Post. (150 moves). Right: 4b_working.tex, pooled over models.
  (() => { const POST = { "HiddenGames": [[41.6, 47.8, 72.6], [21.0, 21.1, 40.6], [21.5, 27.3, 38.4]], "Pro-Worlds": [[27.3, 37.5, 55.0], [17.0, 14.3, 45.7], [18.2, 15.7, 52.3]] };
    bars($("#bars35"), Object.keys(POST).map(bn => ({ name: bn, groups: MODELS.map((m, i) => ({ name: m.replace("Qwen", "Q"), bars: POST[bn][i].map((v, k) => ({ v, c: [B2, P, R][k], lab: true, t: v.toFixed(1) })) })) })), 80, { stagger: 60, ticks: [0, 20, 40, 60, 80], tickLab: true });
    const SUFF = [["HiddenGames", 16, 20, 53], ["Pro-Worlds", 1.8, 8, 49], ["RoboQuest", 45, 58, 79]], col = [B2, P, R], ink = ["var(--ink2)", "var(--ppo-ink)", R];
    $("#suff35").innerHTML = SUFF.map((r, i) => `<div class="s35row"><span class="nm">${r[0]}</span><div>${[1, 2, 3].map(k =>
      `<div class="ln"><div class="tk"><i class="an hbar" data-s="1" style="--d:${i * 200 + k * 90};width:${r[k]}%;background:${col[k - 1]}"></i></div><b style="color:${ink[k - 1]}">${r[k]}%</b></div>`).join("")}</div></div>`).join("");
  })();

  // step tracker on the four method slides, and the three research questions on the RQ slides
  ["s12", "s13", "s14", "s15"].forEach((id, k) => $("#" + id).appendChild(h(`<div class="steps4" aria-hidden="true">${[1, 2, 3, 4].map(n => `<i class="${n === k + 1 ? "on" : ""}">${n}</i>`).join("")}</div>`)));
  ["s24", "s25", "s26"].forEach((id, k) => $("#" + id).appendChild(h(`<div class="steps4" aria-hidden="true">${["reads better?", "better steps?", "acts on its belief?"].map((t, n) => `<span class="${n === k ? "on" : ""}">RQ${n + 1} · ${t}</span>`).join("")}</div>`)));

  /* ---------------- engine ---------------- */
  const maxStep = s => Math.max(0, ...$$("[data-s]", s).map(e => +e.dataset.s));
  function count(el) { const to = +el.dataset.n, f = +(el.dataset.f || 0), t0 = performance.now(); { el.textContent = to.toFixed(f); return; } (function tick(t) { const p = Math.min(1, (t - t0) / 1100), e = 1 - Math.pow(1 - p, 3); el.textContent = (to * e).toFixed(f); if (p < 1 && el.isConnected) requestAnimationFrame(tick); })(t0); }
  function apply(s, n) { $$(".an", s).forEach(e => { let st = 0; for (let a = e; a && a !== s; a = a.parentElement) if (a.dataset && a.dataset.s) st = Math.max(st, +a.dataset.s); const on = st <= n, was = e.classList.contains("shown"); e.classList.toggle("shown", on); if (on && !was) $$("[data-n]", e).concat(e.matches("[data-n]") ? [e] : []).forEach(count); }); }
  function dots() { const s = slides[cur], sd = $(".sd", s), m = maxStep(s); if (!sd) return; sd.innerHTML = m ? Array.from({ length: m + 1 }, (_, k) => `<i class="${k <= step ? "on" : ""}"></i>`).join("") : ""; }
  function arm() { clearTimeout(autoT); const s = slides[cur]; if (!auto || STILL || step >= maxStep(s)) return; const hold = (s.dataset.hold || "").split(",")[step]; autoT = setTimeout(() => show(cur, step + 1, 1), +hold || 2300); }
  function show(i, st = 0, dir = 1) {
    i = Math.max(0, Math.min(slides.length - 1, i)); pendDir = dir;
    if (i !== cur) { clearT(); if (cur >= 0) { const old = slides[cur]; old.classList.remove("on"); slides.forEach(x => { if (x !== old && x.classList.contains("out")) { clearTimeout(x._out); x.classList.remove("out"); $$(".an", x).forEach(e => e.classList.remove("shown")); const sx = SC[x.id]; sx && sx.leave && sx.leave(); } }); old.classList.add("out"); clearTimeout(old._out);
        old._out = setTimeout(() => { if (slides[cur] !== old) { old.classList.remove("out"); $$(".an", old).forEach(e => e.classList.remove("shown")); const sc = SC[old.id]; sc && sc.leave && sc.leave(); } }, STILL ? 0 : 520); }
      cur = i; const s = slides[i]; clearTimeout(s._out); s.classList.remove("out"); s.classList.add("on"); step = st; entered = false; const g = ++gen; void s.offsetWidth;
      requestAnimationFrame(() => requestAnimationFrame(() => { if (g !== gen || slides[cur] !== s) return; apply(s, step); entered = true; const sc = SC[s.id]; if (sc) { sc.enter && sc.enter(pendDir === 2 ? 0 : pendDir); sc.step && sc.step(step, pendDir); } }));
      $("#prog").style.width = (i / (slides.length - 1) * 100) + "%";
      try { history.replaceState(null, "", "#s" + (i + 1)); } catch (e) { }
    } else { step = st; if (entered) { apply(slides[i], step); const sc = SC[slides[i].id]; sc && sc.step && sc.step(step, dir); } }
    dots(); arm();
  }
  const next = () => { const m = maxStep(slides[cur]); if (step < m) show(cur, auto ? m : step + 1, auto ? 2 : 1); else if (cur < slides.length - 1) show(cur + 1, 0, 1); };
  const prev = () => { if (step > 0 && !auto) show(cur, step - 1, -1); else if (cur > 0) show(cur - 1, maxStep(slides[cur - 1]), -1); };
  slides.forEach((s, i) => { if (i === 0) return; s.appendChild(h(`<div class="ft"><span class="br">RLVB</span><span>${(s.dataset.sec || "").toUpperCase()}</span><span class="sp"></span><span class="sd"></span><span class="pg">${i + 1} / ${slides.length}</span></div>`)); });
  function fit() { const w = app.clientWidth, hh = app.clientHeight, k = Math.min(w / 1920, hh / 1080); frame.style.width = 1920 * k + "px"; frame.style.height = 1080 * k + "px"; stage.style.transform = `scale(${k})`; }
  addEventListener("resize", fit); fit(); try { new ResizeObserver(fit).observe(app); } catch (e) { }
  if (STILL) document.documentElement.classList.add("still");
  if (!document.fullscreenEnabled) $("#fs").hidden = true;
  frame.addEventListener("click", e => (e.shiftKey ? prev : next)());
  $("#next").addEventListener("click", next); $("#prev").addEventListener("click", prev);
  $("#fs").addEventListener("click", () => { const p = document.fullscreenElement ? document.exitFullscreen() : app.requestFullscreen && app.requestFullscreen(); p && p.catch && p.catch(() => { }); });
  document.addEventListener("fullscreenchange", () => { const on = !!document.fullscreenElement; $("#fs").textContent = on ? "Exit full screen" : "Full screen"; app.classList.toggle("isfs", on); document.body.style.paddingLeft = document.body.style.paddingRight = on ? "0" : ""; fit(); });
  let idle; app.addEventListener("mousemove", () => { app.classList.add("moved"); clearTimeout(idle); idle = setTimeout(() => app.classList.remove("moved"), 2500); });
  addEventListener("keydown", e => { const k = e.key;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.repeat) { if (/^(Arrow|Page| $|Enter|Backspace)/.test(k)) e.preventDefault(); return; }
    if ((k === " " || k === "Enter") && e.target && e.target.closest && e.target.closest("button")) return;
    if (["ArrowRight", "PageDown", " ", "Enter", "ArrowDown"].includes(k)) { e.preventDefault(); next(); }
    else if (["ArrowLeft", "PageUp", "Backspace", "ArrowUp"].includes(k)) { e.preventDefault(); prev(); }
    else if (k === "Home") show(0); else if (k === "End") show(slides.length - 1);
    else if (k === "f" || k === "F") $("#fs").click(); else if (k === "a" || k === "A") $("#auto").click(); });
  try { auto = localStorage.getItem("rlvb-auto") !== "0"; } catch (e) { }
  const autoLab = () => $("#auto").textContent = "Auto build: " + (auto ? "on" : "off"); autoLab();
  $("#auto").addEventListener("click", () => { auto = !auto; try { localStorage.setItem("rlvb-auto", auto ? "1" : "0"); } catch (e) { } autoLab(); arm(); });
  const fromHash = () => { const m = /^#s(\d+)(e?)$/.exec(location.hash); return m ? +m[1] - 1 : 0; };
  const endHash = () => /^#s\d+e$/.test(location.hash);
  addEventListener("hashchange", () => { const i = Math.max(0, Math.min(slides.length - 1, fromHash())); if (i !== cur) show(i); });
  window.__talk = { show, next, prev, get cur() { return cur; }, get step() { return step; }, maxStep: i => maxStep(slides[i]) };
  { const i = fromHash(); show(i, endHash() ? maxStep(slides[Math.max(0, Math.min(slides.length - 1, i))]) : 0, endHash() ? -1 : 1); }
})();
