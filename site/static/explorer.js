// Episode explorer: one task at a time. The rows show what every method did on that game, one cell per step.
// A click on a row plays that method, and a click on a cell shows that turn.
const METHODS = [["base", "Base"], ["base_b", "Base (w/ belief)"], ["sft", "SFT (action-only)"], ["grpo", "GRPO (action-only)"],
  ["ppo", "PPO (action-only)"], ["ppo_ba", "PPO (belief + action)"], ["rlvb_em", "RLVB (EM)"], ["rlvb_grpo", "RLVB"]];
const NAME = Object.fromEntries(METHODS);
const S = { games: null, task: null, method: "rlvb_grpo", step: 0, cache: {}, timer: null, ms: 900, reveal: false };
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const ours = m => m.startsWith("rlvb");
const clean = a => String(a || "").replace(/^\s*ACTION:\s*/i, "").trim();
const norm = s => String(s || "").toLowerCase().replace(/^\s*possible:\s*/, "").replace(/[\s.]+/g, "");
const ICON = { play: '<svg viewBox="0 0 24 24"><path d="M8 5l11 7-11 7z"/></svg>', pause: '<svg viewBox="0 0 24 24"><path d="M8 5v14M16 5v14"/></svg>' };
const run = () => S.cache[S.task].runs[S.method];
const frameUrl = (task, m, f) => `frames/${task}/${m}/${f}.${S.cache[task].runs[m].ext}`;

const replay = () => S.games.games[S.task].trace === true;
const actions = {
  ask: "Ask the patient", images: "Request images", test: "Request a test", submit: "Give a diagnosis",
  call: "Query the function", check: "Check candidate code", invalid: "Invalid action",
  limit: "Stopped at the limit", long_press: "Press and hold", input_text: "Type text", scroll: "Scroll", wait: "Wait",
  navigate_back: "Go back", navigate_home: "Go to the home screen", keyboard_enter: "Press Enter",
  click: "Tap the screen", open_app: "Open an app", status: "Report task status", run: "Run a command"
};
function actionName(st, bench) {
  if (bench === "androidworld") {
    const target = st.controls[st.tap];
    if (st.k === "click" && target) return `Tap ${target}`;
    if (st.k === "long_press" && target) return `Press and hold ${target}`;
    if (st.k === "open_app") return `Open ${st.app}`;
    if (st.k === "status") return st.done ? "Declare completion" : "Report that the task is not possible";
    if (st.k === "answer") return "Answer the question";
  }
  if (st.k === "answer") return bench === "codearc" ? "Submit code" : "Submit the result";
  return actions[st.k] || st.k;
}

async function init() {
  const res = await fetch("data/games.json?v=120");
  if (!res.ok) throw new Error("Could not load the episode index.");
  S.games = await res.json();
  REPLAY.initControls();
  controls();
  const q = new URLSearchParams(location.search);
  let task = q.get("case");
  if (Object.hasOwn(S.games.alias, task)) task = S.games.alias[task];                    // links to the earlier examples
  if (task && !Object.hasOwn(S.games.games, task)) await Promise.allSettled(S.games.benches.filter(b => b.full).map(loadFull));
  if (Object.hasOwn(S.games.games, task)) { if (Object.hasOwn(NAME, q.get("m"))) S.method = q.get("m"); await pickGame(task, +q.get("s") || 0); }
  else await pickGame("tabletop_cups", 0);
  if (/^#[\w-]+$/.test(location.hash)) { const el = document.querySelector(location.hash); if (el) el.scrollIntoView(); }   // a link to a section
}

// the benchmark cards of the page open a game through this
async function pickBench(bench, task, step) {
  const b = S.games.benches.find(x => x.id === bench);
  await pickGame(task && b.games.includes(task) ? task : (b.defaultGame || b.games[0]), step || 0);
}

// Every seed 0 task of a 27B benchmark sits in one file. Steps are stored once and referenced by number.
const FULL = {};
function loadFull(bench) {
  return FULL[bench.id] ||= (async () => {
    const res = await fetch(`${bench.full}?v=120`);
    if (!res.ok) throw new Error("Episodes unavailable");
    const d = await res.json(), byId = new Map();
    for (const { id, runs, ...own } of d.tasks) {
      byId.set(id, runs);
      S.games.games[id] = { bench: bench.id, ...bench.common, ...own, trace: true };
    }
    return { model: d.model, seed: d.seed, steps: d.steps, byId };
  })().catch(e => { delete FULL[bench.id]; throw e; });
}
function episode(d, task) {
  const runs = Object.entries(d.byId.get(task)).map(([m, [ok, seq]]) => [m, { ok: !!ok, steps: seq.map(i => ({ ...d.steps[i] })) }]);
  return { model: d.model, seed: d.seed, runs: Object.fromEntries(runs) };
}

let requestId = 0;
async function pickGame(task, step) {
  stop();
  const id = ++requestId, g = S.games.games[task];
  const bench = S.games.benches.find(b => b.id === g.bench);
  REPLAY.renderControls(bench, task);
  if (!S.cache[task]) {
    try {
      if (bench.full && !g.file) S.cache[task] = episode(await loadFull(bench), task);
      else {
        const res = await fetch(`data/${task}.json?v=111`);
        if (!res.ok) throw new Error("Episode unavailable");
        S.cache[task] = await res.json();
      }
    } catch (e) {
      if (id === requestId) {
        $("ep-task").textContent = "Could not load this episode. Choose another task or reload the page.";
        $("explorer").classList.add("load-error");
      }
      return;
    }
  }
  if (id !== requestId) return;
  stop();
  S.task = task; S.reveal = false;
  const d = S.cache[task];
  if (g.trace) for (const r of Object.values(d.runs)) {
    for (const st of r.steps) st.a = actionName(st, g.bench);
  }
  $("explorer").classList.remove("load-error");
  $("explorer").dataset.bench = g.bench;
  $("explorer").classList.toggle("trace", !!g.trace);
  $("explorer").classList.toggle("phone", g.bench === "androidworld");
  $("ep-source").textContent = g.trace ? `${d.model} · Seed ${d.seed}` : "Qwen3-VL-4B-Thinking · Seed 0";
  $("replay-note").textContent = g.bench === "androidworld"
    ? "Phone layouts are reconstructed from the recorded controls. The blue marker shows the selected control. Record IDs, file names and most task content are hidden, and long screens are shortened."
    : g.bench === "terminal_bench"
    ? "Each row represents a recorded turn. The terminal shows the program name when available, the exit status and the final grade. Arguments and command output are omitted."
    : g.bench === "codearc"
    ? "The diagram tracks calls to a hidden function and checks of the proposed code. A check tests a candidate. The final grade uses the full test suite."
    : g.trace
    ? "The icons show each step in a recorded visit. Questions, patient responses and the diagnosis are omitted."
    : "In these 4B examples, RLVB uses the additional belief reward. The main results use the action reward alone.";
  const rb = $("reveal-board"); rb.classList.remove("on"); rb.textContent = "Show the whole board";
  if (!S.cache[task].runs[S.method]) S.method = "rlvb_grpo";
  about(); rows(); preload(task, S.method);
  setStep(Number.isSafeInteger(step) ? step : 0);
}

// ---------- the game in one sentence, and its rules behind a fold
function about() {
  const g = S.games.games[S.task], d = S.cache[S.task];
  $("ep-task").innerHTML = esc(g.short) + (g.truth ? ` <span class="ep-ans" id="reveal">Hidden answer <button id="reveal-btn">show</button></span>` : "");
  const own = g.bench === "roboquest" && (d.text || "").includes("Submit.") ? d.text.split("Submit.")[0].trim() + " Submit." : "";
  const items = [["Goal", g.goal], ["This episode", own], ["The agent sees", g.see], ["Actions", g.act], ["Answer", g.answer],
                 ["Budget", g.budget && `at most ${g.budget}`], ["What to watch", g.tip]]
    .filter(r => r[1]).map(r => `<dt>${r[0]}</dt><dd>${fmt(r[1])}</dd>`).join("");
  // Pro-Worlds: where the parts sit, and the parts of each candidate (from the prompt the agent reads); other games list the candidates
  const legend = g.bench === "proworlds" ? pwLegend(d.text, g.members) : null;
  const cands = legend ? (legend.places ? `<dt>Where the parts are</dt><dd>${esc(legend.places)}</dd>` : "") +
      `<dt>Candidates</dt><dd><table class="parts"><tbody>${legend.rows.map(([m, parts], i) =>
        `<tr><td class="num">${i + 1}</td><td><span class="cand ${m === g.truth ? "truth" : ""}">${esc(m)}</span></td><td>${esc(parts)}</td></tr>`).join("")}</tbody></table></dd>`
    : g.members && g.members.length ? `<dt>Candidates</dt><dd><div class="cands">${g.members.map((m, i) =>
        `<span class="cand ${m === g.truth ? "truth" : ""}">${i + 1}. ${esc(m)}</span>`).join("")}</div></dd>` : "";
  let prompt = d.text || "";
  if (d.intro) prompt += "\n\n" + d.intro;
  if (d.help) prompt += "\n\nActions:\n" + d.help;
  $("howto").open = false;
  if (g.trace) {
    $("howto").innerHTML = `<summary>How this task works</summary><dl>${items}</dl>`;
    return;
  }
  $("howto").innerHTML = `<summary>How this game works</summary><dl>${items}${cands}</dl>
    <details class="prompt"><summary>The full prompt the agent reads</summary><pre>${esc(prompt.trim())}</pre></details>`;
  const btn = $("reveal-btn");
  if (btn) btn.onclick = () => {
    $("reveal").innerHTML = `Hidden answer <b>${esc(g.truth)}</b>`;
    document.querySelectorAll(".cand.truth").forEach(el => el.classList.add("revealed"));
  };
}

// Pro-Worlds prompt -> { places: where the parts sit, rows: [[candidate, its parts], ...] }; null if the prompt has another form
function pwLegend(text, members) {
  const t = String(text || "").split("\nThe answers:")[0];
  const q = t.indexOf("Question:");
  if (q < 0 || !members || !members.length) return null;
  const re = s => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const rows = [];
  for (let i = 0; i < members.length; i++) {
    const next = members[i + 1];
    const m = t.slice(q).match(new RegExp("[:;] " + re(members[i]) + " = (.+?)" + (next ? "; " + re(next) + " = " : "\\. Answer")));
    if (!m) return null;
    rows.push([members[i], m[1]]);
  }
  const mv = "each move goes to the next site (up, down, left or right). ";
  const a = t.indexOf(mv), b = t.indexOf(" Question:");
  return { places: a >= 0 && b > a ? t.slice(a + mv.length, b) : "", rows };
}

// command words in the rules as code
function fmt(s) {
  return esc(s).replace(/\b((?:SUBMIT|LIFT|PRESS|PUSH|PULL|TURN LEFT|TURN RIGHT|FORWARD|TOGGLE|LEFT|RIGHT|UP|DOWN|MOVE UP|MOVE DOWN|MOVE LEFT|MOVE RIGHT|FIRE|OPEN|LOOK AROUND THE KITCHEN|LOOK AT COUNTER|LIFT THE CLOCHE ON COUNTER|PUT THE|WEIGH|LIFT CUBE|LOOK AT CUBE|LIFT BOWL|LIFT THE PLATE|PULL SLIDER|PUSH SLIDER|OPEN THE LID|PRINT|WATCH THE BALL|PUT PLATE|REMOVE PLATE|INSPECT THE LEGS)(?:(?:[A-Z0-9 :,]|&lt;|&gt;)*(?:[A-Z0-9]|&gt;))?)/g,
    m => `<code>${m}</code>`);
}

// ---------- one row per method: its steps on a shared axis, the last one green or red, and the outcome in words
function rows() {
  const runs = S.cache[S.task].runs, ms = METHODS.filter(([m]) => runs[m]);
  const box = $("filmstrips");
  const nMax = Math.max(...ms.map(([m]) => runs[m].steps.length));
  box.classList.toggle("long", nMax > 16);
  box.style.setProperty("--n", Math.min(30, nMax));
  box.innerHTML = ms.map(([m, name]) => {
    const r = runs[m], n = r.steps.length, last = r.steps[n - 1], answered = last.k === "answer";
    const first = r.steps.findIndex(st => st.id === true);
    const cells = r.steps.map((st, i) => {
      const cls = i === n - 1 ? (r.ok ? "ok" : "bad") : (st.v === false || st.k === "invalid" || st.k === "unreadable" ? "void" : "");
      return `<button class="tile ${cls}${i === first ? " enough" : ""}" data-m="${m}" data-i="${i}" aria-label="${esc(name)}, step ${i + 1}: ${esc(clean(st.a))}"></button>`;
    }).join("");
    const steps = `${n} step${n > 1 ? "s" : ""}`;
    const res = replay() ? `${r.ok ? "Passed" : "Failed"} · ${steps}` : r.ok ? `Correct in ${steps}` : answered ? `Wrong after ${steps}${last.id === false ? ", too early" : ""}` : `No answer in ${steps}`;
    return `<div class="frow ${ours(m) ? "ours" : ""}" data-m="${m}"><button class="fname" data-m="${m}">${esc(name)}</button>
      <div class="ftiles">${cells}</div><div class="fres ${r.ok ? "ok" : "bad"}">${res}</div></div>`;
  }).join("");
  box.querySelectorAll(".frow").forEach(el => el.onclick = e => {
    const tile = e.target.closest(".tile"), playing = !!S.timer;
    stop(); S.method = el.dataset.m; preload(S.task, S.method);
    setStep(tile ? +tile.dataset.i : 0);
    if (playing && !tile) play();                                   // a new method keeps playing if the last one was playing
  });
}

// ---------- one step
function setStep(i) {
  const r = run(), n = r.steps.length;
  S.step = Math.max(0, Math.min(i, n - 1));
  const st = r.steps[S.step], last = S.step === n - 1, g = S.games.games[S.task], board = S.cache[S.task].board;
  const box = $("frame-box"), url = g.trace ? null : frameUrl(S.task, S.method, st.f);
  box.classList.toggle("pixel", !!g.pixel);
  box.classList.toggle("final-ok", last && r.ok);
  box.classList.toggle("final-bad", last && !r.ok);
  box.classList.toggle("has-board", !!board); box.parentElement.classList.toggle("has-board", !!board);   // the inset sits under the board, beside the controls
  $("action-view").hidden = !g.trace;
  if (g.bench === "androidworld") showPhone(r);
  else if (g.trace) REPLAY.visualize(g, r, S.step);
  else if (board) showBoard(board, r, st.f, url);
  else showFrame(url, `${NAME[S.method]}, step ${S.step + 1}`);
  const ob = $("outcome-badge");
  ob.className = "outcome-badge" + (last ? (r.ok ? " ok" : " bad") : "");
  ob.textContent = last ? (r.ok ? "Passed" : "Failed") : "";
  if (!g.trace) turn(st, last, r);
  $("step-count").innerHTML = `<b>${esc(NAME[S.method])}</b> · step ${S.step + 1} of ${n}`;
  document.querySelectorAll(".frow").forEach(el => el.classList.toggle("on", el.dataset.m === S.method));
  document.querySelectorAll(".tile").forEach(el => el.classList.toggle("cur", el.dataset.m === S.method && +el.dataset.i === S.step));
  history.replaceState(null, "", `?${new URLSearchParams({ case: S.task, m: S.method, s: S.step })}${location.hash}`);
}

// AndroidWorld preserves the accessible controls and the selected index with each action.
function showPhone(r) {
  const step = r.steps[S.step], open = r.steps.findIndex(st => st.k === "open_app");
  const controls = step.controls.map((text, i) => {
    const tapped = step.tap === i;
    return `<span class="screen-row${tapped ? ' tapped' : ''}">${esc(text)}${tapped ? '<i aria-hidden="true"></i>' : ''}</span>`;
  }).join("");
  const native = !!step.o, last = S.step === r.steps.length - 1, started = open >= 0 && S.step >= open;
  $("action-view").innerHTML = `<div class="phone-body">
    <div class="phone-ui">
      <div class="phone-title"><small>${native ? 'Android' : 'Desk'}</small>${esc(step.screen === "Desk" ? "Page" : step.screen)}</div>
      ${REPLAY.phoneGraphic(step.screen, step.controls)}
      <div class="phone-controls${step.controls.length > 9 ? ' compact' : ''}">${controls}</div>
    </div>
    <div class="phone-footer">${esc(step.a)}</div>
  </div>
  <div class="phone-context"><span class="tag">UI reconstruction</span>
    <div class="phone-phases">
      <button data-seek="0" class="${!started && !last ? 'active' : ''}">Find the order</button>
      ${open < 0 ? "" : `<button data-seek="${open}" class="${started && !last ? 'active' : ''}">Open ${esc(r.steps[open].app)}</button>`}
      <button data-seek="${r.steps.length - 1}" class="${last ? 'active' : ''}">See outcome</button>
    </div>
  </div>`;
  $("action-view").querySelectorAll("[data-seek]").forEach(b => b.onclick = () => {
    stop(); setStep(+b.dataset.seek);
    $("action-view").querySelector(".phone-phases .active")?.focus({ preventScroll: true });
  });
  const line = (label, value) => `<div class="trow"><span class="tk">${label}</span><span class="tv">${esc(value)}</span></div>`;
  $("step-panel").innerHTML = (S.step ? line("Previous action", r.steps[S.step - 1].a) : "") +
    line("Action", step.a) + (step.end ? line("Ended by", "Turn limit") : "") + (last ? line("Task check", r.ok ? "Passed" : "Failed") : "");
}

// Transfer tasks use the recorded action sequence. No prompts or synthetic screenshots.
// two stacked images: the next frame loads behind the current one and fades in, so playback does not flicker
let FRONT = null, BACK = null;
function showFrame(src, alt) {
  if (!FRONT) { FRONT = $("frame-a"); BACK = $("frame-b"); }
  if (FRONT.dataset.src === src) return;
  const swap = () => { if (BACK.dataset.src !== src) return; BACK.classList.add("on"); FRONT.classList.remove("on"); [FRONT, BACK] = [BACK, FRONT]; };
  BACK.onload = swap; BACK.alt = alt || ""; BACK.dataset.src = src; BACK.src = src;
  if (BACK.complete && BACK.naturalWidth) swap();
}
const PRE = new Set();
function preload(task, m) {
  if (S.games.games[task].trace) return;
  S.cache[task].runs[m].steps.forEach(st => { const u = frameUrl(task, m, st.f); if (!PRE.has(u)) { PRE.add(u); new Image().src = u; } });
}

// Pro-Worlds: the whole board under fog, the sites seen so far uncovered, the window moving from site to site,
// and the one site the agent sees in the corner
function showBoard(b, r, f, siteUrl) {
  const img = $("board-img"), fog = $("fog"), win = $("win");
  if (img.dataset.src !== b.img) { img.dataset.src = b.img; img.src = b.img; fog.innerHTML = ""; }
  fog.setAttribute("viewBox", `0 0 ${b.cols} ${b.rows}`);
  if (!fog.childElementCount) {
    let h = "";
    for (let y = 1; y <= b.rows; y++) for (let x = 1; x <= b.cols; x++)
      h += `<rect data-k="${x},${y}" x="${x - 1}" y="${y - 1}" width="1" height="1" fill="#f0f0f2" stroke="#dcdce0" stroke-width=".035"/>`;
    fog.innerHTML = h;
  }
  const sites = r.sites || [[1, 1]], seen = new Set(sites.slice(0, f + 1).map(s => s.join(",")));
  fog.querySelectorAll("rect").forEach(el => { el.style.opacity = S.reveal || seen.has(el.dataset.k) ? 0 : 1; });
  const [cx, cy] = sites[Math.min(f, sites.length - 1)];
  Object.assign(win.style, { left: `${(cx - 1) / b.cols * 100}%`, top: `${(cy - 1) / b.rows * 100}%`, width: `${100 / b.cols}%`, height: `${100 / b.rows}%` });
  $("inset-img").src = siteUrl;
}

// what the agent wrote at this step, next to what the evidence supports
function turn(st, last, r) {
  const m = S.method, out = [];
  out.push(`<div class="trow belief"><span class="tk">${m === "ppo_ba" ? "Agent's belief, as claims" : "Agent's belief"}</span>` +
    (st.b ? `<span class="tv">${esc(st.b.trim())}</span>` : `<span class="tv none">This method writes only an action.</span>`) + `</div>`);
  if (st.x) {
    const tag = last && st.id === false ? '<i class="pill bad">several answers still possible</i>' : st.id === true ? '<i class="pill ok">answer identified</i>'
              : st.b && norm(st.b) === norm(st.x) ? '<i class="pill">the belief matches</i>' : "";
    out.push(`<div class="trow exact"><span class="tk">Supported by the evidence</span><span class="tv">${esc(st.x)}${tag}</span></div>`);
  }
  const tag = (st.v === false ? '<i class="pill">no effect</i>' : "") + (last ? `<i class="pill ${r.ok ? "ok" : "bad"}">${r.ok ? "correct" : "wrong"}</i>` : "");
  out.push(`<div class="trow action"><span class="tk">${last ? "Final action" : "Action"}</span><span class="tv">${esc(clean(st.a) || "(no action)")}${tag}</span></div>`);
  if (st.fb) out.push(`<div class="trow reply"><span class="tk">Reply</span><span class="tv">${esc(st.fb)}</span></div>`);
  $("step-panel").innerHTML = out.join("");
}

// ---------- playback and keys
function setPlay(on) { const b = $("btn-play"); b.innerHTML = on ? ICON.pause : ICON.play; b.setAttribute("aria-label", on ? "Pause" : "Play"); b.title = on ? "Pause (space)" : "Play (space)"; }
function stop() { clearInterval(S.timer); S.timer = null; setPlay(false); }
function play() {
  if (S.timer) return stop();
  if (S.step >= run().steps.length - 1) setStep(0);
  setPlay(true);
  S.timer = setInterval(() => { if (S.step >= run().steps.length - 1) stop(); else setStep(S.step + 1); }, S.ms);
}
function controls() {
  $("btn-prev").onclick = () => { stop(); setStep(S.step - 1); };
  $("btn-next").onclick = () => { stop(); setStep(S.step + 1); };
  $("btn-play").onclick = play;
  $("reveal-board").onclick = () => { S.reveal = !S.reveal; $("reveal-board").classList.toggle("on", S.reveal);
    $("reveal-board").textContent = S.reveal ? "Hide the unseen sites" : "Show the whole board"; setStep(S.step); };
  document.addEventListener("keydown", e => {
    const el = document.activeElement, r = $("explorer").getBoundingClientRect();
    if (!S.task || ["INPUT", "TEXTAREA", "SELECT"].includes(el.tagName) || r.bottom < 0 || r.top > innerHeight) return;   // only while the explorer is on screen
    if (e.key === "ArrowRight") { stop(); setStep(S.step + 1); e.preventDefault(); }
    else if (e.key === "ArrowLeft") { stop(); setStep(S.step - 1); e.preventDefault(); }
    else if (e.key === " " && !["BUTTON", "SUMMARY", "A"].includes(el.tagName)) { play(); e.preventDefault(); }
  });
}

init().catch(() => {
  $("ep-task").textContent = "Could not load the examples. Please reload the page.";
  $("explorer").classList.add("load-error");
});
