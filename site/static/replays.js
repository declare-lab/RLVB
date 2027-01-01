// Views of the recorded events. Only the fields represented in the traces are shown.
const REPLAY = (() => {
  const paths = {
    hidden: '<path d="M3 17h8L10 7H4zm11 0h7l-1-10h-5z"/><path d="M2 20h20"/><circle cx="7" cy="4" r="1.4" fill="currentColor"/>',
    proworlds: '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M9 3v18M15 3v18M3 9h18M3 15h18"/><rect x="9" y="9" width="6" height="6" fill="currentColor"/>',
    roboquest: '<rect x="3" y="6" width="18" height="14" rx="4"/><path d="M12 2v4M8 11v2M16 11v2M9 17h6M1 11v4M23 11v4"/>',
    agentclinic: '<rect x="3" y="6" width="18" height="15" rx="3"/><path d="M8 6V3h8v3M12 10v7m-3.5-3.5h7"/>',
    codearc: '<path d="m7 6-6 6 6 6m10-12 6 6-6 6M14 3l-4 18"/>',
    androidworld: '<rect x="6" y="2" width="12" height="20" rx="3"/><path d="M10 5h4m-3 14h2"/><circle cx="12" cy="12" r="2.4"/>',
    terminal_bench: '<rect x="2" y="3" width="20" height="18" rx="3"/><path d="M2 8h20M6 12l3 2.5L6 17m6 0h5"/>',
    patient: '<circle cx="12" cy="7.5" r="4.5"/><path d="M4 21v-2a8 6 0 0116 0v2z"/>',
    ask: '<path d="M5 18H4a2 2 0 01-2-2V6a2 2 0 012-2h16a2 2 0 012 2v10a2 2 0 01-2 2h-8l-6 4v-4zM6 9h12M6 13h8"/>',
    test: '<path d="M8 3h8M10 3v7L4 19q-1 2 2 2h12q3 0 2-2l-6-9V3M8 14h8"/>',
    images: '<rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="15" cy="9" r="2"/><path d="m3 17 6-6 6 7 3-3 3 3"/>',
    submit: '<path d="M8 3H5v18h14V3h-3"/><rect x="8" y="2" width="8" height="4" rx="1"/><path d="m8 13 3 3 5-6"/>',
    record: '<rect x="9" y="2" width="6" height="13" rx="3"/><path d="M5 11a7 7 0 0 0 14 0m-7 7v4m-4 0h8"/>',
    watch: '<circle cx="12" cy="13.5" r="8.5"/><path d="M12 2v3m-3-3h6m-3 7v5l3 1m3-8 2-2"/>',
    camera: '<path d="M3 7h4l2-3h6l2 3h4v13H3z"/><circle cx="12" cy="13" r="4"/>',
    chess: '<path d="M5 20h15m-14-3c0-6 7-4 7-10l-4 4-5-1 5-7 4-1v2c7 2 6 9 5 13z"/>',
    logs: '<path d="M5 2v20h14V7l-5-5zM14 2v5h5M8 11h8m-8 4h8m-8 3h5"/>',
    arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>'
  };
  const icon = name => `<svg class="pic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.agentclinic}</svg>`;
  const group = id => id === "agentclinic_hard" ? "agentclinic" : id;
  const taskIcon = (t, bench) => icon(t.includes("-medqa") ? "ask" : t.includes("-nejm") ? "images" :
    ({AudioRecorderRecordAudio:"record", ClockStopWatchRunning:"watch", "log-summary-date-ranges":"logs", "chess-best-move":"chess"})[t] || bench);
  const toggles = (hard, label) => `<div class="seg clinic-level" role="group" aria-label="${label}">${["Standard", "Hard"].map((name,i) =>
    `<button type="button" data-level="${i ? 'agentclinic_hard' : 'agentclinic'}" aria-pressed="${!!i === hard}" class="${!!i === hard ? 'on' : ''}">${name}</button>`
  ).join("")}</div>`;
  const flatName = name => name.replace(/ · HARD$/, "");
  function renderControls(bench, task) {
    const g = group(bench.id), mode = $("ep-level");
    $("bench-select").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.key === g));
    if (g === "agentclinic") {
      if (!mode.firstChild) mode.innerHTML = toggles(bench.id === "agentclinic_hard", "Episode difficulty");
      mode.querySelectorAll("button").forEach(b => {
        const active = b.dataset.level === bench.id;
        b.setAttribute("aria-pressed", active);
        b.classList.toggle("on", active);
        b.onclick = async () => {
          if (active) return;
          const target = S.games.benches.find(v => v.id === b.dataset.level);
          try { await loadFull(target); } catch (e) { return; }
          const other = task.replace(bench.id, target.id);                      // the same case number in the other setting
          pickGame(S.games.alias[other] || other, 0);
        };
      });
    } else mode.replaceChildren();
    const el = $("game-select");
    const shown = bench.games.includes(task) ? bench.games : [task, ...bench.games];
    if (el.dataset.bench !== bench.id || el.dataset.extra !== shown[0]) {
      el.dataset.bench = bench.id; el.dataset.extra = shown[0];
      el.innerHTML = shown.map(t => {
        const item = S.games.games[t];
        const pic = item.thumb ? `<img src="${esc(item.thumb)}" alt="">` : taskIcon(t, bench.id);
        return `<button type="button" data-task="${t}">${pic}<span>${esc(flatName(item.title))}</span></button>`;
      }).join("");
    }
    for (const b of el.children) {
      b.setAttribute("aria-pressed", b.dataset.task === task);
      if (b.dataset.task === task) {
        const a = b.getBoundingClientRect(), c = el.getBoundingClientRect();
        if (a.left < c.left || a.right > c.right) el.scrollLeft += a.left - c.left - (c.width - a.width) / 2;
      }
    }
    renderAll(bench, task);
    if (typeof window.reflectClinic === "function" && g === "agentclinic") window.reflectClinic(bench.id);
  }

  // the searchable list of every task, with the outcome of each method
  const fold = s => s.toLowerCase().replace(/[^a-z0-9]+/g, "");
  function renderAll(bench, task) {
    const more = $("task-more"), box = $("task-all");
    more.hidden = !bench.full;
    if (!bench.full) { box.hidden = true; more.setAttribute("aria-expanded", "false"); return; }
    more.textContent = `All ${bench.count}`;
    if (box.dataset.bench !== bench.id) { box.dataset.bench = bench.id; $("task-search").value = ""; if (!box.hidden) fillAll(bench); }
    $("task-list").querySelectorAll("[data-task]").forEach(b => b.setAttribute("aria-pressed", b.dataset.task === task));
  }
  async function fillAll(bench) {
    const list = $("task-list");
    list.dataset.bench = bench.id; list.innerHTML = "";
    $("task-hits").textContent = "Loading…";
    let d;
    try { d = await loadFull(bench); } catch (e) { if (list.dataset.bench === bench.id) $("task-hits").textContent = "Could not load the list. Please try again."; return; }
    if (list.dataset.bench !== bench.id) return;
    const names = [["base","Base"],["base_b","Base (w/ belief)"],["rlvb_grpo","RLVB"]];
    list.innerHTML = [...d.byId].map(([id, runs]) => {
      const title = flatName(S.games.games[id].title), res = names.map(([m,n]) => `${n} ${runs[m][0] ? "passed" : "failed"}`);
      return `<button type="button" data-task="${esc(id)}" data-find="${esc(fold(title))}" aria-pressed="${id === S.task}" aria-label="${esc(title)}. ${esc(res.join(", "))}">
        <span>${esc(title)}</span>${names.map(([m],i) => `<i class="${runs[m][0] ? "ok" : "bad"}" title="${esc(res[i])}"></i>`).join("")}</button>`;
    }).join("");
    filterAll();
  }
  function filterAll() {
    const q = fold($("task-search").value), rows = [...$("task-list").children];
    let n = 0;
    for (const b of rows) { const hit = b.dataset.find.includes(q); b.hidden = !hit; n += hit; }
    $("task-hits").textContent = `${n.toLocaleString("en-US")} of ${rows.length.toLocaleString("en-US")} tasks`;
  }

  function initControls() {
    $("task-more").onclick = () => {
      const box = $("task-all"), bench = S.games.benches.find(b => b.id === box.dataset.bench);
      box.hidden = !box.hidden;
      $("task-more").setAttribute("aria-expanded", String(!box.hidden));
      if (box.hidden) return;
      if ($("task-list").dataset.bench !== bench.id || !$("task-list").children.length) fillAll(bench);
      if (matchMedia("(pointer:fine)").matches) $("task-search").focus({ preventScroll: true });
    };
    $("task-search").oninput = filterAll;
    $("task-list").onclick = e => {
      const t = e.target.closest("button");
      if (t && t.dataset.task !== S.task) pickGame(t.dataset.task, 0);
    };
    $("bench-select").innerHTML = S.games.benches.filter(b => group(b.id) === b.id).map(b =>
      `<button type="button" data-key="${b.id}">${icon(b.id)}<span>${esc(b.name)}</span></button>`).join("");
    $("bench-select").onclick = e => {
      const b = e.target.closest("button");
      if (b && b.getAttribute("aria-pressed") !== "true") pickBench(b.dataset.key);
    };
    $("game-select").onclick = e => {
      const t = e.target.closest("button");
      if (t && t.dataset.task !== S.task) pickGame(t.dataset.task, 0);
    };
    for (const id of ["bench-select","game-select","ep-level"]) {
      $(id).onkeydown = e => {
        const buttons = [...$(id).querySelectorAll("button")], i = buttons.indexOf(e.target);
        if (i === -1 || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
        e.preventDefault(); e.stopPropagation();
        const next = e.key === "Home" ? 0 : e.key === "End" ? buttons.length - 1 :
          (i + (e.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
        buttons[next].focus(); buttons[next].click();
      };
    }
  }

  function clinic(r, g, i) {
    const st = r.steps[i], hard = g.bench.endsWith("_hard"), done = st.k === "submit";
    const source = S.task.includes("-nejm") ? "NEJM" : "MedQA";
    const target = {ask:"Patient", images:"Image", test:"Test", submit:"Diagnosis", invalid:"Rejected"}[st.k];
    return `<div class="clinic-visual">
      <div class="vis-label">${source} · ${hard ? "Hard" : "Standard"}</div>
      <div class="visit">
        <div class="person">${icon("agentclinic")}<span>Clinician</span></div>
        <div class="exchange">${icon("arrow")}<div>${icon(st.k)}</div>${icon("arrow")}</div>
        <div class="person">${icon(st.k === "ask" ? "patient" : st.k)}<span>${target}</span></div>
      </div>
      <div class="vis-title">${esc(st.a)}</div>
      <div class="visit-progress">${r.steps.map((s,k) =>
        `<button data-pos="${k}" class="${k===i ? 'current' : k<i ? 'past' : ''}" aria-label="Step ${k+1}, ${esc(s.a)}" title="${esc(s.a)}">${icon(s.k)}</button>`).join("")}</div>
      <p class="vis-caption">${done ? "Diagnosis submitted" : "Visit in progress"} · Step ${i+1} of ${r.steps.length}</p>
    </div>`;
  }

  function code(r, g, i) {
    const st = r.steps[i], before = r.steps.slice(0,i+1);
    const calls = before.reduce((n,s) => n+(s.calls||0),0), checks=before.filter(s=>s.k==="check").length;
    const terms = {
      call: [`${st.calls} input${st.calls===1?'':'s'}`, "f(x)", "Results"],
      check: ["Candidate", "≟", st.match ? "Matched" : "Mismatch"],
      invalid: ["Action", "×", "Rejected"],
      answer: ["Function", "→", r.ok ? "Passed" : "Failed"],
      limit: ["Function", "→", r.ok ? "Passed" : "Failed"]
    }[st.k];
    const stat = (label,n,max) => `<div><div class="meter-top">${label}<b>${n} / ${max}</b></div><div class="meter-line"><span style="width:${100*n/max}%"></span></div></div>`;
    return `<div class="code-visual ${st.k}"><div class="vis-label">CodeARC · ${esc(g.title)}</div>
      <div class="graph"><span>${terms[0]}</span>${icon("arrow")}<b>${terms[1]}</b>${icon("arrow")}<span>${terms[2]}</span></div>
      <div class="vis-title">${esc(st.a)}</div>
      <div class="meters">${stat("Function calls",calls,150)}${stat("Checks",checks,10)}</div></div>`;
  }

  function shell(r, g, i) {
    const first = Math.max(0,i-5);
    const lines = r.steps.slice(first,i+1).map((s,k) => {
      const result = s.timeout ? "Timeout" : Number.isInteger(s.rc) ? `exit ${s.rc}` :
                    s.k === "answer" || s.k === "limit" ? (r.ok ? "Passed" : "Failed") : s.k === "invalid" ? "Rejected" : "—";
      const label = s.k === "answer" ? "Submit" : s.k === "limit" ? "Stopped at the limit" : s.k === "invalid" ? "Invalid action" : s.cmd ? `${s.cmd} …` : "Command block";
      return `<button class="shell-row${first+k === i ? ' current' : ''}" data-pos="${first+k}">
        <span>${String(first+k+1).padStart(2,"0")}</span><b>${s.k==='run'?'$':'›'} ${esc(label)}</b><small class="${s.rc===0 || ((s.k==="answer" || s.k==="limit") && r.ok) ? "success" : result==="—" ? "" : "error"}">${result}</small></button>`;
    }).join("");
    return `<div class="shell-visual">
      <div class="shell-head"><i></i><i></i><i></i><span>${esc(g.title)}</span></div>
      <div class="shell-body">${lines}<div class="shell-cursor" aria-hidden="true">› <i></i></div></div>
      <div class="shell-meta">${i+1} / ${r.steps.length} turns <span>${r.steps.slice(0,i+1).filter(s=>s.k==='run').length} blocks run</span></div>
    </div>`;
  }

  function phoneGraphic(screen, controls) {
    const name = {Clock:"watch", Camera:"camera", "Audio Recorder":"record"}[screen];
    if (!name || controls.length > 8) return "";
    return `<div class="app-symbol ${name}">${icon(name)}</div>`;
  }

  function visualize(g,r,i) {
    const scene = g.bench.startsWith("agentclinic") ? clinic : g.bench === "codearc" ? code : shell;
    const el = $("action-view");
    el.innerHTML = scene(r,g,i);
    el.querySelectorAll("[data-pos]").forEach(b => b.onclick = () => {
      stop(); setStep(+b.dataset.pos);
      el.querySelector(".current")?.focus({ preventScroll: true });
    });
    const st = r.steps[i];
    const tip = {call:`${st.calls} input${st.calls === 1 ? "" : "s"} queried this turn`, check:st.match ? "No difference on the probes" : "A probe found a difference",
      invalid:"The environment rejected this action", ask:"Patient reply", test:"Test result", images:"Case image",
      run:st.timeout ? "Timed out" : Number.isInteger(st.rc) ? `Exit code ${st.rc}` : "No exit code recorded"}[st.k];
    const line = (label, value) => `<div class="trow"><span class="tk">${label}</span><span class="tv">${esc(value)}</span></div>`;
    $("step-panel").innerHTML = line("Action",st.a) + (i === r.steps.length-1 ? line("Task check",r.ok ? "Passed" : "Failed") : tip ? line("Feedback",tip) : "");
  }
  return { icon, group, taskIcon, flatName, toggles, initControls, renderControls, visualize, phoneGraphic };
})();
