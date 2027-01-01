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
    timer: '<path d="M6 2h12M6 22h12M7 2v4c0 3 5 4 5 6s-5 3-5 6v4M17 2v4c0 3-5 4-5 6s5 3 5 6v4"/>',
    note: '<path d="M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7"/><path d="m18.5 2.5 3 3L12 15l-4 1 1-4z"/>',
    todo: '<path d="m3 6 1.5 1.5L7.5 4M3 13l1.5 1.5 3-3.5M3 20l1.5 1.5 3-3.5M11 6h10M11 13h10M11 20h10"/>',
    recipe: '<path d="M5 2v6a3 3 0 0 0 6 0V2M8 2v20M19 22V2c-3 1-4 5-4 11h4"/>',
    calendar: '<rect x="3" y="4" width="18" height="17" rx="2"/><path d="M3 9h18M8 2v4m8-4v4m-4 6v6m-3-3h6"/>',
    draw: '<path d="M12 2a10 10 0 1 0 0 20c2 0 2.5-1.5 1.7-2.8-1-1.7.3-3.2 2.3-3.2h2.5a3.5 3.5 0 0 0 3.5-3.5C22 6.5 17.5 2 12 2z"/><circle cx="7.5" cy="12" r="1" fill="currentColor"/><circle cx="10" cy="7.5" r="1" fill="currentColor"/><circle cx="15" cy="7.5" r="1" fill="currentColor"/>',
    bluetooth: '<path d="m6 7 12 10-6 5V2l6 5L6 17"/>',
    due: '<rect x="3" y="4" width="18" height="17" rx="2"/><path d="M3 9h18M8 2v4m8-4v4m-7.5 9 2.5 2.5 4.5-5"/>',
    cube: '<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10"/>',
    chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="10" y="10" width="4" height="4"/><path d="M9 2v4m6-4v4M9 18v4m6-4v4M2 9h4m-4 6h4m12-6h4m-4 6h4"/>',
    shield: '<path d="M12 2 4 5v6c0 5.5 3.5 9 8 11 4.5-2 8-5.5 8-11V5z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    text: '<path d="M4 7V4h16v3M12 4v16m-4 0h8"/>',
    trophy: '<path d="M7 3h10v6a5 5 0 0 1-10 0zM7 5H3v1a4 4 0 0 0 4 4m10-5h4v1a4 4 0 0 1-4 4m-5 4v4m-4 3h8m-6-3h4"/>',
    trend: '<path d="M3 3v18h18M7 15l4-5 3 3 6-7m-4.5 0H20v4.5"/>',
    regex: '<path d="M15 4v10m-4.3-7.5 8.6 5m0-5-8.6 5"/><circle cx="6" cy="18" r="1.8" fill="currentColor"/>',
    network: '<circle cx="5" cy="6" r="2.5"/><circle cx="5" cy="18" r="2.5"/><circle cx="19" cy="12" r="2.5"/><path d="m7.3 7 9.4 4m-9.4 6 9.4-4M5 8.5v7"/>',
    arrow: '<path d="M4 12h16m-6-6 6 6-6 6"/>'
  };
  const icon = name => `<svg class="pic" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] || paths.agentclinic}</svg>`;
  const group = id => id === "agentclinic_hard" ? "agentclinic" : id;
  const taskIcon = (t, bench) => icon(t.includes("-medqa") ? "ask" : t.includes("-nejm") ? "images" :
    ({AudioRecorderRecordAudio:"record", ClockStopWatchRunning:"watch", "log-summary-date-ranges":"logs", "chess-best-move":"chess",
      ClockTimerEntry:"timer", MarkorAddNoteHeader:"note", NotesIsTodo:"todo", RecipeDeleteDuplicateRecipes2:"recipe",
      SimpleCalendarAddOneEventTomorrow:"calendar", SimpleDrawProCreateDrawing:"draw", SystemBluetoothTurnOffVerify:"bluetooth", TasksDueOnDate:"due",
      "build-pov-ray":"cube", "custom-memory-heap-crash":"chip", "fix-code-vulnerability":"shield", "large-scale-text-editing":"text",
      "mteb-leaderboard":"trophy", "portfolio-optimization":"trend", "regex-log":"regex", "train-fasttext":"network"})[t] || bench);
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
        b.onclick = () => {
          if (active) return;
          const target = S.games.benches.find(v => v.id === b.dataset.level);
          pickGame(target.games[bench.games.indexOf(task)],0);
        };
      });
    } else mode.replaceChildren();
    const el = $("game-select");
    if (el.dataset.bench !== bench.id) {
      el.dataset.bench = bench.id;
      el.innerHTML = bench.games.map(t => {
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
    if (typeof window.reflectClinic === "function" && g === "agentclinic") window.reflectClinic(bench.id);
  }

  function initControls() {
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

  // AgentClinic: the visit as a conversation, up to the current step
  function clinic(r, g, i) {
    const source = S.task.includes("-nejm") ? "NEJM" : "MedQA", hard = g.bench.endsWith("_hard"), truth = S.cache[S.task].expected;
    const said = (who, text, cls) => `<div class="say ${cls}"><small>${who}</small>${esc(text)}</div>`;
    const turns = r.steps.slice(0, i + 1).map((s, k) => {
      const ask = s.k === "ask" ? said("Agent", s.q, "me") : s.k === "test" ? said("Agent requests a test", s.q, "me")
        : s.k === "images" ? said("Agent", "Requests the image of the case", "me") : s.k === "submit" ? said("Diagnosis", s.q, r.ok ? "right" : "wrong") : said("Invalid action", s.q || "", "me");
      const reply = s.k === "submit" ? (r.ok ? "" : said("Correct diagnosis", truth, "right")) : s.k === "images" ? said("Case", "The image is now visible to the agent", "them") : s.r ? said(s.k === "test" ? "Result" : "Patient", s.r, "them") : "";
      return `<div class="talk${k === i ? " now" : ""}">${ask}${reply}</div>`;
    }).join("");
    return `<div class="clinic-visual">
      <div class="clinic-head"><img src="${esc(g.thumb)}" alt=""><div><div class="vis-label">${source} · ${hard ? "Hard" : "Standard"}</div><div class="visit-progress">${r.steps.map((s,k) =>
        `<button data-pos="${k}" class="${k===i ? 'current' : k<i ? 'past' : ''}" aria-label="Step ${k+1}, ${esc(s.a)}" title="${esc(s.a)}">${icon(s.k)}</button>`).join("")}</div></div></div>
      <div class="talks">${turns}</div></div>`;
  }

  // CodeARC: the inputs and outputs, the code the agent checks and the code it submits
  function code(r, g, i) {
    const st = r.steps[i], before = r.steps.slice(0,i+1);
    const calls = before.reduce((n,s) => n+(s.calls||0),0), checks = before.filter(s=>s.k==="check").length;
    const stat = (label,n,max) => `<div><div class="meter-top">${label}<b>${n} / ${max}</b></div><div class="meter-line"><span style="width:${100*n/max}%"></span></div></div>`;
    const table = (rows, heads) => `<table class="io"><thead><tr>${heads.map(x => `<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map(x => `<tr>${x.map(c => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
    const body = st.k === "call" ? table(st.io, ["Input", "Output"])
      : st.k === "check" ? `<pre>${esc(st.code)}</pre>` + (st.diff ? table([st.diff], ["Input", "Hidden function", "Agent’s code"]) : "")
      : st.k === "invalid" ? `<pre>${esc(String(st.q).replace(/^ACTION:\s*/, ""))}</pre>`
      : `<pre>${esc(st.code)}</pre>`;
    return `<div class="code-visual ${st.k}"><div class="vis-label">CodeARC · ${esc(g.title)}</div>
      <div class="vis-title">${esc(st.a)}</div><div class="code-body">${body}</div>
      <div class="meters">${stat("Function calls",calls,150)}${stat("Checks",checks,10)}</div></div>`;
  }

  // Under the replay: what the agent believed, what it did and what came back
  function explain(st, r, last) {
    const line = (label, value, cls = "") => `<div class="trow ${cls}"><span class="tk">${label}</span><span class="tv">${esc(value)}</span></div>`;
    const did = {ask: st.q, test: `Request a test: ${st.q}`, submit: `Submit the diagnosis: ${st.q}`}[st.k] || st.a;
    const back = {call: `${st.calls} output${st.calls === 1 ? "" : "s"}`, check: st.match ? "No difference found" : "A difference was found", invalid: st.r || "The action was rejected"}[st.k];
    const none = S.method === "base" ? "This method writes only an action." : "No belief was written at this step.";
    $("step-panel").innerHTML = `<div class="trow belief"><span class="tk">Agent’s belief</span><span class="tv${st.b ? "" : " none"}">${esc(st.b || none)}</span></div>` +
      line("Action", did, "action") + (last ? (st.end ? line("Ended by", "Turn limit") : "") + line("Task check", r.ok ? "Passed" : "Failed") : back ? line("Reply", back) : "");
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

  function visualize(g,r,i) {
    const scene = g.bench.startsWith("agentclinic") ? clinic : g.bench === "codearc" ? code : shell;
    const el = $("action-view");
    el.innerHTML = scene(r,g,i);
    el.querySelectorAll("[data-pos]").forEach(b => b.onclick = () => {
      stop(); setStep(+b.dataset.pos);
      el.querySelector(".current")?.focus({ preventScroll: true });
    });
    const st = r.steps[i], talks = el.querySelector(".talks");
    if (talks) talks.scrollTop = talks.scrollHeight;
    if (g.rich) return explain(st, r, i === r.steps.length - 1);
    const tip = {invalid:"The environment rejected this action", run:st.timeout ? "Timed out" : Number.isInteger(st.rc) ? `Exit code ${st.rc}` : "No exit code recorded"}[st.k];
    const line = (label, value) => `<div class="trow"><span class="tk">${label}</span><span class="tv">${esc(value)}</span></div>`;
    $("step-panel").innerHTML = line("Action",st.a) + (i === r.steps.length-1 ? line("Task check",r.ok ? "Passed" : "Failed") : tip ? line("Feedback",tip) : "");
  }
  return { icon, group, taskIcon, flatName, toggles, initControls, renderControls, visualize, explain };
})();
