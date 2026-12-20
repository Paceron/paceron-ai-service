// Monitor de entrenamiento: habla con la API del pod (step_07_monitor.py) a través del túnel SSH.
// El token vive solo en sessionStorage de esta pestaña: no se escribe en ningún archivo.
"use strict";

const $ = (s) => document.querySelector(s);
const S = { base: "", token: "", runs: [], sel: null, detail: null, abort: null, gpuTimer: null, config: null, segStep: null };
const MAIN_FIELDS = ["steps", "lora_r", "ema_decay", "learning_rate", "loss", "loss_mix", "queries_per_batch",
  "warmup_steps", "eval_every", "report_every", "seed"];
const CHOICES = { loss: ["mixed", "forward", "reverse", "jsd"], demo_placement: ["extra_user", "system"], dtype: ["bfloat16", "float16", "float32"] };
const fmt = Charts.fmt;
const pct = (r) => (r == null ? "—" : `${Math.round(100 * r)}%`);
const enc = (name) => name.split("/").map(encodeURIComponent).join("/");

function fmtTime(s) {
  if (s == null) return "?";
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  return h ? `${h}h${String(m).padStart(2, "0")}m` : `${m}m${String(sec).padStart(2, "0")}s`;
}

// -- conexión -------------------------------------------------------------------------------
async function api(path, opts = {}) {
  const r = await fetch(S.base + path, { ...opts, headers: { Authorization: `Bearer ${S.token}`, ...(opts.headers || {}) } });
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch { /* sin cuerpo JSON */ }
    if (typeof msg !== "string") msg = JSON.stringify(msg);
    throw new Error(msg);
  }
  return r;
}

function setConn(state, text) {
  const p = $("#conn-state");
  p.className = `pill ${state}`;
  p.textContent = text;
}

async function connect(e) {
  e && e.preventDefault();
  S.base = $("#api-url").value.trim().replace(/\/+$/, "");
  S.token = $("#api-token").value.trim();
  if (!S.token) { setConn("err", "falta el token"); return; }
  setConn("off", "conectando…");
  try {
    await fetch(S.base + "/api/health");
  } catch {
    setConn("err", "no responde: ¿está abierto el túnel?");
    return;
  }
  try {
    S.runs = await (await api("/api/runs")).json();
  } catch (err) {
    setConn("err", err.message === "Token inválido" ? "token inválido" : err.message);
    return;
  }
  sessionStorage.setItem("monitor.url", S.base);
  sessionStorage.setItem("monitor.token", S.token);
  $("#hint").hidden = true;
  $("#app").hidden = false;
  $("#btn-connect").hidden = true;
  $("#btn-disconnect").hidden = false;
  $("#modes").hidden = false;
  setConn("on", "conectado");
  renderRuns();
  if (!$("#view-sandbox").hidden) startStream();
  else if (!S.sel && S.runs.length) select(S.runs[0].kind === "grid" ? { kind: "grid", name: S.runs[0].name } : { kind: "run", name: S.runs[0].name });
  else startStream();
  pollGpu();
}

function disconnect() {
  if (S.abort) S.abort.abort();
  clearTimeout(S.gpuTimer);
  sessionStorage.removeItem("monitor.token");
  S.token = ""; $("#api-token").value = "";
  $("#app").hidden = true; $("#hint").hidden = false;
  $("#btn-connect").hidden = false; $("#btn-disconnect").hidden = true;
  $("#modes").hidden = true;
  setConn("off", "sin conexión");
}

async function pollGpu() {
  clearTimeout(S.gpuTimer);
  try {
    const { gpus } = await (await api("/api/gpu")).json();
    $("#gpu").textContent = gpus ? gpus.map((g) => `${g.name} · ${g.util}% · ${(g.mem_used_mb / 1024).toFixed(1)}/${(g.mem_total_mb / 1024).toFixed(0)} GB`).join(" | ") : "sin GPU visible";
  } catch { $("#gpu").textContent = ""; }
  S.gpuTimer = setTimeout(pollGpu, 10000);
}

// SSE por fetch (EventSource no deja mandar el header Authorization).
async function startStream() {
  if (S.abort) S.abort.abort();
  const ctrl = new AbortController();
  S.abort = ctrl;
  const q = S.sel && S.sel.kind === "run" ? `?run=${encodeURIComponent(S.sel.name)}` : "";
  try {
    const r = await api(`/api/stream${q}`, { signal: ctrl.signal });
    setConn("on", "en vivo");
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        let ev = "message", data = "";
        for (const line of chunk.split("\n")) {
          if (line.startsWith("event: ")) ev = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (!data) continue;
        const obj = JSON.parse(data);
        if (ev === "runs") { S.runs = obj; renderRuns(); if (S.sel && S.sel.kind === "grid") renderGrid(); }
        if (ev === "run" && S.sel && obj.name === S.sel.name) { S.detail = obj; renderRun(); }
      }
    }
  } catch (err) {
    if (ctrl.signal.aborted) return;
    setConn("err", `se cortó: ${err.message}. Reintento…`);
  }
  if (!ctrl.signal.aborted) setTimeout(() => { if (S.abort === ctrl && S.token) startStream(); }, 3000);
}

// -- lista de corridas ------------------------------------------------------------------------
// La corrida ya no avanza. "falló": cortó con un error (el motivo viene en detail). "interrumpida": el
// proceso murió sin avisar (lo deduce la API mirando el pid).
const FINAL = ["terminada", "cancelada", "falló", "interrumpida"];
const isFinal = (st) => !!st && FINAL.includes(st.phase);
const escText = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isFailed = (st) => !!st && (st.phase === "falló" || st.phase === "interrumpida");
const barClass = (st) => !st ? "" : st.phase === "terminada" ? "done" : st.phase === "cancelada" ? "cancelled" : isFailed(st) ? "failed" : "";

function statusLine(st) {
  if (!st) return "en cola";
  const done = isFinal(st);
  const p = st.fraction == null ? "" : ` · ${Math.round(100 * st.fraction)}%`;
  return `${st.phase}${p} · paso ${st.step}/${st.steps}${done ? "" : st.eta_s != null ? ` · faltan ~${fmtTime(st.eta_s)}` : ""}`;
}

function miniBar(st) {
  const f = st && st.fraction != null ? st.fraction : 0;
  return `<div class="mini-bar ${barClass(st)}"><div style="width:${(100 * f).toFixed(1)}%"></div></div>`;
}

function runItem(r, short) {
  const sel = S.sel && S.sel.kind === "run" && S.sel.name === r.name ? "sel" : "";
  const name = short ? r.name.split("/").pop() : r.name;
  if (r.queued) return `<div class="run-item" title="todavía no arrancó"><div class="name">${name}</div><div class="meta">en cola</div>${miniBar(null)}</div>`;
  const tip = isFailed(r.status) ? ` title="${escText(r.status.detail || "")}"` : "";
  return `<div class="run-item ${sel}" data-run="${r.name}"${tip}><div class="name">${name}</div><div class="meta ${isFailed(r.status) ? "failed" : ""}">${statusLine(r.status)}</div>${miniBar(r.status)}</div>`;
}

function renderRuns() {
  const box = $("#runs");
  if (!S.runs.length) { box.innerHTML = `<div class="empty">No hay corridas todavía.</div>`; return; }
  box.innerHTML = S.runs.map((x) => {
    if (x.kind !== "grid") return runItem(x);
    const done = x.runs.filter((r) => isFinal(r.status)).length;
    const sel = S.sel && S.sel.kind === "grid" && S.sel.name === x.name ? "sel" : "";
    return `<div class="grid-item"><div class="run-item ${sel}" data-grid="${x.name}"><div class="name">▦ ${x.name}</div>` +
      `<div class="meta">grilla · ${done}/${x.runs.length} terminadas${x.launcher_alive ? " · corriendo" : ""}</div></div>` +
      `<div class="children">${x.runs.map((r) => runItem(r, true)).join("")}</div></div>`;
  }).join("");
  box.querySelectorAll("[data-run]").forEach((n) => n.addEventListener("click", () => select({ kind: "run", name: n.dataset.run })));
  box.querySelectorAll("[data-grid]").forEach((n) => n.addEventListener("click", () => select({ kind: "grid", name: n.dataset.grid })));
}

function show(view) {
  for (const v of ["#view-run", "#view-grid", "#view-launch", "#view-sandbox", "#view-report"]) $(v).hidden = v !== view;
  const sb = view === "#view-sandbox";
  $("#app").classList.toggle("sb-mode", sb);
  document.querySelectorAll(".mode").forEach((b) => b.classList.toggle("on", (b.dataset.mode === "sandbox") === sb));
}

function select(sel) {
  if (!sel) { show("#view-run"); return; }
  S.sel = sel; S.detail = null; S.segStep = null;
  renderRuns();
  if (sel.kind === "run") {
    show("#view-run");
    $("#run-name").textContent = sel.name;
    $("#run-sub").textContent = "cargando…";
    $("#log").textContent = ""; $("#log-path").textContent = "";
    $("#download-state").textContent = "";
  } else {
    show("#view-grid");
    renderGrid();
  }
  startStream();
}

// -- una corrida ------------------------------------------------------------------------------
function renderRun() {
  const d = S.detail;
  if (!d) return;
  const st = d.status || {};
  const c = d.config;
  $("#run-name").textContent = d.name;
  $("#run-sub").textContent = `ema ${c.ema_decay} · lr ${c.learning_rate} · r ${c.lora_r} · ${c.loss}${c.loss === "mixed" || c.loss === "jsd" ? ` (${c.loss_mix})` : ""} · ${c.steps} pasos · ${c.queries_per_batch} ejercicios por paso`;
  const fill = $("#run-bar");
  fill.style.width = `${(100 * (st.fraction || 0)).toFixed(1)}%`;
  for (const k of ["done", "cancelled", "failed"]) fill.classList.toggle(k, barClass(st) === k);
  $("#run-progress").innerHTML = [
    `<span class="${isFailed(st) ? "failed" : ""}"><b>${st.fraction == null ? "?" : Math.round(100 * st.fraction)}%</b> · ${escText(st.detail || st.phase || "")}</span>`,
    `<span>paso <b>${st.step}/${st.steps}</b></span>`,
    st.evals_total !== "?" ? `<span>evaluaciones <b>${st.evals_done}/${st.evals_total}</b></span>` : "",
    st.elapsed_s != null ? `<span>lleva <b>${fmtTime(st.elapsed_s)}</b></span>` : "",
    `<span>${isFinal(st) ? `<b>${st.phase}</b>` : `faltan <b>~${fmtTime(st.eta_s)}</b>`}</span>`,
    st.sec_per_step ? `<span><b>${st.sec_per_step}</b> s/paso</span>` : "",
    st.sec_per_eval ? `<span><b>${fmtTime(st.sec_per_eval)}</b> por evaluación</span>` : "",
  ].join("");
  $("#btn-report").disabled = !d.has_report;
  $("#btn-report").title = d.has_report && !isFinal(st) ? "Se arma con lo que haya hasta ahora" : "";
  const cancel = $("#btn-cancel");
  cancel.hidden = !st.phase || isFinal(st) || st.phase === "sin progress.json";
  if (cancel.dataset.run !== d.name) { cancel.disabled = false; cancel.textContent = "Cancelar corrida"; cancel.dataset.run = d.name; }

  Charts.stackedParts($("#ch-parts"), d.steps, d.evals);
  Charts.klLines($("#ch-kl"), d.steps, d.evals);
  const sel = $("#seg-step");
  const prev = S.segStep;
  sel.innerHTML = d.steps.map((s) => `<option value="${s.step}">${s.step}</option>`).join("");
  const last = d.steps.length ? d.steps[d.steps.length - 1].step : null;
  S.segStep = prev != null && d.steps.some((s) => s.step === prev) ? prev : last;
  if (S.segStep != null) sel.value = S.segStep;
  Charts.segments($("#ch-seg"), d.steps.find((s) => s.step === S.segStep));
  renderEvals(d.evals);
  $("#tb-config").innerHTML = Object.entries(c).map(([k, v]) => `<tr><td>${k}</td><td>${typeof v === "object" ? JSON.stringify(v) : v}</td></tr>`).join("");
  if ($("#log-box").open) loadLog();
}

function renderEvals(evals) {
  const t = $("#tb-evals");
  if (!evals.length) { t.innerHTML = `<tr><td class="muted">Todavía no hay evaluaciones.</td></tr>`; return; }
  const rate = (o) => (o && o.n ? `${o.ok}/${o.n}` : "—");
  t.innerHTML = `<tr><th>Paso</th><th>KL forward</th><th>KL reverse</th><th>pérdida</th><th>aporte fwd / rev</th><th>drift</th><th>sintaxis</th><th>herramienta</th><th>sandbox éxito</th><th>sección ≤3</th><th>sintaxis sandbox</th><th>sin el &lt;/tool_call&gt;</th><th>duración</th></tr>` +
    evals.map((e) => {
      const x = e.exercises || {}, sb = e.sandbox || {}, lp = x.loss_parts || {};
      return `<tr><td>${e.step}</td><td>${fmt(x.kl_mean, 4)}</td><td>${fmt(x.rkl_mean, 4)}</td><td>${fmt(x.loss, 4)}</td>` +
        `<td>${fmt(lp.forward, 3)} / ${fmt(lp.reverse, 3)}</td><td>${fmt(x.drift_kl, 4)}</td><td>${pct(x.syntax_ok)}</td><td>${pct(x.tool_match)}</td>` +
        `<td>${rate(sb.success)}</td><td>${rate(sb.retrieval_hit_within_3)}</td><td>${rate(sb.syntax_ok)}</td><td>${rate(sb.syntax_lenient_ok)}</td><td>${fmtTime(e.seconds)}</td></tr>`;
    }).join("");
}

async function loadLog() {
  if (!S.sel || S.sel.kind !== "run") return;
  try {
    const { path, lines } = await (await api(`/api/runs/${enc(S.sel.name)}/log?lines=300`)).json();
    $("#log-path").textContent = path || "Esta corrida no se lanzó desde el monitor: su log está donde se la lanzó.";
    const pre = $("#log");
    const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
    pre.textContent = lines.join("\n");
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  } catch (err) { $("#log-path").textContent = err.message; }
}

// Reportes (explorador de tokens, comparación de la grilla) dentro de la página, en un iframe aislado.
// Antes se abrían en una pestaña nueva con un blob: el navegador integrado bloquea esa ventana y no
// muestra archivos armados en el momento, así que el botón parecía no hacer nada.
const R = { path: null, back: "#view-run" };

async function openHtml(path, title) {
  R.path = path;
  R.back = S.sel && S.sel.kind === "grid" ? "#view-grid" : "#view-run";
  $("#report-title").textContent = title;
  show("#view-report");
  await loadReport();
}

async function loadReport() {
  const path = R.path;
  const sub = $("#report-sub"), frame = $("#report-frame"), btn = $("#btn-report-reload");
  const live = S.detail && !isFinal(S.detail.status);
  sub.textContent = live ? "armando con lo que hay hasta ahora…" : "cargando…";
  btn.disabled = true;
  const t0 = performance.now();
  try {
    const html = await (await api(path)).text();
    if (R.path !== path) return;  // mientras tanto se pidió otro
    frame.srcdoc = html;
    const kb = Math.round(html.length / 1024), s = ((performance.now() - t0) / 1000).toFixed(1);
    sub.textContent = `${kb} KB · ${s} s` + (live ? ` · la corrida sigue: "Actualizar" lo rearma con lo nuevo` : "");
  } catch (err) {
    if (R.path === path) sub.textContent = `No se pudo abrir: ${err.message}`;
  } finally { btn.disabled = false; }
}

async function download() {
  if (!S.sel) return;
  const name = S.sel.name;
  const state = $("#download-state");
  state.textContent = "preparando…";
  try {
    const r = await api(`/api/runs/${enc(name)}/download`);
    const reader = r.body.getReader();
    const chunks = []; let n = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value); n += value.length;
      state.textContent = `descargando… ${(n / 1e6).toFixed(1)} MB`;
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob(chunks, { type: "application/json" }));
    a.download = name.replace("/", "__") + ".json";
    a.click();
    state.textContent = `listo: ${(n / 1e6).toFixed(1)} MB`;
  } catch (err) { state.textContent = `no se pudo: ${err.message}`; }
}

// -- grilla -----------------------------------------------------------------------------------
function renderGrid() {
  const g = S.runs.find((x) => x.kind === "grid" && x.name === S.sel.name);
  if (!g) return;
  $("#grid-name").textContent = g.name;
  $("#grid-sub").textContent = `${Object.entries(g.grid || {}).map(([k, v]) => `${k}: ${v.join(", ")}`).join(" · ")} · de a ${g.parallel}` +
    (g.launcher_alive ? " · corriendo" : g.pending ? ` · parada, faltan ${g.pending}` : " · terminada");
  $("#btn-grid-report").disabled = !g.has_report;
  const cancel = $("#btn-grid-cancel"), resume = $("#btn-grid-resume");
  // Los botones quedan deshabilitados mientras se procesa el pedido; se rearman cuando cambia la grilla
  // elegida o cuando el lanzador arranca o termina (cancelar una vez, retomar y volver a cancelar).
  const state = `${g.name}|${g.launcher_alive}`;
  if (cancel.dataset.state !== state) {
    cancel.disabled = false; cancel.textContent = "Cancelar grilla";
    resume.disabled = false;
    cancel.dataset.state = state;
  }
  cancel.hidden = !g.launcher_alive;
  resume.hidden = g.launcher_alive || !g.pending;
  if (!resume.disabled) resume.textContent = `Retomar (${g.pending} sin terminar)`;
  const rows = g.runs.map((r) => {
    const st = r.status;
    const f = st && st.fraction != null ? st.fraction : 0;
    return `<tr data-run="${r.queued ? "" : r.name}" style="cursor:${r.queued ? "default" : "pointer"}"><td>${r.name.split("/").pop()}</td>` +
      `<td style="min-width:160px">${miniBar(st)}</td>` +
      `<td>${r.queued ? "en cola" : st.detail || st.phase}</td><td>${r.queued ? "" : `${st.step}/${st.steps}`}</td>` +
      `<td>${r.queued ? "" : fmtTime(st.elapsed_s)}</td><td>${r.queued || isFinal(st) ? "" : `~${fmtTime(st.eta_s)}`}</td><td>${st && st.sec_per_step ? st.sec_per_step : ""}</td></tr>`;
  }).join("");
  $("#grid-runs").innerHTML = `<div class="table-wrap"><table><tr><th>Corrida</th><th>Avance</th><th>Fase</th><th>Paso</th><th>Lleva</th><th>Falta</th><th>s/paso</th></tr>${rows}</table></div>`;
  $("#grid-runs").querySelectorAll("tr[data-run]").forEach((tr) => {
    if (tr.dataset.run) tr.addEventListener("click", () => select({ kind: "run", name: tr.dataset.run }));
  });
}

// -- lanzar -----------------------------------------------------------------------------------
async function openLaunch() {
  S.sel = null; renderRuns(); show("#view-launch"); startStream();
  if (!S.config) {
    try { S.config = await (await api("/api/config")).json(); } catch (err) { $("#single-msg").textContent = err.message; return; }
    buildFields();
  }
  fillBases();
}

// -- campos de hiperparámetros (los mismos en "Una corrida" y en los fijos de la grilla) -------
const GRID_DECIDES = new Set(["eval_at_start"]);  // la grilla evalúa el paso 0 solo en la primera corrida

function fieldHtml(key, v) {
  const a = `data-key="${key}"`;
  let ctl;
  if (typeof v === "boolean") ctl = `<select ${a}><option value="true">true</option><option value="false">false</option></select>`;
  else if (CHOICES[key]) ctl = `<select ${a}>${CHOICES[key].map((c) => `<option>${c}</option>`).join("")}</select>`;
  else if (typeof v === "number") ctl = `<input ${a} inputmode="decimal">`;
  else if (v === null) ctl = `<input ${a} placeholder="null = como el agente">`;
  else if (typeof v === "object") ctl = `<input ${a} data-json="1" spellcheck="false">`;
  else ctl = `<input ${a} spellcheck="false">`;
  return `<label><span>${key}</span>${ctl}</label>`;
}

function buildFields() {
  const d = S.config.defaults;
  const main = MAIN_FIELDS.filter((k) => k in d), more = S.config.editable.filter((k) => !MAIN_FIELDS.includes(k));
  for (const [m, x] of [["#fields-main", "#fields-more"], ["#grid-fields-main", "#grid-fields-more"]]) {
    $(m).innerHTML = main.map((k) => fieldHtml(k, d[k])).join("");
    $(x).innerHTML = more.map((k) => fieldHtml(k, d[k])).join("");
  }
}

function setFields(form, cfg) {
  for (const el of form.querySelectorAll("[data-key]")) {
    const k = el.dataset.key, v = k in cfg ? cfg[k] : S.config.defaults[k];
    el.value = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
  }
}

// Lo que difiere de config.yaml: eso es lo que se manda como --set.
function readOverrides(form, skip = new Set()) {
  const d = S.config.defaults, out = {};
  for (const el of form.querySelectorAll("[data-key]")) {
    const k = el.dataset.key;
    if (skip.has(k)) continue;
    let v;
    if (el.dataset.json) {
      try { v = JSON.parse(el.value); } catch { throw new Error(`${k}: JSON inválido`); }
    } else v = parseScalar(el.value);
    if (JSON.stringify(v) !== JSON.stringify(d[k])) out[k] = v;
  }
  return out;
}

// -- basar en una corrida ---------------------------------------------------------------------
function allRuns() {
  return S.runs.flatMap((x) => (x.kind === "grid" ? x.runs.filter((r) => !r.queued) : [x]));
}

function fillBases() {
  const runs = allRuns();
  const done = runs.find((r) => r.status && r.status.phase === "terminada");
  for (const form of [$("#form-single"), $("#form-grid")]) {
    const sel = form.base, keep = sel.value;
    sel.innerHTML = `<option value="">config.yaml (valores por defecto)</option>` +
      runs.map((r) => `<option value="${r.name}">${r.name} · ${statusLine(r.status)}</option>`).join("");
    sel.value = keep && runs.some((r) => r.name === keep) ? keep : done ? done.name : "";
    applyBase(form);
  }
}

async function applyBase(form) {
  const name = form.base.value;
  let cfg = {}, base = null;
  if (name) {
    try {
      const d = await (await api(`/api/runs/${enc(name)}`)).json();
      if (form.base.value !== name) return;  // cambió mientras cargaba
      cfg = d.config;
      base = { name, secPerStep: d.status && d.status.sec_per_step };
    } catch (err) { form.querySelector(".msg").textContent = `No pude leer ${name}: ${err.message}`; }
  }
  setFields(form, cfg);
  if (form.id === "form-grid") { S.gridBase = base; markGridKeys(); }
}

// -- grilla: qué varía, qué queda fijo, cuánto tarda -----------------------------------------
function gridSkip() {
  let keys = [];
  try { keys = Object.keys(parseLines($("#form-grid").grid.value, true)); } catch { /* se avisa en el plan */ }
  return new Set([...keys, ...GRID_DECIDES]);
}

function markGridKeys() {
  const skip = gridSkip();
  for (const el of $("#form-grid").querySelectorAll("[data-key]")) {
    const k = el.dataset.key, on = skip.has(k), label = el.closest("label");
    el.disabled = on;
    label.classList.toggle("in-grid", on);
    label.title = !on ? "" : GRID_DECIDES.has(k) ? "Lo decide la grilla: solo la primera corrida evalúa el paso 0" : "Varía en la grilla";
  }
  updateGridPlan();
}

function updateGridPlan() {
  const form = $("#form-grid"), out = $("#grid-plan"), d = S.config.defaults;
  const fail = (t) => { out.className = "small err"; out.textContent = t; };
  let grid, common;
  try { grid = parseLines(form.grid.value, true); common = readOverrides(form, gridSkip()); }
  catch (err) { fail(err.message); return; }
  const keys = Object.keys(grid);
  if (!keys.length) { fail("Poné al menos un hiperparámetro a variar."); return; }
  const unknown = keys.filter((k) => !S.config.editable.includes(k) || GRID_DECIDES.has(k));
  if (unknown.length) { fail(`No se puede variar: ${unknown.join(", ")}`); return; }
  const empty = keys.filter((k) => !grid[k].length);
  if (empty.length) { fail(`Sin valores: ${empty.join(", ")}`); return; }
  const n = Object.values(grid).reduce((a, v) => a * v.length, 1);
  const steps = grid.steps || [common.steps ?? d.steps];
  const avgSteps = steps.reduce((a, b) => a + b, 0) / steps.length;
  const parallel = Math.max(1, Number(form.parallel.value) || 1);
  let text = `${n} corrida${n === 1 ? "" : "s"} × ${steps.join("/")} pasos.`;
  const b = S.gridBase;
  if (b && b.secPerStep) {
    text += ` Con los ${b.secPerStep} s/paso de ${b.name}: ~${fmtTime((n * avgSteps * b.secPerStep) / parallel)} sin contar las evaluaciones` +
      ("queries_per_batch" in grid || "queries_per_batch" in common ? " (cambiar queries_per_batch cambia el s/paso)." : ".");
  }
  const changes = Object.entries(common).map(([k, v]) => `${k}=${fmtValue(v)}`);
  text += ` Fijos distintos de config.yaml: ${changes.length ? changes.join(", ") : "ninguno"}.`;
  if (parallel > 1) {
    const ckpt = common.gradient_checkpointing ?? d.gradient_checkpointing;
    text += ckpt === false
      ? ` Ojo: sin gradient_checkpointing cada corrida llega a ~22 GB al puntuar; de a ${parallel} no entra en 24 GB.`
      : ` Ojo: cada corrida usa ~11 GB al generar; de a ${parallel} puede quedarse sin VRAM.`;
    out.className = "small warn";
  } else out.className = "small muted";
  out.textContent = text;
}

function fmtValue(v) { return v !== null && typeof v === "object" ? JSON.stringify(v) : String(v); }

// POST de lanzamiento: si la GPU está ocupada, pregunta y reintenta con force.
async function postLaunch(path, body) {
  const send = (b) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
  try { return await (await send(body)).json(); }
  catch (err) {
    if (!err.message.startsWith("Ya hay un entrenamiento") || !confirm(`${err.message}\n\n¿Lanzar igual?`)) throw err;
    return (await send({ ...body, force: true })).json();
  }
}

function parseScalar(s) {
  const t = s.trim();
  if (t === "") return null;
  if (t === "true" || t === "false") return t === "true";
  if (t !== "" && !Number.isNaN(Number(t))) return Number(t);
  return t;
}

async function submitSingle(e) {
  e.preventDefault();
  const form = e.target, msg = $("#single-msg");
  let overrides;
  try { overrides = readOverrides(form); } catch (err) { msg.className = "msg err"; msg.textContent = err.message; return; }
  const run_name = form.run_name.value.trim();
  msg.className = "msg"; msg.textContent = "lanzando…";
  try {
    const r = await postLaunch("/api/runs", { run_name, overrides });
    msg.className = "msg ok";
    msg.textContent = `Lanzada (pid ${r.pid}). Cambios: ${Object.keys(overrides).length ? JSON.stringify(overrides) : "ninguno"}. Aparece en la lista en unos segundos.`;
    waitFor(run_name, "run");
  } catch (err) { msg.className = "msg err"; msg.textContent = err.message; }
}

function parseLines(text, list) {
  const out = {};
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const i = line.indexOf(":");
    if (i < 0) throw new Error(`falta ":" en "${line}"`);
    const k = line.slice(0, i).trim(), v = line.slice(i + 1);
    const t = v.trim();
    if (!list && (t.startsWith("{") || t.startsWith("["))) {
      try { out[k] = JSON.parse(t); } catch { throw new Error(`${k}: JSON inválido`); }
    } else out[k] = list ? v.split(",").map(parseScalar).filter((x) => x !== null) : parseScalar(v);
  }
  return out;
}

async function submitGrid(e) {
  e.preventDefault();
  const form = e.target, msg = $("#grid-msg");
  let body;
  try {
    body = { name: form.name.value.trim(), parallel: Number(form.parallel.value), stagger_seconds: Number(form.stagger_seconds.value),
      grid: parseLines(form.grid.value, true), common: readOverrides(form, gridSkip()) };
  } catch (err) { msg.className = "msg err"; msg.textContent = err.message; return; }
  msg.className = "msg"; msg.textContent = "lanzando…";
  try {
    const r = await postLaunch("/api/grids", body);
    msg.className = "msg ok";
    msg.textContent = `Lanzada (pid ${r.pid}): ${r.runs.length} corridas — ${r.runs.join(", ")}`;
    waitFor(body.name, "grid");
  } catch (err) { msg.className = "msg err"; msg.textContent = err.message; }
}

function waitFor(name, kind, tries = 40) {
  const found = S.runs.some((x) => x.name === name);
  if (found) { select({ kind, name }); return; }
  if (tries > 0) setTimeout(() => waitFor(name, kind, tries - 1), 1500);
}

// -- arranque ---------------------------------------------------------------------------------
$("#connect").addEventListener("submit", connect);
$("#btn-disconnect").addEventListener("click", disconnect);
$("#btn-new").addEventListener("click", openLaunch);
$("#btn-download").addEventListener("click", download);
$("#btn-report").addEventListener("click", () => S.sel && openHtml(`/api/runs/${enc(S.sel.name)}/report`, `Explorador de tokens · ${S.sel.name}`));
$("#btn-grid-report").addEventListener("click", () => S.sel && openHtml(`/api/grids/${enc(S.sel.name)}/report`, `Comparación de la grilla · ${S.sel.name}`));
$("#btn-report-reload").addEventListener("click", () => R.path && loadReport());
$("#btn-report-back").addEventListener("click", () => { R.path = null; $("#report-frame").srcdoc = ""; show(R.back); });
$("#btn-cancel").addEventListener("click", async () => {
  if (!S.sel || S.sel.kind !== "run") return;
  const name = S.sel.name;
  if (!confirm(`¿Cancelar ${name}?\n\nCorta antes del próximo ejercicio. No se borra nada: queda el adapter del último paso completo, ` +
               "las métricas, los gradings y el explorador de tokens.")) return;
  const b = $("#btn-cancel");
  b.disabled = true; b.textContent = "Cancelando…";
  try { await api(`/api/runs/${enc(name)}/cancel`, { method: "POST" }); }
  catch (err) { alert(err.message); b.disabled = false; b.textContent = "Cancelar corrida"; }
});
$("#btn-log").addEventListener("click", () => { $("#log-box").open = true; loadLog(); $("#log-box").scrollIntoView({ behavior: "smooth" }); });
$("#log-box").addEventListener("toggle", () => { if ($("#log-box").open) loadLog(); });
$("#seg-step").addEventListener("change", (e) => {
  S.segStep = Number(e.target.value);
  Charts.segments($("#ch-seg"), S.detail.steps.find((s) => s.step === S.segStep));
});
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
  $("#form-single").hidden = t.dataset.tab !== "single";
  $("#form-grid").hidden = t.dataset.tab !== "grid";
}));
$("#form-single").addEventListener("submit", submitSingle);
$("#form-grid").addEventListener("submit", submitGrid);
for (const f of [$("#form-single"), $("#form-grid")]) f.base.addEventListener("change", () => applyBase(f));
$("#form-grid").grid.addEventListener("input", markGridKeys);
$("#form-grid").addEventListener("input", (e) => { if (e.target.name !== "grid") updateGridPlan(); });
$("#form-grid").addEventListener("change", (e) => { if (e.target.dataset.key) updateGridPlan(); });
$("#btn-grid-cancel").addEventListener("click", async () => {
  if (!S.sel || S.sel.kind !== "grid") return;
  const name = S.sel.name;
  if (!confirm(`¿Cancelar la grilla ${name}?\n\nNo se lanzan más corridas y las que están corriendo cortan antes del próximo ejercicio ` +
               "y guardan lo hecho. Después la podés retomar: rehace solo las que no terminaron.")) return;
  const b = $("#btn-grid-cancel");
  b.disabled = true; b.textContent = "Cancelando…";
  try { await api(`/api/grids/${enc(name)}/cancel`, { method: "POST" }); }
  catch (err) { alert(err.message); b.disabled = false; b.textContent = "Cancelar grilla"; }
});
$("#btn-grid-resume").addEventListener("click", async () => {
  if (!S.sel || S.sel.kind !== "grid") return;
  const name = S.sel.name, b = $("#btn-grid-resume");
  if (!confirm(`¿Retomar ${name}?\n\nLas terminadas quedan como están. Las cortadas se apartan (no se borran) y se vuelven a correr desde cero.`)) return;
  b.disabled = true;
  try { const r = await postLaunch(`/api/grids/${enc(name)}/resume`, {}); b.textContent = `Retomada: ${r.pending.length} por correr`; }
  catch (err) { alert(err.message); b.disabled = false; }
});
window.addEventListener("resize", () => { if (S.detail) renderRun(); });

const savedUrl = sessionStorage.getItem("monitor.url"), savedToken = sessionStorage.getItem("monitor.token");
// Servida por la propia API (celular, túnel): la API está en el mismo origen.
// Abierta desde un archivo o desde el servidor local de la PC (8300): por el túnel SSH en 8200.
if (savedUrl) $("#api-url").value = savedUrl;
else if (location.protocol.startsWith("http") && location.port !== "8300") $("#api-url").value = location.origin;
if (savedToken) { $("#api-token").value = savedToken; connect(); }
