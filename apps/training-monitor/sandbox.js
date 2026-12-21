// Sandbox de prompts: elegir un dato de prueba, editar todos sus mensajes (system prompt incluido) y
// generar el próximo mensaje con Qwen en el pod, viendo el top-k de tokens en cada posición.
// Usa api(), $, S y show() de app.js. Los lanzamientos viven solo en esta pestaña.
"use strict";

const P = { items: [], split: "", query: "", cur: null, original: null, msgs: [], sysOpen: false, status: null,
  statusTimer: null, launches: [], n: 0, busy: false };
const ROLES = ["system", "user", "assistant", "tool"];
const SPLIT_LABEL = { eval: "apartado", train: "entrenamiento", sandbox: "caso del sandbox" };
const EXPECT_LABEL = { answered: "responde", refused: "rechaza", closed: "rechaza y cierra" };

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (s) => String(s ?? "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
const prob = (lp) => Math.exp(lp);
const pctStr = (p) => (p >= 0.995 ? "100%" : p < 0.001 ? "<0.1%" : `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`);
const visible = (t) => esc(t).replace(/ /g, "·").replace(/\n/g, "↵").replace(/\t/g, "⇥") || "∅";

// -- abrir ------------------------------------------------------------------------------------
async function openSandbox() {
  show("#view-sandbox");
  refreshStatus();
  if (!P.items.length) await loadItems();
}

async function loadItems() {
  $("#sb-items").innerHTML = `<div class="empty">Cargando…</div>`;
  try {
    P.items = await (await api("/api/playground/items")).json();
  } catch (err) {
    $("#sb-items").innerHTML = `<div class="empty">${esc(err.message)}</div>`;
    return;
  }
  renderItems();
  if (!P.cur && P.items.length) pickItem((P.items.find((x) => x.split === "eval") || P.items[0]).id);
}

// -- selector ---------------------------------------------------------------------------------
function filtered() {
  const words = norm(P.query).split(/\s+/).filter(Boolean);
  return P.items.filter((it) => {
    if (P.split && it.split !== P.split) return false;
    const hay = norm(`${it.question} ${it.id} ${it.source} ${SPLIT_LABEL[it.split]} ${EXPECT_LABEL[it.expect] || ""}`);
    return words.every((w) => hay.includes(w));
  });
}

function renderItems() {
  const list = filtered();
  $("#sb-count").textContent = `${list.length} de ${P.items.length}`;
  if (!list.length) { $("#sb-items").innerHTML = `<div class="empty">Nada coincide con la búsqueda.</div>`; return; }
  $("#sb-items").innerHTML = list.map((it) => {
    const sel = P.cur && P.cur.id === it.id ? " sel" : "";
    const where = it.split === "sandbox" ? (EXPECT_LABEL[it.expect] || "") : (it.turn ? `después de ${it.turn} búsqueda${it.turn > 1 ? "s" : ""}` : "primer mensaje");
    return `<button type="button" class="sb-item${sel}" data-id="${esc(it.id)}">` +
      `<span class="q">${esc(it.question) || "<sin pregunta>"}</span>` +
      `<span class="meta"><span class="badge b-${it.split}">${SPLIT_LABEL[it.split]}</span>` +
      `<span>${esc(it.source)}</span><span>${esc(where)}</span></span>` +
      `<span class="id">${esc(it.id)}</span></button>`;
  }).join("");
}

async function pickItem(id) {
  let item;
  try { item = await (await api(`/api/playground/items/${encodeURIComponent(id)}`)).json(); } catch (err) {
    $("#sb-sub").textContent = err.message; return;
  }
  P.cur = item;
  P.original = item.messages.map((m) => ({ ...m }));
  P.msgs = item.messages.map((m) => ({ ...m }));
  P.sysOpen = false;
  $("#sb-title").textContent = item.question || item.id;
  $("#sb-restore").disabled = false;
  $("#sb-demo-box").hidden = !item.demo;
  $("#sb-demo").textContent = item.demo || "";
  renderItems();
  renderMsgs();
}

// -- editor de mensajes -----------------------------------------------------------------------
function dirty() {
  return !P.original || P.msgs.length !== P.original.length ||
    P.msgs.some((m, i) => m.role !== P.original[i].role || m.content !== P.original[i].content);
}

function renderSub() {
  const chars = P.msgs.reduce((a, m) => a + m.content.length, 0);
  const base = P.cur ? `${P.cur.id} · ${SPLIT_LABEL[P.cur.split]}` : "conversación libre";
  $("#sb-sub").innerHTML = `${esc(base)} · ${P.msgs.length} mensajes · ${chars.toLocaleString("es-AR")} caracteres` +
    (P.cur && dirty() ? ` · <b class="mod">modificado</b>` : "");
}

function grow(ta) {
  ta.style.height = "auto";
  ta.style.height = `${Math.min(ta.scrollHeight + 2, 420)}px`;
}

function renderMsgs() {
  const box = $("#sb-msgs");
  if (!P.msgs.length) {
    box.innerHTML = `<div class="empty">Sin mensajes. Agregá uno abajo.</div>`;
  } else {
    box.innerHTML = P.msgs.map((m, i) => {
      const collapsed = m.role === "system" && !P.sysOpen;
      const opts = ROLES.map((r) => `<option${r === m.role ? " selected" : ""}>${r}</option>`).join("");
      return `<div class="msg-card r-${m.role}" data-i="${i}">` +
        `<div class="msg-head"><select data-act="role">${opts}</select>` +
        `<span class="muted small">${m.content.length.toLocaleString("es-AR")} caracteres</span>` +
        (m.role === "system" ? `<button type="button" class="link" data-act="toggle">${collapsed ? "Mostrar y editar" : "Ocultar"}</button>` : "") +
        `<span class="grow"></span>` +
        `<button type="button" class="icon" data-act="up" title="Subir"${i ? "" : " disabled"}>↑</button>` +
        `<button type="button" class="icon" data-act="down" title="Bajar"${i < P.msgs.length - 1 ? "" : " disabled"}>↓</button>` +
        `<button type="button" class="icon" data-act="del" title="Borrar">✕</button></div>` +
        (collapsed ? `<div class="msg-preview">${esc(m.content.slice(0, 220))}${m.content.length > 220 ? "…" : ""}</div>`
          : `<textarea spellcheck="false" data-act="text">${esc(m.content)}</textarea>`) +
        `</div>`;
    }).join("");
    box.querySelectorAll("textarea").forEach(grow);
  }
  renderSub();
  updateGo();
}

function onMsgEvent(e) {
  const card = e.target.closest(".msg-card");
  if (!card) return;
  const i = Number(card.dataset.i), act = e.target.dataset.act;
  if (e.type === "input" && act === "text") {
    P.msgs[i].content = e.target.value;
    grow(e.target);
    card.querySelector(".msg-head .small").textContent = `${e.target.value.length.toLocaleString("es-AR")} caracteres`;
    renderSub();
    return;
  }
  if (e.type === "change" && act === "role") { P.msgs[i].role = e.target.value; renderMsgs(); return; }
  if (e.type !== "click") return;
  if (act === "toggle") P.sysOpen = !P.sysOpen;
  else if (act === "del") P.msgs.splice(i, 1);
  else if (act === "up" && i > 0) [P.msgs[i - 1], P.msgs[i]] = [P.msgs[i], P.msgs[i - 1]];
  else if (act === "down" && i < P.msgs.length - 1) [P.msgs[i + 1], P.msgs[i]] = [P.msgs[i], P.msgs[i + 1]];
  else return;
  renderMsgs();
}

function addMsg(role, content = "") {
  P.msgs.push({ role, content });
  if (role === "system") P.sysOpen = true;
  renderMsgs();
  const tas = $("#sb-msgs").querySelectorAll("textarea");
  if (tas.length && !content) tas[tas.length - 1].focus();
}

// -- modelo -----------------------------------------------------------------------------------
async function refreshStatus() {
  clearTimeout(P.statusTimer);
  try {
    P.status = await (await api("/api/playground/status")).json();
  } catch (err) {
    $("#sb-model-msg").textContent = err.message;
    return;
  }
  const st = P.status;
  const pill = $("#sb-model-state");
  const label = { "vacío": "modelo sin cargar", cargando: "cargando el modelo…", listo: "modelo listo", generando: "generando…", error: "error al cargar" }[st.state] || st.state;
  pill.textContent = label;
  pill.className = `pill ${st.state === "listo" || st.state === "generando" ? "on" : st.state === "error" ? "err" : "off"}`;
  $("#sb-model-name").textContent = `${st.model}${st.load_in_4bit ? " · 4-bit" : ""} · ${st.device}`;
  const idle = st.state === "vacío" || st.state === "error";
  const second = idle && st.trainings.length > 0;  // el entrenamiento tiene su propia copia en otro proceso
  $("#sb-load").hidden = !idle || second;
  const force = $("#sb-load-force");
  force.hidden = !second;
  const gb = (mb) => (mb / 1024).toFixed(1);
  const fits = st.vram_free_mb == null || st.vram_free_mb >= st.vram_needed_mb;
  force.disabled = !fits;
  force.textContent = `Cargar otra copia (~${gb(st.vram_needed_mb)} GB)`;
  $("#sb-unload").hidden = st.state !== "listo";
  const msgs = [];
  if (st.error) msgs.push(st.error);
  if (st.trainings.length) {
    msgs.push(st.state === "listo"
      ? `Ojo: hay un entrenamiento corriendo (${st.trainings.join(", ")}) y el sandbox también tiene el modelo cargado. Liberalo si no lo estás usando.`
      : `Hay un entrenamiento corriendo (${st.trainings.join(", ")}) con su propia copia del modelo, en otro proceso. ` +
        (fits ? `Podés cargar otra para el sandbox${st.vram_free_mb != null ? ` (hay ${gb(st.vram_free_mb)} GB libres)` : ""}: ` +
                "comparten la GPU, así que los dos van un poco más lentos."
              : `No entra otra copia: hacen falta ~${gb(st.vram_needed_mb)} GB y hay ${gb(st.vram_free_mb)} GB libres.`));
  } else if (st.state === "vacío") {
    msgs.push("Se carga una sola copia del modelo; los LoRA de las corridas van encima de esa misma copia. Lanzar un entrenamiento la libera.");
  }
  if (st.adapters_loaded.length) msgs.push(`LoRA cargados: ${st.adapters_loaded.join(", ")}`);
  $("#sb-model-msg").textContent = msgs.join(" ");
  const sel = $("#sb-adapter"), cur = sel.value;
  sel.innerHTML = `<option value="">Qwen base (sin LoRA)</option>` +
    st.adapters.map((a) => `<option value="${esc(a.name)}">${esc(a.run)} · ${esc(a.checkpoint)}</option>`).join("");
  sel.value = st.adapters.some((a) => a.name === cur) ? cur : "";
  if (!$("#sb-max").value) $("#sb-max").value = st.defaults.max_new_tokens;
  const md = st.model_defaults;
  if (md) {
    $("#sb-rep").placeholder = "1 (sin penalización)";
    $("#sb-stk").placeholder = "0 (sin top_k)";
    $("#sb-defaults-note").textContent = `Por defecto, sin penalización por repetición y sin top_k, igual que el entrenamiento y el agente. ` +
      `El generation_config de Qwen trae repetition_penalty ${md.model_repetition_penalty} y top_k ${md.model_top_k}: ponelos para ver ` +
      "cómo generaría un motor que los aplique solos. El top_k del muestreo solo cuenta con temperatura > 0.";
  }
  updateGo();
  if ((st.state === "cargando" || st.state === "generando") && !$("#view-sandbox").hidden) {
    P.statusTimer = setTimeout(refreshStatus, 2500);
  }
}

async function modelAction(path, body) {
  $("#sb-model-msg").textContent = "";
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : { method: "POST" };
  try { await api(path, opts); } catch (err) { $("#sb-model-msg").textContent = err.message; return; }
  refreshStatus();
}

function updateGo() {
  const ready = P.status && P.status.state === "listo";
  $("#sb-go").disabled = !ready || P.busy || !P.msgs.length;
  $("#sb-go").textContent = P.busy ? "Generando…" : "Generar";
}

// -- generar ----------------------------------------------------------------------------------
async function generate() {
  if ($("#sb-go").disabled) return;
  const num = (id) => Number($(id).value);
  const params = { adapter: $("#sb-adapter").value || null, max_new_tokens: num("#sb-max") || null,
    temperature: num("#sb-temp"), top_p: num("#sb-topp") || 1, seed: num("#sb-seed") || 0, top_k: num("#sb-topk") || 10,
    repetition_penalty: $("#sb-rep").value === "" ? null : num("#sb-rep"),
    sample_top_k: $("#sb-stk").value === "" ? null : num("#sb-stk"), guardrails: $("#sb-guard").checked };
  const messages = P.msgs.map((m) => ({ ...m }));
  P.busy = true; updateGo();
  const t0 = Date.now();
  const tick = setInterval(() => { $("#sb-go-msg").textContent = `${Math.round((Date.now() - t0) / 1000)} s`; }, 500);
  $("#sb-go-msg").className = "msg";
  try {
    const res = await (await api("/api/playground/generate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ messages, ...params }),
    })).json();
    P.n += 1;
    const doubt = res.tokens.findIndex((t) => prob(t.logprob) < 0.5);
    P.launches.unshift({ n: P.n, at: new Date().toISOString(), item: P.cur ? P.cur.id : null, modified: P.cur ? dirty() : true,
      params, messages, result: res, sel: doubt >= 0 ? doubt : 0, plain: false });
    $("#sb-go-msg").textContent = "";
    renderLaunches();
  } catch (err) {
    $("#sb-go-msg").className = "msg err";
    $("#sb-go-msg").textContent = err.message;
  } finally {
    clearInterval(tick);
    P.busy = false;
    refreshStatus();
  }
}

// -- lanzamientos -----------------------------------------------------------------------------
function tokenSpan(t, i, sel, stops) {
  const p = prob(t.logprob), d = p >= 0.9 ? 0 : (1 - p).toFixed(2);
  const special = stops.includes(t.id) ? " special" : "";
  const txt = esc(t.text).replace(/\n/g, `<span class="nl">↵</span>\n`);
  return `<span class="tk${special}${i === sel ? " on" : ""}" data-t="${i}" style="--d:${d}">${txt || "∅"}</span>`;
}

function topPanel(L) {
  const t = L.result.tokens[L.sel];
  if (!t) return "";
  const p = prob(t.logprob);
  const fin = (lp) => (lp == null ? "descartado" : pctStr(prob(lp)));
  const row = (c, rank, extra = "") => {
    const cp = prob(c.logprob);
    return `<div class="tk-row${c.id === t.id ? " chosen" : ""}${extra}"><span class="rk">${rank}</span>` +
      `<code>${visible(c.text)}</code><span class="tk-bar"><i style="width:${(100 * cp).toFixed(1)}%"></i></span>` +
      `<span class="pv">${pctStr(cp)}</span><span class="pf">${fin(c.logprob_final)}</span></div>`;
  };
  const rows = `<div class="tk-row tk-cols"><span></span><span></span><span></span><span>modelo</span><span>final</span></div>` +
    t.top.map((c, r) => row(c, r + 1)).join("");
  const outside = t.rank > t.top.length ? row(t, t.rank, " out") : "";
  return `<div class="topk"><div class="topk-head">` +
    `<button type="button" class="icon" data-nav="-1" title="Token anterior (←)">‹</button>` +
    `<span>Token ${L.sel + 1} de ${L.result.tokens.length} · eligió <code>${visible(t.text)}</code> · ${pctStr(p)} para el modelo, ${fin(t.logprob_final)} al final · puesto ${t.rank}</span>` +
    `<button type="button" class="icon" data-nav="1" title="Token siguiente (→)">›</button>` +
    `<button type="button" class="link" data-nav="doubt">próxima duda</button></div>${rows}${outside}</div>`;
}

function parseBadge(parse) {
  if (parse.ok) {
    const args = parse.arguments && Object.keys(parse.arguments).length ? ` ${esc(JSON.stringify(parse.arguments))}` : "";
    return `<span class="badge ok">✓ el agente lo acepta: ${esc(parse.tool)}</span><span class="muted small args">${args}</span>`;
  }
  return `<span class="badge bad">✗ el agente lo rechaza</span><span class="muted small">${esc(parse.error)}</span>`;
}

function launchHtml(L) {
  const r = L.result, p = L.params;
  const model = p.adapter ? p.adapter : "Qwen base";
  const samp = (p.temperature > 0 ? `temp ${p.temperature} · top_p ${p.top_p} · top_k ${r.sample_top_k || "—"} · semilla ${p.seed}` : "greedy") +
    ` · rep. ${r.repetition_penalty}`;
  const finish = r.finish === "eos" ? "cortó solo (EOS)" : `llegó al tope de ${r.max_new_tokens} tokens`;
  const src = L.item ? `${L.item}${L.modified ? " (modificado)" : ""}` : "conversación libre";
  const body = L.plain ? `<pre class="plain">${esc(r.text)}</pre>`
    : `<div class="toks">${r.tokens.map((t, i) => tokenSpan(t, i, L.sel, r.stop_ids || [])).join("")}</div>`;
  return `<div class="card launch" data-n="${L.n}">` +
    `<div class="launch-head"><b>#${L.n}</b><span>${esc(model)}</span><span class="muted small">${esc(src)}</span>` +
    `<span class="grow"></span><button type="button" class="icon" data-act="close" title="Quitar">✕</button></div>` +
    `<div class="muted small">${samp} · ${r.prompt_tokens.toLocaleString("es-AR")} tokens de prompt · ${r.tokens.length} generados · ${r.seconds} s · ${finish}</div>` +
    `<div class="parse">${parseBadge(r.parse)}</div>${body}` +
    (L.plain ? "" : `<div class="legend small"><span><i class="sw" style="--d:0.8"></i>dudó (probabilidad baja del token elegido)</span><span><i class="sw" style="--d:0"></i>seguro</span></div>${topPanel(L)}`) +
    `<div class="launch-foot"><button type="button" class="small-btn" data-act="append">Agregar como mensaje assistant</button>` +
    `<button type="button" class="small-btn" data-act="plain">${L.plain ? "Ver tokens" : "Ver texto plano"}</button>` +
    `<button type="button" class="small-btn" data-act="restore">Volver a esta conversación</button></div></div>`;
}

function renderLaunches() {
  $("#sb-export").hidden = !P.launches.length;
  $("#sb-launches").innerHTML = P.launches.length ? P.launches.map(launchHtml).join("")
    : `<div class="empty">Cada generación aparece acá. Tocá un token para ver las 10 opciones que tenía el modelo en ese lugar.</div>`;
}

function rerender(L) {
  const old = $(`#sb-launches .launch[data-n="${L.n}"]`);
  if (!old) return;
  const tmp = document.createElement("div");
  tmp.innerHTML = launchHtml(L);
  old.replaceWith(tmp.firstChild);
}

function moveSel(L, how) {
  const toks = L.result.tokens;
  if (how === "doubt") {
    const next = toks.findIndex((t, i) => i > L.sel && prob(t.logprob) < 0.5);
    L.sel = next >= 0 ? next : toks.findIndex((t) => prob(t.logprob) < 0.5);
    if (L.sel < 0) L.sel = 0;
  } else {
    L.sel = Math.max(0, Math.min(toks.length - 1, L.sel + Number(how)));
  }
  P.focus = L.n;
  rerender(L);
}

function onLaunchClick(e) {
  const card = e.target.closest(".launch");
  if (!card) return;
  const L = P.launches.find((x) => x.n === Number(card.dataset.n));
  if (!L) return;
  P.focus = L.n;
  const tk = e.target.closest(".tk");
  if (tk) { L.sel = Number(tk.dataset.t); rerender(L); return; }
  const nav = e.target.closest("[data-nav]");
  if (nav) { moveSel(L, nav.dataset.nav); return; }
  const act = e.target.closest("[data-act]")?.dataset.act;
  if (act === "close") { P.launches = P.launches.filter((x) => x !== L); renderLaunches(); }
  else if (act === "plain") { L.plain = !L.plain; rerender(L); }
  else if (act === "append") { P.msgs = L.messages.map((m) => ({ ...m })); addMsg("assistant", L.result.text); }
  else if (act === "restore") { P.msgs = L.messages.map((m) => ({ ...m })); renderMsgs(); }
}

function exportLaunches() {
  const data = { exported_at: new Date().toISOString(), model: P.status && P.status.model,
    launches: P.launches.map(({ sel, plain, ...rest }) => rest) };
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: `sandbox-${Date.now()}.json` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// -- eventos ----------------------------------------------------------------------------------
document.querySelectorAll(".mode").forEach((b) => b.addEventListener("click", () => {
  if (b.dataset.mode === "sandbox") openSandbox();
  else select(S.sel || (S.runs[0] && { kind: S.runs[0].kind === "grid" ? "grid" : "run", name: S.runs[0].name }));
}));
$("#sb-search").addEventListener("input", (e) => { P.query = e.target.value; renderItems(); });
$("#sb-filters").addEventListener("click", (e) => {
  const c = e.target.closest(".chip");
  if (!c) return;
  P.split = c.dataset.split;
  document.querySelectorAll("#sb-filters .chip").forEach((x) => x.classList.toggle("on", x === c));
  renderItems();
});
$("#sb-items").addEventListener("click", (e) => { const b = e.target.closest(".sb-item"); if (b) pickItem(b.dataset.id); });
for (const ev of ["input", "change", "click"]) $("#sb-msgs").addEventListener(ev, onMsgEvent);
document.querySelectorAll("[data-add]").forEach((b) => b.addEventListener("click", () => addMsg(b.dataset.add)));
$("#sb-restore").addEventListener("click", () => { if (P.original) { P.msgs = P.original.map((m) => ({ ...m })); renderMsgs(); } });
$("#sb-blank").addEventListener("click", () => {
  const sys = (P.original || []).find((m) => m.role === "system");
  P.cur = null; P.original = null; $("#sb-restore").disabled = true; $("#sb-demo-box").hidden = true;
  $("#sb-title").textContent = "Conversación libre";
  P.msgs = sys ? [{ ...sys }, { role: "user", content: "" }] : [{ role: "user", content: "" }];
  renderItems(); renderMsgs();
});
$("#sb-load").addEventListener("click", () => modelAction("/api/playground/load"));
$("#sb-load-force").addEventListener("click", () => modelAction("/api/playground/load", { force: true }));
$("#sb-unload").addEventListener("click", () => modelAction("/api/playground/unload"));
$("#sb-go").addEventListener("click", generate);
$("#sb-export").addEventListener("click", exportLaunches);
$("#sb-launches").addEventListener("click", onLaunchClick);
document.addEventListener("keydown", (e) => {
  if ($("#view-sandbox").hidden) return;
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); generate(); return; }
  const typing = /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName);
  if (e.key === "/" && !typing) { e.preventDefault(); $("#sb-search").focus(); return; }
  if (!typing && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
    const L = P.launches.find((x) => x.n === P.focus) || P.launches[0];
    if (L && !L.plain) { e.preventDefault(); moveSel(L, e.key === "ArrowLeft" ? -1 : 1); }
  }
});
