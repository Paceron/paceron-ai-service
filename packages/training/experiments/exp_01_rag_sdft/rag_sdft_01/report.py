"""Reporte HTML autocontenido de una corrida: curvas de KL, métricas del sandbox y explorador token
por token (KL en cada posición + top-k del student y del teacher). Se regenera durante el
entrenamiento cada `report_every` pasos; se abre con doble clic, sin servidor.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import grading_log as glog


def _sample(items: list, k: int) -> list:
    if k <= 0 or len(items) <= k:
        return items
    if k == 1:
        return [items[-1]]
    step = (len(items) - 1) / (k - 1)
    return [items[round(i * step)] for i in range(k)]


def _slim(r: dict) -> dict:
    keep = ("kind", "step", "exercise_id", "demo_tool", "student_text", "demo_text", "n_tokens", "kl_mean",
            "loss", "loss_parts", "rkl_mean", "kl_by_segment", "rkl_by_segment", "drift_kl", "truncated", "checks",
            "positions")
    return {k: r[k] for k in keep if k in r}


def build_report(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8")) if (run_dir / "config.json").exists() else {}
    steps = glog.read_jsonl(run_dir / "steps.jsonl")
    evals = glog.read_jsonl(run_dir / "evals.jsonl")
    eval_records = [_slim(r) for r in glog.read_gz(run_dir / "gradings_eval.jsonl.gz")]
    train_records = [_slim(r) for r in glog.read_gz(run_dir / "gradings_train.jsonl.gz")]
    train_records = _sample(train_records, int(cfg.get("report_max_train_records", 60)))
    data = {"run": run_dir.name, "config": cfg, "steps": steps, "evals": evals,
            "records": eval_records + train_records}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = _TEMPLATE.replace("__DATA__", payload).replace("__TITLE__", f"exp-01 · {run_dir.name}")
    out = run_dir / "report.html"
    # Atómico: el entrenamiento y el monitor pueden rearmarlo a la vez y nadie lee uno a medias.
    tmp = run_dir / f"report.html.{os.getpid()}.tmp"
    tmp.write_bytes(html.encode("utf-8"))
    os.replace(tmp, out)
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--line:#e2e2e2;--text-primary:#191919;
 --text-secondary:#666666;--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;
 --heat:37,125,224;--mark:#191919}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--surface-2:#222222;--line:#333333;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--heat:51,140,237;--mark:#efefef}}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
 padding:24px;min-height:100vh;box-sizing:border-box}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.muted{color:var(--text-secondary)}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}
.card{background:var(--surface-2);border-radius:8px;padding:14px 16px}
.card h3{font-size:14px;margin:0 0 2px}.card p{margin:0 0 8px;font-size:12px}
svg text{fill:var(--text-secondary);font-size:11px}.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin:6px 0}
.legend span::before{content:"";display:inline-block;width:14px;height:2px;margin-right:6px;vertical-align:middle;background:var(--c)}
.tip{position:fixed;pointer-events:none;background:var(--surface-1);border:1px solid var(--line);border-radius:6px;
 padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.15);display:none;z-index:5}
table{border-collapse:collapse;font-size:12px;width:100%}th,td{text-align:right;padding:3px 6px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}details{margin-top:8px}summary{cursor:pointer;font-size:12px;color:var(--text-secondary)}
.toks{font:13px/1.9 ui-monospace,Consolas,monospace;white-space:pre-wrap;word-break:break-word;background:var(--surface-1);
 border-radius:6px;padding:10px;max-height:420px;overflow:auto}
.tk{border-radius:3px;cursor:pointer;padding:1px 0}.tk.sel{outline:2px solid var(--mark)}.tk.dim{opacity:.25}
.row{display:flex;gap:16px;flex-wrap:wrap}.row>*{flex:1 1 380px;min-width:0}
select,button{font:inherit;color:inherit;background:var(--surface-1);border:1px solid var(--line);border-radius:6px;padding:4px 8px}
.bar{height:10px;background:rgba(var(--heat),.55);border-radius:0 4px 4px 0}
.chosen td{font-weight:600}.kv{display:grid;grid-template-columns:auto auto auto auto;gap:2px 14px;font-size:12px;margin-bottom:8px}
pre.txt{white-space:pre-wrap;font:12px/1.5 ui-monospace,Consolas,monospace;background:var(--surface-1);padding:8px;border-radius:6px;max-height:220px;overflow:auto}
.scale{display:flex;align-items:center;gap:6px;font-size:12px}.scale i{display:inline-block;width:120px;height:10px;border-radius:2px;
 background:linear-gradient(90deg,rgba(var(--heat),0),rgba(var(--heat),.9))}
</style></head>
<body><div class="viz-root">
<h1>__TITLE__</h1>
<div class="muted" id="sub"></div>

<h2>Divergencia KL</h2>
<div class="grid">
 <div class="card"><h3>KL(teacher ‖ student) por paso</h3><p class="muted">Media por token sobre la generación del student. Entrenamiento: los ejercicios del paso (con sampling). Evaluación: ejercicios apartados (greedy).</p><div id="c-kl"></div></div>
 <div class="card"><h3>Cuánto aporta cada término a la pérdida</h3><p class="muted">Con la pérdida mixta (simétrica con 0,5): forward = (1−mix)·KL(teacher‖student), reverse = mix·KL(student‖teacher). Suman la pérdida. Entrenamiento en línea, evaluación en puntos.</p><div id="c-parts"></div></div>
 <div class="card"><h3>Por segmento del mensaje (entrenamiento)</h3><p class="muted">Dónde se concentra la señal: razonamiento, nombre de la herramienta, argumentos, sintaxis del tool_call.</p>
  <select id="segm" style="margin-bottom:6px"><option value="kl_by_segment">KL forward</option><option value="rkl_by_segment">KL reverse</option></select><div id="c-seg"></div></div>
 <div class="card"><h3>Drift: KL(base ‖ student) en evaluación</h3><p class="muted">Cuánto se alejó el student del modelo base sobre sus propias salidas.</p><div id="c-drift"></div></div>
 <div class="card"><h3>Sandbox: agente RAG real con el student</h3><p class="muted">Tasa de casos correctos en cada evaluación (paso 0 = modelo base).</p><div id="c-sb"></div></div>
</div>

<h2>Explorador token por token</h2>
<div class="card">
 <div class="row" style="align-items:center;flex-wrap:wrap;gap:10px">
  <select id="rec" style="flex:3 1 380px"></select>
  <select id="seg" style="flex:1 1 160px"><option value="">Todos los segmentos</option></select>
  <select id="colorby" style="flex:1 1 160px"><option value="loss">Color: pérdida</option><option value="kl">Color: KL forward</option><option value="rkl">Color: KL reverse</option></select>
  <span class="scale"><span id="kname">pérdida</span> 0 <i></i> <span id="kmax"></span></span>
 </div>
 <div class="kv" id="rinfo" style="margin-top:10px"></div>
 <div class="row">
  <div><div class="toks" id="toks"></div><p class="muted" style="font-size:12px">Clic en un token para ver qué proponían el student y el teacher en esa posición. El fondo es la KL de esa posición.</p></div>
  <div id="pos"><p class="muted">Elegí un token.</p></div>
 </div>
 <details><summary>Texto del student y demostración de DeepSeek</summary>
  <div class="row"><div><b>Student</b><pre class="txt" id="stxt"></pre></div><div><b>Demostración</b><pre class="txt" id="dtxt"></pre></div></div>
 </details>
</div>

<h2>Evaluaciones</h2>
<div class="card" style="overflow:auto"><table id="evt"></table></div>
<div class="tip" id="tip"></div>

<script type="application/json" id="data">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('data').textContent);
const css = n => getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(n).trim();
const tip = document.getElementById('tip');
const f = (x, d=3) => x == null ? '—' : (+x).toFixed(d);
const pct = x => x == null ? '—' : Math.round(x*100) + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const SEGN = {thinking:'thinking', tool_name:'nombre de herramienta', argument:'argumentos', tool_call_syntax:'sintaxis tool_call', other:'otros'};

const c = D.config || {};
document.getElementById('sub').textContent =
  `${c.model_name||''} · r=${c.lora_r} α=${c.lora_alpha} ${c.freeze_a?'LoRA-FA':'LoRA'} · ${c.steps} pasos × ${c.queries_per_batch} · lr ${c.learning_rate} · EMA ${c.ema_decay} · max_new_tokens ${c.max_new_tokens}`;

function lineChart(el, series, {yfmt = v => f(v, 2), ymin = 0, ymax = null} = {}) {
  series = series.filter(s => s.pts.length);
  if (!series.length) { el.innerHTML = '<p class="muted">Todavía sin datos.</p>'; return; }
  const W = Math.max(el.clientWidth || 460, 300), H = 220, L = 46, R = 12, T = 10, B = 26;
  const xs = series.flatMap(s => s.pts.map(p => p[0])), ys = series.flatMap(s => s.pts.map(p => p[1]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  const y1 = ymax ?? Math.max(...ys, 1e-6) * 1.1, y0 = ymin;
  const X = v => L + (v - x0) / (x1 - x0) * (W - L - R), Y = v => T + (1 - (v - y0) / (y1 - y0)) * (H - T - B);
  let g = '';
  for (let i = 0; i <= 4; i++) { const v = y0 + (y1 - y0) * i / 4;
    g += `<line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" style="stroke:var(--line)"/>` +
         `<text x="${L-6}" y="${Y(v)+4}" text-anchor="end">${yfmt(v)}</text>`; }
  const xmax = Math.max(...xs);
  const ticks = [...new Set([x0, Math.round((x0+xmax)/2), xmax])];
  ticks.forEach(t => g += `<text x="${X(t)}" y="${H-8}" text-anchor="middle">${t}</text>`);
  series.forEach(s => {
    const col = `var(${s.c})`;
    if (s.pts.length > 1) g += `<path d="${s.pts.map((p,i)=>(i?'L':'M')+X(p[0])+','+Y(p[1])).join('')}" style="fill:none;stroke:${col}" stroke-width="2" stroke-linejoin="round"/>`;
    if (s.dots || s.pts.length === 1) s.pts.forEach(p => g += `<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="4" style="fill:${col};stroke:var(--surface-2)" stroke-width="2"/>`);
  });
  g += `<line id="xh" y1="${T}" y2="${H-B}" style="stroke:var(--text-secondary)" stroke-dasharray="3 3" visibility="hidden"/>`;
  g += `<rect x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="transparent"/>`;
  el.innerHTML = `<div class="legend">${series.map(s=>`<span style="--c:var(${s.c})">${esc(s.name)}</span>`).join('')}</div>` +
    `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img">${g}</svg>` +
    `<details><summary>Ver tabla</summary><table><tr><th>paso</th>${series.map(s=>`<th>${esc(s.name)}</th>`).join('')}</tr>` +
    [...new Set(xs)].sort((a,b)=>a-b).map(x => `<tr><td>${x}</td>${series.map(s => { const p = s.pts.find(q=>q[0]===x); return `<td>${p?yfmt(p[1]):'—'}</td>`; }).join('')}</tr>`).join('') + `</table></details>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('#xh');
  svg.addEventListener('mousemove', e => {
    const r = svg.getBoundingClientRect(), vx = (e.clientX - r.left) / r.width * W;
    const xv = x0 + (vx - L) / (W - L - R) * (x1 - x0);
    const near = [...new Set(xs)].reduce((a, b) => Math.abs(b - xv) < Math.abs(a - xv) ? b : a);
    xh.setAttribute('x1', X(near)); xh.setAttribute('x2', X(near)); xh.setAttribute('visibility', 'visible');
    tip.innerHTML = `<b>paso ${near}</b><br>` + series.map(s => { const p = s.pts.find(q => q[0] === near);
      return `<span style="display:inline-block;width:8px;height:8px;border-radius:4px;background:var(${s.c});margin-right:4px"></span>${esc(s.name)}: ${p ? yfmt(p[1]) : '—'}`; }).join('<br>');
    tip.style.display = 'block'; tip.style.left = (e.clientX + 14) + 'px'; tip.style.top = (e.clientY + 10) + 'px';
  });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; xh.setAttribute('visibility', 'hidden'); });
}

const steps = D.steps, evals = D.evals;
const SEGS = ['thinking', 'tool_name', 'argument', 'tool_call_syntax', 'other'];
const PARTN = {forward: 'aporte forward', reverse: 'aporte reverse', jsd: 'JSD'};
const SB = [['success', 'éxito'], ['retrieval_hit_within_3', 'sección en ≤3 búsquedas'], ['tool_ok', 'herramienta correcta'],
            ['close_chat_ok', 'close_chat correcto'], ['syntax_ok', 'sintaxis'], ['syntax_lenient_ok', 'sintaxis sin el </tool_call> final']];
function drawCharts() {
lineChart(document.getElementById('c-kl'), [
  {name: 'entrenamiento', c: '--s1', pts: steps.filter(s => s.kl_mean != null).map(s => [s.step, s.kl_mean])},
  {name: 'evaluación (apartados)', c: '--s2', dots: true, pts: evals.filter(e => e.exercises && e.exercises.kl_mean != null).map(e => [e.step, e.exercises.kl_mean])},
]);
const partNames = [...new Set(steps.flatMap(s => Object.keys(s.loss_parts || {})))];
lineChart(document.getElementById('c-parts'), [
  {name: 'pérdida total', c: '--s3', pts: steps.filter(s => s.loss != null).map(s => [s.step, s.loss])},
  ...partNames.map((k, i) => ({name: PARTN[k] || k, c: '--s' + (i + 1), pts: steps.filter(s => s.loss_parts && s.loss_parts[k] != null).map(s => [s.step, s.loss_parts[k]])})),
  ...partNames.map((k, i) => ({name: (PARTN[k] || k) + ' (eval)', c: '--s' + (i + 1), dots: true,
    pts: evals.filter(e => e.exercises && e.exercises.loss_parts && e.exercises.loss_parts[k] != null).map(e => [e.step, e.exercises.loss_parts[k]])})),
]);
const segKey = document.getElementById('segm').value;
lineChart(document.getElementById('c-seg'), SEGS.map((s, i) => ({name: SEGN[s], c: '--s' + (i + 1),
  pts: steps.filter(st => st[segKey] && st[segKey][s] != null).map(st => [st.step, st[segKey][s]])})));
lineChart(document.getElementById('c-drift'), [{name: 'drift', c: '--s1', dots: true,
  pts: evals.filter(e => e.exercises && e.exercises.drift_kl != null).map(e => [e.step, e.exercises.drift_kl])}]);
lineChart(document.getElementById('c-sb'), SB.map(([k, n], i) => ({name: n, c: '--s' + (i + 1), dots: true,
  pts: evals.filter(e => e.sandbox && e.sandbox[k]).map(e => [e.step, e.sandbox[k].rate])})), {yfmt: pct, ymax: 1});
}
drawCharts();
document.getElementById('segm').addEventListener('change', drawCharts);
let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(drawCharts, 150); });

// tabla de evaluaciones
const frac = v => v ? `${v.ok}/${v.n}` : '—';
document.getElementById('evt').innerHTML = '<tr><th>paso</th><th>KL apartados</th><th>drift</th><th>sintaxis (ej.)</th><th>herramienta (ej.)</th>' +
  '<th>éxito sandbox</th><th>sección ≤3</th><th>1ra búsqueda</th><th>herramienta</th><th>por iteración</th><th>close_chat</th><th>sintaxis</th><th>sin el &lt;/tool_call&gt; final</th></tr>' +
  evals.map(e => { const x = e.exercises || {}, s = e.sandbox || {};
    return `<tr><td>${e.step}</td><td>${f(x.kl_mean)}</td><td>${f(x.drift_kl)}</td><td>${pct(x.syntax_ok)}</td><td>${pct(x.tool_match)}</td>` +
      `<td>${frac(s.success)}</td><td>${frac(s.retrieval_hit_within_3)}</td><td>${frac(s.retrieval_hit_first)}</td><td>${frac(s.tool_ok)}</td>` +
      `<td>${s.tool_ok_per_iteration ? s.tool_ok_per_iteration.ok + '/' + s.tool_ok_per_iteration.n : '—'}</td><td>${frac(s.close_chat_ok)}</td><td>${frac(s.syntax_ok)}</td><td>${frac(s.syntax_lenient_ok)}</td></tr>`; }).join('');

// explorador
const recSel = document.getElementById('rec'), segSel = document.getElementById('seg'), colorBy = document.getElementById('colorby');
D.records.forEach((r, i) => { const o = document.createElement('option'); o.value = i;
  o.textContent = `${r.kind === 'eval' ? 'eval' : 'train'} · paso ${r.step} · ${r.exercise_id} · KL ${f(r.kl_mean)}${r.truncated ? ' · cortado' : ''}`; recSel.appendChild(o); });
SEGS.forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = SEGN[s]; segSel.appendChild(o); });
let cur = null, selIdx = null;
function showRecord() {
  cur = D.records[+recSel.value]; if (!cur) return;
  const by = colorBy.value, val = p => p[by] ?? (by === 'loss' ? p.kl : 0);
  const kls = cur.positions.map(val).sort((a, b) => a - b);
  const kmax = Math.max(kls[Math.floor(kls.length * 0.95)] || 0, 0.05);
  document.getElementById('kmax').textContent = f(kmax, 2) + '+';
  document.getElementById('kname').textContent = colorBy.options[colorBy.selectedIndex].text.replace('Color: ', '');
  const seg = segSel.value;
  document.getElementById('toks').innerHTML = cur.positions.map((p, i) =>
    `<span class="tk${seg && p.seg !== seg ? ' dim' : ''}" data-i="${i}" style="background:rgba(var(--heat),${(Math.min(Math.max(val(p), 0) / kmax, 1) * 0.9).toFixed(3)})">${esc(p.tok)}</span>`).join('');
  const ck = cur.checks ? Object.entries(cur.checks).filter(([, v]) => v != null).map(([k, v]) => `${k}: ${v ? 'sí' : 'no'}`).join(' · ') : '';
  const parts = Object.entries(cur.loss_parts || {}).map(([k, v]) => `${PARTN[k] || k} <b>${f(v)}</b>`).join(' + ');
  document.getElementById('rinfo').innerHTML = `<span>tokens <b>${cur.n_tokens}</b></span><span>KL forward <b>${f(cur.kl_mean)}</b></span>` +
    `<span>KL reverse <b>${f(cur.rkl_mean)}</b></span><span>drift <b>${f(cur.drift_kl)}</b></span>` +
    `<span style="grid-column:1/-1">pérdida <b>${f(cur.loss)}</b>${parts ? ' = ' + parts : ''}</span>` +
    `<span style="grid-column:1/-1">KL forward por segmento: ${Object.entries(cur.kl_by_segment || {}).map(([k, v]) => `${SEGN[k]} ${f(v)}`).join(' · ')}</span>` +
    (cur.rkl_by_segment ? `<span style="grid-column:1/-1">KL reverse por segmento: ${Object.entries(cur.rkl_by_segment).map(([k, v]) => `${SEGN[k]} ${f(v)}`).join(' · ')}</span>` : '') +
    (ck ? `<span style="grid-column:1/-1">${ck}</span>` : '');
  document.getElementById('stxt').textContent = cur.student_text;
  document.getElementById('dtxt').textContent = cur.demo_text;
  selIdx = null; document.getElementById('pos').innerHTML = '<p class="muted">Elegí un token.</p>';
}
function showPos(i) {
  const p = cur.positions[i]; selIdx = i;
  document.querySelectorAll('.tk.sel').forEach(e => e.classList.remove('sel'));
  document.querySelector(`.tk[data-i="${i}"]`).classList.add('sel');
  const tbl = (title, top, lp) => `<div><b>${title}</b> <span class="muted">p(token)=${f(Math.exp(lp), 4)} · H=${f(p[title === 'Student' ? 'h_s' : 'h_t'], 2)}</span><table>` +
    top.map(([t, q]) => `<tr class="${t === p.tok ? 'chosen' : ''}"><td>${esc(JSON.stringify(t))}</td><td style="width:45%"><div class="bar" style="width:${q * 100}%"></div></td><td>${f(q, 3)}</td></tr>`).join('') + '</table></div>';
  document.getElementById('pos').innerHTML = `<div class="kv"><span>token <b>${esc(JSON.stringify(p.tok))}</b></span><span>segmento <b>${SEGN[p.seg]}</b></span>` +
    `<span>KL forward <b>${f(p.kl, 4)}</b></span><span>KL reverse <b>${f(p.rkl, 4)}</b></span><span>pérdida <b>${f(p.loss, 4)}</b></span><span>peso <b>${p.w}</b></span>` +
    `<span>posición <b>${i}</b></span></div><div class="row">${tbl('Student', p.top_s, p.lp_s)}${tbl('Teacher', p.top_t, p.lp_t)}</div>`;
}
document.getElementById('toks').addEventListener('click', e => { const t = e.target.closest('.tk'); if (t) showPos(+t.dataset.i); });
document.addEventListener('keydown', e => { if (!cur || selIdx == null) return;
  if (e.key === 'ArrowRight' && selIdx < cur.positions.length - 1) showPos(selIdx + 1);
  if (e.key === 'ArrowLeft' && selIdx > 0) showPos(selIdx - 1); });
recSel.addEventListener('change', showRecord); segSel.addEventListener('change', showRecord); colorBy.addEventListener('change', showRecord);
if (D.records.length) showRecord(); else document.getElementById('toks').textContent = 'Todavía no hay gradings.';
</script>
</div></body></html>
"""
