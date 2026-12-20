"""Comparación de una grilla: mapa de calor (ema × lr, o las dos primeras claves de la grilla) para la
métrica que elijas, y la tabla completa con el enlace al report.html de cada corrida. Autocontenido."""

from __future__ import annotations

import json
from pathlib import Path

from .grid import summarize


def build_grid_report(grid_dir: Path) -> Path:
    grid_dir = Path(grid_dir)
    data = summarize(grid_dir)
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = _TEMPLATE.replace("__DATA__", payload).replace("__TITLE__", f"exp-01 · {grid_dir.name}")
    out = grid_dir / "grid_report.html"
    out.write_bytes(html.encode("utf-8"))
    return out


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--line:#e2e2e2;--text-primary:#191919;
 --text-secondary:#666666;--heat:37,125,224}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--surface-2:#222222;--line:#333333;--text-primary:#efefef;--text-secondary:#9c9c9c;--heat:51,140,237}}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;
 padding:24px;min-height:100vh;box-sizing:border-box}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.muted{color:var(--text-secondary)}
.card{background:var(--surface-2);border-radius:8px;padding:14px 16px;overflow-x:auto}
.metrics{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}
.metrics button{font:inherit;color:inherit;background:var(--surface-1);border:1px solid var(--line);border-radius:16px;padding:5px 12px;cursor:pointer}
.metrics button[aria-pressed=true]{border-color:var(--text-primary);font-weight:600}
table{border-collapse:collapse;font-size:13px}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
.heat td.c{min-width:110px;text-align:center;border:2px solid var(--surface-2);border-radius:6px;font-variant-numeric:tabular-nums}
.heat td.c b{display:block;font-size:16px}.heat td.c span{font-size:11px}
.scale{display:flex;align-items:center;gap:6px;font-size:12px;margin-top:8px}.scale i{display:inline-block;width:120px;height:10px;border-radius:2px;
 background:linear-gradient(90deg,rgba(var(--heat),.08),rgba(var(--heat),.9))}
a{color:inherit}
</style></head>
<body><div class="viz-root">
<h1>__TITLE__</h1>
<div class="muted" id="sub"></div>
<h2>Mapa de calor</h2>
<div class="card">
 <div class="metrics" id="metrics"></div>
 <div id="heat"></div>
 <div class="scale"><span id="lo"></span><i></i><span id="hi"></span></div>
 <p class="muted" id="note" style="margin:8px 0 0;font-size:12px"></p>
</div>
<h2>Todas las corridas</h2>
<div class="card"><table id="all"></table></div>
<script type="application/json" id="data">__DATA__</script>
<script>
{
const D=JSON.parse(document.getElementById('data').textContent);
const $=i=>document.getElementById(i);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const M=[
 ['sb_success','Sandbox: éxito',1,'pct'],['sb_retrieval3','Sandbox: sección en ≤3 búsquedas',1,'pct'],
 ['sb_tool','Sandbox: herramienta correcta',1,'pct'],['sb_close_chat','Sandbox: close_chat',1,'pct'],
 ['sb_syntax','Sandbox: sintaxis',1,'pct'],['sb_syntax_lenient','Sandbox: sintaxis sin contar el </tool_call> final',1,'pct'],['ex_tool','Ejercicios: herramienta = demo',1,'pct'],
 ['eval_loss','Pérdida en evaluación',-1,'num'],['eval_kl','KL forward en evaluación',-1,'num'],
 ['eval_rkl','KL reverse en evaluación',-1,'num'],['drift_kl','Drift KL(base‖student)',0,'num']];
const fmt=(v,k)=>v==null?'—':k==='pct'?Math.round(100*v)+' %':v.toFixed(4);
const keys=Object.keys(D.grid||{});
let cur='sb_success';
$('sub').textContent=`${D.runs.length} corridas · grilla ${keys.map(k=>k+' = ['+D.grid[k].join(', ')+']').join(' × ')}`+
 (Object.keys(D.common||{}).length?` · común: ${Object.entries(D.common).map(([k,v])=>k+'='+v).join(', ')}`:'');
$('metrics').innerHTML=M.map(m=>`<button data-k="${m[0]}">${m[1]}</button>`).join('');
$('metrics').addEventListener('click',e=>{const b=e.target.closest('button');if(b){cur=b.dataset.k;heat()}});
const val=(r,k)=>r.final?r.final[k]:null;
function heat(){
 document.querySelectorAll('#metrics button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===cur));
 const m=M.find(x=>x[0]===cur),vals=D.runs.map(r=>val(r,cur)).filter(v=>v!=null);
 const lo=Math.min(...vals),hi=Math.max(...vals),span=hi-lo||1;
 const best=m[2]===0||!vals.length||hi===lo?null:(m[2]>0?hi:lo);
 const base=D.baseline?D.baseline[cur]:null;
 const cell=r=>{if(!r)return'<td class="c">—</td>';const v=val(r,cur);
  if(v==null)return`<td class="c"><b>—</b><span>${r.steps_done}/${r.steps_total} pasos</span></td>`;
  const a=0.08+0.82*(v-lo)/span;const dark=a>0.55;
  return`<td class="c" style="background:rgba(var(--heat),${a.toFixed(2)});${dark?'color:#fff':''}"><b>${fmt(v,m[3])}</b><span>${best!=null&&v===best?'mejor':'&nbsp;'}</span></td>`};
 let h='';
 if(keys.length>=2){
  const [rk,ck]=keys,find=(a,b)=>D.runs.find(r=>r.params[rk]===a&&r.params[ck]===b);
  h=`<table class="heat"><tr><th>${esc(rk)} ↓ · ${esc(ck)} →</th>${D.grid[ck].map(c=>`<th style="text-align:center">${c}</th>`).join('')}</tr>`+
   D.grid[rk].map(a=>`<tr><th>${a}</th>${D.grid[ck].map(b=>cell(find(a,b))).join('')}</tr>`).join('')+'</table>';
  if(keys.length>2)h+=`<p class="muted">La grilla tiene más de dos claves: el mapa muestra la primera combinación que encuentra; la tabla de abajo tiene todas.</p>`;
 }else{
  const k=keys[0];h=`<table class="heat"><tr>${D.grid[k].map(c=>`<th style="text-align:center">${esc(k)} ${c}</th>`).join('')}</tr><tr>${D.grid[k].map(a=>cell(D.runs.find(r=>r.params[k]===a))).join('')}</tr></table>`;
 }
 $('heat').innerHTML=h;
 $('lo').textContent=vals.length?fmt(lo,m[3]):'';$('hi').textContent=vals.length?fmt(hi,m[3]):'';
 $('note').textContent=(m[2]>0?'Más alto es mejor. ':m[2]<0?'Más bajo es mejor. ':'Ni alto ni bajo es mejor por sí solo: cuánto se alejó del modelo base. ')+
  'Valor de la última evaluación de cada corrida.'+(base!=null?` Modelo base (paso 0): ${fmt(base,m[3])}.`:'');
}
function all(){
 let h=`<tr><th>corrida</th>${keys.map(k=>`<th>${esc(k)}</th>`).join('')}<th>estado</th><th>pasos</th>${M.map(m=>`<th>${esc(m[1].replace('Sandbox: ','sb ').replace('Ejercicios: ','ej '))}</th>`).join('')}<th>KL entren. (último)</th><th>s/paso</th><th>VRAM GB</th></tr>`;
 if(D.baseline)h+=`<tr><td><i>modelo base (paso 0)</i></td>${keys.map(()=>'<td></td>').join('')}<td></td><td>0</td>${M.map(m=>`<td>${fmt(D.baseline[m[0]],m[3])}</td>`).join('')}<td></td><td></td><td></td></tr>`;
 for(const r of D.runs)h+=`<tr><td><a href="${encodeURIComponent(r.label)}/report.html">${esc(r.label)}</a></td>${keys.map(k=>`<td>${esc(r.params[k])}</td>`).join('')}<td>${esc(r.status)}</td><td>${r.steps_done}/${r.steps_total}</td>${M.map(m=>`<td>${fmt(val(r,m[0]),m[3])}</td>`).join('')}<td>${fmt(r.train_kl_last,'num')}</td><td>${r.seconds_per_step??'—'}</td><td>${r.vram_max_gb??'—'}</td></tr>`;
 $('all').innerHTML=h;
}
heat();all();
}
</script>
</div></body></html>
"""
