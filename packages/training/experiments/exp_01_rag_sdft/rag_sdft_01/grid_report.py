"""Comparación de una grilla: mapa de calor para la métrica que elijas (dos claves en filas y columnas, que se
pueden cambiar, y un mapa chico por cada combinación de las demás: se ven todas las corridas), con el valor
de la última evaluación o el de la mejor, y la tabla completa con el enlace al report.html de cada corrida.
Autocontenido."""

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
.axes{display:flex;flex-wrap:wrap;gap:14px;margin:0 0 12px;font-size:13px}.axes select{font:inherit;margin-left:4px}
.facets{display:flex;flex-wrap:wrap;gap:18px}.facet-t{font-weight:600;margin:0 0 6px;font-size:13px}
</style></head>
<body><div class="viz-root">
<h1>__TITLE__</h1>
<div class="muted" id="sub"></div>
<h2>Mapa de calor</h2>
<div class="card">
 <div class="metrics" id="metrics"></div>
 <div class="axes" id="axes"></div>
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
$('metrics').innerHTML=M.map(m=>`<button data-k="${m[0]}">${esc(m[1])}</button>`).join('');
$('metrics').addEventListener('click',e=>{const b=e.target.closest('button');if(b){cur=b.dataset.k;heat()}});
// Valor de una corrida: el de la última evaluación o el de la mejor (según el sentido de la métrica).
let mode='last',rowK=keys[0],colK=keys[1];
const pick=(r,k)=>{
 if(mode==='last'||!r.evals||!r.evals.length)return r.final?{v:r.final[k],step:r.final.step}:null;
 const m=M.find(x=>x[0]===k),ok=r.evals.filter(e=>e[k]!=null);if(!ok.length)return null;
 if(!m||m[2]===0){const e=ok[ok.length-1];return{v:e[k],step:e.step}}
 const e=ok.reduce((a,b)=>(m[2]>0?b[k]>a[k]:b[k]<a[k])?b:a);return{v:e[k],step:e.step};
};
const val=(r,k)=>{const p=pick(r,k);return p?p.v:null};
// Todas las combinaciones de las claves que no van en filas ni columnas: un mapa chico por cada una.
const combos=ks=>ks.reduce((acc,k)=>acc.flatMap(c=>D.grid[k].map(v=>({...c,[k]:v}))),[{}]);
function controls(){
 if(keys.length<2){$('axes').innerHTML='';}
 else{const opt=(sel)=>keys.map(k=>`<option${k===sel?' selected':''}>${esc(k)}</option>`).join('');
  $('axes').innerHTML=`<label>Filas <select id="rowk">${opt(rowK)}</select></label> <label>Columnas <select id="colk">${opt(colK)}</select></label>`;}
 $('axes').insertAdjacentHTML('beforeend',` <label>Valor <select id="mode"><option value="last"${mode==='last'?' selected':''}>última evaluación</option><option value="best"${mode==='best'?' selected':''}>mejor evaluación (y su paso)</option></select></label>`);
}
$('axes').addEventListener('change',e=>{
 if(e.target.id==='rowk'){rowK=e.target.value;if(rowK===colK)colK=keys.find(k=>k!==rowK)}
 if(e.target.id==='colk'){colK=e.target.value;if(colK===rowK)rowK=keys.find(k=>k!==colK)}
 if(e.target.id==='mode')mode=e.target.value;
 controls();heat();
});
function heat(){
 document.querySelectorAll('#metrics button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.k===cur));
 const m=M.find(x=>x[0]===cur),vals=D.runs.map(r=>val(r,cur)).filter(v=>v!=null);
 const lo=Math.min(...vals),hi=Math.max(...vals),span=hi-lo||1;
 const best=m[2]===0||!vals.length||hi===lo?null:(m[2]>0?hi:lo);
 const base=D.baseline?D.baseline[cur]:null;
 const cell=r=>{if(!r)return'<td class="c">—</td>';const p=pick(r,cur),v=p?p.v:null;
  if(v==null)return`<td class="c"><b>—</b><span>${r.steps_done}/${r.steps_total} pasos</span></td>`;
  const a=0.08+0.82*(v-lo)/span;const dark=a>0.55;
  const tags=[mode==='best'?`paso ${p.step}`:'',best!=null&&v===best?'mejor':''].filter(Boolean).join(' · ')||'&nbsp;';
  return`<td class="c" title="${esc(r.label)}" style="background:rgba(var(--heat),${a.toFixed(2)});${dark?'color:#fff':''}"><b>${fmt(v,m[3])}</b><span>${tags}</span></td>`};
 const match=(r,c)=>Object.entries(c).every(([k,v])=>r.params[k]===v);
 let h='';
 if(keys.length>=2){
  const rest=keys.filter(k=>k!==rowK&&k!==colK);
  h='<div class="facets">'+combos(rest).map(c=>{
   const find=(a,b)=>D.runs.find(r=>r.params[rowK]===a&&r.params[colK]===b&&match(r,c));
   const title=rest.length?`<div class="facet-t">${Object.entries(c).map(([k,v])=>`${esc(k)} = ${esc(v)}`).join(' · ')}</div>`:'';
   return`<div class="facet">${title}<table class="heat"><tr><th>${esc(rowK)} ↓ · ${esc(colK)} →</th>${D.grid[colK].map(x=>`<th style="text-align:center">${x}</th>`).join('')}</tr>`+
    D.grid[rowK].map(a=>`<tr><th>${a}</th>${D.grid[colK].map(b=>cell(find(a,b))).join('')}</tr>`).join('')+'</table></div>';
  }).join('')+'</div>';
 }else if(keys.length===1){
  const k=keys[0];h=`<table class="heat"><tr>${D.grid[k].map(c=>`<th style="text-align:center">${esc(k)} ${c}</th>`).join('')}</tr><tr>${D.grid[k].map(a=>cell(D.runs.find(r=>r.params[k]===a))).join('')}</tr></table>`;
 }
 $('heat').innerHTML=h;
 $('lo').textContent=vals.length?fmt(lo,m[3]):'';$('hi').textContent=vals.length?fmt(hi,m[3]):'';
 $('note').textContent=(m[2]>0?'Más alto es mejor. ':m[2]<0?'Más bajo es mejor. ':'Ni alto ni bajo es mejor por sí solo: cuánto se alejó del modelo base. ')+
  (mode==='last'?'Valor de la última evaluación de cada corrida.':m[2]===0?'Esta métrica no tiene "mejor": muestra la última evaluación.':'Valor de la mejor evaluación de cada corrida, con su paso.')+
  ' La escala de color es la misma en todos los mapas.'+(base!=null?` Modelo base (paso 0): ${fmt(base,m[3])}.`:'');
}
function all(){
 let h=`<tr><th>corrida</th>${keys.map(k=>`<th>${esc(k)}</th>`).join('')}<th>estado</th><th>pasos</th>${M.map(m=>`<th>${esc(m[1].replace('Sandbox: ','sb ').replace('Ejercicios: ','ej '))}</th>`).join('')}<th>KL entren. (último)</th><th>s/paso</th><th>VRAM GB</th></tr>`;
 if(D.baseline)h+=`<tr><td><i>modelo base (paso 0)</i></td>${keys.map(()=>'<td></td>').join('')}<td></td><td>0</td>${M.map(m=>`<td>${fmt(D.baseline[m[0]],m[3])}</td>`).join('')}<td></td><td></td><td></td></tr>`;
 for(const r of D.runs)h+=`<tr><td><a href="${encodeURIComponent(r.label)}/report.html">${esc(r.label)}</a></td>${keys.map(k=>`<td>${esc(r.params[k])}</td>`).join('')}<td>${esc(r.status)}</td><td>${r.steps_done}/${r.steps_total}</td>${M.map(m=>`<td>${fmt(val(r,m[0]),m[3])}</td>`).join('')}<td>${fmt(r.train_kl_last,'num')}</td><td>${r.seconds_per_step??'—'}</td><td>${r.vram_max_gb??'—'}</td></tr>`;
 $('all').innerHTML=h;
}
controls();heat();all();
}
</script>
</div></body></html>
"""
