// Gráficos SVG chicos, sin librerías: barras apiladas por paso, líneas y barras agrupadas.
// Colores por rol (CSS): forward = --forward, reverse = --reverse, total = --total.
"use strict";

const Charts = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const W = 640, H = 250, M = { t: 24, r: 14, b: 26, l: 46 };
  const tip = () => document.getElementById("tooltip");

  function el(name, attrs = {}, parent) {
    const n = document.createElementNS(NS, name);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (parent) parent.appendChild(n);
    return n;
  }
  const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));

  function niceMax(v) {
    if (!(v > 0)) return 1;
    const p = 10 ** Math.floor(Math.log10(v));
    for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
    return 10 * p;
  }

  function showTip(evt, title, rows) {
    const t = tip();
    t.innerHTML = `<div class="tt-h">${title}</div>` +
      rows.map(([name, val, color]) => `<div class="tt-r"><span>${color ? `<i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${color};margin-right:5px"></i>` : ""}${name}</span><span>${val}</span></div>`).join("");
    t.hidden = false;
    const x = Math.min(evt.clientX + 14, window.innerWidth - t.offsetWidth - 8);
    const y = Math.min(evt.clientY + 14, window.innerHeight - t.offsetHeight - 8);
    t.style.left = x + "px"; t.style.top = y + "px";
  }
  const hideTip = () => { tip().hidden = true; };

  function frame(container, xs, yMax, yLabel) {
    container.innerHTML = "";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img" }, container);
    const iw = W - M.l - M.r, ih = H - M.t - M.b;
    const y = (v) => M.t + ih - (v / yMax) * ih;
    const ax = el("g", { class: "axis" }, svg);
    for (let i = 0; i <= 4; i++) {
      const v = (yMax / 4) * i;
      el("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: i ? "gridline" : "baseline" }, ax);
      el("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end" }, ax).textContent = v.toFixed(yMax < 0.1 ? 3 : 2);
    }
    if (yLabel) el("text", { x: 4, y: 10, class: "lbl" }, svg).textContent = yLabel;
    const n = xs.length;
    const step = iw / Math.max(n, 1);
    const xc = (i) => M.l + step * (i + 0.5);
    const every = Math.ceil(n / 12);
    xs.forEach((xv, i) => {
      if (i % every === 0 || i === n - 1) el("text", { x: xc(i), y: H - 8, "text-anchor": "middle" }, ax).textContent = xv;
    });
    return { svg, y, xc, step, iw, ih };
  }

  function legend(container, items) {
    const d = document.createElement("div");
    d.className = "legend";
    d.innerHTML = items.map(([name, color, kind]) => `<span><i class="${kind || ""}" style="background:${color}"></i>${name}</span>`).join("");
    container.prepend(d);
  }

  // Barras apiladas forward + reverse por paso, con rombos para la pérdida de evaluación.
  function stackedParts(container, steps, evals) {
    if (!steps.length) { container.innerHTML = `<div class="empty">Todavía no hay pasos.</div>`; return; }
    const css = getComputedStyle(document.documentElement);
    const cF = css.getPropertyValue("--forward").trim(), cR = css.getPropertyValue("--reverse").trim();
    const cT = css.getPropertyValue("--total").trim();
    const xs = steps.map((s) => s.step);
    const evalPts = evals.filter((e) => e.exercises && e.exercises.loss != null);
    const yMax = niceMax(Math.max(...steps.map((s) => s.loss || 0), ...evalPts.map((e) => e.exercises.loss)));
    const f = frame(container, xs, yMax, "pérdida");
    const bw = Math.max(2, Math.min(28, f.step - 4));
    steps.forEach((s, i) => {
      const parts = s.loss_parts || { forward: s.loss, reverse: 0 };
      const fw = parts.forward || 0, rv = parts.reverse || 0;
      const x = f.xc(i) - bw / 2;
      const yF = f.y(fw), yR = f.y(fw + rv);
      const g = el("g", {}, f.svg);
      el("rect", { x, y: yF, width: bw, height: Math.max(0, f.y(0) - yF), fill: cF, rx: 1.5 }, g);
      el("rect", { x, y: yR, width: bw, height: Math.max(0, yF - yR - 2), fill: cR, rx: 1.5 }, g);
      const hit = el("rect", { x: f.xc(i) - f.step / 2, y: M.t, width: f.step, height: f.ih, fill: "transparent" }, g);
      const share = (fw + rv) > 0 ? Math.round((100 * fw) / (fw + rv)) : 0;
      hit.addEventListener("mousemove", (e) => showTip(e, `Paso ${s.step}`, [
        ["pérdida", fmt(s.loss, 4)], ["aporte forward", `${fmt(fw, 4)} · ${share}%`, cF],
        ["aporte reverse", `${fmt(rv, 4)} · ${100 - share}%`, cR], ["lr", s.lr != null ? s.lr.toExponential(2) : "—"],
        ["segundos", fmt(s.seconds, 1)]]));
      hit.addEventListener("mouseleave", hideTip);
    });
    // Evaluación: el paso 0 va antes de la primera barra.
    evalPts.forEach((e) => {
      const i = e.step === 0 ? -0.5 : xs.indexOf(e.step);
      if (i < -0.5 || i === -1) return;
      const cx = e.step === 0 ? M.l + 4 : f.xc(i), cy = f.y(e.exercises.loss);
      const d = el("path", { d: `M${cx} ${cy - 6}L${cx + 6} ${cy}L${cx} ${cy + 6}L${cx - 6} ${cy}Z`, fill: cT, stroke: "var(--surface)", "stroke-width": 2 }, f.svg);
      const lp = e.exercises.loss_parts || {};
      d.addEventListener("mousemove", (ev) => showTip(ev, `Evaluación · paso ${e.step}`, [
        ["pérdida", fmt(e.exercises.loss, 4)], ["aporte forward", fmt(lp.forward, 4), cF], ["aporte reverse", fmt(lp.reverse, 4), cR]]));
      d.addEventListener("mouseleave", hideTip);
    });
    legend(container, [["aporte KL forward", cF], ["aporte KL reverse", cR], ["pérdida en evaluación (rombo)", cT]]);
  }

  // Líneas: KL forward y reverse por paso + puntos de evaluación.
  function klLines(container, steps, evals) {
    if (!steps.length) { container.innerHTML = `<div class="empty">Todavía no hay pasos.</div>`; return; }
    const css = getComputedStyle(document.documentElement);
    const cF = css.getPropertyValue("--forward").trim(), cR = css.getPropertyValue("--reverse").trim();
    const xs = steps.map((s) => s.step);
    const ev = evals.filter((e) => e.exercises && e.exercises.kl_mean != null);
    const yMax = niceMax(Math.max(...steps.map((s) => Math.max(s.kl_mean || 0, s.rkl_mean || 0)),
      ...ev.map((e) => Math.max(e.exercises.kl_mean || 0, e.exercises.rkl_mean || 0))));
    const f = frame(container, xs, yMax, "KL por token");
    for (const [key, color] of [["kl_mean", cF], ["rkl_mean", cR]]) {
      const pts = steps.map((s, i) => (s[key] == null ? null : [f.xc(i), f.y(s[key])])).filter(Boolean);
      if (pts.length) el("path", { d: "M" + pts.map((p) => p.join(" ")).join("L"), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" }, f.svg);
    }
    ev.forEach((e) => {
      const i = e.step === 0 ? null : xs.indexOf(e.step);
      if (i === -1) return;
      const cx = i == null ? M.l + 4 : f.xc(i);
      for (const [key, color] of [["kl_mean", cF], ["rkl_mean", cR]]) {
        if (e.exercises[key] == null) continue;
        el("circle", { cx, cy: f.y(e.exercises[key]), r: 4.5, fill: "var(--surface)", stroke: color, "stroke-width": 2 }, f.svg);
      }
    });
    // Capa de hover: una franja por paso con crosshair.
    const cross = el("line", { y1: M.t, y2: M.t + f.ih, stroke: "var(--muted)", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden" }, f.svg);
    steps.forEach((s, i) => {
      const hit = el("rect", { x: f.xc(i) - f.step / 2, y: M.t, width: f.step, height: f.ih, fill: "transparent" }, f.svg);
      hit.addEventListener("mousemove", (e) => {
        cross.setAttribute("x1", f.xc(i)); cross.setAttribute("x2", f.xc(i)); cross.setAttribute("visibility", "visible");
        const evs = ev.find((x) => x.step === s.step);
        const rows = [["KL forward", fmt(s.kl_mean, 4), cF], ["KL reverse", fmt(s.rkl_mean, 4), cR]];
        if (evs) rows.push(["eval forward", fmt(evs.exercises.kl_mean, 4), cF], ["eval reverse", fmt(evs.exercises.rkl_mean, 4), cR]);
        showTip(e, `Paso ${s.step}`, rows);
      });
      hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden"); });
    });
    legend(container, [["KL forward (línea: pasos · círculo: evaluación)", cF, "line"], ["KL reverse", cR, "line"]]);
  }

  // Barras agrupadas por segmento: aporte forward y reverse a la pérdida de ese paso.
  function segments(container, step) {
    const css = getComputedStyle(document.documentElement);
    const cF = css.getPropertyValue("--forward").trim(), cR = css.getPropertyValue("--reverse").trim();
    if (!step || !step.kl_by_segment) { container.innerHTML = `<div class="empty">Sin datos por segmento.</div>`; return; }
    const order = ["thinking", "tool_name", "argument", "tool_call_syntax", "other"];
    const segs = order.filter((s) => s in step.kl_by_segment);
    const lp = step.loss_parts_by_segment;
    const val = (seg, part) => lp ? (lp[part] || {})[seg] : (part === "forward" ? step.kl_by_segment[seg] : (step.rkl_by_segment || {})[seg]);
    const yMax = niceMax(Math.max(...segs.flatMap((s) => [val(s, "forward") || 0, val(s, "reverse") || 0])));
    const f = frame(container, segs, yMax, lp ? "aporte a la pérdida" : "KL");
    const bw = Math.min(34, f.step / 2 - 6);
    segs.forEach((s, i) => {
      const tokens = (step.tokens_by_segment || {})[s];
      [["forward", cF, -1], ["reverse", cR, 1]].forEach(([part, color, side]) => {
        const v = val(s, part) || 0;
        const x = f.xc(i) + (side < 0 ? -bw - 1 : 1);
        el("rect", { x, y: f.y(v), width: bw, height: Math.max(0, f.y(0) - f.y(v)), fill: color, rx: 1.5 }, f.svg);
      });
      const hit = el("rect", { x: f.xc(i) - f.step / 2, y: M.t, width: f.step, height: f.ih, fill: "transparent" }, f.svg);
      hit.addEventListener("mousemove", (e) => showTip(e, `${s} · paso ${step.step}`, [
        ["aporte forward", fmt(val(s, "forward"), 4), cF], ["aporte reverse", fmt(val(s, "reverse"), 4), cR],
        ["KL forward", fmt(step.kl_by_segment[s], 4)], ["KL reverse", fmt((step.rkl_by_segment || {})[s], 4)],
        ["tokens", tokens != null ? tokens : "—"]]));
      hit.addEventListener("mouseleave", hideTip);
    });
    legend(container, [["aporte KL forward", cF], ["aporte KL reverse", cR]]);
  }

  return { stackedParts, klLines, segments, fmt };
})();
