// Widget for Tycho.Kino.Search: the trials of a hyperparameter search as points in 3D
// (scene3d.js), as parallel coordinates or as one slice per hyperparameter, colored by
// rank, with the trials table, the importance of each hyperparameter and the details of
// the trial clicked.

import { createScene } from "./scene3d.js";
import { sizeCanvas, esc, sequentialCss, mount } from "./ui.js";

const GRAY = "#949494";
const METRIC = "__metric";

function fmt(v) {
  if (v == null || typeof v !== "number" || !isFinite(v)) return v == null ? "-" : String(v);
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 0.001 || a >= 100000) return v.toExponential(1).replace("e+", "e");
  if (Number.isInteger(v)) return String(v);
  return String(+v.toPrecision(3));
}

const pretty = s => String(s).replace(/_/g, " ");

function niceTicks(lo, hi, n = 4, integer = false) {
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const err = raw / mag;
  let step = (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1) * mag;
  if (integer) step = Math.max(1, Math.round(step));
  const out = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}

// Ticks of a log axis (values in log10): powers of ten, plus 2 and 5 when there are few.
function logTicks(l0, l1) {
  const out = [];
  for (let e = Math.ceil(l0 - 1e-9); e <= Math.floor(l1 + 1e-9); e++) out.push(10 ** e);
  if (out.length >= 3) return out;
  const more = [];
  for (let e = Math.floor(l0) - 1; e <= Math.ceil(l1); e++)
    for (const m of [1, 2, 5]) {
      const v = m * 10 ** e;
      const l = Math.log10(v);
      if (l >= l0 - 1e-9 && l <= l1 + 1e-9) more.push(+v.toPrecision(12));
    }
  return more.length >= 2 ? more : out;
}

// A deterministic jitter in [-1, 1] for a trial, so points of the same choice spread out.
const jitter = (n, k = 1) => (((Math.sin(n * 12.9898 + k * 78.233) * 43758.5453) % 1) + 1) % 1 * 2 - 1;

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .ts-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ts-title { font-weight: 600; font-size: 15px; }
      .ts-status { color: #666666; }
      .ts-tools { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 8px 0 6px; }
      .ts-axes { display: inline-flex; gap: 8px; align-items: center; color: #666666; }
      .ts-legend { display: flex; gap: 16px; align-items: center; flex-wrap: wrap; color: #55555c; font-size: 12px; margin: 2px 0 6px; }
      .ts-legend .bar { display: inline-block; width: 90px; height: 9px; border-radius: 3px; vertical-align: middle; margin: 0 5px;
        background: linear-gradient(90deg, #cce3fd, #6aabf1, #2370cd, #0e3d7e); }
      .ts-legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; vertical-align: middle; margin-right: 4px; }
      .ts-stage { position: relative; }
      .ts-stage canvas { display: block; }
      .ts-tip { display: none; line-height: 1.4; }
      .ts-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .ts-bottom { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 10px; align-items: flex-start; }
      .ts-panel { flex: 1 1 300px; min-width: 260px; }
      .ts-panel h4 { margin: 0 0 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; color: #666666; font-weight: 600; }
      .ts-table { max-height: 240px; overflow: auto; border: 1px solid #e3e3e6; border-radius: 6px; }
      .ts-table table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
      .ts-table th, .ts-table td { padding: 3px 8px; text-align: right; white-space: nowrap; }
      .ts-table th { position: sticky; top: 0; background: #f7f7f8; color: #666666; font-weight: 600; border-bottom: 1px solid #e3e3e6; }
      .ts-table td:first-child, .ts-table th:first-child { text-align: left; }
      .ts-table tr { cursor: pointer; }
      .ts-table tbody tr:hover { background: #f2f2f4; }
      .ts-table tr.on { background: #eaf3fd; }
      .ts-table tr.pruned td, .ts-table tr.failed td { color: #949494; }
      .ts-imp div { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 12px; }
      .ts-imp span { width: 90px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .ts-imp b { display: inline-block; height: 9px; border-radius: 3px; background: #257de0; }
      .ts-imp em { color: #666666; font-style: normal; font-variant-numeric: tabular-nums; }
      .ts-imp .ts-chance b { background: #c9ccd1; }
      .ts-imp .ts-chance span { color: #757575; }
      .ts-detail { border: 1px solid #e3e3e6; border-radius: 6px; padding: 8px 10px; margin-top: 10px; display: none; }
      .ts-detail .head { font-weight: 600; margin-bottom: 4px; }
      .ts-detail .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 6px; }
      .ts-detail .chips span { background: #f2f2f4; border-radius: 4px; padding: 1px 6px; font-size: 12px; }
      .ts-note { color: #666666; font-size: 12px; line-height: 1.45; }
      .ts-err { color: #c42b2c; font-size: 12px; }
    </style>
    <div class="ts">
      <div class="ts-top"><span class="ts-title">Hyperparameter search</span><span class="ts-status"></span></div>
      <div class="ts-tools">
        <span class="ts-seg ts-views tv-seg"><button data-view="3d">3D</button><button data-view="parallel">Parallel coordinates</button><button data-view="slices">Slices</button></span>
        <span class="ts-axes"></span>
      </div>
      <div class="ts-legend"></div>
      <div class="ts-stage">
        <canvas class="ts-3d"></canvas>
        <canvas class="ts-2d"></canvas>
        <div class="ts-tip tv-tip"></div>
        <div class="ts-empty">The trials appear when the search starts.</div>
      </div>
      <div class="ts-detail"></div>
      <div class="ts-bottom">
        <div class="ts-panel" style="flex: 2 1 380px"><h4>Trials, best first</h4><div class="ts-table"></div></div>
        <div class="ts-panel"><h4>What mattered</h4><div class="ts-imp"></div></div>
      </div>
    </div>`);
  const canvas3d = $(".ts-3d"), canvas2d = $(".ts-2d"), tip = $(".ts-tip");
  const HEIGHT = 440;

  let s = null; // the search: space, metric, label, mode, total, best, importance, done
  let trials = new Map(); // run → trial
  let view = "3d";
  let axes = null; // [x, y, z] names for 3D
  let selected = null;
  let width = 0;
  let hits = []; // 2D views: [{ trial, x, y } | { trial, line: [[x, y], ...] }]

  const scene = createScene(canvas3d, { onClick: pt => pt && select(pt.trial.run) });

  function load(snapshot) {
    s = snapshot;
    trials = new Map(snapshot.trials.map(t => [t.run, t]));
    const params = parameters();
    if (!axes || !axes.every(a => a === METRIC || params.some(p => p.name === a))) {
      const names = params.map(p => p.name);
      axes = names.length >= 3 ? names.slice(0, 3) : [names[0] || METRIC, names[1] || METRIC, METRIC];
      if (names.length === 1) axes = [names[0], METRIC, METRIC];
    }
    if (selected && !trials.has(selected)) selected = null;
    renderAxes();
    redraw();
  }

  const parameters = () => (s ? s.space.filter(p => p.kind !== "fixed") : []);
  const metricLabel = () => pretty(s.label || (s.metric === "auto" ? "loss" : s.metric));
  const lowerBetter = () => s.mode === "min";

  // Rank → color: the best bright, the worst dark. Trials without a value are gray.
  function ranking() {
    const valued = [...trials.values()].filter(t => typeof t.value === "number");
    valued.sort((a, b) => (lowerBetter() ? a.value - b.value : b.value - a.value));
    const rank = new Map(valued.map((t, i) => [t.run, valued.length > 1 ? 1 - i / (valued.length - 1) : 1]));
    return t => (rank.has(t.run) ? sequentialCss(0.2 + 0.8 * rank.get(t.run)) : GRAY);
  }

  // An axis: a transform from a value to a number, its domain and its ticks.
  function axis(name) {
    if (name === METRIC) {
      const vs = [...trials.values()].map(t => t.value).filter(v => typeof v === "number");
      let lo = vs.length ? Math.min(...vs) : 0, hi = vs.length ? Math.max(...vs) : 1;
      const log = lo > 0 && hi / lo > 30;
      if (log) {
        let [l0, l1] = [Math.log10(lo), Math.log10(hi)];
        const pad = (l1 - l0) * 0.05 || 0.1;
        [l0, l1] = [l0 - pad, l1 + pad];
        return {
          name, label: metricLabel() + " (log)", f: v => (typeof v === "number" && v > 0 ? Math.log10(v) : null),
          domain: [l0, l1], ticks: logTicks(l0, l1).map(v => ({ v: Math.log10(v), label: fmt(v) })), metric: true,
        };
      }
      const pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.1 || 0.1;
      [lo, hi] = [lo - pad, hi + pad];
      return {
        name, label: metricLabel(), f: v => (typeof v === "number" ? v : null), domain: [lo, hi],
        ticks: niceTicks(lo, hi, 4).filter(v => v >= lo && v <= hi).map(v => ({ v, label: fmt(v) })), metric: true,
      };
    }
    const p = s.space.find(p => p.name === name);
    if (p.kind === "choice") {
      const n = p.choices.length;
      return {
        name, label: name, choice: true, f: v => { const i = p.choices.indexOf(v); return i < 0 ? null : i; },
        domain: [-0.5, n - 0.5], ticks: p.choices.map((c, i) => ({ v: i, label: String(c) })),
      };
    }
    if (p.kind === "log" || p.kind === "log_int") {
      const l0 = Math.log10(p.lo), l1 = Math.log10(p.hi);
      return {
        name, label: name + " (log)", f: v => (v > 0 ? Math.log10(v) : null), domain: [l0, l1],
        ticks: logTicks(l0, l1).map(v => ({ v: Math.log10(v), label: fmt(v) })),
      };
    }
    return {
      name, label: name, f: v => v, domain: [p.lo, p.hi],
      ticks: niceTicks(p.lo, p.hi, 4, p.kind === "int").filter(v => v >= p.lo && v <= p.hi).map(v => ({ v, label: fmt(v) })),
    };
  }

  const valueOf = (t, name) => (name === METRIC ? t.value : t.config[name]);
  // The position on an axis, with a little jitter for choices.
  const position = (ax, t, k) => {
    const v = ax.f(valueOf(t, ax.name));
    return v == null ? null : ax.choice ? v + 0.18 * jitter(t.trial, k) : v;
  };

  ctx.root.querySelectorAll(".ts-views button").forEach(b =>
    b.addEventListener("click", () => { view = b.dataset.view; renderAxes(); redraw(); }));

  function renderAxes() {
    ctx.root.querySelectorAll(".ts-views button").forEach(b => b.classList.toggle("on", b.dataset.view === view));
    const box = $(".ts-axes");
    if (view !== "3d" || !s) { box.innerHTML = ""; return; }
    const options = [...parameters().map(p => p.name), METRIC];
    const name = o => (o === METRIC ? metricLabel() : o);
    box.innerHTML = ["x", "y", "z"]
      .map((a, i) => `${a} <select data-axis="${i}">${options
        .map(o => `<option value="${esc(o)}"${axes[i] === o ? " selected" : ""}>${esc(name(o))}</option>`).join("")}</select>`)
      .join(" ");
    box.querySelectorAll("select").forEach(sel =>
      sel.addEventListener("change", () => { axes[Number(sel.dataset.axis)] = sel.value; redraw(); }));
  }

  let pending = false;
  function redraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  function draw() {
    width = Math.max(320, ctx.root.clientWidth || 640);
    const empty = !s || trials.size === 0;
    $(".ts-empty").style.display = empty ? "block" : "none";
    canvas3d.style.display = !empty && view === "3d" ? "block" : "none";
    canvas2d.style.display = !empty && view !== "3d" ? "block" : "none";
    renderStatus();
    renderLegend();
    renderTable();
    renderImportance();
    renderDetail();
    if (empty) return;
    const color = ranking();
    if (view === "3d") draw3d(color);
    else if (view === "parallel") drawParallel(color);
    else drawSlices(color);
  }

  function renderStatus() {
    if (!s) { $(".ts-status").textContent = ""; return; }
    const all = [...trials.values()];
    const count = st => all.filter(t => t.status === st).length;
    const finished = all.length - count("running");
    const parts = [`${finished} of ${s.total} trials`];
    if (count("running")) parts.push(`${count("running")} running`);
    if (count("pruned")) parts.push(`${count("pruned")} pruned`);
    if (count("failed")) parts.push(`${count("failed")} failed`);
    const best = s.best && trials.get(s.best);
    if (best) parts.push(`best: trial ${best.trial} (${metricLabel()} ${fmt(best.value)})`);
    if (s.done) parts.push("done");
    $(".ts-status").textContent = parts.join(" · ");
  }

  function renderLegend() {
    if (!s) { $(".ts-legend").innerHTML = ""; return; }
    $(".ts-legend").innerHTML =
      `<span>worse<i class="bar"></i>better (${esc(metricLabel())}, by rank)</span>` +
      `<span><i style="border:2px solid #666666;background:white"></i>running</span>` +
      `<span><i style="background:${GRAY};opacity:.4"></i>pruned</span>` +
      `<span><i style="background:white;box-shadow:0 0 0 2px #191919"></i>best</span>` +
      (view === "3d" ? `<span style="color:#949494">drag to turn · double-click to reset</span>` : "");
  }


  function draw3d(color) {
    if (canvas3d.width !== Math.round(width * (window.devicePixelRatio || 1))) scene.resize(width, HEIGHT);
    const [ax, ay, az] = axes.map(axis);
    const points = [];
    for (const t of trials.values()) {
      const p = [position(ax, t, 1), position(ay, t, 2), position(az, t, 3)];
      if (p.some(v => v == null)) continue;
      const best = t.run === s.best;
      points.push({
        p, trial: t, color: t.status === "running" ? "#666666" : color(t),
        hollow: t.status === "running", faded: t.status === "pruned" || t.status === "failed",
        ring: best ? true : t.run === selected ? "#257de0" : false, r: best ? 5.5 : 4.2,
      });
    }
    scene.set({
      bounds: { x: ax.domain, y: ay.domain, z: az.domain }, cube: true, stems: true, points,
      axisTicks: { x: ax.ticks, y: ay.ticks, z: az.ticks },
      labels: { x: ax.label, y: ay.label, z: az.label },
    });
  }

  // Parallel coordinates: one vertical axis per hyperparameter and the metric, last.
  // The metric axis has the best values at the top.
  function drawParallel(color) {
    const names = [...parameters().map(p => p.name), METRIC];
    const list = names.map(axis);
    const H = 380, top = 36, bottom = 30, left = 50, right = 50;
    const g = sizeCanvas(canvas2d, width, H);
    const xs = list.map((_, i) => left + ((width - left - right) * i) / Math.max(1, list.length - 1));
    const yOf = (ax, v) => {
      let u = (v - ax.domain[0]) / (ax.domain[1] - ax.domain[0] || 1);
      if (ax.metric && lowerBetter()) u = 1 - u;
      return top + (1 - u) * (H - top - bottom);
    };

    // Lines, worst first so the best are on top; running and pruned ones under the rest.
    const order = t => (t.run === s.best ? 3 : t.status === "completed" ? 2 : t.status === "running" ? 1 : 0);
    const rank = ranking();
    const sorted = [...trials.values()].sort((a, b) => order(a) - order(b) || rankKey(a) - rankKey(b));
    function rankKey(t) {
      if (typeof t.value !== "number") return -Infinity;
      return lowerBetter() ? -t.value : t.value;
    }
    hits = [];
    for (const t of sorted) {
      const line = [];
      list.forEach((ax, i) => {
        const v = position(ax, t, i);
        if (v != null) line.push([xs[i], yOf(ax, v)]);
      });
      if (line.length < 2) continue;
      hits.push({ trial: t, line });
      const best = t.run === s.best, sel = t.run === selected;
      g.save();
      g.globalAlpha = t.status === "pruned" || t.status === "failed" ? 0.22 : t.status === "running" ? 0.7 : 0.85;
      if (t.status === "running") g.setLineDash([4, 3]);
      if (best || sel) {
        g.strokeStyle = sel && !best ? "#257de0" : "#191919";
        g.lineWidth = 5;
        path(g, line);
      }
      g.strokeStyle = t.status === "running" ? "#666666" : rank(t);
      g.lineWidth = best ? 3 : 1.6;
      path(g, line);
      g.restore();
    }

    g.font = "11px Inter, system-ui, sans-serif";
    list.forEach((ax, i) => {
      const x = xs[i];
      g.strokeStyle = "#949494";
      g.lineWidth = 1;
      g.beginPath(); g.moveTo(x, top); g.lineTo(x, H - bottom); g.stroke();
      g.fillStyle = "#3d3d42";
      g.font = "600 11px Inter, system-ui, sans-serif";
      g.textAlign = i === 0 ? "left" : i === list.length - 1 ? "right" : "center";
      g.textBaseline = "bottom";
      g.fillText(ax.label, i === 0 ? x - 8 : i === list.length - 1 ? x + 8 : x, top - 14);
      g.font = "11px Inter, system-ui, sans-serif";
      g.fillStyle = "#666666";
      g.textAlign = "right";
      g.textBaseline = "middle";
      for (const tk of ax.ticks) halo(g, tk.label, x - 5, yOf(ax, tk.v));
    });
    g.fillStyle = "#949494";
    g.textAlign = "right";
    g.textBaseline = "top";
    g.fillText(`${lowerBetter() ? "lower" : "higher"} is better, at the top`, width - right + 8, H - bottom + 10);
  }

  function path(g, line) {
    g.beginPath();
    line.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.stroke();
  }

  function halo(g, text, x, y) {
    g.save();
    g.strokeStyle = "rgba(255,255,255,0.9)";
    g.lineWidth = 3;
    g.lineJoin = "round";
    g.strokeText(text, x, y);
    g.restore();
    g.fillText(text, x, y);
  }

  // Slices: the metric against each hyperparameter, on the same vertical scale.
  function drawSlices(color) {
    const params = parameters();
    const cols = Math.max(1, Math.min(params.length, Math.floor(width / 230)));
    const rows = Math.ceil(params.length / cols);
    const cellW = width / cols, cellH = 210;
    const g = sizeCanvas(canvas2d, width, rows * cellH);
    const my = axis(METRIC);
    const pad = { left: 46, right: 12, top: 22, bottom: 34 };
    hits = [];
    params.forEach((p, i) => {
      const ax = axis(p.name);
      const ox = (i % cols) * cellW, oy = Math.floor(i / cols) * cellH;
      const pw = cellW - pad.left - pad.right, ph = cellH - pad.top - pad.bottom;
      const X = v => ox + pad.left + ((v - ax.domain[0]) / (ax.domain[1] - ax.domain[0] || 1)) * pw;
      const Y = v => oy + pad.top + (1 - (v - my.domain[0]) / (my.domain[1] - my.domain[0] || 1)) * ph;
      g.strokeStyle = "#e3e3e6";
      g.lineWidth = 1;
      g.strokeRect(ox + pad.left, oy + pad.top, pw, ph);
      g.font = "11px Inter, system-ui, sans-serif";
      g.fillStyle = "#666666";
      g.textAlign = "center";
      g.textBaseline = "top";
      for (const tk of ax.ticks) g.fillText(tk.label, X(tk.v), oy + pad.top + ph + 4);
      g.textAlign = "right";
      g.textBaseline = "middle";
      for (const tk of my.ticks) g.fillText(tk.label, ox + pad.left - 4, Y(tk.v));
      g.fillStyle = "#3d3d42";
      g.font = "600 11px Inter, system-ui, sans-serif";
      g.textAlign = "center";
      g.textBaseline = "bottom";
      g.fillText(ax.label, ox + pad.left + pw / 2, oy + cellH - 2);
      g.textAlign = "left";
      g.fillText(i === 0 ? my.label : "", ox + pad.left, oy + pad.top - 6);

      const shown = [...trials.values()]
        .filter(t => typeof t.value === "number")
        .sort((a, b) => (a.run === s.best) - (b.run === s.best) || (a.status === "completed") - (b.status === "completed"));
      for (const t of shown) {
        const xv = position(ax, t, 1), yv = my.f(t.value);
        if (xv == null || yv == null) continue;
        const x = X(xv), y = Y(yv);
        const best = t.run === s.best;
        const r = best ? 5.5 : 4;
        g.globalAlpha = t.status === "pruned" || t.status === "failed" ? 0.35 : 1;
        g.beginPath();
        g.arc(x, y, r, 0, Math.PI * 2);
        if (t.status === "running") {
          g.fillStyle = "white"; g.fill();
          g.strokeStyle = "#666666"; g.lineWidth = 1.8; g.stroke();
        } else {
          g.fillStyle = color(t); g.fill();
          g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 0.8; g.stroke();
        }
        g.globalAlpha = 1;
        if (best || t.run === selected) {
          g.beginPath();
          g.arc(x, y, r + 4, 0, Math.PI * 2);
          g.strokeStyle = best ? "#191919" : "#257de0";
          g.lineWidth = 2;
          g.stroke();
        }
        hits.push({ trial: t, x, y });
      }
    });
  }

  function hit2d(px, py) {
    let found = null, bestD = 8;
    for (const h of hits) {
      const d = h.line ? lineDistance(h.line, px, py) : Math.hypot(h.x - px, h.y - py);
      if (d <= bestD) { bestD = d; found = h.trial; }
    }
    return found;
  }

  function showTip(t, px, py) {
    if (!t) { tip.style.display = "none"; return; }
    const config = Object.entries(t.config).map(([k, v]) => `${esc(k)}: ${esc(fmt(v))}`).join("<br>");
    tip.innerHTML = `<b>trial ${t.trial}</b> · ${esc(t.status)}<br>${esc(metricLabel())}: ${fmt(t.value)}<br>${config}`;
    tip.style.display = "block";
    const w = tip.offsetWidth;
    tip.style.left = Math.min(px + 14, width - w - 4) + "px";
    tip.style.top = py + 12 + "px";
  }

  canvas3d.addEventListener("mousemove", e => {
    const pt = scene.pick(e.offsetX, e.offsetY);
    showTip(pt && pt.trial, e.offsetX, e.offsetY);
    canvas3d.style.cursor = pt ? "pointer" : "grab";
  });
  canvas3d.addEventListener("mouseleave", () => showTip(null));
  canvas2d.addEventListener("mousemove", e => {
    const t = hit2d(e.offsetX, e.offsetY);
    showTip(t, e.offsetX, e.offsetY);
    canvas2d.style.cursor = t ? "pointer" : "default";
  });
  canvas2d.addEventListener("mouseleave", () => showTip(null));
  canvas2d.addEventListener("click", e => {
    const t = hit2d(e.offsetX, e.offsetY);
    if (t) select(t.run);
  });

  function select(run) {
    selected = selected === run ? null : run;
    redraw();
  }

  // The table, the importance and the details.
  function sortedTrials() {
    const key = t => (typeof t.value !== "number" ? Infinity : lowerBetter() ? t.value : -t.value);
    return [...trials.values()].sort((a, b) => key(a) - key(b) || a.trial - b.trial);
  }

  function renderTable() {
    if (!s) { $(".ts-table").innerHTML = ""; return; }
    const params = parameters();
    const head = `<tr><th>trial</th><th>status</th>${params.map(p => `<th>${esc(p.name)}</th>`).join("")}<th>${esc(metricLabel())}</th><th>epochs</th></tr>`;
    const body = sortedTrials()
      .map(t => `<tr data-run="${esc(t.run)}" class="${esc(t.status)}${t.run === selected ? " on" : ""}">
        <td>${t.run === s.best ? "★ " : ""}${t.trial}</td><td>${esc(t.status)}</td>
        ${params.map(p => `<td>${esc(fmt(t.config[p.name]))}</td>`).join("")}
        <td>${fmt(t.value)}</td><td>${t.epochs}</td></tr>`)
      .join("");
    const box = $(".ts-table");
    const scroll = box.scrollTop;
    box.innerHTML = `<table><thead>${head}</thead><tbody>${body}</tbody></table>`;
    box.scrollTop = scroll;
    box.querySelectorAll("tbody tr").forEach(tr => tr.addEventListener("click", () => select(tr.dataset.run)));
  }

  function renderImportance() {
    const box = $(".ts-imp");
    const entries = s ? Object.entries(s.importance || {}).sort((a, b) => b[1] - a[1]) : [];
    if (!entries.length) {
      box.innerHTML = `<div class="ts-note">Appears after 5 finished trials: how well each hyperparameter tells the rank of a trial, from 0 to 1.</div>`;
      return;
    }
    const standing = new Set(s.beyond_chance || []);
    const none = standing.size === 0;
    box.innerHTML = entries
      .map(([name, v]) => `<div${standing.has(name) ? "" : ` class="ts-chance" title="chance alone could give it, with these trials"`}><span title="${esc(name)}">${esc(name)}</span><b style="width:${Math.round(v * 140)}px"></b><em>${v.toFixed(2)}</em></div>`)
      .join("") +
      `<div class="ts-note">Correlation with the rank of the trial, less what chance explains. ` +
      (none
        ? `Gray: none stands out from chance yet; with few trials only a large effect does.`
        : `Gray: chance alone could give it, with these trials.`) +
      ` A hint of where to look, blind to interactions.</div>`;
  }

  function renderDetail() {
    const box = $(".ts-detail");
    const t = selected && trials.get(selected);
    if (!t) { box.style.display = "none"; return; }
    box.style.display = "block";
    const chips = Object.entries(t.config).map(([k, v]) => `<span>${esc(k)}: <b>${esc(fmt(v))}</b></span>`).join("");
    box.innerHTML = `<div class="head">trial ${t.trial} · ${esc(t.status)} · ${esc(metricLabel())} ${fmt(t.value)} · ${t.epochs} epochs</div>
      <div class="chips">${chips}</div>${t.error ? `<div class="ts-err">${esc(t.error)}</div>` : ""}<canvas></canvas>
      <div class="ts-note">${esc(metricLabel())} per epoch${s.best && s.best !== t.run ? "; gray: the best trial" : ""}. Click the trial again to close.</div>`;
    drawCurve(box.querySelector("canvas"), t);
  }

  function drawCurve(canvas, t) {
    const w = Math.min(width - 24, 520), h = 120;
    const g = sizeCanvas(canvas, w, h);
    const best = s.best && s.best !== t.run ? trials.get(s.best) : null;
    const series = [best && best.history, t.history].filter(Boolean);
    const all = series.flat().filter(v => typeof v === "number");
    if (!all.length) return;
    const n = Math.max(...series.map(h => h.length));
    const lo = Math.min(...all), hi = Math.max(...all);
    const pad = { left: 44, right: 8, top: 8, bottom: 18 };
    const X = i => pad.left + (i / Math.max(1, n - 1)) * (w - pad.left - pad.right);
    const Y = v => pad.top + (1 - (v - lo) / (hi - lo || 1)) * (h - pad.top - pad.bottom);
    g.font = "11px Inter, system-ui, sans-serif";
    g.fillStyle = "#666666";
    g.textAlign = "right";
    g.textBaseline = "middle";
    g.fillText(fmt(hi), pad.left - 4, Y(hi));
    g.fillText(fmt(lo), pad.left - 4, Y(lo));
    g.textAlign = "center";
    g.textBaseline = "top";
    g.fillText("epoch", (pad.left + w) / 2, h - 14);
    const line = (h, style, lw) => {
      g.strokeStyle = style;
      g.lineWidth = lw;
      g.beginPath();
      let started = false;
      h.forEach((v, i) => {
        if (typeof v !== "number") return;
        started ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v));
        started = true;
      });
      g.stroke();
    };
    if (best) line(best.history, "#d2d2d7", 2);
    line(t.history, "#1b64be", 2);
  }

  new ResizeObserver(() => {
    if (Math.max(320, ctx.root.clientWidth || 640) !== width) redraw();
  }).observe(ctx.root);

  if (state.total) load(state);
  else { s = null; draw(); }

  // Registered last: events sent before the module loaded arrive as soon as these are.
  ctx.handleEvent("reset", snapshot => { selected = null; load(snapshot); });
  ctx.handleEvent("update", u => {
    if (!s) return;
    for (const t of u.trials) trials.set(t.run, t);
    const relabel = u.label !== s.label || u.mode !== s.mode;
    Object.assign(s, { best: u.best, importance: u.importance, beyond_chance: u.beyond_chance, label: u.label, mode: u.mode, done: u.done });
    if (relabel) renderAxes();
    redraw();
  });
}

function lineDistance(line, px, py) {
  let best = Infinity;
  for (let k = 0; k < line.length - 1; k++) {
    const [ax, ay] = line[k], [bx, by] = line[k + 1];
    const dx = bx - ax, dy = by - ay;
    const u = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
    best = Math.min(best, Math.hypot(ax + u * dx - px, ay + u * dy - py));
  }
  return best;
}
