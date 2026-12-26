// Numbers, durations and line charts, shared by the runs table, the report and the widgets
// that draw curves over epochs.
import { sizeCanvas, esc, num, scale, axes, INK2, INK3, SURFACE, FONT, niceTicks } from "./ui.js";

export const STATUS = {
  completed: ["#13782a", "#e9f6ec"],
  halted: ["#8a5300", "#fbf1dc"],
  stopped: ["#555555", "#efeff1"],
  running: ["#1b64be", "#e6f0fc"],
  interrupted: ["#a52223", "#fbe9e9"],
};

export const fmt = num;

export function duration(ms) {
  if (ms === null || ms === undefined) return "-";
  const s = ms / 1000;
  if (s < 1) return `${Math.round(ms)} ms`;
  if (s < 59.95) return `${s.toFixed(1)} s`;
  const whole = Math.round(s), m = Math.floor(whole / 60);
  if (m < 60) return `${m}m ${whole - 60 * m}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

export const params = n => (n === null || n === undefined ? "-" : n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(n));

// Which way a metric is better comes from Elixir (Tycho.Metric), as "min", "max" or
// "assumed": the highest is taken for the best because nothing says so, and the text
// says "highest" instead of "best".
export const bestWord = direction => (direction === "assumed" ? "highest" : "best");

// A hyperparameter as the table shows it: a float drawn by a search has every digit
// (0.0036178211394820557), which says nothing more than four; the whole value is in its tip.
export function shortHyper(v) {
  if (v === undefined || v === null) return "-";
  const n = Number(v);
  if (typeof v !== "string" || v.trim() === "" || !isFinite(n) || Number.isInteger(n)) return esc(v);
  const short = String(+n.toPrecision(4));
  return short.length < v.length ? `<span title="${esc(v)}">${esc(short)}</span>` : esc(v);
}

// Round ticks over [a, b].
export const ticks = (a, b, n = 5) => niceTicks(a, b, n);

// Exponential moving average of [x, y] points, as TensorBoard smooths (alpha in [0, 1)).
// On a log scale, of the logarithms: the mean of 20 and 0.3 would stay far above both of the
// values after a fall, for as long as it takes to forget the 20.
export function smooth(points, alpha, log = false) {
  if (log && points.every(([, y]) => y > 0))
    return smooth(points.map(([x, y]) => [x, Math.log(y)]), alpha).map(([x, y]) => [x, Math.exp(y)]);
  let last = null;
  return points.map(([x, y]) => [x, (last = last === null ? y : last * alpha + y * (1 - alpha))]);
}

const ok = (v, log) => typeof v === "number" && isFinite(v) && (!log || v > 0);

// Draws series of [x, y] points on a canvas: round ticks, hairline grid, 2 px lines,
// markers when there are few points, a soft band behind a line when it has one.
// series: [{label, color, points, dashed, faint, bare, band, width}], band [[x, lo, hi]];
// bare: no markers.
// Returns what hover() needs, or null when there is nothing to draw.
export function lineChart(canvas, { series, width = 560, height = 220, xLabel = "", yLabel = "", log = false, integerX = false, logX = false, xDomain = null, empty = "No data.", yDomain = null }) {
  const g = sizeCanvas(canvas, width, height);
  const banded = series.flatMap(s => (s.band || []).flatMap(([x, lo, hi]) => [[x, lo], [x, hi]]));
  const all = series.flatMap(s => s.points).concat(banded).filter(([, v]) => ok(v, log));
  canvas.__geo = null;

  if (!all.length) {
    g.fillStyle = INK3;
    g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(empty, width / 2, height / 2);
    return null;
  }

  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  let [x0, x1] = xDomain || [Math.min(...xs), Math.max(...xs)];
  if (x1 === x0) { x0 -= integerX ? 0 : 0.5; x1 = x0 + 1; }
  let [y0, y1] = yDomain || [Math.min(...ys), Math.max(...ys)];
  const box = { l: 52, r: width - 14, t: 10, b: height - (xLabel ? 36 : 24) };
  const Y = scale(y0, y1, box.b, box.t, { log, n: Math.max(3, Math.round((box.b - box.t) / 42)) });
  // Measure the widest y label and make room for it.
  g.font = FONT;
  box.l = Math.max(34, ...Y.ticks.map(t => g.measureText(Y.format(t)).width + 14));
  const xt = integerX ? niceTicks(x0, x1, Math.max(2, Math.min(10, Math.round((box.r - box.l) / 70)))).filter(Number.isInteger) : null;
  const X = scale(x0, x1, box.l, box.r, { nice: false, log: logX, n: Math.max(2, Math.round((box.r - box.l) / 80)) });
  if (xt && xt.length) X.ticks = xt;
  X.format = integerX ? v => String(v) : X.format;

  axes(g, box, { x: X, y: Y, xLabel, yLabel });

  const px = x => X.scale(x), py = v => Y.scale(v);

  for (const s of series) {
    const band = (s.band || []).filter(([, lo, hi]) => ok(lo, log) && ok(hi, log));
    if (band.length < 2) continue;
    g.fillStyle = s.color; g.globalAlpha = 0.12;
    g.beginPath();
    band.forEach(([x, lo], i) => (i ? g.lineTo(px(x), py(lo)) : g.moveTo(px(x), py(lo))));
    for (let i = band.length - 1; i >= 0; i--) g.lineTo(px(band[i][0]), py(band[i][2]));
    g.closePath(); g.fill();
    g.globalAlpha = 1;
  }

  g.lineJoin = "round"; g.lineCap = "round";
  for (const s of series) {
    const pts = s.points.filter(([, v]) => ok(v, log));
    g.strokeStyle = s.color; g.fillStyle = s.color;
    g.lineWidth = s.width || (s.faint ? 1 : 2);
    g.globalAlpha = s.faint ? 0.28 : 1;
    g.setLineDash(s.dashed ? [5, 4] : []);
    g.beginPath();
    pts.forEach(([x, v], i) => (i ? g.lineTo(px(x), py(v)) : g.moveTo(px(x), py(v))));
    g.stroke();
    g.setLineDash([]);
    // Markers when they can be told apart; always one at the end of the line.
    const spacing = pts.length > 1 ? (px(pts[pts.length - 1][0]) - px(pts[0][0])) / (pts.length - 1) : 99;
    const marks = s.faint || s.bare ? [] : spacing >= 14 ? pts : pts.slice(-1);
    for (const [x, v] of marks) {
      g.beginPath(); g.arc(px(x), py(v), 3.5, 0, 2 * Math.PI);
      g.lineWidth = 2; g.strokeStyle = SURFACE; g.stroke(); g.fill();
    }
    g.globalAlpha = 1;
  }
  const geo = { series: series.filter(s => !s.faint && s.label), X: px, Y: py, box, height, log, width };
  canvas.__geo = geo;
  return geo;
}

// Hover over a line chart: a hairline at the nearest x and one tooltip with every
// series' value there, largest first.
export function hover(canvas, tip, geometry, xName = "x") {
  tip.classList.add("tv-tip");
  const host = tip.parentNode;
  if (getComputedStyle(host).position === "static") host.style.position = "relative";
  let rule = host.querySelector(":scope > .tv-rule");
  if (!rule) {
    rule = document.createElement("div");
    rule.className = "tv-rule";
    rule.style.cssText = "position:absolute;width:1px;background:rgba(0,0,0,.18);pointer-events:none;display:none";
    host.appendChild(rule);
  }
  canvas.onmousemove = e => {
    const geo = geometry();
    if (!geo) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    let at = null, best = Infinity;
    for (const s of geo.series) for (const p of s.points) {
      if (typeof p[1] !== "number") continue;
      const d = Math.abs(geo.X(p[0]) - mx);
      if (d < best) { best = d; at = p[0]; }
    }
    if (at === null || best > 40) { tip.hidden = true; rule.style.display = "none"; return; }
    const rows = [];
    for (const s of geo.series) {
      const p = s.points.find(q => q[0] === at);
      if (p && typeof p[1] === "number") rows.push([p[1], `<div><span class="k" style="background:${s.color}"></span><b>${esc(fmt(p[1]))}</b> <span class="m">${esc(s.label)}</span></div>`]);
    }
    if (!rows.length) { tip.hidden = true; rule.style.display = "none"; return; }
    rows.sort((a, b) => b[0] - a[0]);
    tip.innerHTML = `<div class="m">${esc(xName)} ${esc(fmt(at))}</div>${rows.map(r => r[1]).join("")}`;
    tip.hidden = false;
    const ox = canvas.offsetLeft, oy = canvas.offsetTop;
    const x = ox + geo.X(at);
    rule.style.display = "";
    rule.style.left = `${Math.round(x)}px`;
    rule.style.top = `${oy + geo.box.t}px`;
    rule.style.height = `${geo.box.b - geo.box.t}px`;
    const w = tip.offsetWidth;
    let left = x + 12;
    if (left + w > host.clientWidth) left = x - w - 12;
    tip.style.left = `${Math.max(0, left)}px`;
    tip.style.top = `${oy + Math.max(0, e.clientY - rect.top - 10)}px`;
  };
  canvas.onmouseleave = () => { tip.hidden = true; rule.style.display = "none"; };
}

export { INK2 };
