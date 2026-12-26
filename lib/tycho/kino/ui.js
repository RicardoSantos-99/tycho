// The look shared by every widget: colors, type, controls, ticks, tooltips.
//
// Each widget calls mount(ctx, html) instead of setting innerHTML itself: the shared
// stylesheet goes into the document once (Livebook gives each widget its own iframe; a
// report puts them all in one page), and every select, slider, checkbox and button under
// the widget takes the same style. A widget's own <style> only lays out its parts.

export const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// The first `max` characters of a text.
export const clip = (s, max) => (s.length > max ? `${s.slice(0, max - 1).trimEnd()}…` : s);

// What a row says, in a cell: two lines of it, and all of it on hover.
export const said = s => `<div class="tv-said" title="${esc(clip(s, 1000))}">${esc(clip(s, 400))}</div>`;

// NaN and infinities come as words, and JSON has none of them: how they are written.
const ODD = { nan: "NaN", infinity: "∞", neg_infinity: "−∞" };
export const odd = v => ODD[v] || "-";

// The last value of a metric, in a page: a number, a word for what is not one, or, of a loss
// lost in the rounding of the mean it is read from, what is known of it: {under: limit}.
export function reading(v, write = num) {
  if (v && v.under !== undefined) return `<span title="Too small, next to all the losses since the start, to be read from their mean in 32 bits: all that is known is that it is below this">&lt; ${write(v.under)}</span>`;
  return typeof v === "string" ? `<span class="lost">${esc(odd(v))}</span>` : write(v);
}

// Whether an input is the name of a category (`categories:`), in place of a number.
export const isName = v => typeof v === "string" && !(v in ODD);

// Epochs count from 1 on the page, as Axon prints them; events count from 0.
export const epochName = e => (e == null ? "start" : `epoch ${e + 1}`);

// ---------- color ----------

// Ink and chart furniture. Text never wears a series color: a colored mark beside it
// carries the identity.
export const INK = "#191919";
export const INK2 = "#666666";
export const INK3 = "#949494";
export const GRID = "#ececec";
export const AXIS = "#c2c2c2";
export const SURFACE = "#ffffff";
export const PLANE = "#f7f7f8";
export const ACCENT = "#257de0";
export const FONT_FAMILY = 'Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
export const FONT = `11px ${FONT_FAMILY}`;

// Eight hues in a fixed order, checked for color blindness as a set (neighbors stay apart
// under protanopia and deuteranopia). An entity keeps its slot: class 2 is aqua in every
// widget, and hiding class 1 does not repaint it.
export const SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];

// The color of the k-th entity. Past eight the hues come back, and `hollow` says the mark
// should be drawn as a ring, so the ninth class never looks like the first.
export function series(k) {
  const i = ((k % 16) + 16) % 16;
  return { color: SERIES[i % 8], hollow: i >= 8 };
}
export const seriesColor = k => series(k).color;

// Status: what a color means when it means good or bad. Always next to a word or an icon.
export const STATUS = { good: "#0aac23", warning: "#e8a10f", serious: "#f18a59", critical: "#dc3c3d" };

// Colors of a finding or an alert, by level.
export const LEVEL = {
  critical: { color: "#c42b2c", bg: "#fdf1f1", label: "critical" },
  warning: { color: "#a86500", bg: "#fdf6e7", label: "warning" },
  info: { color: "#1d64b8", bg: "#eef5fd", label: "info" },
  good: { color: "#13782a", bg: "#eef8f0", label: "good" },
};

const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const css = ([r, g, b], a = 1) => (a === 1 ? `rgb(${r | 0},${g | 0},${b | 0})` : `rgba(${r | 0},${g | 0},${b | 0},${a})`);
export const rgba = (h, a) => css(hex(h), a);

function ramp(stops) {
  const cs = stops.map(hex);
  return t => {
    t = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0)) * (cs.length - 1);
    const i = Math.min(cs.length - 2, Math.floor(t)), f = t - i;
    return cs[i].map((c, k) => c + (cs[i + 1][k] - c) * f);
  };
}

// Magnitude: one hue, light to dark. t in [0, 1] → [r, g, b].
export const sequential = ramp(["#f2f7fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]);
export const sequentialCss = t => css(sequential(t));

// Sign: blue for positive, red for negative, a neutral gray at zero. t in [-1, 1].
const POS = ramp(["#f0f0f0", "#b6d5f8", "#6aabf1", "#2370cd", "#0f4a96"]);
const NEG = ramp(["#f0f0f0", "#f7c3bf", "#ef7d78", "#d23637", "#911c1d"]);
export const diverging = t => (t >= 0 ? POS(t) : NEG(-t));
export const divergingCss = (t, alpha = 1) => css(diverging(t), alpha);
export const POSITIVE = "#2370cd";
export const NEGATIVE = "#d23637";

// A surface read as a landscape (a loss over a plane): low is light, high is dark, in a
// neutral hue, so the paths drawn on it in the colors of their runs stand out.
export const terrain = ramp(["#fbfbfc", "#e9eaef", "#d2d5de", "#b4b8c6", "#9297aa", "#6f748b", "#4d5168", "#2e3146"]);
export const terrainCss = t => css(terrain(t));

// Kept for code written before terrain.
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
export function viridis(t) {
  t = Math.max(0, Math.min(1, t)) * (VIRIDIS.length - 1);
  const i = Math.min(VIRIDIS.length - 2, Math.floor(t));
  const f = t - i;
  return VIRIDIS[i].map((c, k) => c + (VIRIDIS[i + 1][k] - c) * f);
}
export const viridisCss = t => css(viridis(t));

// ---------- numbers ----------

// Ticks on round numbers (1, 2, 5 × 10^k) covering [a, b], about n of them.
export function niceStep(a, b, n = 5) {
  const span = Math.abs(b - a);
  if (!(span > 0) || !Number.isFinite(span)) return 1;
  const raw = span / Math.max(1, n);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const f = raw / mag;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * mag;
}

export function niceTicks(a, b, n = 5) {
  if (!(b > a)) return Number.isFinite(a) ? [a] : [];
  const step = niceStep(a, b, n);
  const out = [];
  for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + step * 1e-9; t += step)
    out.push(Math.abs(t) < step * 1e-9 ? 0 : +t.toPrecision(12));
  return out;
}

// Widens [a, b] to the nearest ticks, so the axis starts and ends on a labeled number.
export function niceDomain(a, b, n = 5) {
  if (!(b > a)) { const d = Math.abs(a) * 0.1 || 1; return [a - d, a + d]; }
  const step = niceStep(a, b, n);
  return [Math.floor(a / step + 1e-9) * step, Math.ceil(b / step - 1e-9) * step];
}

// One format for all the ticks of an axis: as many decimals as the step needs.
export function tickFormat(ticks) {
  if (ticks.length < 2) return v => num(v);
  const step = Math.abs(ticks[1] - ticks[0]);
  const big = Math.max(...ticks.map(Math.abs));
  if (big >= 1e5 || (big > 0 && big < 1e-3)) return v => (v === 0 ? "0" : compact(v));
  // As many decimals as the step has: 0.25 needs two, 0.5 one, 5 none.
  let decimals = 0;
  while (decimals < 6 && Math.abs(step * 10 ** decimals - Math.round(step * 10 ** decimals)) > 1e-6 * 10 ** decimals) decimals++;
  return v => (v === 0 ? "0" : v.toFixed(decimals).replace(/^-0(\.0+)?$/, "0"));
}

// A number for reading, four significant digits at most.
export function num(v) {
  if (v === null || v === undefined || typeof v !== "number") return "-";
  if (Number.isNaN(v)) return "NaN";
  if (!Number.isFinite(v)) return v > 0 ? "∞" : "−∞";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 1e-3 || a >= 1e5) return v.toExponential(2).replace("e+", "e").replace(/\.?0+e/, "e");
  if (Number.isInteger(v)) return String(v);
  return String(+short(v, 4));
}

// v in so many digits, or in as many more as it takes not to read as a whole 1: 59,998 right
// of 60,000 are not all of them.
export function short(v, digits) {
  let text = v.toPrecision(digits);
  if (Math.abs(v) < 1) while (Math.abs(+text) === 1 && digits < 15) text = v.toPrecision(++digits);
  return text;
}

// 1.2k, 3.4M: for counts that only need their size.
export function compact(v) {
  const a = Math.abs(v);
  if (a >= 1e15) return num(v);
  if (a >= 1e9) return `${+(v / 1e9).toPrecision(3)}B`;
  if (a >= 1e6) return `${+(v / 1e6).toPrecision(3)}M`;
  if (a >= 1e4) return `${+(v / 1e3).toPrecision(3)}k`;
  if (a > 0 && a < 1e-3) return v.toExponential(1).replace("e+", "e");
  return num(v);
}

export const pct = (v, digits = 1) => (typeof v === "number" && Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : "-");

// A share of a count: never 0% of some, nor 100% of less than all.
export function share(v, digits = 0) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "-";
  const step = 10 ** -digits, text = pct(v, digits);
  if (v > 0 && Number.parseFloat(text) === 0) return `<${step.toFixed(digits)}%`;
  if (v < 1 && Number.parseFloat(text) === 100) return `>${(100 - step).toFixed(digits)}%`;
  return text;
}

// ---------- canvas ----------

// Sizes a canvas to width × height CSS pixels, sharp on high-density screens, and
// returns its 2D context, cleared, drawing in CSS pixels.
export function sizeCanvas(canvas, width, height) {
  const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
  canvas.style.width = width + "px"; canvas.style.height = height + "px";
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.font = FONT;
  return g;
}

// The width a widget can use: its root's, within [min, max].
export function widthOf(el, min = 320, max = 1200) {
  const w = el.getBoundingClientRect().width || el.clientWidth || 0;
  return Math.max(min, Math.min(max, Math.floor(w || max)));
}

// Draws a y axis (gridlines and labels) and an x axis on a 2D context.
// box: {l, r, t, b} plot edges in px; y/x: {domain:[a,b], ticks, format, scale(v)→px}.
export function axes(g, box, { x, y, xLabel, yLabel, grid = true }) {
  g.save();
  g.font = FONT;
  g.lineWidth = 1;
  if (y) {
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of y.ticks) {
      const py = Math.round(y.scale(t)) + 0.5;
      if (grid) { g.strokeStyle = GRID; g.beginPath(); g.moveTo(box.l, py); g.lineTo(box.r, py); g.stroke(); }
      g.fillStyle = INK2; g.fillText(y.format(t), box.l - 6, py);
    }
  }
  if (x) {
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of x.ticks) {
      const px = Math.round(x.scale(t)) + 0.5;
      if (grid && x.grid) { g.strokeStyle = GRID; g.beginPath(); g.moveTo(px, box.t); g.lineTo(px, box.b); g.stroke(); }
      g.fillStyle = INK2; g.fillText(x.format(t), px, box.b + 6);
    }
  }
  g.strokeStyle = AXIS;
  g.beginPath(); g.moveTo(box.l, Math.round(box.b) + 0.5); g.lineTo(box.r, Math.round(box.b) + 0.5); g.stroke();
  g.fillStyle = INK2;
  if (xLabel) { g.textAlign = "right"; g.textBaseline = "top"; g.fillText(xLabel, box.r, box.b + 20); }
  if (yLabel) {
    g.save(); g.translate(12, (box.t + box.b) / 2); g.rotate(-Math.PI / 2);
    g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(yLabel, 0, 0); g.restore();
  }
  g.restore();
}

// A linear scale with round ticks: {domain, ticks, format, scale}. log: base-10 scale over
// positive values, with ticks on powers of ten; tight: only as wide as the values, with
// round ticks between the powers when they span few.
export function scale(lo, hi, from, to, { nice = true, n = 5, log = false, tight = false } = {}) {
  if (log && tight) {
    let a = Math.log10(Math.max(lo, 1e-300)), b = Math.log10(Math.max(hi, 1e-300));
    const pad = Math.max((b - a) * 0.05, 0.02);
    a -= pad; b += pad;
    const lo10 = Math.pow(10, a), hi10 = Math.pow(10, b);
    let ticks = [];
    if (b - a < 0.7) ticks = niceTicks(lo10, hi10, n);
    else {
      const every = Math.max(1, Math.ceil((b - a) / n)), steps = b - a < 2 ? [1, 2, 5] : [1];
      for (let k = Math.floor(a); k <= b; k += every) for (const m of steps) ticks.push(+(m * Math.pow(10, k)).toPrecision(12));
      ticks = ticks.filter(t => t >= lo10 && t <= hi10);
    }
    return { domain: [lo10, hi10], ticks, format: num, scale: v => from + ((Math.log10(Math.max(v, 1e-300)) - a) / (b - a)) * (to - from), log: true };
  }
  if (log) {
    const a = Math.log10(Math.max(lo, 1e-300)), b = Math.log10(Math.max(hi, lo * 10, 1e-300));
    const d = [Math.floor(a), Math.ceil(b) === Math.floor(a) ? Math.floor(a) + 1 : Math.ceil(b)];
    const ticks = [];
    const every = Math.max(1, Math.ceil((d[1] - d[0]) / n));
    for (let k = d[0]; k <= d[1]; k += every) ticks.push(Math.pow(10, k));
    return { domain: d.map(k => Math.pow(10, k)), ticks, format: v => compact(v), scale: v => from + ((Math.log10(Math.max(v, 1e-300)) - d[0]) / (d[1] - d[0])) * (to - from), log: true };
  }
  const domain = nice ? niceDomain(lo, hi, n) : (hi > lo ? [lo, hi] : niceDomain(lo, hi, n));
  const ticks = niceTicks(domain[0], domain[1], n);
  return { domain, ticks, format: tickFormat(ticks), scale: v => from + ((v - domain[0]) / (domain[1] - domain[0])) * (to - from) };
}

// ---------- icons ----------

const svg = (d, extra = "") => `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" ${extra}>${d}</svg>`;
export const ICON = {
  play: svg('<path d="M4.5 2.8v10.4L13 8z" fill="currentColor"/>'),
  pause: svg('<rect x="3.5" y="2.8" width="3" height="10.4" rx="1" fill="currentColor"/><rect x="9.5" y="2.8" width="3" height="10.4" rx="1" fill="currentColor"/>'),
  stop: svg('<rect x="3.5" y="3.5" width="9" height="9" rx="1.5" fill="currentColor"/>'),
  restart: svg('<path d="M3 8a5 5 0 1 0 1.5-3.6M3 2.5v3h3" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  fit: svg('<path d="M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  plus: svg('<path d="M8 3v10M3 8h10" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'),
  minus: svg('<path d="M3 8h10" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>'),
  expand: svg('<path d="M6 4l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  collapse: svg('<path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  dice: svg('<rect x="2.5" y="2.5" width="11" height="11" rx="2.5" fill="none" stroke="currentColor" stroke-width="1.4"/><circle cx="5.7" cy="5.7" r="1.1" fill="currentColor"/><circle cx="10.3" cy="10.3" r="1.1" fill="currentColor"/><circle cx="8" cy="8" r="1.1" fill="currentColor"/>'),
  prev: svg('<path d="M10 3.5L5.5 8l4.5 4.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  next: svg('<path d="M6 3.5L10.5 8 6 12.5" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'),
  eraser: svg('<path d="M9.5 3l3.5 3.5-6 6H4L2.5 11z M6.5 6l3.5 3.5" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/>'),
};

// ---------- the shared stylesheet ----------

const CHEVRON = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M4.5 6.5L8 10l3.5-3.5' fill='none' stroke='%23666' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\")";
const CHECK = "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath d='M4 8.2l2.6 2.6L12 5.4' fill='none' stroke='white' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E\")";

export const BASE_CSS = `
.tv-root { --ink: ${INK}; --ink2: ${INK2}; --ink3: ${INK3}; --grid: ${GRID}; --axis: ${AXIS};
  --line: #e3e3e6; --line2: #d2d2d7; --plane: ${PLANE}; --accent: ${ACCENT}; --accent-ink: #1b64be;
  --focus: 0 0 0 3px rgba(37,125,224,.28);
  font-family: ${FONT_FAMILY}; font-size: 13px; line-height: 1.45; color: var(--ink);
  -webkit-font-smoothing: antialiased; }
.tv-root *, .tv-root *::before, .tv-root *::after { box-sizing: border-box; }
.tv-root .muted, .tv-root .tv-muted { color: var(--ink2); }
.tv-root .faint { color: var(--ink3); }
/* what a row says, when it is a text: two lines of it */
.tv-root .tv-said { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden;
  white-space: normal; text-align: left; min-width: 170px; max-width: 460px; line-height: 1.35; }
.tv-root .num, .tv-root td.n, .tv-root th.n { font-variant-numeric: tabular-nums; }

/* buttons */
.tv-root button { font: inherit; font-size: 12px; font-weight: 500; color: var(--ink); background: white;
  border: 1px solid var(--line2); border-radius: 7px; height: 26px; padding: 0 10px; cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center; gap: 5px; white-space: nowrap;
  box-shadow: 0 1px 1px rgba(0,0,0,.04); transition: background .12s, border-color .12s, color .12s, box-shadow .12s; }
.tv-root button:hover:not(:disabled) { background: #f6f6f7; border-color: #c4c4ca; }
.tv-root button:active:not(:disabled) { background: #efeff1; }
.tv-root button:focus-visible { outline: none; box-shadow: var(--focus); border-color: var(--accent); }
.tv-root button:disabled { opacity: .42; cursor: not-allowed; }
.tv-root button.primary { background: var(--accent); border-color: var(--accent); color: white; }
.tv-root button.primary:hover:not(:disabled) { background: #1f6fd0; border-color: #1f6fd0; }
.tv-root button.danger { color: #c42b2c; }
.tv-root button.icon { width: 26px; padding: 0; }
/* a chosen button outside a segmented control: an example, a filter chip */
.tv-root button.on { border-color: var(--accent); background: #eaf3fd; color: var(--accent-ink); }
.tv-root button.on:hover:not(:disabled) { background: #dcebfb; border-color: var(--accent); }
.tv-root button svg { flex: none; }

/* a row of buttons where one is chosen: a segmented control */
.tv-root .tv-seg, .tv-root .tv-modes { display: inline-flex; padding: 2px; gap: 2px; background: #efeff1;
  border-radius: 8px; border: 0; vertical-align: middle; }
.tv-root .tv-seg button, .tv-root .tv-modes button { height: 22px; border: 0; background: transparent; box-shadow: none;
  border-radius: 6px; padding: 0 9px; color: var(--ink2); font-weight: 500; }
.tv-root .tv-seg button:hover:not(:disabled), .tv-root .tv-modes button:hover:not(:disabled) { background: rgba(255,255,255,.6); color: var(--ink); }
.tv-root .tv-seg button.active, .tv-root .tv-modes button.active, .tv-root .tv-seg button.on, .tv-root .tv-seg button[aria-pressed="true"] {
  background: white; color: var(--ink); box-shadow: 0 1px 2px rgba(0,0,0,.12), 0 0 0 .5px rgba(0,0,0,.06); }

/* select */
.tv-root select { font: inherit; font-size: 12px; color: var(--ink); height: 26px; padding: 0 26px 0 9px;
  border: 1px solid var(--line2); border-radius: 7px; background: white ${CHEVRON} no-repeat right 6px center / 14px;
  appearance: none; -webkit-appearance: none; cursor: pointer; max-width: 100%;
  box-shadow: 0 1px 1px rgba(0,0,0,.04); transition: border-color .12s, box-shadow .12s; }
.tv-root select:hover { border-color: #c4c4ca; }
.tv-root select:focus-visible { outline: none; border-color: var(--accent); box-shadow: var(--focus); }
.tv-root select:disabled { opacity: .45; cursor: not-allowed; }

/* text fields */
.tv-root input[type=text], .tv-root input[type=search], .tv-root input[type=number] { font: inherit; font-size: 12px;
  height: 26px; padding: 0 9px; border: 1px solid var(--line2); border-radius: 7px; background: white; color: var(--ink); }
.tv-root input[type=text]:focus-visible, .tv-root input[type=search]:focus-visible, .tv-root input[type=number]:focus-visible {
  outline: none; border-color: var(--accent); box-shadow: var(--focus); }
.tv-root input::placeholder { color: var(--ink3); }

/* checkbox */
.tv-root input[type=checkbox] { appearance: none; -webkit-appearance: none; width: 15px; height: 15px; margin: 0 5px 0 0;
  border: 1px solid #b9b9c0; border-radius: 4px; background: white; vertical-align: -3px; cursor: pointer; flex: none;
  transition: background .12s, border-color .12s; }
.tv-root input[type=checkbox]:checked { background: var(--accent) ${CHECK} no-repeat center / 12px; border-color: var(--accent); }
.tv-root input[type=checkbox]:focus-visible { outline: none; box-shadow: var(--focus); }
.tv-root input[type=checkbox]:disabled { opacity: .45; }
.tv-root label:has(> input[type=checkbox]) { cursor: pointer; user-select: none; display: inline-flex; align-items: center; color: var(--ink2); font-size: 12px; }

/* radio */
.tv-root input[type=radio] { appearance: none; -webkit-appearance: none; width: 15px; height: 15px; margin: 0 5px 0 0;
  border: 1px solid #b9b9c0; border-radius: 50%; background: white; vertical-align: -3px; cursor: pointer; flex: none; }
.tv-root input[type=radio]:checked { border: 4.5px solid var(--accent); }
.tv-root input[type=radio]:focus-visible { outline: none; box-shadow: var(--focus); }
.tv-root label:has(> input[type=radio]) { cursor: pointer; user-select: none; display: inline-flex; align-items: center; color: var(--ink2); font-size: 12px; }

/* slider: the part before the thumb is filled (--fill, kept up to date by mount) */
.tv-root input[type=range] { appearance: none; -webkit-appearance: none; height: 18px; background: transparent;
  cursor: pointer; margin: 0; vertical-align: middle; --fill: 0%; }
.tv-root input[type=range]::-webkit-slider-runnable-track { height: 4px; border-radius: 2px;
  background: linear-gradient(to right, var(--accent) var(--fill), #e2e2e6 var(--fill)); }
.tv-root input[type=range]::-moz-range-track { height: 4px; border-radius: 2px; background: #e2e2e6; }
.tv-root input[type=range]::-moz-range-progress { height: 4px; border-radius: 2px; background: var(--accent); }
.tv-root input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; margin-top: -5px;
  border-radius: 50%; background: white; border: 1px solid #c4c4ca; box-shadow: 0 1px 3px rgba(0,0,0,.18); transition: transform .1s; }
.tv-root input[type=range]::-moz-range-thumb { width: 14px; height: 14px; border-radius: 50%; background: white;
  border: 1px solid #c4c4ca; box-shadow: 0 1px 3px rgba(0,0,0,.18); }
.tv-root input[type=range]:hover::-webkit-slider-thumb { transform: scale(1.12); }
.tv-root input[type=range]:focus-visible { outline: none; }
.tv-root input[type=range]:focus-visible::-webkit-slider-thumb { box-shadow: var(--focus); border-color: var(--accent); }
.tv-root input[type=range]:disabled { opacity: .45; cursor: not-allowed; }

/* the header every widget starts with: title, then what it shows, then its controls */
.tv-root .tv-head { display: flex; align-items: center; gap: 8px 12px; flex-wrap: wrap; margin-bottom: 8px; min-height: 26px; }
.tv-root .tv-title { font-weight: 600; font-size: 14px; letter-spacing: -.005em; }
.tv-root .tv-sub { color: var(--ink2); font-size: 12px; font-variant-numeric: tabular-nums; }
.tv-root .tv-spacer { flex: 1; }
.tv-root .tv-bar { display: flex; align-items: center; gap: 8px 10px; flex-wrap: wrap; margin: 6px 0; }
.tv-root .tv-bar > label { display: inline-flex; align-items: center; gap: 6px; color: var(--ink2); font-size: 12px; }

/* an epoch slider with its play button and its label */
.tv-root .tv-time { display: flex; align-items: center; gap: 10px; margin: 8px 0 2px; }
.tv-root .tv-time input[type=range] { flex: 1; min-width: 140px; }
.tv-root .tv-time .tv-sub { min-width: 92px; }

/* tooltip */
.tv-root .tv-tip { position: absolute; z-index: 5; pointer-events: none; background: rgba(25,25,28,.94); color: white;
  font-size: 12px; line-height: 1.4; padding: 6px 9px; border-radius: 7px; box-shadow: 0 4px 14px rgba(0,0,0,.18);
  white-space: nowrap; font-variant-numeric: tabular-nums; max-width: 360px; }
.tv-root .tv-tip.texts { white-space: normal; width: max-content; max-width: 320px; }
.tv-root .tv-tip b { font-weight: 600; }
.tv-root .tv-tip .k { display: inline-block; width: 10px; height: 2px; border-radius: 1px; vertical-align: middle; margin-right: 6px; }
.tv-root .tv-tip .d { display: inline-block; width: 8px; height: 8px; border-radius: 50%; vertical-align: -0.5px; margin-right: 6px; }
.tv-root .tv-tip .m { color: rgba(255,255,255,.62); }

/* legend */
.tv-root .tv-key { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; color: var(--ink2); font-size: 12px; margin-top: 6px; }
.tv-root .tv-key > span { display: inline-flex; align-items: center; gap: 6px; }
.tv-root .tv-key i { display: inline-block; flex: none; }
.tv-root .tv-key i.line { width: 14px; height: 2px; border-radius: 1px; }
.tv-root .tv-key i.dash { width: 14px; height: 0; border-top: 2px dashed; }
.tv-root .tv-key i.dot { width: 8px; height: 8px; border-radius: 50%; }
.tv-root .tv-key i.ring { width: 9px; height: 9px; border-radius: 50%; border: 2px solid; }
.tv-root .tv-key i.box { width: 10px; height: 10px; border-radius: 3px; }
.tv-root .tv-key button.item { height: auto; border: 0; background: none; box-shadow: none; padding: 0; color: var(--ink2); font-weight: 400; gap: 6px; }
.tv-root .tv-key button.item.off { opacity: .38; }
.tv-root .tv-scale { display: inline-flex; align-items: center; gap: 6px; font-size: 11px; color: var(--ink2); font-variant-numeric: tabular-nums; }
.tv-root .tv-scale canvas, .tv-root .tv-scale .bar { width: 96px; height: 8px; border-radius: 4px; }

/* tables */
.tv-root table.tv-table { border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
.tv-root table.tv-table th { text-align: left; font-weight: 500; color: var(--ink2); padding: 5px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
.tv-root table.tv-table td { padding: 5px 10px; border-bottom: 1px solid #f1f1f3; }
.tv-root table.tv-table th.n, .tv-root table.tv-table td.n { text-align: right; }
.tv-root table.tv-table tr.row { cursor: pointer; }
.tv-root table.tv-table tr.row:hover td { background: #f7f7f9; }
.tv-root table.tv-table tr.picked td { background: #eef5fd; }

/* chips, stat tiles, notes */
.tv-root .tv-chip { display: inline-flex; align-items: center; gap: 5px; height: 20px; padding: 0 8px; border-radius: 10px;
  font-size: 11px; font-weight: 500; background: #f0f0f2; color: var(--ink2); white-space: nowrap; }
.tv-root .tv-stats { display: flex; gap: 8px; flex-wrap: wrap; margin: 4px 0 10px; }
.tv-root .tv-stat { border: 1px solid var(--line); border-radius: 10px; padding: 7px 12px; min-width: 104px; background: white; }
.tv-root .tv-stat .v { font-size: 17px; font-weight: 600; letter-spacing: -.01em; }
.tv-root .tv-stat .l { font-size: 11px; color: var(--ink2); }
.tv-root .tv-note { border: 1px solid; border-left-width: 3px; border-radius: 8px; padding: 7px 11px; margin: 6px 0; font-size: 12.5px; }
.tv-root .tv-note .lv { font-size: 10px; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; margin-right: 7px; }
.tv-root .tv-note .why { color: var(--ink2); }
.tv-root .tv-empty { color: var(--ink3); font-size: 12px; padding: 18px 0; text-align: center; }
.tv-root .tv-error { color: #c42b2c; font-size: 12px; }
.tv-root .tv-card { border: 1px solid var(--line); border-radius: 12px; background: white; }
.tv-root .tv-caption { color: var(--ink2); font-size: 12px; margin-top: 6px; max-width: 880px; }
.tv-root .tv-panel-title { font-weight: 600; font-size: 12.5px; margin: 0 0 4px; }
.tv-root canvas { display: block; }
`;

// Puts the shared stylesheet in the document (once) and the widget's html in ctx.root.
// Returns a querySelector bound to the widget.
export function mount(ctx, html) {
  const doc = ctx.root.ownerDocument || document;
  if (!doc.getElementById("tv-base-css")) {
    const style = doc.createElement("style");
    style.id = "tv-base-css";
    style.textContent = BASE_CSS;
    (doc.head || doc.documentElement).prepend(style);
  }
  ctx.root.classList.add("tv-root");
  ctx.root.innerHTML = html;
  watchRanges(ctx.root);
  // Another widget took this one's place as the listener (Tycho.Kino.Assets): it says so.
  if (ctx.handleEvent) ctx.handleEvent("tycho_replaced", text => {
    if (ctx.root.querySelector(".tv-replaced")) return;
    const note = doc.createElement("div");
    note.className = "tv-note tv-replaced";
    note.textContent = text;
    note.style.cssText = `color:${LEVEL.warning.color};background:${LEVEL.warning.bg};border-color:${LEVEL.warning.color}`;
    ctx.root.prepend(note);
  });
  return s => ctx.root.querySelector(s);
}

// A widget made without the model (Tycho.Kino.Sent) waits for the predictions of a training,
// and starts again when other rows come: `init` is run again with the new data. True when it
// takes care of the page, and `init` is to do nothing more.
export function awaits(ctx, data, init) {
  if (data.sent == null || ctx.again) return false;
  let shown = -1;
  // Events may come while a page is being drawn, as soon as they have a handler: they wait
  // for it to be done, or a restart would run inside another and the rest go to the old one.
  let busy = false;
  const handlers = {}, waiting = [];
  const own = {
    root: ctx.root, again: true, offline: ctx.offline,
    pushEvent: (...args) => ctx.pushEvent(...args),
    // Livebook keeps one handler of an event: that of the last start.
    handleEvent(event, fun) {
      const known = event in handlers;
      handlers[event] = fun;
      if (!known) ctx.handleEvent(event, payload => { waiting.push([event, payload]); flush(); });
    },
  };
  const flush = () => {
    if (busy) return;
    busy = true;
    try {
      while (waiting.length) { const [event, payload] = waiting.shift(); handlers[event](payload); }
    } finally { busy = false; }
  };
  const start = d => {
    if (d.sent < shown || (d.sent === shown && !d.waiting)) return; // shown already
    shown = d.sent;
    if (!d.waiting) { init(own, d); return; }
    mount(own, `<div class="tv-empty">${esc(d.waiting)}</div><div class="muted" style="text-align:center">${esc(d.left || "")}</div>`);
  };
  busy = true;
  own.handleEvent("restart", start);
  own.handleEvent("waiting", start);
  try { start(data); } finally { busy = false; }
  flush();
  return true;
}

// Keeps --fill on every slider of root in step with its value, whether the user moves it
// or the widget sets it.
function watchRanges(root) {
  if (root.__tvRanges) return;
  root.__tvRanges = true;
  const proto = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
  const fill = r => {
    const min = Number(r.min || 0), max = Number(r.max === "" ? 100 : r.max), v = Number(proto.get.call(r));
    r.style.setProperty("--fill", `${max > min ? ((v - min) / (max - min)) * 100 : 0}%`);
  };
  const hook = r => {
    if (r.__tvFill) return;
    r.__tvFill = true;
    Object.defineProperty(r, "value", { configurable: true, get() { return proto.get.call(this); }, set(v) { proto.set.call(this, v); fill(this); } });
    for (const p of ["max", "min"]) {
      const d = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, p);
      Object.defineProperty(r, p, { configurable: true, get() { return d.get.call(this); }, set(v) { d.set.call(this, v); fill(this); } });
    }
    r.addEventListener("input", () => fill(r));
    fill(r);
  };
  const scan = () => root.querySelectorAll('input[type="range"]').forEach(hook);
  scan();
  new MutationObserver(scan).observe(root, { childList: true, subtree: true });
}

// A tooltip inside `host` (positioned relative): show(html, x, y) with x, y in host pixels,
// kept inside the host; hide().
export function tooltip(host) {
  if (getComputedStyle(host).position === "static") host.style.position = "relative";
  const tip = document.createElement("div");
  tip.className = "tv-tip";
  tip.hidden = true;
  host.appendChild(tip);
  return {
    el: tip,
    show(html, x, y) {
      tip.innerHTML = html;
      tip.hidden = false;
      const w = tip.offsetWidth, h = tip.offsetHeight, W = host.clientWidth;
      let left = x + 14, top = y + 14;
      if (left + w > W - 2) left = Math.max(2, x - w - 14);
      if (top + h > host.clientHeight + 40) top = Math.max(2, y - h - 10);
      tip.style.left = `${left}px`; tip.style.top = `${top}px`;
    },
    hide() { tip.hidden = true; },
  };
}

// Legend items. kind: line, dash, dot, ring, box.
export const key = (kind, color, label) => `<span><i class="${kind}" style="${kind === "dash" || kind === "ring" ? "border-color" : "background"}:${color}"></i>${esc(label)}</span>`;

// A color-scale legend for a sequential or diverging ramp: "lo [bar] hi".
export function scaleKey(fn, lo, hi, { diverging: div = false, label = "" } = {}) {
  const stops = Array.from({ length: 11 }, (_, i) => {
    const t = div ? -1 + (2 * i) / 10 : i / 10;
    return `${css(fn(t))} ${i * 10}%`;
  }).join(",");
  return `<span class="tv-scale">${label ? `<span>${esc(label)}</span>` : ""}<span>${esc(lo)}</span><span class="bar" style="display:inline-block;background:linear-gradient(to right,${stops})"></span><span>${esc(hi)}</span></span>`;
}

// A finding or an alert as a note: {level, title, text, why}.
export function note({ level = "info", title = "", text = "", why = "", tag = "" }) {
  const L = LEVEL[level] || LEVEL.info;
  return `<div class="tv-note" style="border-color:${L.color}33;border-left-color:${L.color};background:${L.bg}">` +
    `<span class="lv" style="color:${L.color}">${esc(tag || L.label)}</span><b>${esc(title)}</b>` +
    (text ? `<div>${esc(text)}</div>` : "") + (why ? `<div class="why">${esc(why)}</div>` : "") + `</div>`;
}

// Play/pause button for an epoch slider. Returns {button, playing(), stop()}.
// step() returns false at the end.
export function player(button, step, ms = 450) {
  let timer = null;
  const set = on => { button.innerHTML = on ? ICON.pause : ICON.play; button.title = on ? "Pause" : "Play the epochs"; button.setAttribute("aria-label", button.title); };
  set(false);
  const stop = () => { if (timer) clearInterval(timer); timer = null; set(false); };
  button.classList.add("icon");
  button.addEventListener("click", () => {
    if (timer) return stop();
    set(true);
    if (step(true) === false) return stop();
    timer = setInterval(() => { if (step(false) === false) stop(); }, ms);
  });
  return { stop, playing: () => !!timer };
}
