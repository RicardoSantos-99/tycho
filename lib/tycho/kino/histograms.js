// Widget for Tycho.Kino.Histograms: distribution of weights, gradients and
// activations per layer, every epoch.

// The statistics come ready from the server (Tycho.Kino.Histograms.summarize/2): each
// layer has percentiles, mean, sd, norm and a fixed-position sample of its values.

import { esc, mount, num, odd } from "./ui.js";
import { pushThinned } from "./history.js";

const NS = "http://www.w3.org/2000/svg";
let CW = 136, CH = 84;            // size of each chart: set by draw() from the width
const PAD = { l: 6, r: 6, t: 6, b: 16 };
const BINS = 30;

const COLOR = { weight: "#257de0", start: "#949494", grad: "#e8609a", act: "#f2a600", bad: "#d23637" };

function el(tag, attrs = {}) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}

const real = v => typeof v === "number";
const fmt = v => (!real(v) ? `<span class="th-bad">${odd(v)}</span>` : Math.abs(v) >= 1e5 ? num(v) : Math.abs(v) >= 1e-2 || v === 0 ? v.toFixed(3) : v.toExponential(1));
// The ends of a small axis: two significant digits.
const short = v => (v === 0 ? "0" : Math.abs(v) >= 1e-3 && Math.abs(v) < 1e4 ? String(+v.toPrecision(2)) : v.toExponential(0));

function count(vs, a, b) {
  const h = new Array(BINS).fill(0);
  const width = (b - a) || 1;
  for (const v of vs) {
    if (!real(v)) continue;
    const i = Math.min(BINS - 1, Math.max(0, Math.floor(((v - a) / width) * BINS)));
    h[i]++;
  }
  return h;
}

export function init(ctx, payload) {
  const opts = payload.opts;
  const history = payload.history;
  const MAX_HISTORY = opts.max_history || 300;

  let index = history.length - 1;
  let live = true;
  let left = payload.left;         // what it says of a training it does not follow

  const $ = mount(ctx, `
    <style>
      .th-top { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; }
      .th-title { font-weight: 600; font-size: 15px; }
      .th-epoch { color: #666666; font-variant-numeric: tabular-nums; }
      .th-grid { display: grid; gap: 4px 10px; align-items: start; overflow-x: auto; }
      .th-head { color: #666666; font-weight: 600; font-size: 12px; }
      .th-name { font-weight: 600; padding-top: 4px; overflow-wrap: anywhere; }
      .th-name small { display: block; font-weight: 400; color: #666666; }
      .th-cell svg { display: block; }
      .th-txt { color: #666666; font-variant-numeric: tabular-nums; line-height: 1.35; }
      .th-bad { color: ${COLOR.bad}; font-weight: 600; }
      .th-warn { color: #a86500; font-weight: 600; }
      .th-row { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
      .th-epochs { flex: 1; }
      .th-legend { color: #666666; margin-top: 6px; display: flex; gap: 14px; flex-wrap: wrap; }
      .th-swatch { display: inline-block; width: 14px; height: 8px; margin-right: 4px; vertical-align: middle; }
      .th-note, .th-left { color: #666666; margin-top: 4px; }
      .th-empty { color: #949494; padding: 20px 0; }
    </style>
    <div class="th">
      <div class="th-top"><span class="th-title">Distributions</span><span class="th-epoch"></span></div>
      <div class="th-grid"></div>
      <div class="th-row">
        <span>epoch</span>
        <input type="range" class="th-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="th-live" checked> live</label>
      </div>
      <div class="th-legend"></div>
      <div class="th-note"></div>
      <div class="th-left"></div>
    </div>`);
  const grid = $(".th-grid"), slider = $(".th-epochs"), liveBox = $(".th-live"), label = $(".th-epoch");

  slider.addEventListener("input", () => {
    index = Number(slider.value);
    live = index === history.length - 1;
    liveBox.checked = live;
    draw();
  });
  liveBox.addEventListener("change", () => {
    live = liveBox.checked;
    if (live) { index = history.length - 1; draw(); }
  });
  // Draw in a setTimeout: an event that arrives while init is still running finds
  // everything defined, and a burst of events becomes one draw.
  let scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; draw(); }, 30);
  }
  ctx.handleEvent("snapshot", snap => {
    payload.error = null;
    const shown = history[index];
    if (pushThinned(history, snap, MAX_HISTORY) && !live) index = Math.max(0, history.indexOf(shown));
    slider.max = history.length - 1;
    if (live) { index = history.length - 1; }
    schedule();
  });
  ctx.handleEvent("reset", ({ history: kept }) => {
    history.splice(0, history.length, ...kept);
    index = history.length - 1;
    left = null;
    payload.error = payload.ended = null;
    live = liveBox.checked = true;
    schedule();
  });
  ctx.handleEvent("error", message => { payload.error = message; schedule(); });
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { payload.ended = text; schedule(); });
  ctx.handleEvent("left", text => { left = text; schedule(); });

  const layerOf = (snap, name) => snap.layers.find(l => l.name === name);
  const percentilesOf = (i, name) => { const l = layerOf(history[i], name); return l && l.weights.pct.every(real) ? l.weights.pct : null; };

  // ---------- charts ----------

  // Without a finite scale (every value NaN) there are no ticks.
  function histogram(series, a, b, ticks = true) {
    // series: [{ h, color, outline }]
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.l - PAD.r, h = CH - PAD.t - PAD.b;
    const max = Math.max(1, ...series.flatMap(s => s.h));
    const bw = w / BINS;
    for (const s of series) {
      if (s.outline) {
        const d = s.h.map((c, i) => {
          const y = PAD.t + h - (c / max) * h;
          return `${i ? "L" : "M"}${PAD.l + i * bw},${y} L${PAD.l + (i + 1) * bw},${y}`;
        }).join(" ");
        svg.append(el("path", { d, fill: "none", stroke: s.color, "stroke-width": 1.2, "stroke-dasharray": "3 2" }));
      } else {
        s.h.forEach((c, i) => {
          if (!c) return;
          const bh = (c / max) * h;
          svg.append(el("rect", { x: PAD.l + i * bw + 0.5, y: PAD.t + h - bh, width: Math.max(0.5, bw - 1), height: bh, fill: s.color, opacity: 0.8 }));
        });
      }
    }
    svg.append(el("line", { x1: PAD.l, y1: PAD.t + h, x2: PAD.l + w, y2: PAD.t + h, stroke: "#d2d2d7" }));
    if (ticks) {
      [[a, "start"], [(a + b) / 2, "middle"], [b, "end"]].forEach(([v, anchor], i) => {
        const t = el("text", { x: PAD.l + (i * w) / 2, y: CH - 3, "text-anchor": anchor, "font-size": 10, fill: "#949494" });
        t.textContent = short(v);
        svg.append(t);
      });
    }
    return svg;
  }

  function bandsOverTime(name, m, scaled) {
    const svg = el("svg", { width: CW, height: CH });
    const w = CW - PAD.l - PAD.r, h = CH - PAD.t - PAD.b;
    const n = history.length;
    const xs = i => PAD.l + (n === 1 ? w / 2 : (i / (n - 1)) * w);
    const ys = v => PAD.t + h / 2 - (v / (m || 1)) * (h / 2);
    const pcts = history.map((_, i) => percentilesOf(i, name));
    // Symmetric bands: (0,100), (7,93), (16,84), (31,69); darker near the median.
    [[0, 8], [1, 7], [2, 6], [3, 5]].forEach(([lo, hi], k) => {
      const top = pcts.map((p, i) => p && `${xs(i)},${ys(p[hi])}`).filter(Boolean);
      const bottom = pcts.map((p, i) => p && `${xs(i)},${ys(p[lo])}`).filter(Boolean).reverse();
      if (top.length) svg.append(el("polygon", { points: [...top, ...bottom].join(" "), fill: COLOR.weight, opacity: 0.12 + k * 0.1 }));
    });
    const med = pcts.map((p, i) => p && `${xs(i)},${ys(p[4])}`).filter(Boolean);
    if (med.length) svg.append(el("polyline", { points: med.join(" "), fill: "none", stroke: COLOR.weight, "stroke-width": 1.4 }));
    svg.append(el("line", { x1: PAD.l, y1: ys(0), x2: PAD.l + w, y2: ys(0), stroke: "#e3e3e6" }));
    svg.append(el("line", { x1: xs(index), y1: PAD.t, x2: xs(index), y2: PAD.t + h, stroke: "#191919", "stroke-width": 1, "stroke-dasharray": "2 2" }));
    const t = el("text", { x: PAD.l, y: CH - 3, "font-size": 10, fill: "#949494" });
    t.textContent = scaled ? `epochs →  (±${short(m)})` : "epochs →";
    svg.append(t);
    return svg;
  }

  // ---------- drawing ----------

  function layerNames() {
    const snap = history[history.length - 1];
    return snap ? snap.layers.map(l => ({ name: l.name, activation: l.activation, members: l.members })) : [];
  }

  function draw() {
    grid.innerHTML = "";
    $(".th-left").textContent = left || "";
    const layers = layerNames();
    const snap = index >= 0 ? history[index] : null;
    slider.max = Math.max(0, history.length - 1);
    slider.value = Math.max(0, index);

    if (!snap || !layers.length) {
      grid.innerHTML = `<div class="th-empty">${payload.error || payload.ended || "waiting for the first epoch…"}</div>`;
      label.textContent = "";
      return;
    }
    // The first epoch is 1. After 300, the older ones are thinned: both counts differ.
    const number = s => (s.epoch ?? history.indexOf(s)) + 1;
    const latest = number(history[history.length - 1]);
    label.textContent = index === history.length - 1 ? `epoch ${latest}` : `epoch ${number(snap)} of ${latest} so far`;
    if (payload.error) label.textContent += ` · ${payload.error}`;

    const hasGrad = snap.layers.some(l => l.gradients);
    const acts = snap.layers.some(l => l.activations);

    // A neuron is dead or saturated on the rows looked at: the count says how many.
    const some = opts.n_inputs > opts.n_samples;
    const rows = `${some ? `${opts.n_samples.toLocaleString("en")} of ${opts.n_inputs.toLocaleString("en")}` : opts.n_samples.toLocaleString("en")} rows`;
    const on = some ? ` On all ${opts.n_inputs.toLocaleString("en")} rows there may be fewer: samples: :all looks at them.` : "";
    // The first one here is not always the first of the training: a cell run in the middle of it.
    const start = number(history[0]) === 1 ? "1st epoch" : `epoch ${number(history[0])}`;
    const columns = [`weights vs ${start}`, "weights over time"];
    if (hasGrad) columns.push("gradients");
    if (acts) columns.push(`activations (${rows})`);
    // The charts share the width, between 136 and 240 pixels each.
    const width = Math.min(1100, ctx.root.clientWidth || 760);
    // The names wrap at their dots: the column fits the longest part of them.
    const part = Math.max(...layers.flatMap(l => l.name.split(".").map(x => x.length)));
    const names = Math.round(Math.max(76, Math.min(130, 7.5 * (part + 1))));
    CW = Math.round(Math.max(136, Math.min(240, (width - names - 10 * columns.length - 8) / columns.length)));
    CH = Math.round(Math.max(84, Math.min(110, CW * 0.5)));
    grid.style.gridTemplateColumns = `${names}px repeat(${columns.length}, ${CW}px)`;
    grid.append(Object.assign(document.createElement("div"), { className: "th-head" }));
    columns.forEach(c => grid.append(Object.assign(document.createElement("div"), { className: "th-head", textContent: c })));

    layers.forEach(({ name, activation, members }) => {
      const current = layerOf(snap, name);
      const first = layerOf(history[0], name) || current;
      const head = document.createElement("div");
      head.className = "th-name";
      head.innerHTML = `${esc(name).replaceAll(".", ".<wbr>")}${activation ? `<small>${activation}</small>` : ""}${members > 1 ? `<small>${members} layers together</small>` : ""}`;
      grid.append(head);
      if (!current) {
        columns.forEach(() => grid.append(document.createElement("div")));
        return;
      }

      // Fixed scale per layer: the largest |weight| in the whole history, to compare epochs.
      let m = 0;
      for (const s of history) {
        const x = layerOf(s, name);
        if (x && real(x.weights.absmax)) m = Math.max(m, x.weights.absmax);
      }
      const scaled = m > 0;
      m = m || 1;

      const w = current.weights;
      // The change is per epoch, since the previous epoch the server saw.
      const ratio = w.change;

      grid.append(cell(
        histogram([
          { h: count(w.sample, -m, m), color: COLOR.weight },
          { h: count(first.weights.sample, -m, m), color: COLOR.start, outline: true },
        ], -m, m, scaled),
        `mean ${fmt(w.mean)}<br>sd ${fmt(w.sd)}<br>` +
        (ratio === null || ratio === undefined ? "&nbsp;" : `<span title="‖ΔW‖ / ‖W‖ per epoch, since the previous epoch summarized">change ${fmt(ratio)}</span>`)
      ));

      grid.append(cell(bandsOverTime(name, m, scaled), `${w.n.toLocaleString()} weights${w.sample.length < w.n ? ` <span title="${w.measured ? "histograms are drawn from 101 percentiles, measured where it trains" : `histograms use a sample of ${w.sample.length} values spread over all the units; the statistics use all of them`}">(sampled)</span>` : ""}`));

      if (hasGrad) {
        const g = current.gradients;
        if (g) {
          const gm = real(g.absmax) && g.absmax > 0 ? g.absmax : 1;
          const tiny = current.vanishing;
          grid.append(cell(
            histogram([{ h: count(g.sample, -gm, gm), color: COLOR.grad }], -gm, gm, real(g.absmax) && g.absmax > 0),
            `norm <span class="${tiny ? "th-bad" : ""}">${fmt(g.norm)}</span>` +
            (tiny ? ' <span class="th-bad">vanishing</span>' : "")
          ));
        } else grid.append(document.createElement("div"));
      }

      if (acts) {
        const act = current.activations;
        if (!act) { grid.append(document.createElement("div")); return; }
        const units = { length: act.units };
        const [a, b] = real(act.lo) && real(act.hi) ? [act.lo, act.hi] : [-1, 1], vs = act.sample;
        const { dead, saturated } = act;
        // Amber for a few; red above 25% of the layer.
        const cls = n => (n === 0 ? "" : n > 0.25 * units.length ? "th-bad" : "th-warn");
        const parts = [];
        // With NaN outputs there is no telling which units are dead: that is what is said.
        if (act.broken) parts.push(`outputs ${fmt(act.broken)}`);
        else {
          if (["relu", "relu6"].includes(activation))
            parts.push(`<span class="${cls(dead.length)}" title="zero on every one of the ${opts.n_samples} rows.${on} Units: ${dead.join(", ") || "none"}">dead ${dead.length}/${units.length}</span>`);
          if (saturated.length || ["tanh", "sigmoid", "softsign", "hard_tanh", "hard_sigmoid"].includes(activation))
            parts.push(`<span class="${cls(saturated.length)}" title="at the extremes in 95% of what it gives on the ${opts.n_samples} rows. Units: ${saturated.join(", ") || "none"}">saturated ${saturated.length}/${units.length}</span>`);
        }
        grid.append(cell(histogram([{ h: count(vs, a, b), color: COLOR.act }], a, b, real(act.lo) && real(act.hi)), parts.length ? `${parts.join(" · ")}<br><span title="how many rows of inputs: were looked at">on ${opts.n_samples.toLocaleString("en")} rows</span>` : "&nbsp;"));
      }
    });

    // inputs: given and no activations: say why.
    const together = snap.layers.some(l => l.members > 1);
    $(".th-note").textContent = !opts.asked || acts ? ""
      : snap.failed ? `No activations: ${snap.failed}.`
      : opts.none ? `No activations: ${opts.none}.`
      : together ? "No activations: they are of one layer at a time, and these are summarized together (group: false gives each its own)."
      : "";

    $(".th-legend").innerHTML =
      `<span><span class="th-swatch" style="background:${COLOR.weight}"></span>weights</span>
       <span><span class="th-swatch" style="border-top:2px dashed ${COLOR.start}"></span>weights after ${start === "1st epoch" ? "the 1st epoch" : start}</span>
       <span>bands: percentiles 0 to 100, 7 to 93, 16 to 84, 31 to 69 and median</span>
       ${hasGrad ? `<span><span class="th-swatch" style="background:${COLOR.grad}"></span>gradients</span>` : ""}
       ${acts ? `<span><span class="th-swatch" style="background:${COLOR.act}"></span>activations</span>` : ""}`;
  }

  function cell(svg, text) {
    const d = document.createElement("div");
    d.className = "th-cell";
    d.append(svg);
    const t = document.createElement("div");
    t.className = "th-txt";
    t.innerHTML = text;
    d.append(t);
    return d;
  }

  draw();
}
