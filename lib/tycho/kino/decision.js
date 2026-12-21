// Widget for Tycho.Kino.Decision: a large decision map of the network's output,
// with the data points on top, redrawn every epoch.

import { forward, plane, numbers, weightsFromTopology } from "./network.js";
import { pushThinned } from "./history.js";
import { sizeCanvas, mount, SERIES, series, esc, num, share, niceTicks, tickFormat } from "./ui.js";

const SIDE = 400;                          // plot area, in CSS px
const ML = 48, MR = 12, MT = 10, MB = 40;  // margins: left, right, top, bottom

// Where the network gives NaN.
const NOTHING = [226, 226, 230];

function hexRgb(h) {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function blend(color, a) {
  return color.map(v => Math.round(255 * (1 - a) + v * a));
}

export function init(ctx, payload) {
  const opts = payload.opts;
  const topo = opts.topology;
  const history = payload.history;
  history.forEach(numbers);
  let notes = payload; // nothing, left: what to say besides the map
  const X = opts.samples || [];
  const Y = opts.labels || [];

  const nIn = topo.input.units;
  const last = topo.layers[topo.layers.length - 1];
  const nOut = last.units;
  const binary = nOut === 1;
  const threshold = { sigmoid: 0.5, hard_sigmoid: 0.5, log_sigmoid: Math.log(0.5) }[last.activation] ?? 0;

  const nClasses = binary ? 2 : nOut;
  const classes = Array.from({ length: nClasses }, (_, k) =>
    esc((opts.classes && opts.classes[k]) ?? (binary ? String(k) : `class ${k}`)));
  const colors = classes.map((_, k) => hexRgb(series(k).color));

  const inputName = i => (opts.inputs && opts.inputs[i]) || `x${i + 1}`;
  const [ax, ay] = opts.axes;
  const N = opts.resolution;

  // Input ranges from the samples, with 5% slack.
  const ranges = Array.from({ length: nIn }, (_, i) => {
    if (!X.length) return [-1, 1];
    const col = X.map(r => r[i]);
    const mn = Math.min(...col), mx = Math.max(...col), f = (mx - mn) * 0.05 || 0.5;
    return [mn - f, mx + f];
  });
  // Inputs off the axes stay fixed: they start at the samples' mean.
  const fixed = Array.from({ length: nIn }, (_, i) =>
    X.length ? X.reduce((s, r) => s + r[i], 0) / X.length : 0);

  let index = history.length - 1;
  let live = true;
  let showPoints = true;
  let highlightErrors = true;

  const $ = mount(ctx, `
    <style>
      .td { max-width: ${SIDE + ML + MR + 250}px; }
      .td-top { display: flex; align-items: baseline; gap: 12px; margin-bottom: 6px; flex-wrap: wrap; }
      .td-title { font-weight: 600; font-size: 15px; }
      .td-info { color: #666666; font-variant-numeric: tabular-nums; }
      .td-body { display: flex; gap: 14px; align-items: flex-start; flex-wrap: wrap; }
      .td-body canvas { flex: none; }
      .td-side { display: flex; flex-direction: column; gap: 8px; flex: 1 1 160px; min-width: 150px; max-width: 230px; }
      .td-fixed input { width: 100%; }
      .td-legend div { display: flex; align-items: center; gap: 6px; margin: 2px 0; }
      .td-fixeds { max-height: 260px; overflow: auto; }
      .td-color { box-sizing: border-box; flex: none; width: 12px; height: 12px; border-radius: 3px; display: inline-block; }
      .td-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
      .td-epochs { flex: 1; min-width: 200px; }
      .td-fixed { display: flex; flex-direction: column; font-variant-numeric: tabular-nums; }
      .td-readout { color: #3d3d42; min-height: 2.6em; font-variant-numeric: tabular-nums; }
      .td-note { color: #949494; font-size: 12px; }
      .td-said { color: #666666; font-size: 12px; margin: -2px 0 8px; line-height: 1.45; }
      .td-said:empty { display: none; }
      canvas { display: block; cursor: crosshair; }
    </style>
    <div class="td">
      <div class="td-top">
        <span class="td-title">Decision</span>
        <span class="td-info td-epoch"></span>
        <span class="td-info td-accuracy"></span>
      </div>
      <div class="td-said"></div>
      <div class="td-body">
        <canvas></canvas>
        <div class="td-side">
          <div class="td-legend"></div>
          <label><input type="checkbox" class="td-points" checked> show samples</label>
          <label><input type="checkbox" class="td-errors" checked> highlight errors</label>
          <div class="td-fixeds"></div>
          <div class="td-readout">hover over the map</div>
          <div class="td-note"></div>
        </div>
      </div>
      <div class="td-row">
        <span>epoch</span>
        <input type="range" class="td-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="td-live" checked> live</label>
      </div>
    </div>`);
  const canvas = $("canvas");
  const width = ML + SIDE + MR, height = MT + SIDE + MB;
  const c2d = sizeCanvas(canvas, width, height);

  const epochSlider = $(".td-epochs"), liveBox = $(".td-live");
  const epochLabel = $(".td-epoch"), accLabel = $(".td-accuracy"), readout = $(".td-readout");

  const swatch = k => (series(k).hollow ? `background:white;border:3px solid ${series(k).color}` : `background:${series(k).color}`);
  $(".td-legend").innerHTML = classes.map((c, k) =>
    `<div><span class="td-color" style="${swatch(k)}"></span>${c}</div>`).join("") +
    `<div><span class="td-color" style="background:white;border:2px solid #191919"></span>network error</div>`;
  const tips = [];
  if (nClasses > SERIES.length)
    tips.push("From the ninth class on the colors come back, with rings for samples: hover over the map for the name.");

  if (nIn > 2) {
    tips.push(
      `Map over ${inputName(ax)} × ${inputName(ay)}; the other inputs come from the controls. ` +
      `Each sample is right or wrong with its own values on those.`);
    const box = $(".td-fixeds");
    for (let i = 0; i < nIn; i++) {
      if (i === ax || i === ay) continue;
      const [a, b] = ranges[i];
      const w = document.createElement("label");
      w.className = "td-fixed";
      w.innerHTML = `<span>${esc(inputName(i))}: <b></b></span><input type="range" min="${a}" max="${b}" step="${(b - a) / 200}">`;
      const input = w.querySelector("input"), value = w.querySelector("b");
      input.value = fixed[i];
      value.textContent = num(fixed[i]);
      input.addEventListener("input", () => {
        fixed[i] = Number(input.value);
        value.textContent = num(fixed[i]);
        gridCache = null;
        draw();
      });
      box.append(w);
    }
  }
  $(".td-note").textContent = tips.join(" ");

  $(".td-points").addEventListener("change", e => { showPoints = e.target.checked; draw(); });
  $(".td-errors").addEventListener("change", e => { highlightErrors = e.target.checked; draw(); });

  epochSlider.addEventListener("input", () => {
    index = Number(epochSlider.value);
    live = index === history.length - 1;
    liveBox.checked = live;
    gridCache = null;
    draw();
  });
  liveBox.addEventListener("change", () => {
    live = liveBox.checked;
    if (live) { index = history.length - 1; gridCache = null; draw(); }
  });

  // Draw in a setTimeout: an event that arrives while init is still running finds
  // everything defined, and a burst of events becomes one draw.
  let scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; gridCache = null; draw(); }, 30);
  }
  // The epoch shown stays the one shown, or the first after it when it was thinned away.
  ctx.handleEvent("snapshot", snap => {
    const shown = history[index];
    pushThinned(history, numbers(snap), snap.max);
    if (live || !shown) index = history.length - 1;
    else {
      const at = history.indexOf(shown);
      index = at >= 0 ? at : Math.max(0, history.findIndex(s => s.epoch >= shown.epoch));
    }
    schedule();
  });
  // Another training, or the same one again from an epoch (`before`): what it had until
  // there stays.
  ctx.handleEvent("reset", r => {
    const shown = history[index];
    const kept = history.filter(s => r.before != null && s.epoch != null && s.epoch < r.before);
    history.splice(0, history.length, ...kept);
    if (live || !kept.includes(shown)) { index = history.length - 1; live = liveBox.checked = true; }
    else index = history.indexOf(shown);
    notes = r;
    schedule();
  });
  ctx.handleEvent("notes", n => { notes = n; schedule(); });
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { notes = { ...notes, ended: text }; schedule(); });

  // ---------- math ----------

  const predict = (weights, x) => read(forward(weights, topo.layers, x).pop());

  // The class an output says, -1 for one with NaN.
  function read(out) {
    if (out.some(Number.isNaN)) return { cls: -1, scores: new Array(nClasses).fill(NaN), output: out };
    if (binary) {
      const p = out[0];
      return { cls: p >= threshold ? 1 : 0, scores: [threshold - p, p - threshold], output: out };
    }
    let m = 0;
    out.forEach((v, k) => { if (v > out[m]) m = k; });
    return { cls: m, scores: out, output: out };
  }

  // Confidence in [0, 1], to paint the background.
  function confidence(r) {
    if (r.cls < 0) return 0;
    if (binary) {
      const p = r.output[0];
      return threshold === 0.5 ? Math.min(1, Math.abs(p - 0.5) * 2) : Math.min(1, Math.abs(p - threshold) / 3);
    }
    const s = r.output;
    if (last.activation === "softmax") return Math.max(0, (Math.max(...s) - 1 / nOut) / (1 - 1 / nOut));
    const sorted = [...s].sort((a, b) => b - a);
    // Two infinite ones are a tie.
    return sorted[0] === sorted[1] ? 0 : Math.min(1, (sorted[0] - sorted[1]) / 3);
  }

  const px = v => ML + ((v - ranges[ax][0]) / (ranges[ax][1] - ranges[ax][0])) * SIDE;
  const py = v => MT + SIDE - ((v - ranges[ay][0]) / (ranges[ay][1] - ranges[ay][0])) * SIDE;
  const dx = p => ranges[ax][0] + ((p - ML) / SIDE) * (ranges[ax][1] - ranges[ax][0]);
  const dy = p => ranges[ay][0] + ((MT + SIDE - p) / SIDE) * (ranges[ay][1] - ranges[ay][0]);

  const gridX = ix => ranges[ax][0] + ((ix + 0.5) / N) * (ranges[ax][1] - ranges[ax][0]);
  const gridY = iy => ranges[ay][1] - ((iy + 0.5) / N) * (ranges[ay][1] - ranges[ay][0]);

  let gridCache = null;

  function computeGrid(weights) {
    if (gridCache) return gridCache;
    const at = plane(weights, topo.layers, fixed, ax, ay);
    const cls = new Int16Array(N * N);
    const conf = new Float32Array(N * N);
    // For each class, margin = its score − the best of the others: the boundary is where it crosses zero.
    const margins = Array.from({ length: nClasses }, () => new Float32Array(N * N));
    for (let iy = 0; iy < N; iy++) {
      for (let ix = 0; ix < N; ix++) {
        const r = read(at(gridX(ix), gridY(iy)));
        const p = iy * N + ix;
        cls[p] = r.cls;
        conf[p] = confidence(r);
        for (let k = 0; k < nClasses; k++) {
          let bestOther = -Infinity;
          for (let j = 0; j < nClasses; j++) if (j !== k) bestOther = Math.max(bestOther, r.scores[j]);
          margins[k][p] = r.scores[k] - bestOther;
        }
      }
    }
    // A sample the network gives NaN for is neither right nor wrong.
    let right = 0, said = 0;
    const wrong = new Uint8Array(X.length);
    X.forEach((x, i) => {
      const c = predict(weights, x).cls;
      if (c >= 0) said++;
      if (c === Y[i]) right++; else if (c >= 0) wrong[i] = 1;
    });
    const lost = cls.reduce((s, c) => s + (c < 0), 0) / (N * N);
    gridCache = { cls, conf, margins, wrong, right, said, lost };
    return gridCache;
  }

  // ---------- drawing ----------

  function draw() {
    const snap = index >= 0 ? history[index] : null;
    const weights = weightsFromTopology(topo, snap);
    c2d.clearRect(0, 0, width, height);
    epochSlider.max = Math.max(0, history.length - 1);
    epochSlider.value = Math.max(0, index);

    const rows = [
      opts.rows - opts.lost > X.length ? `${X.length} of the ${opts.rows} rows are drawn, evenly spaced (samples: says how many).` : "",
      opts.lost ? `${opts.lost} of the ${opts.rows} rows ${opts.lost === 1 ? "is" : "are"} left out, with a NaN or an infinite among the inputs.` : "",
    ];
    const say = more => ($(".td-said").textContent = [...rows, more, notes.nothing, notes.left].filter(Boolean).join(" "));

    if (!snap || weights.some(p => !p)) {
      say("");
      readout.textContent = "";
      epochLabel.textContent = notes.nothing ? "" : notes.ended || "waiting for training…";
      accLabel.textContent = "";
      c2d.fillStyle = "#f7f7f8";
      c2d.fillRect(ML, MT, SIDE, SIDE);
      axesAndTicks();
      if (showPoints) points(null);
      return;
    }

    if (!readout.textContent) readout.textContent = "hover over the map";
    const g = computeGrid(weights);
    // The first epoch is 1.
    epochLabel.textContent = `epoch ${(snap.epoch ?? index) + 1}${history.length > 1 ? ` · ${index + 1} of ${history.length}` : ""}`;
    accLabel.textContent = g.said ? `· accuracy on samples ${share(g.right / g.said, 1)} (${g.right}/${g.said})` : "";
    say(g.lost === 1
      ? "The network gives NaN everywhere at this epoch: did the training diverge?"
      : g.lost ? `The network gives NaN over ${share(g.lost)} of the map, in gray.` : "");

    // Background: color of the chosen class, stronger the higher the confidence.
    const img = c2d.createImageData(N, N);
    for (let p = 0; p < N * N; p++) {
      const [r, gg, b] = g.cls[p] < 0 ? NOTHING : blend(colors[g.cls[p]], 0.12 + 0.5 * g.conf[p]);
      img.data[4 * p] = r; img.data[4 * p + 1] = gg; img.data[4 * p + 2] = b; img.data[4 * p + 3] = 255;
    }
    const off = document.createElement("canvas");
    off.width = off.height = N;
    off.getContext("2d").putImageData(img, 0, 0);
    c2d.imageSmoothingEnabled = true;
    c2d.drawImage(off, ML, MT, SIDE, SIDE);

    boundary(g.margins);
    axesAndTicks();
    if (showPoints) points(g.wrong);
  }

  // Smooth boundary: marching squares at the zero of each margin.
  function boundary(margins) {
    const cell = SIDE / N;
    const cx = ix => ML + (ix + 0.5) * cell;
    const cy = iy => MT + (iy + 0.5) * cell;
    c2d.strokeStyle = "rgba(25, 25, 25, 0.75)";
    c2d.lineWidth = 1.6;
    c2d.lineJoin = "round";
    c2d.beginPath();
    const cut = (a, b) => a / (a - b);
    for (const m of (binary ? [margins[1]] : margins)) {
      for (let iy = 0; iy < N - 1; iy++) {
        for (let ix = 0; ix < N - 1; ix++) {
          const tl = m[iy * N + ix], tr = m[iy * N + ix + 1];
          const bl = m[(iy + 1) * N + ix], br = m[(iy + 1) * N + ix + 1];
          if (Number.isNaN(tl + tr + bl + br) && [tl, tr, bl, br].some(Number.isNaN)) continue;
          const pts = [];
          if ((tl > 0) !== (tr > 0)) pts.push([cx(ix) + cut(tl, tr) * cell, cy(iy)]);
          if ((tr > 0) !== (br > 0)) pts.push([cx(ix + 1), cy(iy) + cut(tr, br) * cell]);
          if ((bl > 0) !== (br > 0)) pts.push([cx(ix) + cut(bl, br) * cell, cy(iy + 1)]);
          if ((tl > 0) !== (bl > 0)) pts.push([cx(ix), cy(iy) + cut(tl, bl) * cell]);
          for (let k = 0; k + 1 < pts.length; k += 2) {
            // Between two infinite ones there is no place to cut.
            if (![...pts[k], ...pts[k + 1]].every(Number.isFinite)) continue;
            c2d.moveTo(pts[k][0], pts[k][1]);
            c2d.lineTo(pts[k + 1][0], pts[k + 1][1]);
          }
        }
      }
    }
    c2d.stroke();
  }

  function axesAndTicks() {
    c2d.strokeStyle = "#d2d2d7";
    c2d.lineWidth = 1;
    c2d.strokeRect(ML + 0.5, MT + 0.5, SIDE - 1, SIDE - 1);
    c2d.fillStyle = "#666666";
    c2d.font = "11px Inter, system-ui, sans-serif";
    const ticks = (a, b) => niceTicks(a, b, 5);
    c2d.textAlign = "center"; c2d.textBaseline = "top";
    const tx = ticks(...ranges[ax]), fx = tickFormat(tx);
    for (const v of tx) c2d.fillText(fx(v), px(v), MT + SIDE + 4);
    c2d.textAlign = "right"; c2d.textBaseline = "middle";
    const ty = ticks(...ranges[ay]), fy = tickFormat(ty);
    for (const v of ty) c2d.fillText(fy(v), ML - 4, py(v));
    c2d.fillStyle = "#3d3d42";
    c2d.font = "12px Inter, system-ui, sans-serif";
    c2d.textAlign = "center"; c2d.textBaseline = "bottom";
    c2d.fillText(inputName(ax), ML + SIDE / 2, height - 2);
    c2d.save();
    c2d.translate(11, MT + SIDE / 2);
    c2d.rotate(-Math.PI / 2);
    c2d.textBaseline = "top";
    c2d.fillText(inputName(ay), 0, -8);
    c2d.restore();
  }

  function points(wrong) {
    const r = X.length > 600 ? 2.2 : 3.2;
    X.forEach((x, i) => {
      const { color, hollow } = series(Y[i]);
      const missed = wrong && highlightErrors && wrong[i];
      c2d.beginPath();
      c2d.arc(px(x[ax]), py(x[ay]), missed ? r + 1.5 : r, 0, 2 * Math.PI);
      c2d.fillStyle = color;
      c2d.fill();
      c2d.lineWidth = missed ? 2 : 0.8;
      c2d.strokeStyle = missed ? "#191919" : "white";
      c2d.stroke();
      if (!hollow) return;
      c2d.beginPath();
      c2d.arc(px(x[ax]), py(x[ay]), r / 2, 0, 2 * Math.PI);
      c2d.fillStyle = "white";
      c2d.fill();
    });
  }

  // Readout under the mouse: what the network says at that point.
  canvas.addEventListener("mousemove", e => {
    const b = canvas.getBoundingClientRect();
    const mx = e.clientX - b.left, my = e.clientY - b.top;
    if (mx < ML || mx > ML + SIDE || my < MT || my > MT + SIDE) { readout.textContent = "hover over the map"; return; }
    const snap = index >= 0 ? history[index] : null;
    const weights = weightsFromTopology(topo, snap);
    if (!snap || weights.some(p => !p)) return;
    const x = fixed.slice();
    x[ax] = dx(mx); x[ay] = dy(my);
    const r = predict(weights, x);
    const values = binary
      ? `output ${num(r.output[0])}`
      : r.output.map((v, k) => `${classes[k]} ${Number.isFinite(v) ? v.toFixed(2) : num(v)}`).join(" · ");
    readout.innerHTML = `${esc(inputName(ax))} ${num(x[ax])}, ${esc(inputName(ay))} ${num(x[ay])}<br>` +
      (r.cls < 0 ? "the network gives NaN here" : `<b>${classes[r.cls]}</b> · ${values}`);
  });
  canvas.addEventListener("mouseleave", () => (readout.textContent = "hover over the map"));

  draw();
}
