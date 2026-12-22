// Widget for Tycho.Kino.GradientFlow: a heatmap of layers (rows, input side at the
// top) by epochs (columns), colored by the log of the gradient norm or of the relative
// weight update.

import { heat } from "./image.js";
import { sizeCanvas, esc, mount, num, niceStep, FONT_FAMILY } from "./ui.js";
import { put } from "./history.js";

// The colors cover this many powers of ten at the least: what Tycho.Health takes as too far
// below the largest. A healthy network, within a factor of 10, does not look like a fading one.
const DECADES = 4;
// Below this share of its size in an epoch, a layer is taken as no longer changing (as
// Tycho.Health does).
const STILL = 1e-6;
const COLOR = { zero: "#d5d5da", broken: "#f2f2f4", cross: "#d23637", brokenThin: "#e58a86", frozen: "#8a8a90", warn: "#a86500" };

const MEASURES = {
  gradient: {
    label: "Gradient norm",
    tip: "‖∂loss/∂W‖",
    note: "The norm of each layer's loss gradient on the fixed sample. Rows that fade toward the top are vanishing gradients: those layers barely learn. Rows that get darker epoch after epoch are exploding.",
    byName: "The norm of each layer's loss gradient on the fixed sample. Rows far lighter than the rest are vanishing gradients: those layers barely learn. Rows that get darker epoch after epoch are exploding.",
    measured: "The norm of each layer's gradient as the optimizer took it (after any clipping): the root mean square over the steps measured in the epoch. Rows that fade toward the top are vanishing gradients: those layers barely learn. Rows that get darker epoch after epoch are exploding.",
    empty: "No gradients in this training: give gradients: {x, y} to Tycho.Axon.attach/2, or model= to run.start in Python. The update ratio needs none.",
  },
  update: {
    label: "Update ratio",
    tip: "‖ΔW‖ / ‖W‖",
    note: "How much each layer's weights changed in the epoch, relative to their size (averaged over the epochs in between when the widget skipped some to keep up with the training). A row far lighter than the rest is a layer that stopped learning; a row far darker is being thrown around.",
    empty: "The update ratio needs the weights of two epochs (or those the training starts with).",
  },
};

// Without the model (or with one its recording could not map), nothing says which layer is first.
const BY_NAME = " The rows are in the order of their names, which need not be from the input to the output: the model was not given, or its recording has no map of it.";

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tf [hidden] { display: none !important; }
      .tf-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tf-title { font-weight: 600; font-size: 15px; }
      .tf-status { color: #666666; }
      .tf-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 8px 0 6px; }
      .tf-stage { position: relative; }
      .tf-stage canvas { display: block; }
      .tf-tip { display: none; line-height: 1.5; }
      .tf-empty { color: #666666; padding: 40px 16px; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .tf-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .tf-keys { display: flex; gap: 14px; flex-wrap: wrap; color: #666666; font-size: 12px; margin-top: 4px; }
      .tf-keys span { display: inline-flex; align-items: center; gap: 5px; }
      .tf-marks { color: ${COLOR.warn}; margin-top: 6px; max-width: 760px; line-height: 1.45; }
      .tf-note, .tf-left { color: #666666; font-size: 12px; margin-top: 6px; line-height: 1.45; max-width: 760px; }
    </style>
    <div class="tf">
      <div class="tf-top"><span class="tf-title">Gradient flow</span><span class="tf-status"></span></div>
      <div class="tf-tools">
        <span class="tf-seg tv-seg">${Object.entries(MEASURES).map(([k, m]) => `<button data-m="${k}">${m.label}</button>`).join("")}</span>
      </div>
      <div class="tf-error" hidden></div>
      <div class="tf-stage"><canvas></canvas><div class="tf-tip tv-tip"></div></div>
      <div class="tf-keys"></div>
      <div class="tf-marks"></div>
      <div class="tf-empty" hidden></div>
      <div class="tf-note"></div>
      <div class="tf-left"></div>
    </div>`);
  const canvas = $("canvas");
  const tip = $(".tf-tip");
  let { rows, columns, nothing, error, left, ended } = state;
  let byName = state.by_name, measured = state.measured;
  let measure = null; // chosen by the user; null follows the data
  let layout = null;
  let pending = false;
  let width = 0;

  ctx.root.querySelectorAll(".tf-seg button").forEach(b =>
    b.addEventListener("click", () => { measure = b.dataset.m; draw(); }));

  canvas.addEventListener("mousemove", e => hover(e));
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; });

  const has = m => columns.some(c => c[m] && c[m].some(v => v != null));
  const current = () => measure || (has("gradient") || !has("update") ? "gradient" : "update");
  // The first epoch is 1.
  const number = c => (c.epoch ?? columns.indexOf(c)) + 1;

  function schedule() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  function draw() {
    const m = current();
    ctx.root.querySelectorAll(".tf-seg button").forEach(b => {
      b.classList.toggle("on", b.dataset.m === m);
      b.disabled = !has(b.dataset.m) && b.dataset.m !== m;
    });
    const drawn = rows.length > 0 && columns.length > 0;
    $(".tf-error").hidden = !error;
    $(".tf-error").textContent = error || "";
    $(".tf-left").textContent = left || "";
    $(".tf-status").textContent = drawn ? status() : nothing || error || ended ? "" : "waiting for training…";
    $(".tf-note").textContent = !drawn ? "" : byName ? (MEASURES[m].byName || MEASURES[m].note) + BY_NAME : (measured && MEASURES[m].measured) || MEASURES[m].note;
    tip.style.display = "none";
    width = ctx.root.clientWidth;

    const shown = drawn && has(m);
    $(".tf-stage").hidden = !shown;
    $(".tf-keys").hidden = !shown;
    $(".tf-marks").textContent = shown ? marks(m) : "";
    $(".tf-empty").hidden = shown || (!drawn && !!error);
    if (!shown) {
      $(".tf-empty").textContent = drawn ? MEASURES[m].empty : nothing || ended || "Waiting for the first epoch…";
      layout = null;
      return;
    }
    render(m);
  }

  function status() {
    const latest = number(columns[columns.length - 1]), n = columns.length;
    const what = rows.some(r => r.members > 1) ? "rows (blocks of layers)" : rows.length === 1 ? "layer" : "layers";
    // Some are skipped to keep up with a fast training, and thinned in a very long one.
    const of = n < latest ? `${n} of ${latest} epochs` : `${n} epoch${n === 1 ? "" : "s"}`;
    return `${rows.length} ${what} · ${of}`;
  }

  // The rows to worry about at the last epoch with values, in words.
  function low(m, c, i) {
    if (rows[i].frozen || !c || !c[m]) return 0;
    if (m === "gradient") return (c.vanishing || [])[i] || 0;
    return typeof c.update[i] === "number" && c.update[i] < STILL ? rows[i].members : 0;
  }

  function lastColumn(m) {
    for (let j = columns.length - 1; j >= 0; j--) if (columns[j][m] && columns[j][m].some(v => v != null)) return columns[j];
    return null;
  }

  function marks(m) {
    const c = lastColumn(m);
    const names = rows.flatMap((r, i) => {
      const n = low(m, c, i);
      return n === 0 ? [] : [n < r.members ? `${r.name} (${n} of its ${r.members} layers)` : label(r)];
    });
    if (!names.length) return "";
    const some = names.slice(0, 6).join(", ") + (names.length > 6 ? ` and ${names.length - 6} more` : "");
    return m === "gradient"
      ? `Vanishing at epoch ${number(c)}: ${some}. The gradient is practically zero, or over 10,000 times below that of the layer that gets the most.`
      : `Not changing at epoch ${number(c)}: ${some}. Less than a millionth of their size in the epoch.`;
  }

  // Which column each pixel shows: one each while they fit at two pixels or more, and past
  // that some for each: the last of them (of the first ones the first), unless one is not
  // finite.
  function cells(m, plotW) {
    const n = columns.length, most = Math.floor(plotW / 2);
    if (n <= most) return columns;
    const out = [];
    for (let k = 0; k < most; k++) {
      const group = columns.slice(Math.floor((k * n) / most), Math.floor(((k + 1) * n) / most));
      out.push(group.find(c => (c[m] || []).includes("nan")) || group[k === 0 ? 0 : group.length - 1]);
    }
    return out;
  }

  function render(m) {
    const font = `12px ${FONT_FAMILY}`;
    const g0 = canvas.getContext("2d");
    g0.font = font;
    const labelW = Math.ceil(Math.min(220, Math.max(60, ...rows.map(r => g0.measureText(label(r)).width))) + 12);
    const legendW = 70;
    const total = Math.max(320, Math.min(1000, (width || 760) - 4));
    const plotMax = Math.max(120, total - labelW - legendW - 10);
    const shown = cells(m, plotMax), n = shown.length;
    const cellW = Math.min(72, plotMax / n);
    const cellH = rows.length > 24 ? 13 : rows.length > 8 ? 20 : 30;
    const top = 6, plotH = rows.length * cellH, plotW = Math.round(n * cellW);
    const at = j => labelW + Math.round(j * cellW);
    const height = top + plotH + 22;

    // The color scale: log10 over the finite, positive values.
    let lo = Infinity, hi = -Infinity;
    for (const c of columns) for (const v of c[m] || []) {
      if (typeof v === "number" && v > 0) { const l = Math.log10(v); if (l < lo) lo = l; if (l > hi) hi = l; }
    }
    const scaled = isFinite(lo);
    lo = Math.min(lo, hi - DECADES);
    const t = v => (Math.log10(v) - lo) / (hi - lo);

    const g = sizeCanvas(canvas, labelW + plotW + 10 + legendW, height);
    g.clearRect(0, 0, canvas.width, height);
    g.font = cellH < 14 ? `10px ${FONT_FAMILY}` : font;
    g.textBaseline = "middle";

    const last = lastColumn(m);
    rows.forEach((r, i) => {
      g.fillStyle = r.frozen ? COLOR.frozen : last[m][i] === "nan" ? COLOR.cross : low(m, last, i) ? COLOR.warn : "#3d3d42";
      g.textAlign = "right";
      g.fillText(clip(g, label(r), labelW - 12), labelW - 8, top + (i + 0.5) * cellH);
    });

    const found = { zero: false, nan: false, none: false };
    shown.forEach((c, j) => {
      const x = at(j), w = at(j + 1) - x;
      rows.forEach((_, i) => {
        const kind = cell(g, x, top + i * cellH, w, cellH, c[m] ? c[m][i] : null, t);
        if (kind) found[kind] = true;
      });
    });
    // A hairline of the surface between the cells, so each one reads as one value.
    g.strokeStyle = "white"; g.lineWidth = 1;
    g.beginPath();
    for (let i = 1; i < rows.length; i++) { const y = top + i * cellH + 0.5; g.moveTo(labelW, y); g.lineTo(labelW + plotW, y); }
    if (cellW >= 10) for (let j = 1; j < n; j++) { const x = at(j) + 0.5; g.moveTo(x, top); g.lineTo(x, top + plotH); }
    g.stroke();

    epochs(g, shown, at, labelW, cellW, top + plotH + 4);
    if (scaled) ramp(g, labelW + plotW + 18, top, Math.max(60, plotH), lo, hi);
    keys(found);
    layout = { m, shown, at, labelW, plotW, cellW, cellH, top };
  }

  // One value, as a color; what is no value on the scale has a look of its own, named here.
  function cell(g, x, y, w, h, v, t) {
    if (typeof v === "number" && v > 0) {
      const [R, G, B] = heat(t(v));
      g.fillStyle = `rgb(${R},${G},${B})`;
      g.fillRect(x, y, w, h);
      return null;
    }
    if (v === "nan") {
      g.fillStyle = w < 8 ? COLOR.brokenThin : COLOR.broken;
      g.fillRect(x, y, w, h);
      if (w >= 8) {
        g.strokeStyle = COLOR.cross; g.lineWidth = 1.2;
        g.beginPath(); g.moveTo(x + 1, y + 1); g.lineTo(x + w - 1, y + h - 1);
        g.moveTo(x + w - 1, y + 1); g.lineTo(x + 1, y + h - 1); g.stroke();
      }
      return "nan";
    }
    if (v === 0) { g.fillStyle = COLOR.zero; g.fillRect(x, y, w, h); return "zero"; }
    g.strokeStyle = COLOR.zero; g.lineWidth = 1;
    if (w >= 8) g.strokeRect(x + 1.5, y + 1.5, w - 3, h - 3);
    return "none";
  }

  // Epochs on round numbers, and the first, at least 40 pixels apart.
  function epochs(g, shown, at, labelW, cellW, y) {
    g.font = `12px ${FONT_FAMILY}`;
    g.fillStyle = "#666666"; g.textAlign = "center"; g.textBaseline = "top";
    const first = number(shown[0]), span = number(shown[shown.length - 1]) - first;
    const step = Math.max(1, Math.ceil(niceStep(0, span, Math.max(1, Math.floor((shown.length * cellW) / 46)))));
    let before = -Infinity, k = -1;
    shown.forEach((c, j) => {
      const e = number(c), x = (at(j) + at(j + 1)) / 2, round = Math.floor(e / step);
      if ((j === 0 || round > k) && x - before >= Math.min(40, cellW)) {
        // Where a cell stands for some epochs, the round one is among them.
        g.fillText(String(j > 0 && shown.length < columns.length ? round * step : e), x, y);
        before = x;
      }
      k = Math.max(k, round);
    });
    g.textAlign = "right";
    g.fillText("epoch", labelW - 12, y);
  }

  // Legend: the ramp with powers of ten.
  function ramp(g, x, top, h, lo, hi) {
    for (let k = 0; k < h; k++) {
      const [R, G, B] = heat(1 - k / h);
      g.fillStyle = `rgb(${R},${G},${B})`; g.fillRect(x, top + k, 12, 1);
    }
    g.fillStyle = "#666666"; g.textBaseline = "middle"; g.textAlign = "left";
    const step = Math.max(1, Math.ceil((hi - lo) / Math.max(2, Math.min(6, h / 18))));
    for (let p = Math.ceil(lo); p <= hi; p += step) {
      g.fillText(p >= -3 && p <= 3 ? String(+(10 ** p).toPrecision(1)) : `1e${p}`, x + 16, top + (1 - (p - lo) / (hi - lo)) * h);
    }
  }

  function keys(found) {
    const box = $(".tf-keys");
    box.replaceChildren();
    for (const [kind, v, text] of [["zero", 0, "exactly zero"], ["nan", "nan", "NaN or infinite"], ["none", null, "no value"]]) {
      if (!found[kind]) continue;
      const item = document.createElement("span"), c = document.createElement("canvas");
      cell(sizeCanvas(c, 16, 12), 0, 0, 16, 12, v);
      item.append(c, text);
      box.append(item);
    }
  }

  function hover(e) {
    if (!layout) return;
    const { m, shown, at, labelW, plotW, cellW, cellH, top } = layout;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const i = Math.floor((y - top) / cellH);
    if (x < labelW || x >= labelW + plotW || i < 0 || i >= rows.length) { tip.style.display = "none"; return; }
    let j = Math.min(shown.length - 1, Math.floor((x - labelW) / cellW));
    if (x < at(j)) j--; else if (x >= at(j + 1)) j++;
    const c = shown[j], r = rows[i], v = c[m] ? c[m][i] : null;
    let text = v === "nan" ? "NaN or infinite" : typeof v === "number" ? `${MEASURES[m].tip} = ${num(v)}` : "no value";
    const first = columns.find(col => col[m] && typeof col[m][i] === "number" && col[m][i] > 0);
    if (typeof v === "number" && first && number(first) < number(c)) text += ` · ${num(v / first[m][i])}× epoch ${number(first)}`;
    const n = low(m, c, i);
    if (n) text += m === "update" ? " · not changing" : n < r.members ? ` · vanishing in ${n} of its ${r.members} layers` : " · vanishing";
    tip.innerHTML = `<b>${esc(r.name)}</b>${r.members > 1 ? ` (${r.members} layers)` : ""}${r.frozen ? " (frozen)" : ""} · epoch ${number(c)}<br>${esc(text)}`;
    tip.style.display = "block";
    tip.style.left = Math.max(0, Math.min(x + 14, canvas.clientWidth - tip.offsetWidth - 4)) + "px";
    tip.style.top = y + 14 + "px";
  }

  const label = r => `${r.name}${r.members > 1 ? ` (${r.members})` : ""}${r.frozen ? " (frozen)" : ""}`;

  function clip(g, text, w) {
    if (g.measureText(text).width <= w) return text;
    while (text.length > 1 && g.measureText("…" + text).width > w) text = text.slice(1);
    return "…" + text;
  }

  draw();

  new ResizeObserver(() => {
    const w = ctx.root.clientWidth;
    if (w && Math.abs(w - width) > 2) draw();
  }).observe(ctx.root);

  ctx.handleEvent("reset", next => { ({ rows, columns, nothing, error, left, ended, measured, by_name: byName } = next); draw(); });
  ctx.handleEvent("column", c => { put(columns, c); error = null; schedule(); });
  ctx.handleEvent("nothing", text => { nothing = text; draw(); });
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { ended = text; draw(); });
  ctx.handleEvent("left", text => { left = text; draw(); });
  ctx.handleEvent("error", text => { error = text; draw(); });
}
