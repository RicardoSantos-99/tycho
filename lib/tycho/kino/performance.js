// Widget for Tycho.Kino.Performance: where the time of the training goes.
import { sizeCanvas, esc, LEVEL, mount, niceTicks, niceDomain, tickFormat } from "./ui.js";

const PARTS = [
  ["compute", "steps (compute)", "#257de0"],
  ["data", "between steps (data)", "#f2a600"],
  ["overhead", "Tycho events", "#6a4ce2"],
  ["widgets", "wait for the widgets", "#e0533d"],
  ["rest", "after the last step", "#17a2b8"],
  ["validation", "validation", "#00b894"],
  ["gradients", "gradients", "#ee7fac"],
  ["params", "copying weights", "#949494"],
];

function dur(s) {
  if (s === null || s === undefined) return "-";
  if (s >= 100) return `${Math.round(s)} s`;
  if (s >= 1) return `${s.toFixed(1)} s`;
  if (s >= 0.1) return `${Math.round(s * 1000)} ms`;
  if (s >= 0.001) return `${(s * 1000).toFixed(1)} ms`;
  return `${(s * 1e6).toFixed(0)} µs`;
}

function num(v) {
  if (v === null || v === undefined) return "-";
  if (v >= 1000) return Math.round(v).toLocaleString();
  if (v >= 10) return v.toFixed(0);
  return v.toFixed(1);
}

const mb = b => (b === null || b === undefined ? "-" : `${(b / 1048576).toFixed(0)} MB`);

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tp2 [hidden] { display: none !important; }
      .tp2-top { display: flex; align-items: baseline; gap: 10px; margin-bottom: 8px; }
      .tp2-title { font-weight: 600; font-size: 15px; }
      .tp2-sum { color: #666666; }
      .tp2-tiles { display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
      .tp2-tile { border: 1px solid #e3e3e6; border-radius: 8px; padding: 6px 12px; min-width: 96px; }
      .tp2-tile b { display: block; font-size: 18px; font-variant-numeric: tabular-nums; }
      .tp2-tile span { color: #666666; font-size: 12px; }
      .tp2-bar { display: flex; height: 22px; border-radius: 5px; overflow: hidden; margin: 4px 0 6px; max-width: 760px; background: #f2f2f4; }
      .tp2-bar div { height: 100%; }
      .tp2-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: #3d3d42; max-width: 760px; }
      .tp2-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
      .tp2-h { font-weight: 600; margin: 14px 0 4px; }
      .tp2-note { color: #666666; font-size: 12px; max-width: 760px; }
      .tp2-f { border-left: 4px solid; border-radius: 6px; padding: 7px 12px; margin: 8px 0 0; max-width: 760px; }
      .tp2-f-head { display: flex; gap: 8px; align-items: baseline; }
      .tp2-badge { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
      .tp2-hint { margin-top: 2px; color: #55555c; }
      .tp2-hint::before { content: "→ "; }
      .tp2 table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .tp2 th { text-align: right; font-weight: 600; color: #666666; font-size: 12px; padding: 3px 0 3px 14px; border-bottom: 1px solid #e3e3e6; }
      .tp2 th:first-child, .tp2 td:first-child { text-align: left; padding-left: 0; }
      .tp2 td { text-align: right; padding: 2px 0 2px 14px; border-bottom: 1px solid #f2f2f4; }
      .tp2 canvas { display: block; }
    </style>
    <div class="tp2">
      <div class="tp2-top"><span class="tp2-title">Performance</span><span class="tp2-sum"></span></div>
      <div class="tp2-body"></div>
    </div>`);
  let s = state;

  function draw() {
    const m = s.summary;
    if (!m.shares) {
      $(".tp2-sum").textContent = s.untimed ? "no timings"
        : s.status === "waiting" ? "waiting for training…"
        : s.status === "done" ? "finished: nothing timed after the first step" : "measuring…";
      $(".tp2-body").innerHTML = (s.left ? `<div class="tp2-note" style="margin-bottom:10px">${esc(s.left)}</div>` : "") + (s.untimed
        ? `<div class="tp2-note">The training's events carry no timings. Tycho.Axon.attach/2 (timing: true, the default) and Tycho.Loop measure them, and so does a recent Python package: events of your own send none.</div>`
        : s.status === "waiting"
        ? `<div class="tp2-note">Timings come from Tycho.Axon.attach/2 (timing: true, the default) or Tycho.Loop, or from a training in Python.</div>` : "");
      return;
    }
    const several = m.runs && m.runs.length > 1;
    $(".tp2-sum").textContent = `${s.status === "done" ? "finished · " : ""}measured over ${m.window}${several && m.run ? ` of ${m.run}` : ""}`;

    // A Tycho.Loop may not tell the wait for its batches from its steps, or have no steps.
    const label = (k, l) => k === "params" && s.python ? "measuring the layers"
      : k !== "compute" || m.split ? l : m.rate ? "steps, with their data" : "the whole epoch";
    const last = s.epochs[s.epochs.length - 1];
    const tiles = [
      m.rate ? [num(m.rate), "steps / s"] : [dur(last.total), "per epoch"],
      m.samples ? [num(m.samples), "samples / s"] : null,
      m.rate ? [dur(m.step), "per step"] : null,
      m.first_step ? [dur(m.first_step), s.python ? "first step" : "first step (compiling)"] : null,
      last ? [mb(last.memory), last.memory_of || "BEAM memory"] : null,
    ].filter(Boolean);

    const parts = PARTS.filter(([k]) => m.shares[k] > 0).map(([k, l, c]) => [k, label(k, l), c]);
    let html = s.left ? `<div class="tp2-note" style="margin-bottom:10px">${esc(s.left)}</div>` : "";
    html += several
      ? `<div class="tp2-f" style="border-color:${LEVEL.warning.color};background:${LEVEL.warning.bg};margin-bottom:10px">${esc(`${m.runs.length} runs train at once (${m.runs.join(", ")}): each figure is from the last one to report. Give the widget run: to follow one, as Tycho.Kino.Performance.new(run: ${JSON.stringify(String(m.runs[0]))}).`)}</div>`
      : "";
    html += `<div class="tp2-tiles">${tiles.map(([v, l]) => `<div class="tp2-tile"><b>${v}</b><span>${l}</span></div>`).join("")}</div>`;
    html += `<div class="tp2-h">Where the time goes</div>`;
    html += `<div class="tp2-bar">${parts.map(([k, l, c]) =>
      `<div style="width:${100 * m.shares[k]}%;background:${c}" title="${l}: ${dur(m.seconds[k])} (${(100 * m.shares[k]).toFixed(1)}%)"></div>`).join("")}</div>`;
    html += `<div class="tp2-legend">${parts.map(([k, l, c]) =>
      `<span><i style="background:${c}"></i>${l} ${(100 * m.shares[k]).toFixed(m.shares[k] < 0.1 ? 1 : 0)}% · ${dur(m.seconds[k])}</span>`).join("")}</div>`;

    for (const f of m.findings) {
      const L = LEVEL[f.level] || LEVEL.info;
      html += `<div class="tp2-f" style="border-color:${L.color};background:${L.bg}">
        <div class="tp2-f-head"><span class="tp2-badge" style="color:${L.color}">${f.level === "info" ? "note" : f.level}</span><b>${esc(f.title)}</b></div>
        <div>${esc(f.detail)}</div><div class="tp2-hint">${esc(f.hint)}</div></div>`;
    }

    if (s.intervals.length) {
      html += `<div class="tp2-h">Time per step</div><div class="steps"></div>
        <div class="tp2-note">Each column is the mean of the steps since the previous step event (every${s.python ? "= in tycho.Run" : ": in Tycho.Axon.attach/2 and Tycho.Loop.new/3"}); past 600 columns, the older ones are joined two by two. A spike in compute is often ${s.python ? "the machine doing something else, or garbage collection" : "a recompilation (a smaller last batch) or garbage collection"}${m.split ? "; a growing amber part, a data pipeline slowing down" : ", or a batch slow to come"}.</div>`;
    }

    if (s.epochs.length) {
      // The validation of a Tycho.Loop is in its function: after its last step.
      const own = s.epochs.some(e => e.rest !== null && e.rest !== undefined);
      const held = s.epochs.some(e => e.widgets > 0);
      html += `<div class="tp2-h">Epochs</div><table><tr><th>epoch</th><th>steps</th><th>${s.epochs.some(e => e.split) ? "compute" : s.epochs.some(e => e.steps) ? "steps + data" : "the function"}</th><th>between steps</th><th>Tycho</th>${held ? "<th>widgets</th>" : ""}<th>${own ? "after the steps" : "validation"}</th>${s.python ? "<th>layers</th>" : "<th>gradients</th><th>weights</th>"}<th>total</th><th>memory</th></tr>`;
      for (const e of s.epochs.slice(-12).reverse()) {
        html += `<tr><td>${e.epoch + 1}</td><td>${e.steps}</td><td>${dur(e.compute)}</td><td>${e.split ? dur(e.data) : "-"}</td><td>${dur(e.overhead)}</td>${held ? `<td>${dur(e.widgets)}</td>` : ""}` +
          `<td>${dur(own ? (e.rest || 0) + (e.validation || 0) : e.validation)}</td>${s.python ? "" : `<td>${e.gradients === null ? "-" : dur(e.gradients)}</td>`}<td>${e.params === null || e.params === false ? "-" : dur(e.params)}</td>` +
          `<td><b>${dur(e.total)}</b></td><td>${mb(e.memory)}</td></tr>`;
      }
      html += `</table>`;
      if (s.epochs.length > 12) html += `<div class="tp2-note">The last 12 of ${s.epochs.length} epochs.</div>`;
      if (!s.python && s.epochs[0].epoch === 0 && (s.epochs[0].validation || s.epochs[0].gradients)) {
        html += `<div class="tp2-note">The first epoch's ${own ? "gradients include" : "validation and gradients include"} compiling them.</div>`;
      }
    }

    $(".tp2-body").innerHTML = html;
    if (s.intervals.length) $(".steps").appendChild(stepsChart(s.intervals));
  }

  // Stacked columns of milliseconds per step: compute, between steps, Tycho, the widgets.
  function stepsChart(intervals) {
    const W = Math.min(760, ctx.root.clientWidth || 760), H = 150, L = 46, B = 18, T = 6;
    const c = document.createElement("canvas");
    const g = sizeCanvas(c, W, H);
    g.font = "11px Inter, system-ui, sans-serif";
    const rows = intervals.map(i => ({
      step: i.step, epoch: i.epoch,
      parts: [i.compute, i.data, i.overhead, i.widgets].map(v => (1000 * v) / i.steps),
    }));
    if (!rows.length) return c;
    // The scale stops at the 98th percentile, so one huge spike does not flatten the rest.
    const totals = rows.map(r => r.parts.reduce((a, b) => a + b, 0)).sort((a, b) => a - b);
    const top = niceDomain(0, Math.max(1e-6, totals[Math.min(totals.length - 1, Math.floor(totals.length * 0.98))] * 1.05), 3)[1];
    const w = (W - L) / rows.length;
    const y = v => T + (H - B - T) * (1 - Math.min(v, top) / top);

    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.textAlign = "right";
    const yt = niceTicks(0, top, 3), yf = tickFormat(yt);
    for (const v of yt) {
      g.beginPath(); g.moveTo(L, y(v)); g.lineTo(W, y(v)); g.stroke();
      g.fillText(yf(v), L - 6, y(v) + 3);
    }
    g.save(); g.translate(10, (H - B) / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("ms / step", 0, 0); g.restore();

    rows.forEach((r, i) => {
      let base = 0;
      r.parts.forEach((v, k) => {
        g.fillStyle = PARTS[k][2];
        const y0 = y(base), y1 = y(base + v);
        g.fillRect(L + i * w, y1, Math.max(1, w - (w > 3 ? 1 : 0)), y0 - y1);
        base += v;
      });
    });

    // Epoch boundaries and labels along the bottom.
    g.fillStyle = "#666666"; g.textAlign = "left";
    let last = null, lastX = -100;
    rows.forEach((r, i) => {
      if (r.epoch !== last) {
        const x = L + i * w;
        if (last !== null) { g.strokeStyle = "#d2d2d7"; g.beginPath(); g.moveTo(x, T); g.lineTo(x, H - B); g.stroke(); }
        const name = `epoch ${r.epoch + 1}`;
        if (x - lastX > 50 && x + 2 + g.measureText(name).width <= W) { g.fillText(name, x + 2, H - 4); lastX = x; }
        last = r.epoch;
      }
    });
    return c;
  }

  draw();
  ctx.handleEvent("state", next => { s = next; draw(); });
}
