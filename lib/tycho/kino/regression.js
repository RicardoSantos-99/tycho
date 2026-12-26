// Widget for Tycho.Kino.Regression: predicted × actual, residuals against the
// prediction and against a feature, their histogram, the metrics, what stands out in words,
// and the examples with the largest errors or with errors that grew, by epoch with a slider and ▶. An example
// clicked is picked out in every chart (and in linked widgets).
import { esc, isName, LEVEL, sizeCanvas, mount, clip, said, awaits } from "./ui.js";
import { put } from "./history.js";
import { fmt, ticks, lineChart, hover } from "./chart.js";

const BLUE = "#257de0", ORANGE = "#f47230", PICK = "#d23637";
const W = 330, H = 250, PAD = { l: 52, r: 10, t: 10, b: 30 };

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const $ = mount(ctx, `
    <style>
      .rg-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
      .rg-bar input[type=range] { width: 220px; }
      .rg-metrics { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 10px; }
      .rg-metrics span { background: #f2f2f4; border-radius: 9px; padding: 1px 9px; font-variant-numeric: tabular-nums; }
      .rg-grid { display: flex; flex-wrap: wrap; gap: 12px 22px; }
      .rg-cell { position: relative; }
      .rg-cell .title { font-weight: 600; margin-bottom: 2px; }
      .rg-tabs { margin: 14px 0 6px; }
      .rg table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .rg th { text-align: left; color: #666666; font-weight: 600; font-size: 12px; padding: 3px 12px 3px 0; border-bottom: 1px solid #e3e3e6; }
      .rg td { padding: 2px 12px 2px 0; border-bottom: 1px solid #f2f2f4; }
      .rg tr.ex { cursor: pointer; } .rg tr.ex:hover { background: #f7f7f8; } .rg tr.on { background: #fdf1f1; }
      .rg .num { text-align: right; }
      .rg-detail { display: flex; gap: 22px; flex-wrap: wrap; margin-top: 10px; }
      .rg-error { color: #c42b2c; }
      .rg-left:empty { display: none; }
      .rg-left { margin-bottom: 6px; }
      .rg-findings { display: flex; flex-direction: column; gap: 5px; margin-bottom: 12px; max-width: 900px; }
      .rg-finding { border-left: 3px solid; padding: 4px 9px; border-radius: 3px; }
      .rg-finding b { margin-right: 6px; }
      .rg-finding .hint { font-style: italic; color: #55555c; margin-top: 2px; }
      .rg-finding button { margin-left: 6px; font-size: 11px; padding: 0 7px; }
    </style>
    <div class="rg">
      <div class="rg-error"></div>
      <div class="muted rg-left"></div>
      <div class="rg-bar"><b class="title"></b><button class="play">▶</button><input type="range" class="slider" min="0" max="0" value="0"><span class="epoch muted"></span></div>
      <div class="rg-metrics"></div>
      <div class="rg-findings"></div>
      <div class="rg-grid">
        <div class="rg-cell"><div class="title">Predicted × actual</div><canvas class="pva"></canvas><div class="rg-tip tv-tip" hidden></div></div>
        <div class="rg-cell"><div class="title">Residuals × prediction</div><canvas class="rvp"></canvas><div class="rg-tip tv-tip" hidden></div></div>
        <div class="rg-cell"><div class="title">Residuals × <select class="feature"></select></div><canvas class="rvf"></canvas><div class="rg-tip tv-tip" hidden></div></div>
        <div class="rg-cell"><div class="title">Residuals</div><canvas class="hist"></canvas></div>
        <div class="rg-cell"><div class="title">RMSE by epoch</div><canvas class="curve"></canvas><div class="rg-tip tv-tip" hidden></div></div>
        <div class="rg-cell rg-outputs" hidden><div class="title">R² by output</div><canvas class="outputs"></canvas><div class="rg-tip tv-tip" hidden></div></div>
      </div>
      <div class="muted" style="font-size:12px;margin-top:4px">residual = prediction − ${esc(data.target)}: above zero, predicted too high · orange: the mean residual in bins</div>
      <div class="rg-tabs tv-seg"><button data-tab="worst" class="on">Largest errors</button><button data-tab="growing">Errors that grew</button></div>
      <div class="list"></div>
      <div class="detail"></div>
    </div>`);
  let at = data.epochs.length - 1; // epoch shown, by position
  let follow = true;               // the slider follows new epochs
  let picked = null;               // position in the sample
  let tab = "worst";
  let timer = null;
  const hits = {};

  // A column of categories comes with their names, which are no place on an axis.
  const named = j => (data.inputs[j] || []).some(isName);
  $(".feature").innerHTML = data.features.map((f, j) => named(j) ? "" : `<option value="${j}">${esc(f)}</option>`).join("");
  $(".feature").onchange = draw;
  const none = data.features.length > 0 && data.features.every((_, j) => named(j));
  if (none) $(".rvf").closest(".rg-cell").hidden = true;

  // Rows of the original data → positions in the sample.
  const position = new Map(data.indices.map((row, i) => [row, i]));

  function residuals(e) {
    return e.predictions.map((p, i) => (typeof p === "number" ? p - data.targets[i] : null));
  }

  const nothing = () => (data.epochs.length ? "No numbers to draw at this epoch." : "No predictions yet.");

  // A scatter plot of [x, y, i] points. Returns the hit list for hovering.
  function scatter(canvas, pts, { xLabel, yLabel, diagonal = false, zero = false, bins = false }) {
    const g = sizeCanvas(canvas, W, H);
    g.font = "11px Inter, system-ui, sans-serif";
    const ok = pts.filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y));
    if (!ok.length) { g.fillStyle = "#949494"; g.fillText(nothing(), PAD.l, H / 2); return []; }
    let [x0, x1] = range(ok.map(p => p[0])), [y0, y1] = range(ok.map(p => p[1]));
    if (diagonal) { x0 = y0 = Math.min(x0, y0); x1 = y1 = Math.max(x1, y1); }
    if (zero) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
    const X = x => PAD.l + ((x - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
    const Y = y => PAD.t + (1 - (y - y0) / (y1 - y0)) * (H - PAD.t - PAD.b);
    axes(g, x0, x1, y0, y1, X, Y, xLabel, yLabel);
    g.strokeStyle = "#666666"; g.lineWidth = 1; g.setLineDash([4, 3]); g.beginPath();
    if (diagonal) { g.moveTo(X(x0), Y(x0)); g.lineTo(X(x1), Y(x1)); }
    if (zero) { g.moveTo(PAD.l, Y(0)); g.lineTo(W - PAD.r, Y(0)); }
    g.stroke(); g.setLineDash([]);
    const alpha = Math.max(0.15, Math.min(0.7, 60 / Math.sqrt(ok.length) / 3));
    g.fillStyle = BLUE; g.globalAlpha = alpha;
    for (const [x, y] of ok) { g.beginPath(); g.arc(X(x), Y(y), 2.2, 0, 2 * Math.PI); g.fill(); }
    g.globalAlpha = 1;
    if (bins) {
      const m = binned(ok, x0, x1, 12);
      g.strokeStyle = ORANGE; g.lineWidth = 2; g.beginPath();
      m.forEach(([x, y], k) => (k ? g.lineTo(X(x), Y(y)) : g.moveTo(X(x), Y(y))));
      g.stroke();
    }
    const p = picked !== null && ok.find(q => q[2] === picked);
    if (p) { g.strokeStyle = PICK; g.lineWidth = 2; g.beginPath(); g.arc(X(p[0]), Y(p[1]), 6, 0, 2 * Math.PI); g.stroke(); }
    return ok.map(([x, y, i]) => ({ x: X(x), y: Y(y), i, vx: x, vy: y }));
  }

  // Loops, not Math.min(...vs): a spread of many thousand values overflows the stack.
  function range(vs) {
    let lo = Infinity, hi = -Infinity;
    for (const v of vs) { if (v < lo) lo = v; if (v > hi) hi = v; }
    if (hi === lo) { lo -= 1; hi += 1; }
    const s = hi - lo; return [lo - s * 0.04, hi + s * 0.04];
  }

  // The mean of y in equal-width bins of x (bins with at least 3 points).
  function binned(pts, x0, x1, k) {
    const sum = new Array(k).fill(0), cnt = new Array(k).fill(0), sx = new Array(k).fill(0);
    for (const [x, y] of pts) { const b = Math.min(k - 1, Math.max(0, Math.floor(((x - x0) / (x1 - x0)) * k))); sum[b] += y; sx[b] += x; cnt[b]++; }
    const out = [];
    for (let b = 0; b < k; b++) if (cnt[b] >= 3) out.push([sx[b] / cnt[b], sum[b] / cnt[b]]);
    return out;
  }

  function axes(g, x0, x1, y0, y1, X, Y, xLabel, yLabel) {
    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of ticks(y0, y1, 5)) { g.beginPath(); g.moveTo(PAD.l, Y(t)); g.lineTo(W - PAD.r, Y(t)); g.stroke(); g.fillText(fmt(t), PAD.l - 5, Y(t)); }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(x0, x1, 5)) { g.beginPath(); g.moveTo(X(t), PAD.t); g.lineTo(X(t), H - PAD.b); g.stroke(); g.fillText(fmt(t), X(t), H - PAD.b + 4); }
    g.textAlign = "right"; g.fillText(xLabel, W - PAD.r, H - 12);
    g.save(); g.translate(11, PAD.t); g.rotate(-Math.PI / 2); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(yLabel, 0, 0); g.restore();
  }

  function histogram(canvas, rs) {
    const g = sizeCanvas(canvas, W, H);
    g.font = "11px Inter, system-ui, sans-serif";
    const ok = rs.filter(Number.isFinite);
    if (!ok.length) { g.fillStyle = "#949494"; g.fillText(nothing(), PAD.l, H / 2); return; }
    const [x0, x1] = range(ok), k = 30, counts = new Array(k).fill(0);
    for (const v of ok) counts[Math.min(k - 1, Math.floor(((v - x0) / (x1 - x0)) * k))]++;
    const n = ok.length, mean = ok.reduce((a, b) => a + b, 0) / n;
    const sd = Math.sqrt(ok.reduce((a, b) => a + (b - mean) ** 2, 0) / n) || 1;
    const bw = (x1 - x0) / k;
    const normal = x => (n * bw) / (sd * Math.sqrt(2 * Math.PI)) * Math.exp(-((x - mean) ** 2) / (2 * sd * sd));
    const top = Math.max(...counts, normal(mean)) * 1.05;
    const X = x => PAD.l + ((x - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
    const Y = y => PAD.t + (1 - y / top) * (H - PAD.t - PAD.b);
    axes(g, x0, x1, 0, top, X, Y, "residual", "examples");
    g.fillStyle = BLUE; g.globalAlpha = 0.55;
    counts.forEach((c, b) => g.fillRect(X(x0 + b * bw) + 0.5, Y(c), Math.max(1, X(x0 + bw) - X(x0) - 1), Y(0) - Y(c)));
    g.globalAlpha = 1;
    g.strokeStyle = "#191919"; g.setLineDash([4, 3]); g.beginPath();
    for (let s = 0; s <= 80; s++) { const x = x0 + ((x1 - x0) * s) / 80; s ? g.lineTo(X(x), Y(normal(x))) : g.moveTo(X(x), Y(normal(x))); }
    g.stroke(); g.setLineDash([]);
    g.strokeStyle = ORANGE; g.lineWidth = 2; g.beginPath(); g.moveTo(X(mean), PAD.t); g.lineTo(X(mean), H - PAD.b); g.stroke();
    if (x0 < 0 && x1 > 0) { g.strokeStyle = "#666666"; g.lineWidth = 1; g.beginPath(); g.moveTo(X(0), PAD.t); g.lineTo(X(0), H - PAD.b); g.stroke(); }
    if (picked !== null && Number.isFinite(rs[picked])) { g.strokeStyle = PICK; g.lineWidth = 2; g.beginPath(); g.moveTo(X(rs[picked]), PAD.t); g.lineTo(X(rs[picked]), H - PAD.b); g.stroke(); }
  }

  // What stands out at the last epoch; one about a feature can put it in its chart.
  function findings() {
    const list = (data.analysis && data.analysis.findings) || [];
    const past = at < data.epochs.length - 1;
    const box = $(".rg-findings");
    box.innerHTML = (past && list.length ? `<div class="muted" style="font-size:12px">at the last epoch, not at the one shown</div>` : "") + list.map(f => {
      const l = LEVEL[f.level] || LEVEL.info;
      const j = f.feature ? data.features.indexOf(f.feature) : -1;
      return `<div class="rg-finding" style="border-color:${l.color};background:${l.bg}"><b style="color:${l.color}">${esc(f.title)}</b>${esc(f.detail)}` +
        (j >= 0 && !named(j) ? `<button data-feature="${j}">show it</button>` : "") +
        (f.hint ? `<div class="hint">${esc(f.hint)}</div>` : "") + `</div>`;
    }).join("");
    for (const b of box.querySelectorAll("button")) b.onclick = () => {
      $(".feature").value = b.dataset.feature;
      draw();
      $(".rvf").scrollIntoView({ block: "nearest" });
    };
  }

  let curveGeo = null, outputsGeo = null;

  function draw() {
    const e = data.epochs[at];
    const several = data.output; // several numbers a row: the charts are of one
    $(".title").textContent = `${data.target}${several ? ` (output ${several.index} of ${several.of})` : ""}, ${data.n} examples`;
    const slider = $(".slider");
    slider.max = Math.max(0, data.epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? `epoch ${e.epoch + 1} (${at + 1} of ${data.epochs.length})` : data.ended || "waiting for the first epoch…";
    const m = e && e.metrics;
    $(".rg-metrics").innerHTML = m
      ? [["R²", m.r2], ["RMSE", m.rmse], ["MAE", m.mae], ["bias", m.bias], ["largest error", m.max_error]].map(([k, v]) => `<span>${k} <b>${fmt(v)}</b></span>`).join("")
      : "";
    findings();
    const preds = e ? e.predictions : [];
    const rs = e ? residuals(e) : [];
    const f = Number($(".feature").value || 0);
    hits.pva = scatter($(".pva"), preds.map((p, i) => [data.targets[i], p, i]), { xLabel: `actual ${data.target}`, yLabel: "predicted", diagonal: true });
    hits.rvp = scatter($(".rvp"), preds.map((p, i) => [p, rs[i], i]), { xLabel: "predicted", yLabel: "residual", zero: true, bins: true });
    hits.rvf = data.inputs.length && !none ? scatter($(".rvf"), rs.map((r, i) => [data.inputs[f][i], r, i]), { xLabel: data.features[f] || "", yLabel: "residual", zero: true, bins: true }) : [];
    histogram($(".hist"), rs);
    const series = [{ label: "RMSE", color: BLUE, points: data.epochs.map(x => [x.epoch + 1, x.metrics.rmse]) }];
    if (e) series.push({ label: "shown", color: PICK, points: [[e.epoch + 1, e.metrics.rmse]] });
    curveGeo = lineChart($(".curve"), { series, width: W, height: H, xLabel: "epoch", integerX: true, empty: "No epochs yet." });
    outputs(e, several);
    list();
    detail();
  }

  function outputs(e, several) {
    const r2 = e && e.metrics && e.metrics.r2_by_output;
    $(".rg-outputs").hidden = !several || !r2;
    if (!several || !r2) return;
    const points = r2.map((v, i) => [i, v]);
    outputsGeo = lineChart($(".outputs"), {
      series: [
        { label: "R²", color: BLUE, points },
        { label: "shown here", color: PICK, points: [points[several.index]] },
      ],
      width: W, height: H, xLabel: "output", integerX: true, empty: "No numbers to draw at this epoch.",
    });
  }

  function grown() {
    if (data.epochs.length < 3) return "Whether the error of an example grew is told from the third epoch on.";
    return "No example's error clearly grew: by over a fifth of the target's spread, and half again of what it was where the RMSE was lowest. Smaller rises, even of all of them, are not listed: the RMSE by epoch shows those.";
  }

  function list() {
    const a = data.analysis;
    const box = $(".list");
    if (!a) { box.innerHTML = `<div class="muted">The lists come with the first epoch.</div>`; return; }
    const e = data.epochs[at];
    const rows = tab === "worst" ? a.worst : a.growing;
    if (data.epochs.length && !data.epochs[data.epochs.length - 1].predictions.some(Number.isFinite)) {
      box.innerHTML = `<div class="muted">No errors to list: no prediction of the last epoch is a number.</div>`;
      return;
    }
    if (!rows.length) {
      box.innerHTML = `<div class="muted">${tab === "worst" ? "No errors yet." : grown()}</div>`;
      return;
    }
    const head = tab === "growing"
      ? `<div class="muted" style="font-size:12px;margin-bottom:4px">${a.growing_count} example${a.growing_count === 1 ? "" : "s"} whose mean error over the last epochs is clearly above what it was where the RMSE was lowest (by over a fifth of the target's spread, and half again). Many of them while the training loss still falls: overfitting.</div>`
      : `<div class="muted" style="font-size:12px;margin-bottom:4px">at the last epoch</div>`;
    box.innerHTML = head + `<table><tr><th>row</th>${data.texts ? "<th>text</th>" : ""}<th class="num">${esc(data.target)}</th><th class="num">predicted</th><th class="num">residual</th><th class="num">best error</th><th>at</th></tr>` +
      rows.map(r => {
        const last = data.epochs[data.epochs.length - 1];
        const p = last ? last.predictions[r.i] : null;
        return `<tr class="ex${r.i === picked ? " on" : ""}" data-i="${r.i}"><td>${r.row}</td>${data.texts ? `<td>${said(data.texts[r.i])}</td>` : ""}<td class="num">${fmt(data.targets[r.i])}</td><td class="num">${fmt(p)}</td><td class="num">${fmt(typeof p === "number" ? p - data.targets[r.i] : null)}</td><td class="num">${fmt(r.best_error)}</td><td class="muted">${r.best_epoch !== null ? `epoch ${r.best_epoch + 1}` : ""}</td></tr>`;
      }).join("") + `</table>`;
    for (const tr of box.querySelectorAll("tr.ex")) tr.onclick = () => pick(Number(tr.dataset.i), true);
  }

  function detail() {
    const box = $(".detail");
    if (picked === null) { box.innerHTML = ""; return; }
    const i = picked;
    box.innerHTML = `<div class="rg-cell"><div class="title">Row ${data.indices[i]}: prediction by epoch</div><canvas class="ex-curve"></canvas></div>
      ${data.texts ? `<div style="max-width:420px"><div class="title" style="font-weight:600;margin-bottom:4px">Text</div><div style="line-height:1.5">${esc(data.texts[i])}</div></div>` : `<div><div class="title" style="font-weight:600;margin-bottom:4px">Inputs</div><table>${data.features.map((f, j) => `<tr><td class="muted">${esc(f)}</td><td class="num">${isName(data.inputs[j][i]) ? esc(data.inputs[j][i]) : fmt(data.inputs[j][i])}</td></tr>`).join("")}</table></div>`}`;
    lineChart(box.querySelector(".ex-curve"), {
      series: [
        { label: data.target, color: "#666666", dashed: true, points: data.epochs.map(e => [e.epoch + 1, data.targets[i]]) },
        { label: "predicted", color: PICK, points: data.epochs.map(e => [e.epoch + 1, e.predictions[i]]) },
      ],
      width: W, height: 200, xLabel: "epoch", integerX: true, empty: "No epochs yet.",
    });
  }

  function pick(i, publish) {
    picked = picked === i ? null : i;
    if (publish && picked !== null) ctx.pushEvent("select", { row: data.indices[picked] });
    draw();
  }

  function tipOn(name) {
    const canvas = $(`.${name}`), tip = canvas.parentNode.querySelector(".rg-tip");
    const near = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      let best = null, d = 49;
      for (const h of hits[name] || []) { const dd = (h.x - mx) ** 2 + (h.y - my) ** 2; if (dd < d) { d = dd; best = h; } }
      return { best, mx, my, r };
    };
    canvas.onmousemove = ev => {
      const { best, mx, my, r } = near(ev);
      if (!best) { tip.hidden = true; canvas.style.cursor = ""; return; }
      const e = data.epochs[at];
      canvas.style.cursor = "pointer";
      tip.innerHTML = `row ${data.indices[best.i]}<br>${esc(data.target)} ${fmt(data.targets[best.i])} · predicted ${fmt(e.predictions[best.i])}${data.texts ? `<br>${esc(clip(data.texts[best.i], 140))}` : ""}`;
      tip.classList.toggle("texts", !!data.texts);
      tip.hidden = false; tip.style.left = `${Math.min(mx + 12, r.width - 170)}px`; tip.style.top = `${my + 12}px`;
    };
    canvas.onmouseleave = () => (tip.hidden = true);
    canvas.onclick = ev => { const { best } = near(ev); if (best) pick(best.i, true); };
  }
  ["pva", "rvp", "rvf"].forEach(tipOn);
  hover($(".curve"), $(".curve").parentNode.querySelector(".rg-tip"), () => curveGeo, "epoch");

  hover($(".outputs"), $(".outputs").parentNode.querySelector(".rg-tip"), () => outputsGeo, "output");

  $(".slider").oninput = ev => { at = Number(ev.target.value); follow = at === data.epochs.length - 1; draw(); };
  $(".play").onclick = () => {
    if (timer) { clearInterval(timer); timer = null; $(".play").textContent = "▶"; return; }
    if (at >= data.epochs.length - 1) at = 0;
    $(".play").textContent = "❚❚";
    timer = setInterval(() => {
      if (at >= data.epochs.length - 1) { clearInterval(timer); timer = null; $(".play").textContent = "▶"; follow = true; return; }
      at++; draw();
    }, 400);
  };
  for (const b of ctx.root.querySelectorAll(".rg-tabs button")) b.onclick = () => {
    tab = b.dataset.tab;
    for (const o of ctx.root.querySelectorAll(".rg-tabs button")) o.classList.toggle("on", o === b);
    list();
  };

  const complain = message => { $(".rg-error").textContent = message ? `Could not predict: ${message}` : ""; };
  // Before the handlers: an event that came before them is handed over as they are
  // registered, and is newer than the payload.
  complain(data.error);
  $(".rg-left").textContent = data.left || "";
  ctx.handleEvent("update", u => {
    complain(u.error);
    u.epochs.forEach(e => put(data.epochs, e));
    data.analysis = u.analysis;
    if (follow && !timer) at = data.epochs.length - 1;
    draw();
  });
  ctx.handleEvent("left", ({ text }) => { $(".rg-left").textContent = text; });
  ctx.handleEvent("reset", () => { complain(""); data.ended = null; $(".rg-left").textContent = ""; data.epochs = []; data.analysis = null; at = -1; picked = null; follow = true; draw(); });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });
  ctx.handleEvent("select", ({ row }) => {
    const i = position.get(row);
    if (i === undefined) { $(".rg-error").textContent = ""; $(".detail").innerHTML = `<div class="muted">Row ${row} is not among the ${data.n} examples followed here.</div>`; picked = null; return; }
    picked = i; draw();
  });

  draw();
}
