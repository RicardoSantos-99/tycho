// Widget for Tycho.Kino.Generations: population fitness per generation, the
// distribution of the chosen generation and gene diversity.
import { sizeCanvas, mount, niceTicks, niceDomain, tickFormat, widthOf } from "./ui.js";
import { put } from "./history.js";

// The charts are at most WMAX wide, less on a narrow screen; the histogram then goes below.
const WMAX = 600, H = 250, HW = 150, DH = 84;
const M = { l: 52, r: 12, t: 10, b: 24 };
const COLOR = {
  point: "rgba(80, 80, 90, 0.22)", band: "rgba(37, 125, 224, 0.14)",
  best: "#00b894", mean: "#257de0", worst: "#f47230", record: "#3d3d42",
  div: "#6a4ce2", axis: "#949494", grid: "#ececec", text: "#666666",
};
const MAX_TOTAL_POINTS = 120000;

// "Round" ticks over an interval (1, 2, 5 × 10^k).
function ticks(a, b, n = 5) {
  const step0 = (b - a) / n || 1;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 5, 10].map(m => m * mag).find(p => p >= step0) || step0;
  const r = [];
  for (let v = Math.ceil(a / step) * step; v <= b + step * 1e-9; v += step) r.push(+v.toPrecision(12));
  return r;
}

const fmt = v => {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-3 || a >= 1e5)) return v.toExponential(2);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
};

export function init(ctx, payload) {
  const opts = payload.opts;
  const hist = payload.history;
  let left = payload.left; // what it says of an evolution it does not follow
  let focus = null; // index of the generation under the mouse
  let pending = false;
  let W = WMAX;

  const $ = mount(ctx, `
    <style>
      .tg { position: relative; }
      .tg-top { display: flex; gap: 14px; align-items: baseline; flex-wrap: wrap; margin-bottom: 6px; }
      .tg-title { font-weight: 600; font-size: 15px; }
      .tg-info { color: #55555c; font-variant-numeric: tabular-nums; }
      .tg-info b { color: #191919; font-weight: 600; }
      .tg-warn { color: #a86500; }
      .tg-row { display: flex; gap: 6px; align-items: flex-start; flex-wrap: wrap; }
      .tg-label { font-size: 12px; color: #666666; margin: 2px 0 2px ${M.l}px; }
      .tg-legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: #55555c; margin: 4px 0 0 ${M.l}px; }
      .tg-legend i { display: inline-block; width: 14px; height: 3px; margin-right: 5px; vertical-align: middle; }
      .tg-tip { display: none; }
      .tg-left { color: #666666; margin: 4px 0; }
      .tg-empty { color: #949494; padding: 24px 0 24px ${M.l}px; }
      canvas { display: block; }
    </style>
    <div class="tg">
      <div class="tg-top"><span class="tg-title"></span><span class="tg-info"></span></div>
      <div class="tg-empty">waiting for the first generation…</div>
      <div class="tg-left"></div>
      <div class="tg-charts" style="display:none">
        <div class="tg-row">
          <canvas class="tg-fit"></canvas>
          <div><canvas class="tg-hist"></canvas></div>
        </div>
        <div class="tg-legend">
          <span><i style="background:${COLOR.best}"></i>best</span>
          <span><i style="background:${COLOR.mean}"></i>mean</span>
          <span><i style="background:${COLOR.worst}"></i>worst</span>
          <span><i style="background:${COLOR.band};height:9px"></i>1st to 3rd quartile</span>
          <span><i style="background:${COLOR.point};height:4px;width:4px"></i>individuals</span>
          <span><i style="border-top:2px dashed ${COLOR.record};height:0"></i>record</span>
        </div>
        <div class="tg-label tg-label-div">diversity (mean standard deviation of the genes)</div>
        <canvas class="tg-div"></canvas>
      </div>
      <div class="tg-tip tv-tip"></div>
    </div>`);
  $(".tg-title").textContent = opts.title;
  const cFit = $(".tg-fit"), cHist = $(".tg-hist"), cDiv = $(".tg-div");
  const gFit = sizeCanvas(cFit, W, H), gHist = sizeCanvas(cHist, HW, H), gDiv = sizeCanvas(cDiv, W, DH);
  const tip = $(".tg-tip");

  // Drawing happens in a setTimeout: an event delivered while init is still running
  // then never touches anything not yet defined, and a burst of generations turns
  // into a single draw.
  ctx.handleEvent("generation", r => {
    put(hist, r, r => r.g);
    schedule();
  });
  // Another evolution: the panel starts over.
  ctx.handleEvent("reset", () => {
    hist.length = 0;
    focus = null;
    left = null;
    tip.style.display = "none";
    schedule();
  });
  ctx.handleEvent("left", text => { left = text; schedule(); });

  cFit.addEventListener("mousemove", ev => {
    if (!hist.length) return;
    const box = cFit.getBoundingClientRect();
    const px = ev.clientX - box.left;
    const { x0, x1 } = domainX();
    const g = x0 + ((px - M.l) / (W - M.l - M.r)) * (x1 - x0);
    let nearest = 0;
    hist.forEach((r, i) => { if (Math.abs(r.g - g) < Math.abs(hist[nearest].g - g)) nearest = i; });
    focus = nearest;
    draw();
    showTip(ev, hist[focus]);
  });
  cFit.addEventListener("mouseleave", () => { focus = null; tip.style.display = "none"; draw(); });

  function schedule() {
    if (pending) return;
    pending = true;
    setTimeout(() => { pending = false; draw(); }, 30);
  }

  function domainX() {
    const x0 = hist[0].g, x1 = hist[hist.length - 1].g;
    return { x0, x1: x1 > x0 ? x1 : x0 + 1 };
  }

  function domainY() {
    if (opts.range) return { y0: opts.range[0], y1: opts.range[1] };
    let y0 = Infinity, y1 = -Infinity;
    for (const r of hist) { if (r.worst < y0) y0 = r.worst; if (r.best > y1) y1 = r.best; }
    if (y1 - y0 < 1e-9) { y0 -= 1; y1 += 1; }
    const slack = (y1 - y0) * 0.05;
    return { y0: y0 - slack, y1: y1 + slack };
  }

  // Running record and the generation in which it was last beaten.
  function records() {
    let rec = -Infinity, when = null;
    const series = hist.map(r => {
      if (r.best > rec + 1e-12) { rec = r.best; when = r.g; }
      return rec;
    });
    return { series, rec, when };
  }

  function draw() {
    $(".tg-left").textContent = left || "";
    $(".tg-empty").style.display = hist.length ? "none" : "";
    $(".tg-charts").style.display = hist.length ? "" : "none";
    if (!hist.length) return;
    const w = Math.min(WMAX, widthOf(ctx.root, 280, WMAX));
    if (w !== W) { W = w; sizeCanvas(cFit, W, H); sizeCanvas(cDiv, W, DH); }

    const { x0, x1 } = domainX();
    const { y0, y1 } = domainY();
    const pw = W - M.l - M.r, ph = H - M.t - M.b;
    const X = g => M.l + ((g - x0) / (x1 - x0)) * pw;
    const Y = v => M.t + (1 - (v - y0) / (y1 - y0)) * ph;
    const { series, rec, when } = records();
    const last = hist[hist.length - 1];
    const shown = focus === null ? last : hist[focus];

    const stalled = last.g - when;
    const div = last.div === null || last.div === undefined ? "" : ` · diversity <b>${fmt(last.div)}</b>`;
    $(".tg-info").innerHTML =
      `generation <b>${last.g}</b> · best <b>${fmt(last.best)}</b> · mean ${fmt(last.mean)}` +
      ` · record <b>${fmt(rec)}</b> (generation ${when})${div}` +
      (stalled >= 10 ? ` · <span class="tg-warn">no improvement for ${stalled} generations</span>` : "");

    gFit.clearRect(0, 0, W, H);
    gFit.font = "11px Inter, system-ui, sans-serif";
    gFit.fillStyle = COLOR.text;
    gFit.textAlign = "right"; gFit.textBaseline = "middle";
    const ys = ticks(y0, y1);
    const decimals = ys.length > 1 ? Math.max(0, Math.min(6, -Math.floor(Math.log10(ys[1] - ys[0]) + 1e-9))) : 2;
    for (const v of ys) {
      const y = Y(v);
      if (y < M.t - 1 || y > H - M.b + 1) continue;
      gFit.fillStyle = COLOR.grid; gFit.fillRect(M.l, Math.round(y), pw, 1);
      gFit.fillStyle = COLOR.text; gFit.fillText(v.toFixed(decimals), M.l - 6, y);
    }
    gFit.textAlign = "center"; gFit.textBaseline = "top";
    for (const g of ticks(x0, x1, Math.max(3, Math.round(pw / 70))).filter(Number.isInteger)) gFit.fillText(g, X(g), H - M.b + 6);
    gFit.fillStyle = COLOR.axis; gFit.fillRect(M.l, H - M.b, pw, 1);

    gFit.save();
    gFit.beginPath(); gFit.rect(M.l, M.t - 2, pw, ph + 4); gFit.clip();

    // Individuals (sampled when there are too many points)
    const total = hist.reduce((s, r) => s + r.points.length, 0);
    const skip = Math.max(1, Math.ceil(total / MAX_TOTAL_POINTS));
    gFit.fillStyle = COLOR.point;
    for (let i = 0; i < hist.length; i += skip) {
      const x = X(hist[i].g);
      for (const v of hist[i].points) gFit.fillRect(x - 1, Y(v) - 1, 2.2, 2.2);
    }

    // Band between the quartiles
    if (hist.length > 1) {
      gFit.beginPath();
      hist.forEach((r, i) => (i ? gFit.lineTo(X(r.g), Y(r.q3)) : gFit.moveTo(X(r.g), Y(r.q3))));
      for (let i = hist.length - 1; i >= 0; i--) gFit.lineTo(X(hist[i].g), Y(hist[i].q1));
      gFit.closePath(); gFit.fillStyle = COLOR.band; gFit.fill();
    }

    const line = (values, color, width, dash = []) => {
      gFit.beginPath();
      values.forEach((v, i) => (i ? gFit.lineTo(X(hist[i].g), Y(v)) : gFit.moveTo(X(hist[i].g), Y(v))));
      gFit.setLineDash(dash); gFit.strokeStyle = color; gFit.lineWidth = width; gFit.stroke();
      gFit.setLineDash([]);
      if (values.length === 1) { gFit.fillStyle = color; gFit.fillRect(X(hist[0].g) - 2, Y(values[0]) - 2, 4, 4); }
    };
    line(hist.map(r => r.worst), COLOR.worst, 1);
    line(hist.map(r => r.mean), COLOR.mean, 1.5);
    line(series, COLOR.record, 1, [4, 3]);
    line(hist.map(r => r.best), COLOR.best, 2);

    if (focus !== null) {
      gFit.fillStyle = "rgba(25, 25, 25,.35)";
      gFit.fillRect(Math.round(X(shown.g)), M.t, 1, ph);
    }
    gFit.restore();

    drawHistogram(shown, Y, y0, y1);
    drawDiversity(X, shown);
  }

  function drawHistogram(r, Y, y0, y1) {
    gHist.clearRect(0, 0, HW, H);
    const BINS = 24, counts = new Array(BINS).fill(0);
    for (const v of r.points) {
      const i = Math.floor(((v - y0) / (y1 - y0)) * BINS);
      if (i >= 0 && i < BINS) counts[i]++;
    }
    const max = Math.max(1, ...counts);
    const height = (H - M.t - M.b) / BINS, width = HW - 34;
    gHist.fillStyle = "rgba(85, 85, 92, 0.45)";
    counts.forEach((c, i) => {
      if (!c) return;
      const y = M.t + (BINS - 1 - i) * height;
      gHist.fillRect(4, y + 0.5, (c / max) * width, Math.max(1, height - 1));
    });
    const mark = (v, color) => { gHist.fillStyle = color; gHist.fillRect(0, Math.round(Y(v)), width + 8, 1.5); };
    mark(r.mean, COLOR.mean);
    mark(r.best, COLOR.best);
    gHist.fillStyle = COLOR.axis; gHist.fillRect(3, M.t, 1, H - M.t - M.b);
    gHist.font = "11px Inter, system-ui, sans-serif"; gHist.fillStyle = COLOR.text;
    gHist.textAlign = "left"; gHist.textBaseline = "top";
    gHist.fillText(`generation ${r.g}`, 4, H - M.b + 6);
    if (r.n > r.points.length) gHist.fillText(`(${r.points.length} of ${r.n})`, 4, H - M.b + 18);
  }

  function drawDiversity(X, shown) {
    gDiv.clearRect(0, 0, W, DH);
    const withDiv = hist.filter(r => r.div !== null && r.div !== undefined);
    $(".tg-label-div").style.display = withDiv.length ? "" : "none";
    cDiv.style.display = withDiv.length ? "" : "none";
    if (!withDiv.length) return;
    const t = 6, b = 16, ph = DH - t - b;
    const max = niceDomain(0, Math.max(1e-9, ...withDiv.map(r => r.div)), 2)[1];
    const Y = v => t + (1 - v / max) * ph;
    const dt = niceTicks(0, max, 2), df = tickFormat(dt);
    gDiv.font = "11px Inter, system-ui, sans-serif"; gDiv.fillStyle = COLOR.text;
    gDiv.textAlign = "right"; gDiv.textBaseline = "middle";
    for (const v of dt) gDiv.fillText(df(v), M.l - 6, Y(v));
    gDiv.fillStyle = COLOR.grid;
    for (const v of dt) if (v > 0) gDiv.fillRect(M.l, Math.round(Y(v)), W - M.l - M.r, 1);
    gDiv.fillStyle = COLOR.axis; gDiv.fillRect(M.l, Math.round(Y(0)), W - M.l - M.r, 1);
    gDiv.beginPath();
    withDiv.forEach((r, i) => (i ? gDiv.lineTo(X(r.g), Y(r.div)) : gDiv.moveTo(X(r.g), Y(r.div))));
    gDiv.lineTo(X(withDiv[withDiv.length - 1].g), Y(0)); gDiv.lineTo(X(withDiv[0].g), Y(0)); gDiv.closePath();
    gDiv.fillStyle = "rgba(106, 76, 226, 0.12)"; gDiv.fill();
    gDiv.beginPath();
    withDiv.forEach((r, i) => (i ? gDiv.lineTo(X(r.g), Y(r.div)) : gDiv.moveTo(X(r.g), Y(r.div))));
    gDiv.strokeStyle = COLOR.div; gDiv.lineWidth = 1.5; gDiv.stroke();
    if (focus !== null) { gDiv.fillStyle = "rgba(25, 25, 25,.35)"; gDiv.fillRect(Math.round(X(shown.g)), t, 1, ph); }
  }

  function showTip(ev, r) {
    const root = ctx.root.querySelector(".tg").getBoundingClientRect();
    tip.innerHTML =
      `<b>generation ${r.g}</b> (${r.n} individuals)<br>` +
      `best ${fmt(r.best)}<br>3rd quartile ${fmt(r.q3)}<br>median ${fmt(r.median)}<br>` +
      `mean ${fmt(r.mean)}<br>1st quartile ${fmt(r.q1)}<br>worst ${fmt(r.worst)}` +
      (r.div === null || r.div === undefined ? "" : `<br>diversity ${fmt(r.div)}`);
    tip.style.display = "block";
    let x = ev.clientX - root.left + 14;
    if (x + 170 > root.width) x = ev.clientX - root.left - 180;
    tip.style.left = `${x}px`;
    tip.style.top = `${ev.clientY - root.top + 10}px`;
  }

  draw();
}
