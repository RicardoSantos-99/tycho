// Widget for Tycho.Kino.Calibration: the reliability diagram, the confidence of the
// predictions, confidence × accuracy, ECE and NLL by epoch (with what temperature
// scaling would give), the metrics and the findings, by epoch with a slider and ▶.
import { esc, sizeCanvas, LEVEL, mount, awaits } from "./ui.js";
import { put } from "./history.js";
import { fmt, ticks, lineChart, hover } from "./chart.js";

const BLUE = "#257de0", GREEN = "#0aac23", RED = "#d23637", GRAY = "#949494", PICK = "#191919";
const OVER = "rgba(210, 54, 55, 0.35)", UNDER = "rgba(37, 125, 224, 0.3)";
const W = 330, PAD = { l: 46, r: 10, t: 10, b: 32 };
const LEVELS = { ...LEVEL, good: { color: GREEN, bg: "#eef8f0", label: "good" } };

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const $ = mount(ctx, `
    <style>
      .cb-key { display: inline-flex; margin: 0 0 0 8px; font-weight: 400; gap: 4px 10px; vertical-align: 1px; }
      .cb-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
      .cb-bar input[type=range] { width: 220px; }
      .cb-metrics { display: flex; gap: 6px; flex-wrap: wrap; margin: 4px 0 8px; }
      .cb-metrics span { background: #f2f2f4; border-radius: 9px; padding: 1px 9px; font-variant-numeric: tabular-nums; }
      .cb-findings { display: flex; flex-direction: column; gap: 5px; margin-bottom: 10px; max-width: 900px; }
      .cb-finding { border-left: 3px solid; padding: 4px 9px; border-radius: 3px; }
      .cb-finding b { margin-right: 6px; }
      .cb-grid { display: flex; flex-wrap: wrap; gap: 12px 22px; }
      .cb-cell { position: relative; }
      .cb-cell .title { font-weight: 600; margin-bottom: 2px; }
      .cb-error { color: #c42b2c; }
      .cb-left:empty { display: none; }
      .cb-left { margin-bottom: 6px; }
    </style>
    <div class="cb">
      <div class="cb-error"></div>
      <div class="muted cb-left"></div>
      <div class="cb-bar"><b class="title"></b><button class="play">▶</button><input type="range" class="slider" min="0" max="0" value="0"><span class="epoch muted"></span><label class="muted">of <select class="mode"></select></label></div>
      <div class="cb-metrics"></div>
      <div class="cb-findings"></div>
      <div class="cb-grid">
        <div class="cb-cell"><div class="title rel-title">Reliability</div><canvas class="rel"></canvas><div class="cb-tip tv-tip" hidden></div></div>
        <div class="cb-cell"><div class="title hist-title">Confidence of the predictions</div><canvas class="hist"></canvas><div class="cb-tip tv-tip" hidden></div></div>
        <div class="cb-cell"><div class="title">Confidence and accuracy by epoch <span class="tv-key cb-key"><span><i class="line" style="background:#257de0"></i>accuracy</span><span><i class="line" style="background:#f47230"></i>mean confidence</span></span></div><canvas class="gap"></canvas><div class="cb-tip tv-tip" hidden></div></div>
        <div class="cb-cell"><div class="title">ECE by epoch <span class="tv-key cb-key"><span><i class="line" style="background:#257de0"></i>now</span><span><i class="dash" style="border-color:#257de0"></i>after temperature</span></span></div><canvas class="ece"></canvas><div class="cb-tip tv-tip" hidden></div></div>
        <div class="cb-cell"><div class="title">NLL (validation loss) by epoch <span class="tv-key cb-key"><span><i class="line" style="background:#257de0"></i>now</span><span><i class="dash" style="border-color:#257de0"></i>after temperature</span></span></div><canvas class="nll"></canvas><div class="cb-tip tv-tip" hidden></div></div>
      </div>
      <div class="muted legend" style="font-size:12px;margin-top:4px"></div>
    </div>`);
  let at = data.epochs.length - 1; // epoch shown, by position
  let follow = true;               // the slider follows new epochs
  let mode = Number.isInteger(data.class) ? data.class : "top"; // "top" or a class index
  let timer = null;
  let relHits = [], histHits = [];
  const geo = {};

  const className = c => (data.classes && data.classes[c] !== undefined ? data.classes[c] : `class ${c}`);

  function modes() {
    const e = data.epochs[data.epochs.length - 1];
    // Past 20 classes there are no bins by class: the predicted class only.
    const k = e ? (e.by_class ? e.by_class.length : 0) : data.classes ? data.classes.length : 0;
    const sel = $(".mode");
    if (e && mode !== "top" && mode >= k) mode = "top"; // no such class
    const opts = [`<option value="top">the predicted class</option>`];
    for (let c = 0; c < k; c++) opts.push(`<option value="${c}">${esc(className(c))}</option>`);
    if (sel.options.length !== opts.length) sel.innerHTML = opts.join("");
    sel.value = String(mode);
  }
  $(".mode").onchange = ev => { mode = ev.target.value === "top" ? "top" : Number(ev.target.value); draw(); };

  // The bins shown: [count, right, mean value] with their range.
  function binsOf(e) {
    if (!e) return [];
    const raw = mode === "top" ? e.top : e.by_class && e.by_class[mode];
    if (!raw) return [];
    const k = raw.length;
    return raw.map(([count, right, mean], b) => ({ from: b / k, to: (b + 1) / k, count, right, mean, acc: count ? right / count : null }));
  }

  function frame(g, h, xLabel, yLabel, y1 = 1) {
    const X = x => PAD.l + x * (W - PAD.l - PAD.r);
    const Y = y => PAD.t + (1 - y / y1) * (h - PAD.t - PAD.b);
    g.font = "11px Inter, system-ui, sans-serif";
    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of ticks(0, y1, 5)) { g.beginPath(); g.moveTo(PAD.l, Y(t)); g.lineTo(W - PAD.r, Y(t)); g.stroke(); g.fillText(fmt(t), PAD.l - 5, Y(t)); }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(0, 1, 5)) { g.beginPath(); g.moveTo(X(t), PAD.t); g.lineTo(X(t), h - PAD.b); g.stroke(); g.fillText(fmt(t), X(t), h - PAD.b + 4); }
    g.textAlign = "right"; g.fillText(xLabel, W - PAD.r, h - 12);
    g.save(); g.translate(11, PAD.t); g.rotate(-Math.PI / 2); g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(yLabel, 0, 0); g.restore();
    return { X, Y };
  }

  function reliability(e) {
    const h = 300, g = sizeCanvas($(".rel"), W, h);
    const top = mode === "top";
    const { X, Y } = frame(g, h, top ? "confidence" : `P(${className(mode)})`, top ? "share right" : `share of ${className(mode)}`);
    const bins = binsOf(e);
    if (!bins.some(b => b.count)) { g.fillStyle = GRAY; g.fillText("No predictions yet.", W / 2 + 40, h / 2); return []; }
    const most = Math.max(...bins.map(b => b.count));
    const hits = [];
    for (const b of bins) {
      if (!b.count) continue;
      const x0 = X(b.from) + 1, x1 = X(b.to) - 1;
      const faint = b.count < Math.max(5, most * 0.01);
      g.globalAlpha = faint ? 0.35 : 1;
      g.fillStyle = "rgba(37, 125, 224, 0.55)";
      g.fillRect(x0, Y(b.acc), x1 - x0, Y(0) - Y(b.acc));
      // The gap to the bin's mean confidence: red when it says more than it gets right.
      g.fillStyle = b.mean > b.acc ? OVER : UNDER;
      g.fillRect(x0, Math.min(Y(b.mean), Y(b.acc)), x1 - x0, Math.abs(Y(b.mean) - Y(b.acc)));
      g.globalAlpha = 1;
      hits.push({ x0, x1, b });
    }
    g.strokeStyle = PICK; g.lineWidth = 1; g.setLineDash([4, 3]);
    g.beginPath(); g.moveTo(X(0), Y(0)); g.lineTo(X(1), Y(1)); g.stroke(); g.setLineDash([]);
    return hits;
  }

  function histogram(e) {
    const h = 200, g = sizeCanvas($(".hist"), W, h);
    const bins = binsOf(e);
    const most = Math.max(1, ...bins.map(b => b.count));
    const { X, Y } = frame(g, h, mode === "top" ? "confidence" : `P(${className(mode)})`, "examples", most);
    if (!bins.some(b => b.count)) { g.fillStyle = GRAY; g.fillText("No predictions yet.", W / 2 + 40, h / 2); return []; }
    const hits = [];
    for (const b of bins) {
      if (!b.count) continue;
      const x0 = X(b.from) + 1, x1 = X(b.to) - 1;
      g.fillStyle = mode === "top" ? GREEN : BLUE; g.globalAlpha = 0.7;
      g.fillRect(x0, Y(b.right), x1 - x0, Y(0) - Y(b.right));
      g.fillStyle = mode === "top" ? RED : GRAY;
      g.fillRect(x0, Y(b.count), x1 - x0, Y(b.right) - Y(b.count));
      g.globalAlpha = 1;
      hits.push({ x0, x1, b });
    }
    return hits;
  }

  function metrics(e) {
    if (!e) { $(".cb-metrics").innerHTML = ""; return; }
    const m = e.metrics, t = e.temperature;
    const chips = [["accuracy", pct(m.accuracy)], ["mean confidence", pct(m.confidence)], ["gap", signed(m.gap)], ["ECE", fmt(m.ece)], ["MCE", fmt(m.mce)], ["NLL", fmt(m.nll)], ["Brier", fmt(m.brier)]];
    // Right every time, or scores that tell nothing: the fit only stops at the end of its range.
    if (t) chips.push(["temperature", m.accuracy === 1 || t.t > 49 ? "none fits" : `${fmt(t.t)} → ECE ${fmt(t.ece_scaled)}`]);
    if (mode !== "top" && e.class_ece) chips.push([`ECE of ${className(mode)}`, fmt(e.class_ece[mode])]);
    $(".cb-metrics").innerHTML = chips.map(([k, v]) => `<span>${esc(k)} <b>${esc(v)}</b></span>`).join("");
  }

  const pct = v => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "-");
  const signed = v => (typeof v === "number" ? `${v > 0 ? "+" : ""}${(v * 100).toFixed(1)} pts` : "-");

  function findings() {
    const list = data.findings || [], last = data.epochs.length - 1;
    const of = list.length && at < last ? `<div class="muted">What follows is said of epoch ${data.epochs[last].epoch + 1}, the last one:</div>` : "";
    $(".cb-findings").innerHTML = of + list.map(f => {
      const l = LEVELS[f.level] || LEVELS.info;
      return `<div class="cb-finding" style="border-color:${l.color};background:${l.bg}"><b style="color:${l.color}">${esc(f.title)}</b>${esc(f.detail)}</div>`;
    }).join("");
  }

  function curves(e) {
    const ep = data.epochs;
    const mark = get => (e ? [{ label: "shown", color: PICK, points: [[e.epoch + 1, get(e)]] }] : []);
    geo.gap = lineChart($(".gap"), {
      series: [
        { label: "accuracy", color: "#257de0", points: ep.map(x => [x.epoch + 1, x.metrics.accuracy]) },
        { label: "mean confidence", color: "#f47230", points: ep.map(x => [x.epoch + 1, x.metrics.confidence]) },
      ], width: W, height: 200, xLabel: "epoch", integerX: true, empty: "No epochs yet.",
    });
    geo.ece = lineChart($(".ece"), {
      series: [
        { label: "ECE", color: BLUE, points: ep.map(x => [x.epoch + 1, x.metrics.ece]) },
        { label: "after temperature", color: BLUE, dashed: true, points: ep.map(x => [x.epoch + 1, x.temperature && x.temperature.ece_scaled]) },
        ...mark(x => x.metrics.ece),
      ], width: W, height: 200, xLabel: "epoch", integerX: true, empty: "No epochs yet.",
    });
    geo.nll = lineChart($(".nll"), {
      series: [
        { label: "NLL", color: "#257de0", points: ep.map(x => [x.epoch + 1, x.metrics.nll]) },
        { label: "after temperature", color: "#257de0", dashed: true, points: ep.map(x => [x.epoch + 1, x.temperature && x.temperature.nll_scaled]) },
        ...mark(x => x.metrics.nll),
      ], width: W, height: 200, xLabel: "epoch", integerX: true, empty: "No epochs yet.",
    });
  }

  function draw() {
    modes();
    const e = data.epochs[at];
    $(".title").textContent = `Calibration, ${data.n} examples`;
    const slider = $(".slider");
    slider.max = Math.max(0, data.epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? `epoch ${e.epoch + 1} (${at + 1} of ${data.epochs.length})` : data.ended || "waiting for the first epoch…";
    const top = mode === "top";
    $(".rel-title").textContent = top ? "Reliability: share right by confidence" : `Reliability of P(${className(mode)})`;
    $(".hist-title").textContent = top ? "Confidence of the predictions" : `P(${className(mode)}) given`;
    $(".legend").innerHTML = top
      ? `bars: the share right among the predictions of each confidence; dashed: where it would equal the confidence · <span style="color:${RED}">red</span>: overconfident there, <span style="color:${BLUE}">blue</span>: underconfident · faint: few predictions · histogram: <span style="color:${GREEN}">right</span> and <span style="color:${RED}">wrong</span>`
      : `bars: among the examples given each probability of ${esc(className(mode))}, the share that are ${esc(className(mode))} · histogram: <span style="color:${BLUE}">${esc(className(mode))}</span> and <span style="color:${GRAY}">the others</span>`;
    metrics(e);
    findings();
    relHits = reliability(e);
    histHits = histogram(e);
    curves(e);
  }

  function binTip(canvas, hits, text) {
    const tip = canvas.parentNode.querySelector(".cb-tip");
    canvas.onmousemove = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const h = hits().find(h => mx >= h.x0 && mx <= h.x1);
      if (!h) { tip.hidden = true; return; }
      tip.innerHTML = text(h.b);
      tip.hidden = false; tip.style.left = `${Math.min(mx + 12, r.width - 200)}px`; tip.style.top = `${my + 12}px`;
    };
    canvas.onmouseleave = () => (tip.hidden = true);
  }
  const range = b => `${fmt(b.from)} to ${fmt(b.to)}`;
  binTip($(".rel"), () => relHits, b => mode === "top"
    ? `confidence ${range(b)}: ${b.count} predictions<br>mean confidence ${pct(b.mean)}, right ${pct(b.acc)}`
    : `P(${esc(className(mode))}) ${range(b)}: ${b.count} examples<br>mean ${pct(b.mean)}, ${esc(className(mode))} ${pct(b.acc)}`);
  binTip($(".hist"), () => histHits, b => mode === "top"
    ? `confidence ${range(b)}: ${b.right} right, ${b.count - b.right} wrong`
    : `P(${esc(className(mode))}) ${range(b)}: ${b.right} ${esc(className(mode))}, ${b.count - b.right} others`);
  for (const name of ["gap", "ece", "nll"]) hover($(`.${name}`), $(`.${name}`).parentNode.querySelector(".cb-tip"), () => geo[name], "epoch");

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

  const complain = message => { $(".cb-error").textContent = message ? `Could not measure: ${message}` : ""; };
  // Before the handlers: an event that came before them is handed over as they are
  // registered, and is newer than the payload.
  complain(data.error);
  $(".cb-left").textContent = data.left || "";
  ctx.handleEvent("update", u => {
    u.epochs.forEach(e => put(data.epochs, e));
    data.findings = u.findings;
    complain(u.error);
    if (follow && !timer) at = data.epochs.length - 1;
    draw();
  });
  ctx.handleEvent("reset", () => { complain(""); data.ended = null; data.epochs = []; data.findings = []; at = -1; follow = true; $(".cb-left").textContent = ""; draw(); });
  ctx.handleEvent("left", ({ text }) => { $(".cb-left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });

  draw();
}
