// Widget for Tycho.Kino.Examples: the training examples sorted by what happened to
// them over the epochs. A data map (mean confidence × variability), one tab per
// category with each example's curve, and the details of the example clicked. The
// analysis is done on the server; the probabilities epoch by epoch are kept here.

import { createImages } from "./image.js";
import { sizeCanvas, esc, isName, mount, SERIES, clip, said } from "./ui.js";
import { put } from "./history.js";

const CATEGORIES = [
  { id: "mislabeled", name: "Suspect labels", color: "#d23637",
    about: "The model keeps preferring another class for these, by far (their label less than 14% as likely as that class on average, and under 20% in most epochs), and either predicts it confidently at the end or only got them right by memorizing them late. Check their labels first: where the classes are well apart most of them are wrong, where they overlap many are right labels that are unlikely." },
  { id: "never_learned", name: "Never learned", color: "#f47230",
    about: "Never predicted right in any epoch: hard examples, often on a border between classes, a model too small for them, wrong labels, or a class it does not learn as a whole." },
  { id: "forgotten", name: "Forgotten", color: "#a86500",
    about: "Right at some epoch, wrong at the end: learned, then lost when the weights moved for other examples, or right by chance while the model was changing." },
  { id: "unstable", name: "Unstable", color: "#6a4ce2",
    about: "Right at the end, but forgotten at least once on the way (a forgetting event: right, then wrong)." },
  { id: "easy", name: "Easy", color: "#0aac23",
    about: "Right from the first epochs and never forgotten: often most of the examples. Do not drop them all: in 12 trainings on public data they were 21% to 93% of the rows, and training again without them cost 7 to 74 points of accuracy, where as many rows drawn at random cost 0 to 8." },
  { id: "learned", name: "Learned", color: "#64748b",
    about: "Learned at some point and kept: the ordinary case." },
];
const ALL = { id: "all", name: "All", about: "Every example followed, the most suspicious (lowest area under the margin) first." };
const COLOR = Object.fromEntries(CATEGORIES.map(c => [c.id, c.color]));
const CLASS_COLORS = SERIES;
const MAX_ROWS = 200;

const fmt = v => (v == null ? "-" : typeof v === "number" ? String(+v.toFixed(2)) : String(v));
const pct = v => (v == null ? "-" : `${Math.round(v * 100)}%`);

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .tx-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tx-title { font-weight: 600; font-size: 15px; }
      .tx-status { color: #666666; }
      .tx-tabs { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
      .tx-tabs button i { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
      .tx-tabs button b { font-weight: 600; font-variant-numeric: tabular-nums; }
      .tx-about { color: #55555c; font-size: 12px; line-height: 1.45; margin-bottom: 8px; max-width: 900px; }
      .tx-main { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
      .tx-map { position: relative; flex: 0 0 auto; }
      .tx-map canvas { display: block; }
      .tx-list { flex: 1 1 380px; min-width: 320px; max-height: 420px; overflow: auto; border: 1px solid #e3e3e6; border-radius: 6px; }
      .tx-list table { border-collapse: collapse; width: 100%; font-size: 12px; font-variant-numeric: tabular-nums; }
      .tx-list th, .tx-list td { padding: 3px 8px; text-align: right; white-space: nowrap; }
      .tx-list th { position: sticky; top: 0; background: #f7f7f8; color: #666666; font-weight: 600; border-bottom: 1px solid #e3e3e6; z-index: 1; }
      .tx-list td:first-child, .tx-list th:first-child { text-align: left; }
      .tx-list tbody tr { cursor: pointer; }
      .tx-list tbody tr:hover { background: #f2f2f4; }
      .tx-list tr.on { background: #eaf3fd; }
      .tx-list td.cat i { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; }
      .tx-list canvas { display: block; }
      .tx-list.texts { flex-basis: 560px; }
      .tx-list.texts td { vertical-align: top; }
      .tx-text { max-width: 760px; line-height: 1.5; margin: 2px 0 6px; }
      .tx-more { color: #666666; font-size: 12px; padding: 6px 8px; }
      .tx-tip { display: none; }
      .tx-detail { border: 1px solid #e3e3e6; border-radius: 6px; padding: 8px 10px; margin-top: 12px; display: none; }
      .tx-detail .head { font-weight: 600; margin-bottom: 4px; }
      .tx-detail .chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 4px 0 6px; }
      .tx-detail .chips span { background: #f2f2f4; border-radius: 4px; padding: 1px 6px; font-size: 12px; }
      .tx-note { color: #666666; font-size: 12px; line-height: 1.45; }
      .tx-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .tx-left:empty { display: none; }
      .tx-left { margin: 4px 0; }
      .tx-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; display: none; }
    </style>
    <div class="tx">
      <div class="tx-top"><span class="tx-title">Examples</span><span class="tx-status"></span></div>
      <div class="tx-error"></div>
      <div class="tx-note tx-left"></div>
      <div class="tx-empty">The examples appear after the first epoch.</div>
      <div class="tx-body" style="display:none">
        <div class="tx-tabs"></div>
        <div class="tx-about"></div>
        <div class="tx-main">
          <div class="tx-map"><canvas></canvas><div class="tx-tip tv-tip"></div></div>
          <div class="tx-list"></div>
        </div>
        <div class="tx-detail"></div>
      </div>
    </div>`);
  const mapCanvas = $(".tx-map canvas"), tip = $(".tx-tip");
  const s = data;
  let n = s.n;
  let images = createImages(s.images);
  const thumb = (i, size) => (images ? `<img src="${images.url(i)}" width="${size}" height="${Math.round((size * images.h) / images.w)}" style="image-rendering:pixelated;vertical-align:middle;margin-right:6px;border:1px solid #e3e3e6">` : "");
  let seen = []; // what came of each epoch
  let epochs = []; // epoch numbers
  let p = []; // p[epoch][example]
  let predicted = []; // predicted[epoch][example]
  let stats = null;
  let tab = "mislabeled";
  let chosen = false; // until a tab is clicked, the first with any example is open
  let selected = null; // example position
  let points = []; // data map positions, for hover and click
  let pending = null; // a row picked in a linked widget before the first epoch
  let pickNote = "";
  const layout = () => { for (const part of [".tx-list", ".tx-tip"]) $(part).classList.toggle("texts", !!s.texts); };
  layout();

  const className = id => (s.classes.find(c => c.id === id) || { name: String(id) }).name;
  const classColor = id => CLASS_COLORS[Math.max(0, s.classes.findIndex(c => c.id === id)) % CLASS_COLORS.length];

  // Where an epoch is, from 0 to 1. Of a long training the page has some of the epochs, not
  // evenly spaced, so it goes by their numbers.
  const at = k => {
    const first = epochs[0], last = epochs[epochs.length - 1];
    return last > first && epochs[k] != null ? (epochs[k] - first) / (last - first) : k / Math.max(1, epochs.length - 1);
  };

  function addColumns(columns) {
    for (const c of columns) put(seen, c);
    epochs = seen.map(c => c.epoch);
    p = seen.map(c => c.p);
    predicted = seen.map(c => c.predicted);
  }

  addColumns(s.columns || []);
  stats = s.stats;
  if (s.error) showError(s.error);
  $(".tx-left").textContent = s.left || "";

  function showError(message) {
    $(".tx-error").style.display = "block";
    $(".tx-error").textContent = message;
  }

  // Classes the model has not learned: what is wrong there is the class, not the labels.
  function unlearned() {
    const all = stats.unlearned || [];
    // Learned in the last epochs: most of its examples are right at the end.
    const own = c => s.labels.map((l, i) => i).filter(i => s.labels[i] === c && stats.right[i] != null);
    const late = all.filter(c => { const rows = own(c); return 2 * rows.filter(i => stats.predicted[i] === c).length > rows.length; });
    const list = all.filter(c => !late.includes(c));
    const some = l => l.slice(0, 5).map(className).join(", ") + (l.length > 5 ? ` and ${l.length - 5} more` : "");
    const then = late.length && tab === "mislabeled" ? ` Not counted here: ${some(late)}, learned late: over most of the training the model preferred another class for most of ${late.length === 1 ? "its" : "their"} examples, whose labels it cannot judge by that. A longer training may.` : "";
    if (!list.length) return then;
    const names = some(list);
    const one = list.length === 1;
    if (tab === "mislabeled") return ` Not counted here: ${names}, where the model prefers another class for most examples: it has not learned ${one ? "that class" : "those classes"}, or most of ${one ? "its" : "their"} labels are wrong (a few percent of wrong labels among the other classes can outnumber a rare one). Look at a few of them.${then}`;
    if (tab === "never_learned") return ` Most examples of ${names} are not learned as a whole: too few of them, too little training, or labels that are wrong, rather than hard ones.`;
    return "";
  }

  // Of the validation rows, a wrong label is one reason among others.
  function evaluated() {
    if (!s.evaluated || tab !== "mislabeled") return "";
    const wrong = stats.right.reduce((k, r, i) => k + (stats.predicted[i] !== s.labels[i]), 0) / n;
    return ` These are the rows sent to be evaluated on: if the model did not train on them, and a wrong label and a mistake of its own look the same here. It is wrong in ${Math.round(100 * wrong)}% of them: the more that is, the more of these are its mistakes.`;
  }

  // The examples of the current tab, most telling first.
  function members() {
    const all = Array.from({ length: n }, (_, i) => i);
    const list = tab === "all" ? all : all.filter(i => stats.category[i] === tab);
    if (tab === "easy" || tab === "learned") return list.sort((a, b) => stats.learned_at[a] - stats.learned_at[b] || stats.aum[b] - stats.aum[a] || a - b);
    return list.sort((a, b) => stats.aum[a] - stats.aum[b] || a - b);
  }

  function render() {
    const ready = stats && epochs.length;
    $(".tx-empty").style.display = ready ? "none" : "block";
    $(".tx-empty").textContent = s.ended || "The examples appear after the first epoch.";
    $(".tx-body").style.display = ready ? "block" : "none";
    if (!ready) { $(".tx-status").textContent = ""; return; }
    $(".tx-status").textContent = `${n} examples followed · ${stats.epochs} epochs (last: ${epochs[epochs.length - 1] + 1})${pickNote}`;

    if (!chosen) tab = (CATEGORIES.find(c => stats.counts[c.id]) || CATEGORIES[0]).id;
    $(".tx-tabs").innerHTML = [...CATEGORIES, ALL]
      .map(c => `<button data-tab="${c.id}" class="${c.id === tab ? "on" : ""}">${c.color ? `<i style="background:${c.color}"></i>` : ""}${c.name} <b>${c.id === "all" ? n : stats.counts[c.id] || 0}</b></button>`)
      .join("");
    ctx.root.querySelectorAll(".tx-tabs button").forEach(b =>
      b.addEventListener("click", () => { tab = b.dataset.tab; chosen = true; render(); }));
    $(".tx-about").textContent = ([...CATEGORIES, ALL].find(c => c.id === tab) || ALL).about + unlearned() + evaluated();

    drawMap();
    renderList();
    renderDetail();
  }

  // The data map: mean probability of the label (up) × its standard deviation (right).
  function drawMap() {
    const W = 380, H = 380, pad = { left: 46, right: 12, top: 12, bottom: 40 };
    const g = sizeCanvas(mapCanvas, W, H);
    g.clearRect(0, 0, W, H);
    const pw = W - pad.left - pad.right, ph = H - pad.top - pad.bottom;
    const X = v => pad.left + (v / 0.5) * pw;
    const Y = v => pad.top + (1 - v) * ph;

    g.strokeStyle = "#e3e3e6";
    g.strokeRect(pad.left, pad.top, pw, ph);
    g.fillStyle = "#949494";
    g.font = "italic 11px Inter, system-ui, sans-serif";
    g.textAlign = "left"; g.textBaseline = "top";
    g.fillText("easy to learn", pad.left + 6, pad.top + 4);
    g.textBaseline = "bottom";
    g.fillText("hard to learn", pad.left + 6, pad.top + ph - 4);
    g.textAlign = "right"; g.textBaseline = "middle";
    g.fillText("ambiguous", pad.left + pw - 6, Y(0.5));

    g.fillStyle = "#666666";
    g.font = "11px Inter, system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "top";
    for (const v of [0, 0.1, 0.2, 0.3, 0.4, 0.5]) g.fillText(String(v), X(v), pad.top + ph + 4);
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of [0, 0.25, 0.5, 0.75, 1]) g.fillText(String(v), pad.left - 5, Y(v));
    g.fillStyle = "#3d3d42";
    g.font = "600 11px Inter, system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "bottom";
    g.fillText("variability of the label's probability", pad.left + pw / 2, H - 2);
    g.save();
    g.translate(12, pad.top + ph / 2); g.rotate(-Math.PI / 2);
    g.textBaseline = "middle";
    g.fillText("mean probability of the label", 0, 0);
    g.restore();

    points = [];
    const order = Array.from({ length: n }, (_, i) => i);
    const inTab = i => tab === "all" || stats.category[i] === tab;
    order.sort((a, b) => inTab(a) - inTab(b));
    for (const i of order) {
      const x = X(Math.min(0.5, stats.variability[i])), y = Y(stats.mean[i]);
      const on = inTab(i);
      g.globalAlpha = on ? 0.9 : 0.18;
      g.beginPath();
      g.arc(x, y, on ? 3.4 : 2.4, 0, Math.PI * 2);
      g.fillStyle = COLOR[stats.category[i]] || "#64748b";
      g.fill();
      if (on) points.push({ i, x, y });
    }
    g.globalAlpha = 1;
    if (selected != null) {
      const x = X(Math.min(0.5, stats.variability[selected])), y = Y(stats.mean[selected]);
      g.beginPath(); g.arc(x, y, 7, 0, Math.PI * 2);
      g.strokeStyle = "#191919"; g.lineWidth = 2; g.stroke();
    }
  }

  function nearest(px, py) {
    let best = null, d = 7;
    for (const pt of points) {
      const e = Math.hypot(pt.x - px, pt.y - py);
      if (e <= d) { d = e; best = pt.i; }
    }
    return best;
  }

  mapCanvas.addEventListener("mousemove", e => {
    const i = stats && nearest(e.offsetX, e.offsetY);
    if (i == null) { tip.style.display = "none"; mapCanvas.style.cursor = "default"; return; }
    mapCanvas.style.cursor = "pointer";
    tip.innerHTML = `${images ? thumb(i, 56) + "<br>" : ""}#${s.indices[i]} · label <b>${esc(className(s.labels[i]))}</b>, predicted ${esc(className(stats.predicted[i]))} (${pct(stats.confidence[i])})<br>AUM ${fmt(stats.aum[i])} · forgotten ${stats.forgets[i]}×${s.texts ? `<br>${esc(clip(s.texts[i], 160))}` : ""}`;
    tip.style.display = "block";
    tip.style.left = Math.min(e.offsetX + 12, 380 - tip.offsetWidth) + "px";
    tip.style.top = e.offsetY + 12 + "px";
  });
  mapCanvas.addEventListener("mouseleave", () => (tip.style.display = "none"));
  mapCanvas.addEventListener("click", e => {
    const i = stats && nearest(e.offsetX, e.offsetY);
    if (i != null) select(i);
  });

  function select(i) {
    selected = selected === i ? null : i;
    pickNote = "";
    if (selected != null) ctx.pushEvent("select", { row: s.indices[selected] });
    render();
  }

  // A row picked in a linked widget: open it, in its category's tab.
  function pickRow(row) {
    const i = s.indices.indexOf(row);
    if (i < 0) { pickNote = ` · row ${row}, picked elsewhere, is not among the ${n} followed here`; render(); return; }
    if (!stats) { pending = row; return; }
    pending = null;
    pickNote = "";
    selected = i;
    if (tab !== "all" && stats.category[i] !== tab) tab = stats.category[i];
    chosen = true;
    render();
    // Scroll the list only, not the page.
    const box = $(".tx-list"), tr = box.querySelector(`tr[data-i="${i}"]`);
    if (tr) box.scrollTop += tr.getBoundingClientRect().top - box.getBoundingClientRect().top - box.clientHeight / 2;
  }

  function renderList() {
    const list = members();
    const shown = list.slice(0, MAX_ROWS);
    if (selected != null && !shown.includes(selected) && list.includes(selected)) shown.push(selected);
    const box = $(".tx-list");
    const scroll = box.scrollTop;
    // A sentence needs the room: what is left out here is in the detail of the example.
    const rest = cells => (s.texts ? "" : cells);
    const head = `<tr><th>example</th>${s.texts ? `<th style="text-align:left">text</th>` : ""}<th>label</th><th>predicted</th><th title="area under the margin">AUM</th>${rest(`<th title="forgetting events">forgotten</th><th>learned at</th>`)}<th>p(label) by epoch</th></tr>`;
    const body = shown
      .map(i => `<tr data-i="${i}" class="${i === selected ? "on" : ""}">
        <td class="cat"><i style="background:${COLOR[stats.category[i]]}"></i>${thumb(i, 28)}#${s.indices[i]}</td>
        ${s.texts ? `<td>${said(s.texts[i])}</td>` : ""}<td>${esc(className(s.labels[i]))}</td>
        <td>${esc(className(stats.predicted[i]))} ${pct(stats.confidence[i])}</td>
        <td>${fmt(stats.aum[i])}</td>${rest(`<td>${stats.forgets[i]}</td><td>${stats.learned_at[i] == null ? "-" : stats.learned_at[i] + 1}</td>`)}
        <td><canvas width="90" height="18"></canvas></td></tr>`)
      .join("");
    box.innerHTML = list.length
      ? `<table><thead>${head}</thead><tbody>${body}</tbody></table>${list.length > shown.length ? `<div class="tx-more">${list.length - shown.length} more not shown.</div>` : ""}`
      : `<div class="tx-more">None.</div>`;
    box.scrollTop = scroll;
    box.querySelectorAll("tbody tr").forEach(tr => {
      const i = Number(tr.dataset.i);
      tr.addEventListener("click", () => select(i));
      spark(tr.querySelector("canvas"), i);
    });
  }

  // The probability of the label epoch by epoch, red where the prediction was wrong.
  function spark(canvas, i) {
    const w = 90, h = 18;
    const g = sizeCanvas(canvas, w, h);
    const E = epochs.length;
    const X = k => (E > 1 ? at(k) * (w - 2) + 1 : w / 2);
    const Y = v => 1 + (1 - v) * (h - 2);
    g.strokeStyle = "#e3e3e6";
    g.beginPath(); g.moveTo(0, Y(0.5)); g.lineTo(w, Y(0.5)); g.stroke();
    g.lineWidth = 1.4;
    for (let k = 1; k < E; k++) {
      g.strokeStyle = predicted[k][i] === s.labels[i] ? "#257de0" : "#d23637";
      g.beginPath(); g.moveTo(X(k - 1), Y(p[k - 1][i])); g.lineTo(X(k), Y(p[k][i])); g.stroke();
    }
  }

  function renderDetail() {
    const box = $(".tx-detail");
    if (selected == null) { box.style.display = "none"; return; }
    const i = selected;
    const cat = CATEGORIES.find(c => c.id === stats.category[i]);
    box.style.display = "block";
    const inputs = images
      ? thumb(i, Math.max(84, images.w * 3))
      : s.texts ? ""
      : (s.inputs[i] || []).map((v, k) => `<span>${esc(s.features[k])}: <b>${isName(v) ? esc(v) : fmt(v)}</b></span>`).join("");
    box.innerHTML = `
      <div class="head">Example #${s.indices[i]} · label ${esc(className(s.labels[i]))} · <span style="color:${cat.color}">${cat.name.toLowerCase()}</span></div>
      ${s.texts ? `<div class="tx-text">${esc(s.texts[i])}</div>` : ""}
      <div class="chips"><span>predicted at the end: <b>${esc(className(stats.predicted[i]))}</b> (${pct(stats.confidence[i])})</span>
        <span>AUM <b>${fmt(stats.aum[i])}</b></span><span>forgotten <b>${stats.forgets[i]}×</b></span>
        <span>first right: <b>${stats.first_right[i] == null ? "never" : "epoch " + (stats.first_right[i] + 1)}</b></span>
        <span>learned for good: <b>${stats.learned_at[i] == null ? "no" : "epoch " + (stats.learned_at[i] + 1)}</b></span></div>
      <canvas class="tx-curve"></canvas>
      <div class="chips">${inputs}</div>
      <div class="tx-note">The line is the probability the model gives to the label, epoch by epoch; under it, the class predicted at each epoch. Click the example again to close.</div>`;
    curve(box.querySelector(".tx-curve"), i);
  }

  function curve(canvas, i) {
    const w = Math.min(Math.max(320, ctx.root.clientWidth - 30), 700), h = 150;
    const g = sizeCanvas(canvas, w, h);
    const pad = { left: 36, right: 8, top: 8, bottom: 34 };
    const pw = w - pad.left - pad.right, ph = h - pad.top - pad.bottom - 14;
    const E = epochs.length;
    const X = k => pad.left + (E > 1 ? at(k) * pw : pw / 2);
    const Y = v => pad.top + (1 - v) * ph;
    g.font = "11px Inter, system-ui, sans-serif";
    g.fillStyle = "#666666";
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of [0, 0.5, 1]) {
      g.fillText(String(v), pad.left - 5, Y(v));
      g.strokeStyle = v === 0.5 ? "#d2d2d7" : "#f2f2f4";
      g.setLineDash(v === 0.5 ? [4, 3] : []);
      g.beginPath(); g.moveTo(pad.left, Y(v)); g.lineTo(pad.left + pw, Y(v)); g.stroke();
    }
    g.setLineDash([]);
    g.strokeStyle = "#257de0"; g.lineWidth = 2;
    g.beginPath();
    for (let k = 0; k < E; k++) (k ? g.lineTo(X(k), Y(p[k][i])) : g.moveTo(X(k), Y(p[k][i])));
    g.stroke();

    // The predicted class at each epoch, as a strip of class colors.
    const top = pad.top + ph + 6;
    const bw = E > 1 ? pw / ((epochs[E - 1] - epochs[0] || E - 1) + 1) : pw; // of one epoch
    const from = k => pad.left + (E > 1 ? at(k) * (pw - bw) : 0);
    for (let k = 0; k < E; k++) {
      g.fillStyle = classColor(predicted[k][i]);
      const width = k + 1 < E ? from(k + 1) - from(k) : bw;
      g.fillRect(from(k), top, Math.max(1, width - 0.5), 10);
    }
    g.fillStyle = "#666666";
    g.textAlign = "left"; g.textBaseline = "top";
    g.fillText(`epoch ${epochs[0] + 1}`, pad.left, top + 13);
    g.textAlign = "right";
    g.fillText(`epoch ${epochs[E - 1] + 1}`, pad.left + pw, top + 13);
    g.textAlign = "center";
    const legend = s.classes.map(c => c.name).join(" · ");
    g.fillText(`predicted: ${legend}`, pad.left + pw / 2, top + 13);
    // Color key for the strip.
    let x = pad.left + pw / 2 - g.measureText(`predicted: ${legend}`).width / 2 + g.measureText("predicted: ").width;
    for (const c of s.classes) {
      const tw = g.measureText(c.name).width;
      g.fillStyle = classColor(c.id);
      g.fillRect(x, top + 25, tw, 2);
      x += tw + g.measureText(" · ").width;
    }
  }

  render();

  // Registered last: events sent before the module loaded arrive as soon as these are.
  // Without a model, the examples and their labels come with the first event.
  ctx.handleEvent("examples", d => { Object.assign(s, d); n = d.n; images = createImages(s.images); layout(); seen = []; epochs = []; p = []; predicted = []; stats = null; selected = null; render(); });
  ctx.handleEvent("left", ({ text }) => { $(".tx-left").textContent = text; });
  ctx.handleEvent("reset", () => { s.ended = null; $(".tx-error").style.display = "none"; $(".tx-left").textContent = ""; seen = []; epochs = []; p = []; predicted = []; stats = null; selected = null; render(); });
  ctx.handleEvent("update", u => { if (u.error) showError(u.error); else $(".tx-error").style.display = "none"; addColumns(u.columns); stats = u.stats; render(); if (pending != null) pickRow(pending); });
  ctx.handleEvent("select", ({ row }) => pickRow(row));
  ctx.handleEvent("error", e => showError(e.message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { s.ended = text; render(); });
}
