// Widget for Tycho.Kino.Anomaly: the error of each row that a model copies, with a threshold to
// drag; how it goes by epoch; which columns are copied; and the rows copied worst, up close.
import { esc, mount, note, num, pct, share, key, player, widthOf, epochName, awaits, scale, axes, sizeCanvas, ACCENT, INK, INK3, SURFACE, SERIES } from "./ui.js";
import { pushThinned } from "./history.js";
import { lineChart, hover } from "./chart.js";
import { createImages } from "./image.js";

const NORMAL = ACCENT, ODD = SERIES[1];

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const $ = mount(ctx, `
    <style>
      .an-two { display: flex; flex-wrap: wrap; gap: 14px 24px; margin: 8px 0; align-items: flex-start; }
      .an-cell { position: relative; min-width: 0; }
      .an-errors canvas { cursor: ew-resize; touch-action: none; border-radius: 6px; }
      .an-errors canvas:focus-visible { outline: none; box-shadow: var(--focus); }
      .an-says { min-height: 40px; margin: 6px 0 0; display: flex; gap: 10px; align-items: flex-start; }
      .an-says > div { flex: 1; }
      /* It keeps its place: the lines below do not move while the threshold is dragged. */
      .an-says button[hidden] { display: inline-flex; visibility: hidden; }
      .an-scroll { max-height: 420px; overflow: auto; border: 1px solid var(--line); border-radius: 10px; }
      .an-scroll table { width: 100%; }
      .an-scroll th { position: sticky; top: 0; background: white; z-index: 1; }
      .an-columns th { padding: 0 !important; }
      .an-columns th button { border: 0; box-shadow: none; background: none; height: 28px; width: 100%; padding: 0 10px; color: var(--ink2); justify-content: flex-start; }
      .an-columns th.n button { justify-content: flex-end; }
      .an-columns th[aria-sort] button { color: var(--ink); }
      .an-name { max-width: 190px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .an-bar { display: inline-block; vertical-align: middle; position: relative; width: 70px; height: 8px; border-radius: 4px; background: #efeff1; margin-left: 8px; }
      .an-bar i { position: absolute; left: 0; top: 0; height: 8px; border-radius: 4px; background: ${ACCENT}; }
      .an-head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 6px; }
      .an-row { min-width: 0; }
      .an-pics { display: flex; gap: 14px; flex-wrap: wrap; margin: 6px 0; }
      .an-pics div { font-size: 11px; color: var(--ink2); }
      .an-pics canvas { margin-bottom: 4px; border: 1px solid var(--line); }
      .an-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
      .an-thumb canvas { display: block; }
    </style>
    <div class="an">
      <div class="tv-error"></div>
      <div class="muted left" style="font-size:12px"></div>
      <div class="tv-head"><span class="tv-title">Anomalies, by the error of the copy</span><span class="tv-sub about"></span></div>
      <div class="tv-time"><button class="play"></button><input type="range" class="epochs" min="0" max="0" value="0" aria-label="Epoch"><span class="tv-sub epoch"></span></div>
      <div class="tv-stats"></div>
      <div class="findings"></div>
      <div class="an-two">
        <div class="an-cell an-errors"><div class="tv-panel-title">The error of each row</div><canvas tabindex="0" role="slider" aria-label="Threshold"></canvas><div class="tv-key"></div>
          <div class="an-says"><div></div><button class="back" hidden>Back to the chosen one</button></div></div>
        <div class="an-cell by-epoch"><div class="tv-panel-title"></div><canvas></canvas><div class="tv-tip" hidden></div><div class="tv-key"></div></div>
      </div>
      <div class="an-two">
        <div class="an-cell an-columns"><div class="tv-panel-title"></div><div class="an-scroll"><table class="tv-table"></table></div><div class="tv-caption"></div></div>
        <div class="an-cell an-list"><div class="an-head"></div><div class="an-scroll"><table class="tv-table"></table></div></div>
        <div class="an-row"></div>
      </div>
    </div>`);

  const N = data.n, THERE = data.there;
  const ok = Number.isFinite;
  let epochs = data.epochs, last = data.last;
  let at = epochs.length - 1, follow = true;
  // The threshold moved by hand, until it goes back to the chosen one.
  let hand = null;
  let list = "worst", sort = ["share", -1], row = null, geo = {}, width = 0, images = {};

  const some = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`;
  const at3 = v => num(+v.toPrecision(3));
  const old = () => at < epochs.length - 1;

  // What each threshold does in an epoch, from the one that flags no row to the one that flags all.
  function points(e) {
    if (!e.cache) {
      const flat = new Float32Array(Uint8Array.from(atob(e.points), c => c.charCodeAt(0)).buffer);
      const list = [];
      for (let i = 0; i < flat.length; i += 3) list.push({ t: flat[i], found: flat[i + 1], alarms: flat[i + 2] });
      Object.defineProperty(e, "cache", { value: list });
    }
    return e.cache;
  }

  const log = v => Math.log10(Math.max(v, 1e-30));

  // The threshold in use in the epoch shown. One moved by hand is the nearest that was sent.
  function now() {
    const e = epochs[at];
    if (!e || !ok(e.metrics.error)) return null;
    const m = e.metrics;
    if (hand === null) return { t: m.threshold, found: m.found, alarms: m.alarms, flagged: m.flagged };
    const p = points(e).reduce((a, b) => (Math.abs(log(b.t) - log(hand)) < Math.abs(log(a.t) - log(hand)) ? b : a));
    return { t: p.t, found: p.found, alarms: p.alarms, flagged: p.found + p.alarms };
  }

  // ---------- in numbers ----------

  function header() {
    const e = epochs[at], m = e && e.metrics, p = now();
    $(".about").textContent = `${N} rows${N < data.rows ? ` of ${data.rows}` : ""}${THERE === null ? "" : `, ${THERE === 1 ? "1 anomaly" : `${THERE} anomalies`}`}`;
    const slider = $(".epochs");
    slider.max = Math.max(0, epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? epochName(e.epoch) : data.ended || "waiting for the first epoch…";
    const tile = (v, l, tip = "") => `<div class="tv-stat"${tip ? ` title="${esc(tip)}"` : ""}><div class="v">${v}</div><div class="l">${esc(l)}</div></div>`;
    $(".tv-stats").innerHTML = !m ? "" : !p ? `<div class="muted">Nothing to measure: the copies of this epoch are not all numbers (NaN). Did the training diverge?</div>` : [
      THERE === null ? "" : tile(num(+m.auc.toFixed(3)), `AUC, ${m.auc_range.map(v => num(+v.toFixed(2))).join(" to ")} · ${num(+data.by_mean.auc.toFixed(3))} by the distance from the mean`,
        "How often an anomaly has a higher error than a normal row, of all the pairs. By chance it is 0.5. The distance from the mean of each column needs no model"),
      THERE === null ? "" : tile(num(+m.average_precision.toFixed(3)), `average precision · ${num(+data.by_mean.average_precision.toFixed(3))} by the distance from the mean`,
        `How well the anomalies come first. By chance it is ${num(+(THERE / N).toPrecision(2))}, the share of the rows that are anomalies`),
      THERE === null ? tile(`${p.flagged} <span class="muted" style="font-size:12px;font-weight:400">of ${N}</span>`, "rows flagged")
        : tile(`${p.found} <span class="muted" style="font-size:12px;font-weight:400">of ${THERE}</span>`, `anomalies found, with ${some(p.alarms, "false alarm")}`),
      tile(ok(m.copied) ? pct(m.copied) : "-", THERE === null ? "of what varies is copied" : "of what varies in the normal rows is copied",
        "100% is a perfect copy, and 0% one that is no better than the mean of each column"),
      tile(num(m.error), THERE === null ? "mean error of a row" : "mean error of a normal row"),
    ].join("");
    const findings = (last && last.findings) || [];
    $(".findings").innerHTML = (old() && findings.length ? `<div class="muted" style="font-size:12px">at the last epoch, not at the one shown</div>` : "") +
      findings.map(f => note({ level: f.level, title: f.title, text: f.detail, why: f.hint })).join("");
  }

  // ---------- the errors, and the threshold ----------

  const size = () => (width < 700 ? width : Math.floor((width - 24) / 2));

  function errors() {
    const w = size(), h = 240, canvas = $(".an-errors canvas"), e = epochs[at], p = now();
    $(".an-errors").style.width = `${w}px`;
    const g = sizeCanvas(canvas, w, h);
    geo.errors = null;
    if (!p) {
      g.fillStyle = INK3; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(e ? "No errors to draw." : "No epochs yet.", w / 2, h / 2);
      $(".an-errors .tv-key").innerHTML = ""; $(".an-says div").innerHTML = ""; $(".back").hidden = true;
      return;
    }
    const b = e.bins, count = b.normal.length, step = (b.high - b.low) / count;
    // Of each kind, as a share: a few anomalies are seen next to thousands of the others.
    const shares = [[b.normal, NORMAL]].concat(b.odd ? [[b.odd, ODD]] : []).map(([c, color]) => { const all = c.reduce((s, v) => s + v, 0); return [c.map(v => v / (all || 1)), color]; });
    const top = Math.max(...shares.flatMap(([s]) => s));
    const box = { l: 46, r: w - 14, t: 12, b: h - 36 };
    const X = scale(Math.pow(10, b.low), Math.pow(10, b.high), box.l, box.r, { log: true, tight: true, n: 5 });
    const Y = scale(0, top, box.b, box.t, { n: 4 });
    const digits = Y.ticks.every(v => Math.abs(100 * v - Math.round(100 * v)) < 1e-6) ? 0 : 1;
    Y.format = v => share(v, digits);
    axes(g, box, { x: X, y: Y, xLabel: "error of the row", yLabel: "" });
    const x = i => X.scale(Math.pow(10, b.low + i * step));
    // What is flagged is behind, to the right of the threshold.
    const tx = Math.max(box.l, Math.min(box.r, X.scale(Math.max(p.t, 1e-30))));
    g.fillStyle = "rgba(0,0,0,.045)"; g.fillRect(tx, box.t, box.r - tx, box.b - box.t);
    for (const [s, color] of shares) {
      g.beginPath(); g.moveTo(x(0), Y.scale(0));
      s.forEach((v, i) => { g.lineTo(x(i), Y.scale(v)); g.lineTo(x(i + 1), Y.scale(v)); });
      g.lineTo(x(count), Y.scale(0)); g.closePath();
      g.globalAlpha = 0.18; g.fillStyle = color; g.fill();
      g.globalAlpha = 1; g.strokeStyle = color; g.lineWidth = 1.5; g.lineJoin = "round"; g.stroke();
    }
    g.strokeStyle = INK; g.lineWidth = 2; g.beginPath(); g.moveTo(tx, box.t); g.lineTo(tx, box.b); g.stroke();
    g.fillStyle = INK; g.strokeStyle = SURFACE; g.beginPath(); g.arc(tx, box.t + 4, 6, 0, 2 * Math.PI); g.fill(); g.stroke();
    geo.errors = { box, back: px => Math.pow(10, log(X.domain[0]) + ((px - box.l) / (box.r - box.l)) * (log(X.domain[1]) - log(X.domain[0]))) };
    canvas.setAttribute("aria-valuetext", `${at3(p.t)}, ${some(p.flagged, "row")} flagged`);
    canvas.setAttribute("aria-valuenow", String(p.t));
    $(".an-errors .tv-key").innerHTML = THERE === null ? "" : key("box", NORMAL, "normal rows") + key("box", ODD, "anomalies") + `<span class="muted">each as a share of its own</span>`;
    const flagged = `From an error of <b>${at3(p.t)}</b> on, ${some(p.flagged, "row")} flagged (${share(p.flagged / N, 1)})`;
    $(".an-says div").innerHTML = (THERE === null ? `${flagged}.` : `${flagged}: finds <b>${p.found}</b> of the ${THERE}, with <b>${p.alarms}</b> ${p.alarms === 1 ? "false alarm" : "false alarms"}${p.flagged ? `. ${share(p.found / p.flagged)} of the flagged are anomalies` : ""}.`) +
      `<div class="muted" style="font-size:12px">${hand === null ? `Chosen ${esc(data.goal)}. Drag it to see another.` : "Moved by hand."}</div>`;
    $(".back").hidden = hand === null;
  }

  function moved() { header(); errors(); rows(); }

  // ---------- by epoch ----------

  function byEpoch() {
    const w = size(), e = epochs[at], canvas = $(".by-epoch canvas");
    $(".by-epoch").style.width = `${w}px`;
    const line = f => epochs.map(x => [x.epoch + 1, x.metrics[f]]).filter(p => ok(p[1]));
    const across = v => (epochs.length ? [[epochs[0].epoch + 1, v], [epochs[epochs.length - 1].epoch + 1, v]] : []);
    $(".by-epoch .tv-panel-title").textContent = THERE === null ? "The mean error, by epoch" : "How well the anomalies come first, by epoch";
    const series = THERE === null ? [{ label: "error", color: ACCENT, points: line("error") }] : [
      { label: "AUC", color: ACCENT, points: line("auc") },
      { label: "AUC by the distance from the mean", color: ACCENT, dashed: true, bare: true, width: 1.5, points: across(data.by_mean.auc) },
      { label: "average precision", color: SERIES[2], points: line("average_precision") },
      { label: "average precision by the distance from the mean", color: SERIES[2], dashed: true, bare: true, width: 1.5, points: across(data.by_mean.average_precision) },
    ];
    geo.epochs = lineChart(canvas, { width: w, height: 240, xLabel: "epoch", integerX: true, empty: "No epochs yet.", yDomain: THERE === null ? null : [0, 1], series });
    if (geo.epochs && e && epochs.length > 1) {
      const g = canvas.getContext("2d"), x = Math.round(geo.epochs.X(e.epoch + 1)) + 0.5;
      g.save(); g.strokeStyle = INK3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, geo.epochs.box.t); g.lineTo(x, geo.epochs.box.b); g.stroke(); g.restore();
    }
    $(".by-epoch .tv-key").innerHTML = !geo.epochs || THERE === null ? "" : key("line", ACCENT, "AUC") + key("line", SERIES[2], "average precision") + key("dash", INK3, "by the distance from the mean");
  }

  // ---------- the columns ----------

  const bar = v => `<span class="an-bar"><i style="width:${(100 * Math.max(0, Math.min(1, v))).toFixed(1)}%"></i></span>`;
  const times = v => (!ok(v) ? "-" : v >= 9.95 ? `${num(Math.round(v))}×` : `${num(+v.toFixed(1))}×`);

  function columns() {
    const cs = (last && last.columns) || [], cell = $(".an-columns");
    cell.style.display = cs.length ? "" : "none";
    if (!cs.length) return;
    cell.style.width = `${size()}px`;
    $(".an-columns .tv-panel-title").innerHTML = `Where the error is${old() ? ` <span class="muted" style="font-weight:400">at the last epoch</span>` : ""}`;
    const heads = [["name", data.kind === "steps" ? "feature" : "column", ""], ["share", "of the error", "How much of all the error is of this column"],
      ["copied", "copied", "How much of what varies in it is in the copies: 0% is no better than its mean"]]
      .concat(THERE === null ? [] : [["times", "in the anomalies", "How many times higher its error is in the anomalies than in the normal rows"]]);
    const [by, way] = sort, most = Math.max(...cs.map(c => c.share || 0));
    // What is not known goes last, either way.
    const sorted = [...cs].sort((a, b) => (by === "name" ? way * a.name.localeCompare(b.name, undefined, { numeric: true }) : ok(a[by]) && ok(b[by]) ? way * (a[by] - b[by]) : ok(b[by]) - ok(a[by])));
    const box = $(".an-columns .an-scroll"), top = box.scrollTop;
    $(".an-columns table").innerHTML = `<thead><tr>${heads.map(([id, text, tip]) => `<th${id === "name" ? "" : ` class="n"`}${id === by ? ` aria-sort="${way > 0 ? "ascending" : "descending"}"` : ""}><button data-by="${id}" title="${tip}">${text}${id === by ? (way > 0 ? " ↑" : " ↓") : ""}</button></th>`).join("")}</tr></thead><tbody>` +
      sorted.map(c => `<tr><td><div class="an-name" title="${esc(c.name)}">${esc(c.name)}</div></td><td class="n">${ok(c.share) ? share(c.share, 1) + bar(c.share / (most || 1)) : "-"}</td><td class="n">${ok(c.copied) ? share(Math.max(0, c.copied)) : `<span class="muted" title="It is the same in every row">-</span>`}</td>${THERE === null ? "" : `<td class="n">${times(c.times)}</td>`}</tr>`).join("") + "</tbody>";
    box.scrollTop = top;
    for (const b of box.querySelectorAll("button")) b.onclick = () => {
      const id = b.dataset.by;
      sort = [id, id === by ? -way : id === "name" ? 1 : -1];
      columns();
      box.scrollTop = 0; box.querySelector(`button[data-by="${id}"]`).focus();
    };
    $(".an-columns .tv-caption").textContent = cs.length < data.groups ? `The ${cs.length} with most of the error, of ${data.groups}.` : "";
  }

  // ---------- the rows ----------

  const pictures = kind => images[kind] || (images[kind] = createImages(last.rows.drawn[kind]));

  function rows() {
    const r = last && last.rows, cell = $(".an-list");
    cell.style.display = r ? "" : "none";
    if (!r) { $(".an-row").innerHTML = ""; return; }
    cell.style.width = `${size()}px`;
    // Next to the list there is room for the pictures of one.
    const room = data.kind === "image" ? size() : width;
    $(".an-row").style.width = `${room}px`;
    if (THERE === null) list = "worst";
    // Of a series, the features; each step alone says little.
    const fits = s => (r.drawn && r.drawn.of ? r.drawn.of[s.place].parts : s.cells);
    $(".an-head").innerHTML = (THERE === null ? `<span class="tv-panel-title" style="margin:0">The rows copied worst</span>` :
      `<span class="tv-seg"><button data-list="worst"${list === "worst" ? ` class="active"` : ""}>Copied worst</button><button data-list="best"${list === "best" ? ` class="active"` : ""}>Anomalies copied best</button></span>`) +
      (old() ? `<span class="muted">at the last epoch</span>` : "");
    for (const b of $(".an-head").querySelectorAll("button")) b.onclick = () => { list = b.dataset.list; rows(); };
    const shown = r[list].map(i => ({ ...r.rows[i], place: i }));
    // The one up close: the one chosen, or the first.
    const close = shown.find(s => s.row === row) || (r.rows.some(s => s.row === row) ? { ...r.rows.find(s => s.row === row), place: r.rows.findIndex(s => s.row === row) } : shown[0]);
    const p = old() ? null : now(), pics = data.kind === "image";
    $(".an-list table").innerHTML = `<thead><tr><th class="n">row</th>${pics ? "<th></th>" : ""}<th class="n">error</th>${THERE === null ? "" : "<th></th>"}<th></th>${pics ? "" : "<th>what does not fit</th>"}</tr></thead><tbody>` +
      shown.map(s => `<tr class="row${close && s.row === close.row ? " picked" : ""}" data-row="${s.row}" tabindex="0"><td class="n">${s.row}</td>${pics ? `<td class="an-thumb" data-i="${s.place}"></td>` : ""}<td class="n">${num(s.error)}</td>${THERE === null ? "" : `<td><span class="an-dot" style="background:${s.anomaly ? ODD : NORMAL}"></span>${s.anomaly ? "anomaly" : "normal"}</td>`}<td class="muted">${(p ? s.error >= p.t : s.flagged) ? "flagged" : ""}</td>${pics ? "" : `<td><div class="an-name" title="${esc(fits(s).map(c => c.name).join(", "))}">${fits(s).slice(0, 3).map(c => `${esc(c.name)} <span class="muted">${share(c.share)}</span>`).join(", ")}</div></td>`}</tr>`).join("") + "</tbody>";
    if (pics) for (const td of $(".an-list").querySelectorAll(".an-thumb")) td.append(pictures("x").element(Number(td.dataset.i), 28 / Math.max(data.picture.w, data.picture.h)));
    for (const tr of $(".an-list").querySelectorAll("tr.row")) {
      const choose = () => {
        row = Number(tr.dataset.row);
        if (data.linked) ctx.pushEvent("select", { row });
        rows();
      };
      tr.onclick = choose;
      tr.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); choose(); const again = $(`.an-list tr[data-row="${row}"]`); if (again) again.focus(); } };
    }
    upClose(close, r.drawn, room);
  }

  function upClose(s, drawn, room) {
    const box = $(".an-row");
    if (!s) { box.innerHTML = ""; return; }
    const title = `<div class="tv-panel-title">Row ${s.row}, up close <span class="muted" style="font-weight:400">error ${num(s.error)}${THERE === null ? "" : s.anomaly ? ", an anomaly" : ", a normal row"}</span></div>`;
    if (data.kind === "image") {
      const { w, h } = data.picture, by = Math.max(1, Math.min(8, Math.min(220, (room - 34) / 3) / Math.max(w, h)));
      box.innerHTML = `${title}<div class="an-pics"></div>`;
      for (const [kind, text] of [["x", "as it is"], ["copies", "its copy"], ["away", "where they differ, white the most"]]) {
        const d = document.createElement("div"), t = document.createElement("span");
        t.textContent = text; d.append(pictures(kind).element(s.place, by), t); $(".an-pics").append(d);
      }
      return;
    }
    const chart = data.kind === "steps" ? `<div class="an-cell an-series"><canvas></canvas><div class="tv-tip" hidden></div><div class="tv-key"></div></div>` : "";
    const how = THERE === null ? "How many times higher the error is than usual in this column" : "How many times higher the error is than in the normal rows";
    box.innerHTML = `${title}${chart}<div style="overflow-x:auto"><table class="tv-table"><tr><th>${data.kind === "steps" ? "feature and step" : "column"}</th><th class="n">value</th><th class="n">copy</th><th class="n" title="How much of the error of this row">of its error</th><th class="n" title="${how}">than usual</th></tr>` +
      s.cells.map(c => `<tr><td><div class="an-name" style="max-width:320px" title="${esc(c.name)}">${esc(c.name)}</div></td><td class="n">${num(c.value)}</td><td class="n">${num(c.copy)}</td><td class="n">${ok(c.share) ? share(c.share) + bar(c.share) : "-"}</td><td class="n">${times(c.times)}</td></tr>`).join("") + "</table></div>" +
      (s.cells.length < data.k ? `<div class="tv-caption">The ${s.cells.length} with most of the error, of ${data.k}.</div>` : "");
    if (!drawn || data.kind !== "steps") return;
    const f = drawn.of[s.place], canvas = $(".an-series canvas"), of = v => v.map((y, i) => [drawn.steps[i] + 1, y]);
    const g = lineChart(canvas, { width: Math.min(width, 720), height: 200, xLabel: "step", integerX: true, series: [{ label: f.name, color: INK, bare: true, points: of(f.x) }, { label: "its copy", color: ACCENT, bare: true, points: of(f.copies) }] });
    $(".an-series .tv-key").innerHTML = key("line", INK, `${f.name}, the feature copied worst`) + key("line", ACCENT, "its copy");
    hover(canvas, $(".an-series .tv-tip"), () => g, "step");
  }

  // ---------- all of it ----------

  function draw() {
    width = widthOf(ctx.root, 320, 1100);
    header(); errors(); byEpoch(); columns(); rows();
  }

  hover($(".by-epoch canvas"), $(".by-epoch .tv-tip"), () => geo.epochs, "epoch");
  {
    const canvas = $(".an-errors canvas");
    let dragging = false;
    const put = ev => {
      if (!geo.errors) return;
      hand = geo.errors.back(ev.clientX - canvas.getBoundingClientRect().left);
      moved();
    };
    canvas.addEventListener("pointerdown", ev => {
      dragging = true; put(ev);
      try { canvas.setPointerCapture(ev.pointerId); } catch { /* the pointer is already gone */ }
    });
    canvas.addEventListener("pointermove", ev => { if (dragging) put(ev); });
    canvas.addEventListener("pointerup", () => { dragging = false; });
    canvas.addEventListener("pointercancel", () => { dragging = false; });
    canvas.addEventListener("keydown", ev => {
      const way = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[ev.key], p = now();
      if (!way || !p) return;
      ev.preventDefault();
      // The next threshold on that side.
      const side = points(epochs[at]).filter(q => (way > 0 ? q.t > p.t : q.t < p.t));
      if (side.length) { hand = (way > 0 ? side[side.length - 1] : side[0]).t; moved(); }
    });
  }
  $(".back").onclick = () => { hand = null; moved(); };
  $(".epochs").oninput = ev => { play.stop(); at = Number(ev.target.value); follow = at === epochs.length - 1; draw(); };
  const play = player($(".play"), first => {
    if (!epochs.length) return false;
    if (at >= epochs.length - 1) { if (!first) { follow = true; return false; } at = 0; } else at++;
    follow = false; draw();
  });

  const complain = message => { $(".tv-error").textContent = message ? `Could not measure: ${message}` : ""; };
  complain(data.error);
  $(".left").textContent = data.left || "";
  draw();
  if (window.ResizeObserver) new ResizeObserver(() => { if (Math.abs(widthOf(ctx.root, 320, 1100) - width) > 2) draw(); }).observe(ctx.root);

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("update", u => {
    const shown = epochs[at];
    for (const e of u.epochs) pushThinned(epochs, e, data.keep);
    last = u.last; images = {};
    complain(u.error);
    const still = epochs.indexOf(shown);
    at = (follow && !play.playing()) || still < 0 ? epochs.length - 1 : still;
    draw();
  });
  ctx.handleEvent("select", s => { row = s.row; rows(); });
  ctx.handleEvent("left", ({ text }) => { $(".left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });
  ctx.handleEvent("reset", () => {
    play.stop(); complain(""); data.ended = null; $(".left").textContent = "";
    epochs = []; last = null; images = {}; at = -1; follow = true; hand = null; row = null; draw();
  });
}
