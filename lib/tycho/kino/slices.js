// Widget for Tycho.Kino.Slices: the error by group at an epoch (bars with their
// uncertainty), by epoch (a line per group), the slices found where the errors
// concentrate, and the findings, with a slider and ▶.
import { esc, sizeCanvas, LEVEL, seriesColor, mount, clip, awaits } from "./ui.js";
import { put } from "./history.js";
import { fmt, ticks, lineChart, hover } from "./chart.js";

const GREEN = "#0aac23", GRAY = "#949494", PICK = "#191919", BAR = "rgba(37, 125, 224, 0.6)", BAD = "rgba(210, 54, 55, 0.65)";
const LEVELS = { ...LEVEL, good: { color: GREEN, bg: "#eef8f0", label: "good" } };
const MAX_BARS = 30, MAX_LINES = 8;

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const $ = mount(ctx, `
    <style>
      .sl-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
      .sl-bar input[type=range] { width: 220px; }
      .sl-findings { display: flex; flex-direction: column; gap: 5px; margin: 4px 0 10px; max-width: 900px; }
      .sl-finding { border-left: 3px solid; padding: 4px 9px; border-radius: 3px; }
      .sl-finding b { margin-right: 6px; }
      .sl-grid { display: flex; flex-wrap: wrap; gap: 12px 26px; }
      .sl-cell { position: relative; }
      .sl-cell .title { font-weight: 600; margin-bottom: 2px; }
      .sl-found { border-collapse: collapse; margin-top: 10px; font-size: 12px; }
      .sl-found th, .sl-found td { padding: 3px 9px; text-align: left; border-bottom: 1px solid #f2f2f4; }
      .sl-found td.n { text-align: right; font-variant-numeric: tabular-nums; }
      .sl-found tr.row { cursor: pointer; }
      .sl-found tr.row:hover, .sl-found tr.picked { background: #f2f2f4; }
      .sl-said { margin: 8px 0 2px; max-width: 860px; font-size: 12.5px; line-height: 1.45; }
      .sl-said > div { padding: 2px 0; }
      .sl-error { color: #c42b2c; }
      .sl-left:empty { display: none; }
      .sl-left { margin-bottom: 6px; }
      .sl-key { display: flex; flex-wrap: wrap; gap: 2px 10px; max-width: 420px; font-size: 11px; color: #55555c; }
    </style>
    <div class="sl">
      <div class="sl-error"></div>
      <div class="muted sl-left"></div>
      <div class="sl-bar"><b class="title"></b><button class="play">▶</button><input type="range" class="slider" min="0" max="0" value="0"><span class="epoch muted"></span><label class="muted">by <select class="by"></select></label></div>
      <div class="sl-findings"></div>
      <div class="sl-grid">
        <div class="sl-cell"><div class="title bars-title"></div><canvas class="bars"></canvas><div class="sl-tip tv-tip" hidden></div></div>
        <div class="sl-cell"><div class="title lines-title"></div><canvas class="lines"></canvas><div class="sl-key"></div><div class="sl-tip tv-tip" hidden></div></div>
      </div>
      <div class="found"></div>
      <div class="muted legend" style="font-size:12px;margin-top:6px"></div>
    </div>`);
  let at = data.epochs.length - 1;
  let follow = true;
  let by = data.groupings.length ? 0 : "found"; // a grouping's index, or "found"
  let picked = null;                              // a slice found, by position
  let timer = null, barHits = [], lineGeo = null;
  // The worst first, by what is sure of them: 1 wrong of 1 says less than 60 of 80. (The low
  // end of what a rate may be, Wilson's interval; two standard errors below a mean.)
  const sure = (error, se, n) => {
    if (typeof error !== "number") return -Infinity;
    if (!data.rate) return n > 1 ? error - 2 * (se || 0) : -Infinity;
    return n > 0 ? (error + 2 / n - 2 * Math.sqrt((error * (1 - error) + 1 / n) / n)) / (1 + 4 / n) : -Infinity;
  };
  const value = v => (typeof v !== "number" ? "-" : data.rate ? `${(v * 100).toFixed(1)}%` : fmt(v));

  function selector() {
    const opts = data.groupings.map((g, i) => `<option value="${i}">${esc(g.name)}</option>`);
    if (data.searched) opts.push(`<option value="found">slices found</option>`);
    const sel = $(".by");
    if (sel.options.length !== opts.length) sel.innerHTML = opts.join("");
    sel.value = String(by);
  }
  $(".by").onchange = ev => { by = ev.target.value === "found" ? "found" : Number(ev.target.value); draw(); };

  // With group: (rows that go together), how many of them these rows are from.
  const units = n => (data.group && typeof n === "number" ? `, ${esc(data.group.name)}: ${n}` : "");

  // The groups shown at an epoch: {label, count, units, error, se, color}.
  function groupsAt(e) {
    if (!e) return [];
    if (by === "found") {
      return (data.found || []).map((s, i) => {
        const h = s.history.find(p => p[0] === e.epoch);
        return { label: s.text, count: s.count, units: s.units, error: h ? h[1] : null, se: null, color: seriesColor(i), i };
      });
    }
    const g = data.groupings[by], stats = e.groups[by] || [];
    return g.labels.map((label, j) => ({
      label, count: g.counts[j], units: g.units ? g.units[j] : null, error: stats[j] ? stats[j][0] : null, se: stats[j] ? stats[j][1] : null, j,
    }));
  }

  function bars(e) {
    let groups = groupsAt(e).filter(g => typeof g.error === "number");
    const many = groups.length > MAX_BARS;
    if (many) groups = groups.sort((a, b) => sure(b.error, b.se, b.units || b.count) - sure(a.error, a.se, a.units || a.count)).slice(0, MAX_BARS);
    const W = 430, rowH = 20, labelW = 200, pad = { t: 8, b: 26, r: 50 };
    const h = Math.max(80, pad.t + pad.b + rowH * groups.length);
    const g = sizeCanvas($(".bars"), W, h);
    g.font = "11px Inter, system-ui, sans-serif";
    $(".bars-title").textContent = `${cap(data.metric)} by ${by === "found" ? "slice found" : data.groupings[by].name}${e ? `, epoch ${e.epoch + 1}` : ""}${many ? ` (the ${MAX_BARS} worst)` : ""}`;
    if (!groups.length) {
      g.fillStyle = GRAY; g.textAlign = "center";
      g.fillText(!data.epochs.length ? "No epochs yet." : typeof e.error !== "number" ? "No error to measure at this epoch." : by === "found" ? "No slice stands out." : "No group to show at this epoch.", W / 2, h / 2);
      return [];
    }
    // Two standard errors above a rate can pass 100%, and the rate cannot.
    const high = x => { const v = x.error + 2 * (x.se || 0); return data.rate ? Math.min(1, v) : v; };
    const top = Math.max(0, e.error || 0, ...groups.map(high)) * 1.08 || (e.signed ? 0 : 1);
    const low = e.signed ? Math.min(0, e.error || 0, ...groups.map(x => x.error - 2 * (x.se || 0))) * 1.08 : 0;
    const X = v => labelW + ((v - low) / (top - low || 1)) * (W - labelW - pad.r);
    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(low, top, 4)) {
      g.beginPath(); g.moveTo(X(t), pad.t); g.lineTo(X(t), h - pad.b); g.stroke();
      g.fillText(value(t), X(t), h - pad.b + 4);
    }
    const hits = [];
    groups.forEach((x, k) => {
      const y = pad.t + k * rowH;
      const worse = typeof e.error === "number" && x.error > e.error;
      g.fillStyle = x.color || (worse ? BAD : BAR);
      g.globalAlpha = by === "found" && picked !== null && picked !== x.i ? 0.35 : 1;
      g.fillRect(Math.min(X(0), X(x.error)), y + 3, Math.abs(X(x.error) - X(0)), rowH - 6);
      g.globalAlpha = 1;
      if (x.se) {
        g.strokeStyle = PICK; g.lineWidth = 1;
        const lo = X(Math.max(low, x.error - 2 * x.se)), hi = X(high(x)), m = y + rowH / 2;
        g.beginPath(); g.moveTo(lo, m); g.lineTo(hi, m); g.moveTo(lo, m - 3); g.lineTo(lo, m + 3); g.moveTo(hi, m - 3); g.lineTo(hi, m + 3); g.stroke();
      }
      g.fillStyle = "#3d3d42"; g.textAlign = "right"; g.textBaseline = "middle";
      g.fillText(short(x.label, 32), labelW - 6, y + rowH / 2);
      g.textAlign = "left"; g.fillStyle = "#666666";
      g.fillText(String(x.count), W - pad.r + 6, y + rowH / 2);
      hits.push({ y0: y, y1: y + rowH, x });
    });
    if (typeof e.error === "number") {
      g.strokeStyle = PICK; g.setLineDash([4, 3]); g.lineWidth = 1;
      g.beginPath(); g.moveTo(X(e.error), pad.t); g.lineTo(X(e.error), h - pad.b); g.stroke(); g.setLineDash([]);
    }
    return hits;
  }

  function lines(e) {
    const ep = data.epochs;
    const overall = { label: "average", color: PICK, dashed: true, points: ep.map(x => [x.epoch + 1, x.error]) };
    let series;
    if (by === "found") {
      series = (data.found || []).map((s, i) => ({ label: short(s.text, 40), color: seriesColor(i), faint: picked !== null && picked !== i, points: s.history }));
      $(".lines-title").textContent = `${cap(data.metric)} of the slices found, by epoch`;
    } else {
      const g = data.groupings[by], last = ep[ep.length - 1];
      let idx = g.labels.map((_, j) => j), told = [];
      if (idx.length > MAX_LINES && last && last.groups[by]) {
        const err = j => (last.groups[by][j] ? sure(...last.groups[by][j], g.units ? g.units[j] : g.counts[j]) : -Infinity);
        idx = idx.sort((a, b) => err(b) - err(a));
        // The one a finding says got worse has its line, even when it is not among the worst.
        const worse = j => (data.findings || []).some(f => f.id === "got_worse" && [g.labels[j], `“${g.labels[j]}”`].some(l => f.title.startsWith(`${l} got worse`)));
        told = idx.slice(MAX_LINES).filter(worse).slice(0, 1);
        idx = [...idx.slice(0, MAX_LINES - told.length), ...told];
      }
      series = idx.map((j, k) => ({ label: g.labels[j], color: seriesColor(k), points: ep.map(x => [x.epoch + 1, x.groups[by] && x.groups[by][j] ? x.groups[by][j][0] : null]) }));
      $(".lines-title").textContent = `${cap(data.metric)} by ${g.name}, by epoch${g.labels.length > MAX_LINES ? ` (the ${MAX_LINES - told.length} worst${told.map(j => `, and ${short(g.labels[j], 24)}`).join("")})` : ""}`;
    }
    const mark = e ? [{ label: "shown", color: PICK, points: [[e.epoch + 1, e.error]] }] : [];
    lineGeo = lineChart($(".lines"), { series: [...series, overall, ...mark], width: 420, height: 240, xLabel: "epoch", integerX: true, empty: "No epochs yet." });
    $(".sl-key").innerHTML = ep.length
      ? [...series.filter(s => !s.faint), overall].map(s => `<span><span style="color:${s.color}">${s.dashed ? "┅" : "■"}</span> ${esc(short(s.label, 36))}</span>`).join("")
      : "";
  }

  // The predictions a training sends (`sent`) come with their rows, and not with options given here.
  function notSearched() {
    const by = data.sent ? "" : ", or give groups with by:";
    return {
      asked: data.sent
        ? "Not searched for slices: the training sent its answers without the rows they are of (its inputs), or discover: false was given."
        : "Not searched for slices, as asked (discover: false).",
      ids: `Not searched for slices: its rows are ids of words, and a range of them says nothing. ${data.sent ? "Send the texts themselves as the inputs" : "Say what each row says with text:"}${by}.`,
      wide: `Not searched for slices: over 200 columns, they need names (${data.sent ? "features, sent with the predictions" : "features:"})${by}.`,
      shape: `Slices are searched in the columns of a table, and the rows here are not one (images, sequences).${data.sent || data.groupings.length > 1 ? "" : " Give groups of them with by: to compare their errors."}`,
    }[data.why_not];
  }

  function found() {
    const list = data.found || [];
    if (!data.searched) { $(".found").innerHTML = `<div class="muted" style="margin-top:8px">${notSearched()}</div>`; return; }
    // The search is over the errors of the last epoch.
    const last = data.epochs[data.epochs.length - 1];
    if (last && typeof last.error !== "number") { $(".found").innerHTML = `<div class="muted" style="margin-top:8px">No slices to search for: the last epoch has no error to measure.</div>`; return; }
    if (!list.length) { $(".found").innerHTML = data.epochs.length ? `<div class="muted" style="margin-top:8px">No slice found among ${data.conditions} conditions${data.pairs === false ? "" : " and their pairs"}.</div>` : ""; return; }
    $(".found").innerHTML = `<table class="sl-found"><tr><th></th><th>where the errors concentrate</th><th>examples</th><th>${esc(data.metric)}</th><th>average</th><th>×</th>${data.confirm ? `<th>on the ${data.confirm} rows kept to check</th>` : ""}</tr>${list.map((s, i) => `
      <tr class="row${picked === i ? " picked" : ""}" data-i="${i}"><td><span style="color:${seriesColor(i)}">■</span></td><td>${esc(s.text)}</td><td class="n">${s.count} (${(s.share * 100).toFixed(1)}%${units(s.units)})</td><td class="n">${value(s.error)}</td><td class="n">${value(s.overall)}</td><td class="n">${s.lift ? s.lift.toFixed(1) : "-"}</td>${data.confirm ? `<td>${checked(s.confirm)}</td>` : ""}</tr>`).join("")}</table>${said(picked ?? 0)}`;
    ctx.root.querySelectorAll(".sl-found tr.row").forEach(tr => (tr.onclick = () => {
      const i = Number(tr.dataset.i);
      picked = picked === i ? null : i; by = "found"; draw();
    }));
  }

  // What the rows a slice gets most wrong say.
  function said(i) {
    const s = data.found[i];
    if (!s || !s.examples || !s.examples.length) return "";
    return `<div class="sl-said"><div class="muted">${s.examples.length === 1 ? "The example" : `${s.examples.length} of the examples`} it gets wrong where ${esc(s.text)}${data.found.length > 1 ? " (click another slice for its own)" : ""}</div>${s.examples.map(e =>
      `<div><span class="muted">row ${e.row}</span> ${esc(clip(e.text, 400))}</div>`).join("")}</div>`;
  }

  // What a slice found is on the rows the search did not see.
  function checked(c) {
    if (!c || !c.count) return `<span class="muted">no example of it</span>`;
    const held = c.held ? `<b style="color:${GREEN}">✓ held</b>` : `<span class="muted">✗ did not hold</span>`;
    return `${held}: ${value(c.error)} against ${value(c.overall)} (${c.count} examples${units(c.units)})`;
  }

  function findings() {
    $(".sl-findings").innerHTML = (data.findings || []).map(f => {
      const l = LEVELS[f.level] || LEVELS.info;
      return `<div class="sl-finding" style="border-color:${l.color};background:${l.bg}"><b style="color:${l.color}">${esc(f.title)}</b>${esc(f.detail)}</div>`;
    }).join("");
  }

  function draw() {
    selector();
    const e = data.epochs[at];
    $(".title").textContent = `Slices: ${data.metric}, ${data.n} examples${data.group ? ` (${data.group.name}: ${data.group.count})` : ""}`;
    const slider = $(".slider");
    slider.max = Math.max(0, data.epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? `epoch ${e.epoch + 1} (${at + 1} of ${data.epochs.length})` : data.ended || "waiting for the first epoch…";
    $(".legend").innerHTML = by === "found"
      ? "bars: each slice's error at the epoch; dashed: the average · the slices are searched at the last epoch, and followed back to the first · click a row to pick it out"
      : `bars: the error of each group at the epoch, ± two standard errors${data.group ? ` (rows of the same ${esc(data.group.name)} count together)` : ""}; <span style="color:#c42b2c">red</span>: above the average (dashed) · the number on the right: its examples${data.groupings[by].labels.length > MAX_LINES ? " · the worst are told by what is sure: 1 wrong of 1 says less than 60 of 80" : ""}`;
    findings();
    barHits = bars(e);
    lines(e);
    found();
  }

  const cap = s => s.charAt(0).toUpperCase() + s.slice(1);
  const short = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

  const barTip = $(".bars").parentNode.querySelector(".sl-tip");
  $(".bars").onmousemove = ev => {
    const r = $(".bars").getBoundingClientRect(), my = ev.clientY - r.top, mx = ev.clientX - r.left;
    const h = barHits.find(h => my >= h.y0 && my < h.y1);
    if (!h) { barTip.hidden = true; return; }
    const x = h.x;
    barTip.innerHTML = `${esc(x.label)}<br>${x.count} examples${units(x.units)}, ${esc(data.metric)} ${value(x.error)}${x.se ? ` ± ${value(2 * x.se)}` : ""}`;
    barTip.hidden = false; barTip.style.left = `${Math.min(mx + 12, r.width - 220)}px`; barTip.style.top = `${my + 12}px`;
  };
  $(".bars").onmouseleave = () => (barTip.hidden = true);
  hover($(".lines"), $(".lines").parentNode.querySelector(".sl-tip"), () => lineGeo, "epoch");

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

  const complain = message => { $(".sl-error").textContent = message ? `Could not measure: ${message}` : ""; };
  // Before the handlers: an event that came before them is handed over as they are
  // registered, and is newer than the payload.
  complain(data.error);
  $(".sl-left").textContent = data.left || "";
  ctx.handleEvent("update", u => {
    u.epochs.forEach(e => put(data.epochs, e));
    data.found = u.found;
    data.findings = u.findings;
    if (picked !== null && picked >= data.found.length) picked = null;
    complain(u.error);
    if (follow && !timer) at = data.epochs.length - 1;
    draw();
  });
  ctx.handleEvent("reset", () => { complain(""); data.ended = null; data.epochs = []; data.found = []; data.findings = []; at = -1; follow = true; picked = null; $(".sl-left").textContent = ""; draw(); });
  ctx.handleEvent("left", ({ text }) => { $(".sl-left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });

  draw();
}
