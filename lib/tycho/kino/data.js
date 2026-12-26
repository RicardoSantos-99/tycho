// Widget for Tycho.Kino.Data: the report of Tycho.Data.check, in tabs.

import { createImages } from "./image.js";
import { sizeCanvas, esc, LEVEL, mount, said } from "./ui.js";

const TRAIN = "#257de0";
const TEST = "#f47230";
// The most features shown in a table of rows, and in the list of them.
const COLUMNS = 30;
const LISTED = 300;

function fmt(v) {
  if (v === null || v === undefined) return "-";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (Number.isInteger(v) && a < 1e9) return v.toLocaleString();
  if (a >= 1e5 || a < 1e-3) return v.toExponential(2);
  if (a >= 100) return v.toFixed(1);
  return (+v.toPrecision(4)).toString();
}

const pct = (k, n) => (n ? (100 * k / n).toFixed(1) : "0") + "%";

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .td [hidden] { display: none !important; }
      .td-top { display: flex; align-items: baseline; gap: 10px; margin-bottom: 8px; flex-wrap: wrap; }
      .td-title { font-weight: 600; font-size: 15px; }
      .td-sum { color: #666666; }
      .td-wait { color: #666666; padding: 10px 0; }
      .td-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; }
      .td-ok { color: #13782a; padding: 10px 12px; border: 1px solid #cfe9d5; background: #eef8f0; border-radius: 8px; margin-bottom: 8px; }
      .td-f { border-left: 4px solid; border-radius: 6px; padding: 7px 12px; margin-bottom: 6px; }
      .td-f-head { display: flex; gap: 8px; align-items: baseline; }
      .td-badge { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
      .td-f-title { font-weight: 600; }
      .td-hint { margin-top: 2px; color: #55555c; }
      .td-hint::before { content: "→ "; }
      .td-long { max-height: 480px; overflow: auto; }
      .td-tabs { margin: 12px 0 10px; flex-wrap: wrap; }
      .td-tab .n { font-size: 11px; color: #949494; margin-left: 2px; font-weight: 400; }
      .td-pane { overflow-x: auto; }
      .td table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .td th { text-align: left; font-weight: 600; color: #666666; font-size: 12px; padding: 4px 10px 4px 0; border-bottom: 1px solid #e3e3e6; white-space: nowrap; }
      .td td { padding: 3px 10px 3px 0; border-bottom: 1px solid #f2f2f4; white-space: nowrap; }
      .td td.num, .td th.num { text-align: right; }
      .td tr.feat { cursor: pointer; }
      .td tr.feat:hover td { background: #f7f7f8; }
      .td tr.open td { background: #f2f2f4; }
      .td .flag { display: inline-block; font-size: 11px; padding: 0 6px; border-radius: 9px; margin-right: 4px; }
      .td .bar { display: inline-block; height: 10px; border-radius: 2px; vertical-align: middle; }
      .td .hot { color: #c42b2c; font-weight: 600; }
      .td-note { color: #666666; margin: 6px 0 10px; max-width: 760px; }
      .td-h { font-weight: 600; margin: 14px 0 6px; }
      .td-grid { display: flex; flex-wrap: wrap; gap: 10px; }
      .td-cell { display: flex; flex-direction: column; align-items: center; gap: 3px; font-size: 12px; }
      .td-cell canvas { border: 1px solid #e3e3e6; }
      .td-pair { display: flex; gap: 6px; align-items: center; padding: 6px; border: 1px solid #e3e3e6; border-radius: 6px; }
    </style>
    <div class="td">
      <div class="td-top"><span class="td-title">Data check</span><span class="td-sum"></span></div>
      <div class="td-body"></div>
    </div>`);
  let s = state;
  let tab = null;
  let open = new Set();
  let train = null, test = null;
  let several = false, each = null;

  function draw() {
    if (s.status === "checking") {
      $(".td-sum").textContent = "";
      $(".td-body").innerHTML = `<div class="td-wait">Checking the data…</div>`;
      return;
    }
    if (s.status === "error") {
      $(".td-body").innerHTML = `<div class="td-error">${esc(s.message)}</div>`;
      return;
    }

    train = s.train && s.train.images ? createImages(s.train.images) : null;
    test = s.test && s.test.images ? createImages(s.test.images) : null;
    // The classes, or the labels of which a row has several.
    several = !!s.labels;
    each = several ? s.labels.each : s.classes;

    $(".td-sum").textContent =
      `${s.rows.toLocaleString()} rows of ${s.shape.length ? s.shape.join("×") : "1"} ${s.type}` +
      (s.test_rows ? ` · ${s.test_rows.toLocaleString()} test rows` : "") +
      (s.tokens ? " · read as ids of words or items (tokens: false if they are measures)" :
        s.sampled < s.rows ? ` · statistics from ${s.sampled.toLocaleString()} rows` : "");

    const tabs = [];
    if (s.target) tabs.push(["target", "Target", null]);
    if (each) tabs.push(["classes", several ? "Labels" : "Classes", each.length]);
    if (s.image) tabs.push(["pixels", "Pixels", null]);
    else if (!s.tokens) tabs.push(["features", "Features", s.features.length]);
    tabs.push(["dups", s.leakage ? "Duplicates & leakage" : "Duplicates", s.duplicates.rows + (s.leakage ? s.leakage.rows : 0) + (s.groups && s.groups.shared_rows || 0) + (s.near ? s.near.rows : 0)]);
    if (!s.tokens) tabs.push(["outliers", "Outliers", null]);
    if (!tab || !tabs.find(t => t[0] === tab)) tab = tabs[0][0];

    let html = findings();
    html += `<div class="td-tabs tv-seg">${tabs.map(([id, label, n]) =>
      `<button class="td-tab ${id === tab ? "on" : ""}" data-tab="${id}">${label}${n !== null ? `<span class="n">${n}</span>` : ""}</button>`).join("")}</div>`;
    html += `<div class="td-pane"></div>`;
    $(".td-body").innerHTML = html;
    ctx.root.querySelectorAll(".td-tab").forEach(b => b.addEventListener("click", () => { tab = b.dataset.tab; draw(); }));
    pane();
  }

  function findings() {
    // What was not given was not looked at: silence about it is no good news.
    const unseen = [
      !s.test_rows ? "rows shared with a test set, or one that looks different (no test:)" : null,
      s.answers === false ? "the answers (no y)" : null,
    ].filter(Boolean);
    const not = unseen.length ? `<div class="td-note" style="margin:0 0 8px">Not looked at: ${esc(unseen.join("; "))}.</div>` : "";
    if (!s.findings.length) return `<div class="td-ok">Nothing worrying found.</div>` + not;
    return s.findings.map(f => {
      const L = LEVEL[f.level] || LEVEL.info;
      return `<div class="td-f" style="border-color:${L.color};background:${L.bg}">
        <div class="td-f-head"><span class="td-badge" style="color:${L.color}">${f.level}</span><span class="td-f-title">${esc(f.title)}</span></div>
        <div>${esc(f.detail)}</div>
        <div class="td-hint">${esc(f.hint)}</div>
      </div>`;
    }).join("") + not;
  }

  function pane() {
    const el = $(".td-pane");
    if (tab === "target") target(el);
    else if (tab === "classes") classes(el);
    else if (tab === "features") features(el);
    else if (tab === "pixels") pixels(el);
    else if (tab === "dups") duplicates(el);
    else if (tab === "outliers") outliers(el);
  }

  // Classes: the share of each class in train and in test, side by side. Of labels, the share of
  // the rows that have each.
  function classes(el) {
    const what = several ? "label" : "class";
    const tested = s.test_rows && each[0].test !== null;
    const tr = several ? s.rows : each.reduce((a, c) => a + c.train, 0);
    const te = !tested ? 0 : several ? s.test_rows : each.reduce((a, c) => a + c.test, 0);
    const top = Math.max(1e-9, ...each.map(c => Math.max(c.train / tr, te ? c.test / te : 0)));
    const bar = (k, n, color) => `<span class="bar" style="width:${Math.max(1, 160 * (k / n) / top)}px;background:${color}"></span>`;
    let html = "";
    if (several) {
      const l = s.labels, none = (k, n) => k ? `, and ${k.toLocaleString()} of the ${n.toLocaleString()} rows have none` : "";
      html += `<div class="td-note" style="margin:0 0 8px">${l.a_row.toFixed(1)} labels a row in training${none(l.none, s.rows)}.` +
        (te ? ` In the test set, ${l.test_a_row.toFixed(1)}${none(l.test_none, s.test_rows)}.` : "") + `</div>`;
    }
    html += `<div class="${each.length > 30 ? "td-long" : ""}"><table><tr><th>${what}</th><th>train</th><th class="num">rows</th><th class="num">share</th>` +
      (te ? `<th>test</th><th class="num">rows</th><th class="num">share</th>` : "") + `</tr>`;
    for (const c of each) {
      html += `<tr><td>${esc(c.name)}</td><td>${bar(c.train, tr, TRAIN)}</td><td class="num ${c.train ? "" : "hot"}">${c.train.toLocaleString()}</td><td class="num">${pct(c.train, tr)}</td>` +
        (te ? `<td>${bar(c.test, te, TEST)}</td><td class="num ${c.test ? "" : "hot"}">${c.test.toLocaleString()}</td><td class="num">${pct(c.test, te)}</td>` : "") + `</tr>`;
    }
    html += `</table></div>`;
    if (te) html += `<div class="td-note">${several ? "Each bar is the share of the rows of its own set that have the label" : "Each bar is the class's share of its own set"}: train and test should look alike.</div>`;
    if (s.separations.length) {
      html += `<h4 style="margin:14px 0 4px">What one feature alone says about ${several ? "one label" : "the class"}</h4><table><tr><th>feature</th><th class="num">AUC</th><th>of ${what}</th><th class="num">rows right with it alone</th><th class="num">always the more common ${several ? "answer" : "class"}</th></tr>` +
        s.separations.slice(0, 10).map(f => `<tr><td>${esc(f.name)}</td><td class="num ${f.auc >= 0.92 ? "hot" : ""}">${f.auc === null ? "" : f.auc.toFixed(3)}</td><td>${f.class === null ? "" : esc((each.find(c => c.class === f.class) || { name: f.class }).name)}</td><td class="num">${(100 * f.alone).toFixed(1)}%</td><td class="num">${(100 * f.base).toFixed(1)}%</td></tr>`).join("") +
        `</table><div class="td-note">AUC 0.5: nothing. Near 1: the feature tells ${several ? "the rows with that label" : "that class"} from the rest by itself. Compare its rows right with always saying the more common ${several ? "answer" : "class"}, both over the rows where the feature has a value.</div>`;
    }
    el.innerHTML = html;
  }

  // A histogram into a new canvas; `mark` draws vertical lines (value → color).
  function histogram(counts, lo, hi, width, height, marks = []) {
    const c = document.createElement("canvas");
    const g = sizeCanvas(c, width, height);
    const top = Math.max(1, ...counts);
    const w = width / counts.length;
    g.fillStyle = "#94a3b8";
    counts.forEach((k, i) => {
      if (!k) return;
      const h = Math.max(1, (height - 2) * Math.sqrt(k / top));
      g.fillRect(i * w + 0.5, height - h, Math.max(1, w - 1), h);
    });
    for (const [v, color] of marks) {
      if (v === null || v === undefined || hi <= lo) continue;
      const x = ((v - lo) / (hi - lo)) * width;
      g.strokeStyle = color; g.lineWidth = 1.5;
      g.beginPath(); g.moveTo(x, 0); g.lineTo(x, height); g.stroke();
    }
    return c;
  }

  // Features: one row each, with a small histogram; click for a larger one.
  function features(el) {
    const flags = f => {
      const out = [];
      if (f.bad) out.push(["NaN", "#fee2e2", "#c42b2c"]);
      if (f.test_bad) out.push(["NaN in test", "#fee2e2", "#c42b2c"]);
      if (f.constant) out.push(["constant", "#e3e3e6", "#3d3d42"]);
      if (f.lost) out.push(["constant in f32", "#fef3c7", "#a86500"]);
      if (f.code) out.push([`${f.code.value}: missing?`, "#fef3c7", "#a86500"]);
      if (f.far) out.push(["extreme", "#fef3c7", "#a86500"]);
      if (f.shift !== undefined || f.spread !== undefined) out.push(["drift", "#ffedd5", "#9a3412"]);
      return out.map(([t, bg, fg]) => `<span class="flag" style="background:${bg};color:${fg}">${t}</span>`).join("");
    };
    let listed = s.features;
    if (listed.length > LISTED) {
      const marked = f => (flags(f) ? 0 : 1);
      listed = [...listed].sort((a, b) => marked(a) - marked(b) || a.index - b.index).slice(0, LISTED);
    }
    let html = listed.length < s.features.length ? `<div class="td-note">${LISTED} of the ${s.features.length.toLocaleString()} features: the marked ones first.</div>` : "";
    html += `<table><tr><th>feature</th><th>histogram</th><th class="num">min</th><th class="num">max</th><th class="num">mean</th><th class="num">std</th><th class="num">NaN</th><th class="num">max |z|</th><th></th></tr>`;
    for (const f of listed) {
      html += `<tr class="feat ${open.has(f.index) ? "open" : ""}" data-i="${f.index}"><td>${esc(f.name)}</td><td class="h"></td>` +
        `<td class="num">${fmt(f.min)}</td><td class="num">${fmt(f.max)}</td><td class="num">${fmt(f.mean)}</td><td class="num">${fmt(f.std)}</td>` +
        `<td class="num ${f.bad ? "hot" : "muted"}">${f.bad}</td><td class="num ${f.far ? "hot" : ""}">${f.std ? fmt(f.zmax) : "-"}</td><td>${flags(f)}</td></tr>`;
      if (open.has(f.index)) html += `<tr><td></td><td colspan="8" class="big" data-i="${f.index}"></td></tr>`;
    }
    html += `</table><div class="td-note">Click a feature for a larger histogram (bar heights are square roots of the counts, so rare values still show).` +
      (s.test_rows ? ` The blue line is the training set's mean, the orange one the test set's.` : "") + `</div>`;
    el.innerHTML = html;
    const byIndex = new Map(s.features.map(f => [f.index, f]));
    el.querySelectorAll("tr.feat").forEach(tr => {
      const f = byIndex.get(+tr.dataset.i);
      tr.querySelector(".h").appendChild(histogram(f.histogram, f.min, f.max, 100, 22));
      tr.addEventListener("click", () => {
        open.has(f.index) ? open.delete(f.index) : open.add(f.index);
        features(el);
      });
    });
    el.querySelectorAll("td.big").forEach(td => {
      const f = byIndex.get(+td.dataset.i);
      td.appendChild(histogram(f.histogram, f.min, f.max, 420, 90, [[f.mean, TRAIN], [f.test_mean, TEST]]));
      const axis = document.createElement("div");
      axis.style.cssText = "display:flex;justify-content:space-between;width:420px;color:#666666;font-size:11px";
      axis.innerHTML = `<span>${fmt(f.min)}</span><span>${f.far ? `${f.far} values beyond 6 sd` : ""}${f.shift !== undefined ? ` · test mean ${fmt(f.test_mean)} (${f.shift > 0 ? "+" : ""}${f.shift} sd)` : ""}${f.spread !== undefined ? ` · test std ${fmt(f.spread * f.std)}` : ""}</span><span>${fmt(f.max)}</span>`;
      td.appendChild(axis);
    });
  }

  // Pixels: the histogram of all values and the mean image of each class.
  function pixels(el) {
    const p = s.pixels;
    el.innerHTML = `<div>Values from <b>${fmt(p.min)}</b> to <b>${fmt(p.max)}</b>, mean ${fmt(p.mean)}` +
      (p.test && p.test.mean !== null ? ` · test set from <b>${fmt(p.test.min)}</b> to <b>${fmt(p.test.max)}</b>, mean ${fmt(p.test.mean)}` : "") +
      (p.bad ? ` · <span class="hot">${p.bad} NaN or infinite</span>` : "") +
      (p.test_bad ? ` · <span class="hot">${p.test_bad} NaN or infinite in the test set</span>` : "") +
      (p.constant ? ` · ${p.constant} pixels always the same${s.sampled < s.rows ? " in the sampled rows" : ""} (often a border)` : "") + `</div>
      <div class="hist" style="margin-top:6px"></div>
      <div class="td-h">Mean image of each class</div>
      <div class="td-note">The average of the class's images (from the sampled rows): a blurry but recognizable shape means the class is consistent; a shape that belongs to another class, or a frame or mark that only one class has, is worth a look.</div>
      <div class="td-grid means"></div>`;
    el.querySelector(".hist").appendChild(histogram(p.histogram, p.min, p.max, 420, 80));
    if (s.means) {
      const imgs = createImages(s.means.images);
      const names = s.classes ? new Map(s.classes.map(c => [c.class, c.name])) : new Map();
      const scale = Math.max(1, Math.floor(84 / Math.max(imgs.w, imgs.h)));
      s.means.classes.forEach((c, i) => {
        const cell = document.createElement("div");
        cell.className = "td-cell";
        cell.appendChild(imgs.element(i, scale));
        cell.appendChild(Object.assign(document.createElement("span"), { textContent: s.classes ? names.get(c) ?? c : "all" }));
        el.querySelector(".means").appendChild(cell);
      });
    }
  }

  // A train or test row: its picture, or its values.
  function rowCell(set, row, scale = 2) {
    const data = set === "test" ? s.test : s.train;
    const imgs = set === "test" ? test : train;
    const i = data ? data.rows.indexOf(row) : -1;
    const cell = document.createElement("div");
    cell.className = "td-cell";
    if (imgs && i >= 0) cell.appendChild(imgs.element(i, scale));
    const label = data && data.labels && i >= 0 ? ` · ${data.labels[i]}` : "";
    cell.appendChild(Object.assign(document.createElement("span"), { textContent: `${set} ${row}${label}` }));
    return cell;
  }

  // Nobody reads a table of 4000 columns: the ones with the most extreme values in `groups`.
  function widest(groups) {
    const all = s.features.map((_, j) => j);
    if (all.length <= COLUMNS) return all;
    const far = all.map(() => 0);
    for (const [set, row] of groups.flat()) {
      const data = set === "test" ? s.test : s.train;
      const i = data && data.values ? data.rows.indexOf(row) : -1;
      if (i < 0) continue;
      data.values[i].forEach((v, j) => {
        const f = s.features[j];
        far[j] = Math.max(far[j], v === null ? Infinity : f.std ? Math.abs(v - f.mean) / f.std : 0);
      });
    }
    return all.sort((a, b) => (far[b] > far[a]) - (far[b] < far[a]) || a - b).slice(0, COLUMNS).sort((a, b) => a - b);
  }

  // Rows of a table as a table of values, |z| > 3 in red. `groups` is a list of lists of
  // [set, row]; a line separates the groups.
  function valuesTable(groups, extra = () => "") {
    const texts = !!(s.train && s.train.texts) || !!(s.test && s.test.texts);
    const shown = texts ? [] : widest(groups);
    const names = shown.map(j => s.features[j].name);
    let html = shown.length < s.features.length && !texts ? `<div class="td-note">${shown.length} of the ${s.features.length.toLocaleString()} features: those with the most extreme values in these rows.</div>` : "";
    html += `<table><tr><th>row</th>${each ? `<th>${several ? "labels" : "label"}</th>` : ""}${extra(null)}${texts ? "<th>text</th>" : ""}${names.map(n => `<th class="num">${esc(n)}</th>`).join("")}</tr>`;
    for (const group of groups) {
      group.forEach(([set, row], k) => {
        const data = set === "test" ? s.test : s.train;
        const i = data && data.values ? data.rows.indexOf(row) : -1;
        if (i < 0) return;
        const sep = k === 0 ? ` style="border-top:2px solid #e3e3e6"` : "";
        html += `<tr${sep}><td>${set} ${row}</td>${each ? `<td>${data.labels ? esc(data.labels[i]) : ""}</td>` : ""}${extra(row)}` +
          (texts ? `<td>${data.texts ? said(data.texts[i]) : `<span class="muted">${set}_text: not given</span>`}</td>` : shown.map(j => {
            const f = s.features[j], v = data.values[i][j];
            const z = v === null ? Infinity : f.std ? Math.abs(v - f.mean) / f.std : 0;
            return `<td class="num ${z > 3 ? "hot" : ""}">${v === null ? "NaN" : fmt(v)}</td>`;
          }).join("")) + `</tr>`;
      });
    }
    return html + `</table>`;
  }

  function duplicates(el) {
    const d = s.duplicates;
    let html = `<div>${d.rows ? `<b>${d.rows.toLocaleString()}</b> training ${d.by_chance ? `${d.rows === 1 ? "row has" : "rows have"} the same values as another row` : `${d.rows === 1 ? "row has" : "rows have"} exactly the values of another row`} (${pct(d.rows, s.rows)})${d.groups > 1 ? `, in ${d.groups.toLocaleString()} groups` : ""}.` : d.merged && d.merged.rows ? "No two training rows say the same text." : "No two training rows are identical."}` +
      (d.conflicting ? ` <span class="hot">${d.conflicting === 1 ? "1 group disagrees" : `${d.conflicting} groups disagree`} on their label.</span>` : "") + `</div>`;
    if (s.leakage) {
      html += `<div style="margin-top:4px">${s.leakage.rows ? (s.leakage.by_chance ? `<b>${s.leakage.rows.toLocaleString()}</b> test rows (${pct(s.leakage.rows, s.test_rows)}) have the same values as a training row: the values repeat, and go together, so much that chance alone may do that.` : s.leakage.expected !== undefined ? `<span class="hot"><b>${s.leakage.rows.toLocaleString()}</b> test rows (${pct(s.leakage.rows, s.test_rows)}) have the same values as a training row. Chance makes about ${s.leakage.expected.toLocaleString()}.</span>` : `<span class="hot"><b>${s.leakage.rows.toLocaleString()}</b> test rows (${pct(s.leakage.rows, s.test_rows)}) have exactly the values of a training row.</span>`) : s.leakage.merged && s.leakage.merged.rows ? "No test row says the text of a training row." : "No test row has the values of a training row."}</div>`;
      if (s.leakage.merged && s.leakage.merged.rows) html += `<div style="margin-top:4px"><b>${s.leakage.merged.rows.toLocaleString()}</b> test rows (${pct(s.leakage.merged.rows, s.test_rows)}) hold the ids of a training row with another text.</div>`;
    }
    const g = s.groups;
    if (g && g.shared != null) {
      html += `<div style="margin-top:4px">${g.shared ? `<span class="hot"><b>${g.shared_rows.toLocaleString()}</b> test rows (${pct(g.shared_rows, s.test_rows)}) are of a ${esc(g.name)} with rows in the training set too: <b>${g.shared.toLocaleString()}</b> of the ${g.test.toLocaleString()} in the test set (${g.examples.map(esc).join(", ")}${g.shared > g.examples.length ? "..." : ""}).</span>` : `No ${esc(g.name)} has rows on both sides: ${g.train.toLocaleString()} in train, ${g.test.toLocaleString()} in test.`}</div>`;
    } else if (g) html += `<div style="margin-top:4px">The rows are of ${g.train.toLocaleString()} different ones (${esc(g.name)}).</div>`;
    if (d.merged && d.merged.rows) html += `<div style="margin-top:4px"><b>${d.merged.rows.toLocaleString()}</b> training rows (${pct(d.merged.rows, s.rows)}) hold the ids of another text, in ${d.merged.groups.toLocaleString()} groups.</div>`;
    const near = s.near, what = s.leakage ? "test images" : "images", other = s.leakage ? "a training one" : "another";
    if (near && near.group) html += `<div style="margin-top:4px" class="hot">Half of the ${what} have at least <b>${near.group}</b> ${s.leakage ? "training images" : "others"} almost the same: they come in groups, as the frames of a video do.</div>`;
    else if (near) html += `<div style="margin-top:4px">${near.rows ? `<span${s.leakage ? ` class="hot"` : ""}><b>${near.rows.toLocaleString()}</b> ${what} (${pct(near.rows, near.searched)}) look almost the same as ${other}.</span>` : `No ${what.slice(0, -1)} stands out as almost the same as ${other}.`}${near.searched < near.of ? ` <span class="muted">Looked for ${near.searched.toLocaleString()} of the ${near.of.toLocaleString()}; near: true looks for all.</span>` : ""}</div>`;
    else if (s.image) html += `<div style="margin-top:4px" class="muted">Only exact copies were looked for. Images almost the same are too, with a backend such as EXLA, from 500 finite images on.</div>`;
    html += `<div class="sections"></div>`;
    el.innerHTML = html;
    const box = el.querySelector(".sections");

    const section = (title, note, groups, sets) => {
      if (!groups.length) return;
      const h = document.createElement("div");
      h.className = "td-h"; h.textContent = title;
      box.appendChild(h);
      if (note) box.appendChild(Object.assign(document.createElement("div"), { className: "td-note", textContent: note }));
      if (s.image) {
        const grid = document.createElement("div");
        grid.className = "td-grid";
        for (const g of groups) {
          const pair = document.createElement("div");
          pair.className = "td-pair";
          g.forEach((row, k) => pair.appendChild(rowCell(sets(k), row)));
          grid.appendChild(pair);
        }
        box.appendChild(grid);
      } else {
        const div = document.createElement("div");
        div.innerHTML = valuesTable(groups.map(g => g.map((row, k) => [sets(k), row])));
        box.appendChild(div);
      }
    };

    const notCopies = s.leakage && (s.leakage.by_chance || s.leakage.few || s.leakage.expected !== undefined);
    section("Identical rows with different labels", d.agree ? "Equal rows agree on the label no more often than any two rows: are x and y in step?" : d.few ? "Different cases with the same values: no model can get all of these right." : d.by_chance ? "Different cases with the same values, or wrong labels: no model can get all of these right." : "No model can get all of these right: one of each group is probably mislabeled.", d.conflicting_examples, () => "train");
    if (s.leakage) section(notCopies ? "Test rows equal to a training one" : "Test rows copied from the training set", notCopies ? "Each pair: the test row, then the training row with the same values." : "Each pair: the test row, then the training row it copies.", s.leakage.pairs.slice(0, s.image ? 30 : 8), k => (k === 0 ? "test" : "train"));
    if (near) {
      const pairs = (title, note, list) => section(title, note, list, k => (k === 0 && s.leakage ? "test" : "train"));
      const each = s.leakage ? "Each pair: the test image, then the training one nearest to it." : "Each pair: an image, then the one nearest to it.";
      if (!near.group) pairs("Almost the same image", `${each} Far closer than chance brings two images of this set: the same one, or two things that only look alike. Look, and judge.`, near.pairs.slice(0, 30).map(p => p.slice(0, 2)));
      pairs(near.group ? "The most alike" : near.rows ? "The next most alike" : "The most alike", `${each} ${near.group ? "" : "Chance alone may bring two images this close: look, and judge."}`, near.alike.map(p => p.slice(0, 2)));
    }
    if (d.merged) section("Different texts that became the same row", "One row of each text. What tells them apart is out of the vocabulary or past the end of the row: to the network they are the same.", d.merged.examples.slice(0, 12), () => "train");
    section(notCopies || d.by_chance || d.few ? "Largest groups of equal rows" : "Largest groups of copies", null, d.examples.slice(0, 8), () => "train");
  }

  function outliers(el) {
    el.innerHTML = `<div class="td-note">${s.image
      ? "The images furthest from the mean image of their class, in standard deviations of those distances: a wrong label, a different source, an empty or corrupted image."
      : "The rows with the most extreme values, by their largest |z| (how many standard deviations a value is from its feature's mean). Values beyond 3 are in red."}` +
      (s.sampled < s.rows ? ` Searched among the ${s.sampled.toLocaleString()} sampled rows.` : "") + `</div><div class="list"></div>`;
    const list = el.querySelector(".list");
    if (s.image) {
      const grid = document.createElement("div");
      grid.className = "td-grid";
      for (const o of s.outliers) {
        const cell = rowCell("train", o.row);
        cell.appendChild(Object.assign(document.createElement("span"), { className: "muted", textContent: `${o.score} sd` }));
        grid.appendChild(cell);
      }
      list.appendChild(grid);
    } else {
      const score = new Map(s.outliers.map(o => [o.row, o.score]));
      list.innerHTML = valuesTable([s.outliers.map(o => ["train", o.row])], row => (row === null ? `<th class="num">max |z|</th>` : `<td class="num">${score.get(row)}</td>`));
    }
  }

  // A numeric target: train and test histograms, statistics, correlations, far values.
  function target(el) {
    const t = s.target, h = t.histogram;
    const keys = [["n", "rows"], ["mean", "mean"], ["std", "std"], ["min", "min"], ["q1", "1st quartile"], ["median", "median"], ["q3", "3rd quartile"], ["max", "max"], ["skew", "skewness"]];
    let html = `<div style="display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start"><div><canvas class="tg-hist"></canvas>
      <div class="td-note"><span style="color:${TRAIN}">■</span> train${t.test ? ` · <span style="color:${TEST}">■</span> test` : ""} · each set as a share of its rows${t.ks !== null && t.ks !== false && t.ks !== undefined ? ` · largest gap between them: ${(100 * t.ks).toFixed(1)}% of the rows` : ""}</div></div>`;
    html += `<table><tr><th></th><th class="num">train</th>${t.test ? `<th class="num">test</th>` : ""}</tr>` +
      keys.map(([k, label]) => `<tr><td class="muted">${label}</td><td class="num">${fmt(t.train && t.train[k])}</td>${t.test ? `<td class="num">${fmt(t.test[k])}</td>` : ""}</tr>`).join("") + `</table></div>`;
    if (t.capped) html += `<div class="td-note"><b>${t.capped.rows.toLocaleString()}</b> rows (${pct(t.capped.rows, t.train.n)}) at exactly the ${t.capped.side === "max" ? "largest" : "smallest"} value, ${fmt(t.capped.value)}${t.capped.side === "min" && t.capped.value === 0 ? "" : ": perhaps a cap"}.</div>`;
    if (t.test_missing) html += `<div class="td-note hot">${t.test_missing} test rows have a target that is not a finite number.</div>`;
    if (t.missing) html += `<div class="td-note hot">${t.missing} rows have a target that is not a finite number.</div>`;
    if (t.correlations.length) {
      html += `<h4 style="margin:14px 0 4px">Correlation with the target</h4><table><tr><th>feature</th><th class="num">Pearson</th><th class="num">Spearman</th><th></th></tr>` +
        t.correlations.slice(0, 20).map(c => {
          const m = Math.max(Math.abs(c.pearson || 0), Math.abs(c.spearman || 0));
          const hot = m >= 0.95 ? "hot" : "";
          return `<tr><td>${esc(c.name)}</td><td class="num ${hot}">${fmt(c.pearson)}</td><td class="num ${hot}">${fmt(c.spearman)}</td><td><span class="bar" style="width:${Math.max(1, 120 * m)}px;background:${m >= 0.95 ? "#d23637" : "#94a3b8"}"></span></td></tr>`;
        }).join("") + `</table><div class="td-note">Spearman sees any relation that only goes up (or down), not only straight lines. Near ±1: the feature gives the target away.</div>`;
    }
    if (t.outliers.count) {
      html += `<h4 style="margin:14px 0 4px">Far from the others</h4><div class="td-note">${t.outliers.count} rows more than ${t.outliers.limit} robust standard deviations from the median (from the median absolute deviation, which a few extreme values do not move).</div>` +
        `<table><tr><th>row</th><th class="num">target</th><th class="num">robust z</th></tr>` + t.outliers.rows.map(o => `<tr><td>train ${o.row}</td><td class="num">${fmt(o.value)}</td><td class="num hot">${o.z}</td></tr>`).join("") + `</table>`;
    }
    el.innerHTML = html;

    const canvas = el.querySelector(".tg-hist");
    const width = 420, height = 170, pad = { l: 8, r: 8, t: 6, b: 22 };
    const g = sizeCanvas(canvas, width, height);
    const share = (cs) => { const n = cs.reduce((a, b) => a + b, 0) || 1; return cs.map(c => c / n); };
    const a = share(h.train), b = h.test ? share(h.test) : null;
    const top = Math.max(...a, ...(b || [0])) || 1;
    const bw = (width - pad.l - pad.r) / a.length;
    const Y = v => pad.t + (1 - v / top) * (height - pad.t - pad.b);
    g.globalAlpha = 0.6; g.fillStyle = TRAIN;
    a.forEach((v, i) => v && g.fillRect(pad.l + i * bw + 0.5, Y(v), Math.max(1, bw - 1), Y(0) - Y(v)));
    g.globalAlpha = 1;
    if (b) {
      g.strokeStyle = TEST; g.lineWidth = 2; g.beginPath();
      b.forEach((v, i) => { const x0 = pad.l + i * bw; i ? g.lineTo(x0, Y(v)) : g.moveTo(x0, Y(v)); g.lineTo(x0 + bw, Y(v)); });
      g.stroke();
    }
    g.fillStyle = "#666666"; g.font = "11px Inter, system-ui, sans-serif"; g.textBaseline = "top";
    g.textAlign = "left"; g.fillText(fmt(h.lo), pad.l, height - pad.b + 5);
    g.textAlign = "right"; g.fillText(fmt(h.hi), width - pad.r, height - pad.b + 5);
  }

  draw();
  ctx.handleEvent("report", next => { s = next; open = new Set(); draw(); });
}
