// Widget for Tycho.Kino.Confusion: confusion matrix per epoch, per-class metrics
// and the examples in each cell (most confident errors first).

import { mount, said, esc, num, odd, isName, share as plain, awaits, LEVEL } from "./ui.js";
import { pushThinned } from "./history.js";
import { createImages } from "./image.js";

const MAX_LIST = 25;
const MAX_GALLERY = 60;
// Past this many classes the cells shrink, the numbers go to the tooltips and the pairs
// most often confused are listed.
const MANY = 12;
const MAX_PAIRS = 10;
const share = (v, digits) => esc(plain(v, digits));

export function init(ctx, payload) {
  if (awaits(ctx, payload, init)) return;
  const opts = payload.opts;
  const history = payload.history;
  const X = opts.samples, Y = opts.labels;
  const images = createImages(opts.images);
  let notes = payload; // nothing, error, left: what to say besides the matrix
  // Predictions come from the server, with the number of classes (2 for a single sigmoid
  // output).
  let K = 2, classes = [];
  function setClasses(k) {
    K = Math.max(k, ...Y.map(c => c + 1));
    classes = Array.from({ length: K }, (_, i) => esc((opts.classes && opts.classes[i]) ?? (K === 2 ? String(i) : `class ${i}`)));
  }
  setClasses(history.length ? history[0].k : 2);
  const inputName = i => esc((opts.inputs && opts.inputs[i]) || `x${i + 1}`);

  let index = history.length - 1;
  let live = true;
  let selected = null; // [actual, predicted]
  let picked = null; // the example picked here or in a linked widget (its row)
  let pickNote = "";

  const $ = mount(ctx, `
    <style>
      .tc-top { display: flex; gap: 12px; align-items: baseline; margin-bottom: 8px; flex-wrap: wrap; }
      .tc-title { font-weight: 600; font-size: 15px; }
      .tc-info { color: #666666; font-variant-numeric: tabular-nums; }
      .tc-body { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
      table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .tc-mat td, .tc-mat th { padding: 0; }
      .tc-mat th { font-weight: 500; color: #55555c; font-size: 12px; padding: 3px 6px; }
      .tc-mat th.tc-row-head { text-align: right; }
      .tc-cell { width: 70px; height: 52px; text-align: center; cursor: pointer; border: 2px solid white; border-radius: 6px; }
      .tc-cell:hover { box-shadow: inset 0 0 0 1px #191919; }
      .tc-cell.sel { box-shadow: inset 0 0 0 2px #191919; }
      .tc-cell b { display: block; font-size: 15px; }
      .tc-cell small { opacity: .8; }
      .tc-axis { color: #666666; font-size: 12px; }
      .tc-wrap { max-width: 100%; overflow-x: auto; }
      .tc-mat.many th { font-size: 11px; padding: 0 5px 0 0; white-space: nowrap; line-height: 1; }
      .tc-mat.many tr:first-child th { writing-mode: vertical-rl; transform: rotate(180deg); padding: 5px 0 0; text-align: left; vertical-align: bottom; }
      .tc-mat.many .tc-cell { border-width: 1px; border-radius: 3px; font-size: 10px; line-height: 1; }
      .tc-mat.many .tc-cell b { font-size: 10px; font-weight: 500; }
      .tc-met.many { display: block; max-height: 420px; overflow: auto; }
      .tc-met.many th { position: sticky; top: 0; background: white; }
      .tc-pairs { margin: 0 0 14px; }
      .tc-pairs b { display: block; margin-bottom: 4px; }
      .tc-pairs button { display: block; border: 0; background: none; padding: 2px 4px; font: inherit; cursor: pointer; text-align: left; border-radius: 4px; }
      .tc-pairs button:hover, .tc-pairs button.sel { background: #eaf3fd; }
      .tc-pairs small { color: #666666; font-variant-numeric: tabular-nums; }
      .tc-met td, .tc-met th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f2f2f4; }
      .tc-met th { color: #666666; font-weight: 500; }
      .tc-met td:first-child, .tc-met th:first-child { text-align: left; }
      .tc-list { margin-top: 12px; max-height: 320px; overflow: auto; }
      .tc-list table { font-size: 12px; }
      .tc-list td, .tc-list th { padding: 3px 8px; text-align: right; border-bottom: 1px solid #f2f2f4; }
      .tc-list th { color: #666666; font-weight: 500; position: sticky; top: 0; background: white; }
      .tc-hint { color: #949494; }
      .tc-said { color: #c42b2c; margin-bottom: 8px; }
      .tc-said:empty { display: none; }
      .tc-row { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
      .tc-epochs { flex: 1; }
      .tc-ex { cursor: pointer; }
      .tc-ex.picked img { outline: 2px solid #1b64be; outline-offset: 1px; }
      .tc-list tr.tc-ex:hover { background: #f7f7f8; }
      .tc-list tr.picked { background: #eaf3fd; }
      .tc-pick { color: #1b64be; }
      .tc-note { color: #666666; font-size: 12px; margin: -4px 0 8px; line-height: 1.45; max-width: 760px; }
      .tc-note:empty, .tc-scores:empty { display: none; }
      .tc-scores { font-size: 12px; margin: 0 0 8px; line-height: 1.45; max-width: 760px; }
      .tc-scores b { color: ${LEVEL.warning.color}; }
    </style>
    <div class="tc">
      <div class="tc-top"><span class="tc-title">Confusion matrix</span><span class="tc-info tc-epoch"></span><span class="tc-info tc-acc"></span><span class="tc-pick"></span></div>
      <div class="tc-said"></div>
      <div class="tc-note"></div>
      <div class="tc-scores"></div>
      <div class="tc-body">
        <div class="tc-wrap">
          <div class="tc-axis" style="margin-left:90px">predicted by the network →</div>
          <table class="tc-mat"></table>
          <div class="tc-axis tc-rows"></div>
        </div>
        <div><div class="tc-pairs"></div><table class="tc-met"></table></div>
      </div>
      <div class="tc-list"><span class="tc-hint">click a cell to see its examples</span></div>
      <div class="tc-row">
        <span>epoch</span>
        <input type="range" class="tc-epochs" min="0" max="0" value="0" step="1">
        <label><input type="checkbox" class="tc-live" checked> live</label>
      </div>
    </div>`);
  const mat = $(".tc-mat"), met = $(".tc-met"), list = $(".tc-list"), pairs = $(".tc-pairs");
  const slider = $(".tc-epochs"), liveBox = $(".tc-live");

  slider.addEventListener("input", () => {
    index = Number(slider.value);
    live = index === history.length - 1;
    liveBox.checked = live;
    draw();
  });
  liveBox.addEventListener("change", () => {
    live = liveBox.checked;
    if (live) { index = history.length - 1; draw(); }
  });
  // Draw in a setTimeout: an event that arrives while init is still running finds
  // everything defined, and a burst of events becomes one draw.
  let scheduled = false;
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; draw(); }, 30);
  }
  // The epoch shown stays the one shown, or the first after it when it was thinned away.
  ctx.handleEvent("snapshot", snap => {
    const shown = history[index];
    if (!history.length) setClasses(snap.k);
    pushThinned(history, snap, snap.max);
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
  ctx.handleEvent("select", ({ row }) => {
    const i = opts.indices.indexOf(row);
    if (i >= 0) { pick(i, false); return; }
    picked = null;
    pickNote = `· row ${row}, picked elsewhere, is not among the ${Y.length} rows here`;
    draw();
  });

  // The probabilities of an example come whole, or, of many classes, as the highest ones and
  // that of the actual class, [class, probability].
  const predictions = snap => snap.pred.map((cls, i) => ({ cls, probs: snap.probs[i] }));
  const probability = (r, k) => (K > MANY ? r.probs.find(q => q[0] === k)?.[1] ?? 0 : r.probs[k]);

  function draw() {
    const snap = index >= 0 ? history[index] : null;
    slider.max = Math.max(0, history.length - 1);
    slider.value = Math.max(0, index);
    $(".tc-said").textContent = notes.error || "";
    $(".tc-scores").innerHTML = snap && snap.scores ? `<b>These look like scores, not probabilities.</b> ${esc(snap.scores)}` : "";
    if (!snap) {
      $(".tc-epoch").textContent = notes.nothing || notes.error ? "" : notes.ended || "waiting for the first epoch…";
      $(".tc-note").textContent = [notes.nothing, notes.left].filter(Boolean).join(" ");
      // What another training left.
      for (const el of [mat, met, pairs, $(".tc-acc"), $(".tc-rows")]) el.textContent = "";
      list.innerHTML = `<span class="tc-hint">click a cell to see its examples</span>`;
      selected = null;
      return;
    }
    // The first epoch is 1.
    $(".tc-epoch").textContent = `epoch ${(snap.epoch ?? index) + 1}${history.length > 1 ? ` · ${index + 1} of ${history.length}` : ""}`;

    const preds = predictions(snap);
    const M = Array.from({ length: K }, () => new Array(K).fill(0));
    let total = 0;
    preds.forEach((p, i) => { if (p.cls != null) { M[Y[i]][p.cls]++; total++; } });
    const right = M.reduce((s, row, k) => s + row[k], 0);
    $(".tc-acc").textContent = `· accuracy ${plain(right / total, 1)} (${right}/${total})`;
    const lost = Y.length - total;
    $(".tc-note").textContent = [
      opts.rows > Y.length ? `Over ${Y.length} of the ${opts.rows} rows, evenly spaced (samples: says how many).` : "",
      opts.few,
      lost ? `${lost} of the ${Y.length} rows ${lost === 1 ? "is" : "are"} left out: the model gives NaN for ${lost === 1 ? "it" : "them"}. A NaN among the inputs does that.` : "",
      notes.nothing, notes.left,
    ].filter(Boolean).join(" ");

    // Matrix: diagonal in green, errors in red, intensity by the fraction of the row.
    const many = K > MANY;
    const side = Math.max(11, Math.min(26, Math.floor(820 / K)));
    mat.classList.toggle("many", many);
    met.classList.toggle("many", many);
    $(".tc-rows").textContent = `↑ actual class (rows) · ${many ? "color: the share of the row; hover for it" : "% of the row"}`;
    const select = el => { selected = [Number(el.dataset.c), Number(el.dataset.p)]; draw(); };
    const isSel = (c, p) => (selected && selected[0] === c && selected[1] === p ? " sel" : "");
    let html = `<tr><th></th>${classes.map(c => `<th>${c}</th>`).join("")}</tr>`;
    M.forEach((row, c) => {
      const sum = row.reduce((a, b) => a + b, 0);
      html += `<tr><th class="tc-row-head">${classes[c]}</th>`;
      row.forEach((n, p) => {
        const f = sum ? n / sum : 0;
        // A class without examples has no share: its row stays blank.
        const color = !sum ? "#fafafb" : c === p ? `rgba(10, 172, 35, ${0.1 + 0.8 * f})` : `rgba(210, 54, 55, ${n ? 0.12 + 0.8 * f : 0.03})`;
        // Dark reads better than white on all but the strongest red.
        const ink = c !== p && f > 0.9 ? "white" : "#191919";
        const at = `data-c="${c}" data-p="${p}"`;
        html += many
          ? `<td class="tc-cell${isSel(c, p)}" ${at} title="${classes[c]}, said ${classes[p]}: ${n}${sum ? ` of ${sum} (${share(f)})` : ""}" style="width:${side}px;height:${side}px;background:${color};color:${ink}">${n && side >= 15 ? `<b>${n}</b>` : ""}</td>`
          : `<td class="tc-cell${isSel(c, p)}" ${at} style="background:${color};color:${ink}">
                   <b>${n}</b><small>${sum ? `${share(f)}` : "-"}</small></td>`;
      });
      html += "</tr>";
    });
    mat.innerHTML = html;
    mat.querySelectorAll(".tc-cell").forEach(td => td.addEventListener("click", () => select(td)));

    // With many classes, the errors that count, in order.
    if (many) {
      const all = [];
      M.forEach((row, c) => row.forEach((n, p) => { if (n && c !== p) all.push({ c, p, n, f: n / row.reduce((a, b) => a + b, 0) }); }));
      all.sort((a, b) => b.n - a.n || b.f - a.f);
      pairs.innerHTML = all.length
        ? `<b>Most often confused</b>${all.slice(0, MAX_PAIRS).map(q => `<button class="${isSel(q.c, q.p)}" data-c="${q.c}" data-p="${q.p}">${classes[q.c]} → ${classes[q.p]} <small>${q.n} (${share(q.f)} of ${classes[q.c]})</small></button>`).join("")}`
        : "";
      pairs.querySelectorAll("button").forEach(b => b.addEventListener("click", () => select(b)));
    } else pairs.innerHTML = "";

    // A class never predicted has no precision, and one without examples no recall.
    let m = `<tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>samples</th></tr>`;
    for (let k = 0; k < K; k++) {
      const tp = M[k][k];
      const predicted = M.reduce((s, row) => s + row[k], 0);
      const actual = M[k].reduce((a, b) => a + b, 0);
      const ratio = (a, b) => share(b ? a / b : null, 1);
      m += `<tr><td>${classes[k]}</td><td>${ratio(tp, predicted)}</td><td>${ratio(tp, actual)}</td><td>${ratio(2 * tp, actual && predicted + actual)}</td><td>${actual}</td></tr>`;
    }
    met.innerHTML = m;

    if (selected) showExamples(preds, ...selected);
    $(".tc-pick").textContent = pickNote;
  }

  // An example clicked here goes to the linked widgets; one picked there opens its cell.
  function pick(i, publish) {
    picked = i;
    pickNote = "";
    if (publish) ctx.pushEvent("select", { row: opts.indices[i] });
    const snap = index >= 0 ? history[index] : null;
    if (snap) {
      selected = snap.pred[i] == null ? null : [Y[i], snap.pred[i]];
      if (!selected) {
        pickNote = `· row ${opts.indices[i]} has no prediction: the model gives NaN for it`;
        list.innerHTML = "";
      }
    }
    draw();
    // Scroll the list only, not the page.
    const el = list.querySelector(".picked");
    if (el && !publish) list.scrollTop += el.getBoundingClientRect().top - list.getBoundingClientRect().top - list.clientHeight / 2;
  }

  const top = probs => probs.map(([k, q]) => `p(${classes[k]}) ${q.toFixed(3)}`).join(", ");
  const input = v => (typeof v === "number" ? num(v) : isName(v) ? esc(v) : odd(v));

  // Examples of the chosen cell; for errors, the most confident first.
  function showExamples(preds, c, p) {
    const items = [];
    preds.forEach((r, i) => { if (Y[i] === c && r.cls === p) items.push({ i, conf: probability(r, p), r }); });
    items.sort((a, b) => b.conf - a.conf);
    // The first `cap`, and the picked example even when it comes later.
    const first = cap => {
      const shown = items.slice(0, cap);
      const it = items.find(t => t.i === picked);
      return it && !shown.includes(it) ? shown.concat([it]) : shown;
    };
    const title = c === p
      ? `${items.length} correct “${classes[c]}”`
      : `${items.length} errors: was “${classes[c]}”, the network said “${classes[p]}” (most confident first)`;
    if (!items.length) { list.innerHTML = `<b>${title}</b>`; return; }
    if (images) {
      const shown = first(MAX_GALLERY);
      const size = Math.max(42, Math.min(images.w * 2, 64));
      const tiles = shown.map(({ i, r }) =>
        `<div class="tc-ex${i === picked ? " picked" : ""}" data-i="${i}" title="row ${opts.indices[i]}: ${K > MANY ? top(r.probs) : r.probs.map((q, j) => `p(${classes[j]}) ${q.toFixed(3)}`).join(", ")}" style="text-align:center;font-size:10px;color:#666666;line-height:1.3">
          <img src="${images.url(i)}" width="${size}" style="image-rendering:pixelated;display:block;border:1px solid #e3e3e6">${share(probability(r, p))}</div>`).join("");
      const more = items.length > shown.length ? `<div class="tc-hint">showing ${shown.length} of ${items.length}</div>` : "";
      list.innerHTML = `<b>${title}</b><div class="tc-hint">under each one: the probability of “${classes[p]}”; hover for all${opts.linked ? "; click one to pick it in the linked widgets" : ""}</div><div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px">${tiles}</div>${more}`;
      clickable();
      return;
    }
    const texts = opts.texts;
    const nIn = texts ? 0 : X[0].length;
    const hidden = texts ? 0 : opts.n_inputs - nIn;
    const head = `<tr><th>#</th>${texts ? `<th style="text-align:left">text</th>` : ""}${Array.from({ length: nIn }, (_, j) => `<th>${inputName(j)}</th>`).join("")}
                 ${hidden > 0 ? `<th title="only the first ${nIn} inputs are shown">+${hidden}</th>` : ""}
                 ${K > MANY ? `<th style="text-align:left">probabilities</th>` : classes.map(k => `<th>p(${k})</th>`).join("")}</tr>`;
    const listed = first(MAX_LIST);
    const rows = listed.map(({ i, r }) =>
      `<tr class="tc-ex${i === picked ? " picked" : ""}" data-i="${i}"><td>${opts.indices[i]}</td>${texts ? `<td>${said(texts[i])}</td>` : X[i].map(v => `<td>${input(v)}</td>`).join("")}${hidden > 0 ? "<td>…</td>" : ""}
       ${K > MANY ? `<td style="text-align:left">${top(r.probs)}</td>` : r.probs.map((q, k) => `<td style="${k === p ? "font-weight:700" : ""}">${q.toFixed(3)}</td>`).join("")}</tr>`).join("");
    const more = items.length > listed.length ? `<div class="tc-hint">showing ${listed.length} of ${items.length}</div>` : "";
    list.innerHTML = `<b>${title}</b><table>${head}${rows}</table>${more}`;
    clickable();
  }

  function clickable() {
    list.querySelectorAll(".tc-ex").forEach(el => el.addEventListener("click", () => pick(Number(el.dataset.i), true)));
  }

  draw();
}
