// Widget for Tycho.Kino.Attribution: which inputs pushed the prediction for one
// example (computed on the server on request), over the image or as bars per feature.

import { createImages, pixelCanvas, drawPixels, bytes, diverging } from "./image.js";
import { sizeCanvas, esc, mount, clip, odd, num } from "./ui.js";

// The events count epochs from 0; people, from 1.
const epochName = e => (e == null ? "start" : `epoch ${e + 1}`);

const fmt = v => (v == null ? "-" : typeof v !== "number" ? odd(v) : v === 0 ? "0" : Math.abs(v) >= 1e5 ? num(v) : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : Math.abs(v) >= 0.001 ? v.toFixed(3) : v.toExponential(1));
// From this many classes on, only the likeliest are drawn.
const MANY = 24, LIKELIEST = 12;
const METHODS = [["integrated", "Integrated gradients"], ["gradient_x_input", "Gradient × input"], ["gradient", "Gradient"], ["occlusion", "One at a time"]];

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .ta [hidden] { display: none !important; }
      .ta-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ta-title { font-weight: 600; font-size: 15px; }
      .ta-status { color: #666666; }
      .ta-examples { display: flex; gap: 6px; flex-wrap: wrap; margin: 8px 0; }
      .ta-examples button { height: auto; padding: 2px; line-height: 0; }
      .ta-examples button.text { line-height: normal; padding: 0 9px; height: 26px; }
      .ta-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 4px 0 8px; }
      .ta-main { display: flex; gap: 24px; flex-wrap: wrap; align-items: flex-start; }
      .ta-panel { display: flex; flex-direction: column; gap: 4px; align-items: center; color: #666666; font-size: 12px; }
      .ta-bars { min-width: 220px; }
      .ta-bar { display: flex; align-items: center; gap: 6px; margin: 2px 0; cursor: pointer; }
      .ta-bar span.name { width: 70px; text-align: right; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .ta-bar .track { position: relative; flex: 1; height: 14px; background: #f2f2f4; border-radius: 3px; min-width: 120px; }
      .ta-bar .fill { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
      .ta-bar.on span.name { font-weight: 600; color: #1b64be; }
      .ta-feat { display: grid; grid-template-columns: auto auto 1fr auto; gap: 2px 8px; align-items: center; font-variant-numeric: tabular-nums; }
      .ta-feat .track { position: relative; height: 12px; min-width: 200px; }
      .ta-feat .axis { position: absolute; left: 50%; top: -2px; bottom: -2px; border-left: 1px solid #d2d2d7; }
      .ta-feat .fill { position: absolute; top: 0; bottom: 0; }
      .ta-texts { max-width: 640px; }
      .ta-text { font-size: 15px; line-height: 2; margin: 2px 0 10px; }
      .ta-text span { border-radius: 4px; padding: 2px 3px; cursor: default; }
      .ta-apart { color: #666666; font-size: 12px; line-height: 1.45; margin: 0 0 8px; }
      .ta-text span.cut { color: #949494; }
      .ta-note { color: #666666; font-size: 12px; margin-top: 8px; line-height: 1.45; }
      .ta-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; display: none; }
      .ta-said { color: #666666; font-size: 12px; line-height: 1.45; margin: 4px 0; max-width: 900px; }
      .ta-said:empty { display: none; }
      .ta-empty { color: #666666; padding: 30px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
    </style>
    <div class="ta">
      <div class="ta-top"><span class="ta-title">Why this prediction</span><span class="ta-status"></span></div>
      <div class="ta-examples"></div>
      <div class="ta-tools">
        <span class="ta-seg ta-methods tv-seg"></span>
        <label>explain <select class="ta-class"></select></label>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <input type="range" class="ta-slider" min="0" max="0" value="0" style="width:180px">
          <span class="ta-epoch"></span>
        </span>
      </div>
      <div class="ta-said"></div>
      <div class="ta-error"></div>
      <div class="ta-empty">The attributions appear when training starts.</div>
      <div class="ta-main"></div>
      <div class="ta-note"></div>
    </div>`);
  const s = state;
  const images = createImages(s.images);
  let epochs = state.epochs; // [{key, epoch}]
  let example = 0;
  let method = s.methods[0];
  let target = null; // null: the predicted class
  let index = Infinity; // the epoch shown (Infinity: the latest)
  let result = null;
  let waiting = false;
  let stale = false; // a newer epoch arrived while computing
  let notes = { nothing: state.nothing, left: state.left };

  // A model that predicts a number: no classes, the prediction itself is explained.
  const number = s.number;
  const COLORS = number ? "blue: it raised the prediction, red: it lowered it" : "blue: toward the class, red: away";
  const className = c => (s.classes && s.classes[c] != null ? s.classes[c] : String(c));

  const ex = $(".ta-examples");
  function button(row, i) {
    const b = document.createElement("button");
    const label = s.labels ? ` · ${number ? fmt(s.labels[i]) : className(s.labels[i])}` : "";
    if (images) { b.appendChild(images.element(i, 1.6)); b.title = `row ${row}${label}`; }
    else {
      b.className = "text";
      const t = s.texts && s.texts[i].sentence;
      b.textContent = t ? `“${clip(t, 30)}”${label}` : `row ${row}${label}`;
      if (t) b.title = `row ${row}: ${t}`;
    }
    // Clicking one picks it in the linked widgets too.
    b.addEventListener("click", () => {
      example = i;
      if (s.linked) ctx.pushEvent("select", { row });
      request();
    });
    ex.appendChild(b);
  }
  s.indices.forEach(button);

  // One method only, for ids: nothing to choose.
  $(".ta-methods").hidden = s.methods.length < 2;
  $(".ta-class").parentElement.hidden = number;
  $(".ta-methods").innerHTML = METHODS.filter(([k]) => s.methods.includes(k)).map(([k, name]) => `<button data-m="${k}">${name}</button>`).join("");
  ctx.root.querySelectorAll(".ta-methods button").forEach(b =>
    b.addEventListener("click", () => { method = b.dataset.m; request(); }));

  $(".ta-class").addEventListener("change", e => {
    target = e.target.value === "" ? null : Number(e.target.value);
    request();
  });

  let timer = null;
  $(".ta-slider").addEventListener("input", e => {
    const i = Number(e.target.value);
    index = i >= epochs.length - 1 ? Infinity : i;
    clearTimeout(timer);
    timer = setTimeout(request, 120);
    tools();
  });

  const current = () => (epochs.length ? epochs[Math.min(index, epochs.length - 1)] : null);

  function request() {
    const e = current();
    tools();
    if (!e) return;
    waiting = true;
    status();
    ctx.pushEvent("explain", { example, key: e.key, method, class: target });
  }

  function tools() {
    ctx.root.querySelectorAll(".ta-examples button").forEach((b, i) => b.classList.toggle("on", i === example));
    ctx.root.querySelectorAll(".ta-methods button").forEach(b => b.classList.toggle("on", b.dataset.m === method));
    const n = epochs.length;
    const slider = $(".ta-slider");
    slider.max = Math.max(0, n - 1);
    slider.value = index === Infinity ? n - 1 : index;
    const e = current();
    $(".ta-epoch").textContent = e ? epochName(e.epoch) : "";
    $(".ta-said").textContent = [notes.nothing, notes.left].filter(Boolean).join(" ");
    $(".ta-empty").style.display = n || notes.nothing ? "none" : "block";
    const classes = result && !number ? result.probabilities.length : (s.classes || []).length;
    const select = $(".ta-class");
    if (select.options.length !== classes + 1) {
      const count = Math.max(classes, 2);
      select.innerHTML = `<option value="">the predicted class</option>` +
        Array.from({ length: count }, (_, c) => `<option value="${c}">class ${esc(className(c))}</option>`).join("");
    }
    select.value = target == null ? "" : String(target);
  }

  function status() {
    const e = current();
    $(".ta-status").textContent = !e ? "waiting for training…" : waiting ? "computing…" : `row ${s.indices[example]} at ${epochName(e.epoch)}`;
  }

  function draw() {
    tools();
    status();
    const main = $(".ta-main");
    main.innerHTML = "";
    if (!result) { $(".ta-note").innerHTML = ""; return; }
    if (images) drawImage(main); else if (s.texts && s.ids) drawText(main); else drawFeatures(main);
    main.appendChild(number ? predictedNumber() : predictionBars());
    note();
  }

  // The scale: the 99th percentile of |attribution|, so one extreme pixel does not wash
  // out the rest.
  function scaleOf(values) {
    const a = values.map(Math.abs).sort((x, y) => x - y);
    return a[Math.floor((a.length - 1) * 0.99)] || a[a.length - 1] || 1;
  }

  function drawImage(main) {
    const { w, h } = images;
    const size = Math.max(140, Math.min(260, 9 * Math.max(w, h)));
    const values = result.values;
    const m = scaleOf(values) || 1;
    const px = bytes(s.images.data[result.example]);
    const c = images.c;
    const gray = (x, y) => {
      const k = (y * w + x) * c;
      return c === 3 ? (px[k] + px[k + 1] + px[k + 2]) / 3 : px[k];
    };
    const map = pixelCanvas(w, h, (x, y) => {
      const t = Math.max(-1, Math.min(1, values[y * w + x] / m));
      const [r, g, b] = diverging(t);
      // A faint copy of the input underneath, to see where the strokes are.
      const k = 0.78 + 0.22 * (1 - gray(x, y) / 255);
      return [r * k, g * k, b * k];
    });

    for (const [label, paint] of [
      ["input", g => images.draw(g, result.example, 0, 0, size)],
      [`attribution (${COLORS})`, g => drawPixels(g, map, 0, 0, size * (w / Math.max(w, h)), size * (h / Math.max(w, h)))],
    ]) {
      const panel = document.createElement("div");
      panel.className = "ta-panel";
      const canvas = document.createElement("canvas");
      const g = sizeCanvas(canvas, size, size);
      paint(g);
      panel.appendChild(canvas);
      const caption = document.createElement("span");
      caption.textContent = label;
      panel.appendChild(caption);
      main.appendChild(panel);
    }
  }

  function predictedNumber() {
    const box = document.createElement("div");
    const truth = s.labels ? s.labels[result.example] : null;
    const line = (name, v) => `<tr><td>${name}</td><td class="n">${fmt(v)}</td></tr>`;
    box.innerHTML = `<table class="tv-table">${line("prediction", result.score)}${truth != null ? line("target", truth) : ""}${line(s.ids ? "nothing known of it" : "at the baseline", result.baseline_score)}</table>`;
    return box;
  }

  // The sentence, each word colored by what it brought; the largest ones as bars below.
  function drawText(main) {
    const { sentence, tokens, left } = s.texts[result.example];
    const box = document.createElement("div");
    box.className = "ta-texts";
    const p = document.createElement("div");
    p.className = "ta-text";
    box.appendChild(p);
    main.appendChild(box);
    if (!tokens) {
      p.textContent = sentence;
      const ids = s.values[result.example].length;
      box.insertAdjacentHTML("beforeend", `<div class="ta-apart">The words of this text and the ${ids} ids of its row do not match one by one, so the ids are shown by their position. To see the words, give the tokens themselves, a list per row: <code>text: [["a", "fine", "##ly", …], …]</code></div>`);
      drawFeatures(box, { top: 12 });
      return;
    }
    const values = result.values;
    const m = Math.max(...values.map(Math.abs)) || 1;
    tokens.forEach((token, i) => {
      if (token == null) return;
      const part = piece(token);
      if (part.space && p.childNodes.length) p.appendChild(document.createTextNode(" "));
      const word = document.createElement("span");
      const t = values[i] / m;
      const [r, g, b] = diverging(t * 0.8);
      word.textContent = part.text;
      // Next to nothing is left without a color: a sentence is mostly that.
      if (Math.abs(t) > 0.04) word.style.background = `rgb(${r},${g},${b})`;
      if (Math.abs(t) > 0.62) word.style.color = "white";
      word.title = `${part.text}: ${signed(values[i])}\n${without(i)}`;
      p.appendChild(word);
    });
    if (left.length) {
      const cut = document.createElement("span");
      cut.className = "cut";
      cut.textContent = ` ${left.join(" ")}`;
      cut.title = `Not read: the row holds ${tokens.length} words.`;
      p.appendChild(cut);
    }
    drawFeatures(box, { names: tokens.map((t, i) => (t == null ? null : piece(t).text)), top: 8 });
  }

  // "##ing" goes with the word before it; "Ġthe" and "▁the" start one.
  const piece = t => ({ text: t.replace(/^(##|Ġ|▁)/, "") || t, space: !t.startsWith("##") && (/^[Ġ▁]/.test(t) || !marked()) });
  const marked = () => s.texts[result.example].tokens.some(t => t && /^[Ġ▁]/.test(t));
  const signed = v => `${v > 0 ? "+" : ""}${fmt(v)}`;
  const without = i => (number ? `without it, ${fmt(result.without[i])} (now ${fmt(result.score)})`
    : `without it, ${className(result.class)} ${share(result.without[i])} (now ${share(result.probabilities[result.class])})`);
  const share = v => v == null ? "has no answer" : `${(v * 100).toFixed(v > 0.995 || v < 0.005 ? 1 : 0)}%`;

  function drawFeatures(main, { names: given, top = 20 } = {}) {
    const values = result.values;
    const inputs = s.values[result.example];
    const names = given || s.features || values.map((_, i) => `${s.ids ? "position" : "input"} ${i}`);
    // Of ids, the padding brought nothing: it is not one of them.
    const shown = values.map((v, i) => i).filter(i => !s.ids || (names[i] != null && values[i] !== 0));
    const order = shown.sort((a, b) => Math.abs(values[b]) - Math.abs(values[a])).slice(0, top);
    const m = Math.max(...values.map(Math.abs)) || 1;
    const rows = order.map(i => {
      const t = values[i] / m;
      const [r, g, b] = diverging(Math.sign(t) * 0.85);
      const left = t >= 0 ? 50 : 50 + 50 * t;
      return `<span>${esc(names[i])}</span><span style="color:#666666">${given ? "" : s.ids ? `id ${inputs[i]}` : `= ${fmt(inputs[i])}`}</span>
        <span class="track"><span class="axis"></span><span class="fill" style="left:${left}%;width:${Math.abs(t) * 50}%;background:rgb(${r},${g},${b})"></span></span>
        <span${result.without ? ` title="${esc(without(i))}"` : ""}>${values[i] >= 0 ? "+" : ""}${fmt(values[i])}</span>`;
    }).join("");
    const box = document.createElement("div");
    box.innerHTML = `<div style="color:#666666;font-size:12px;margin-bottom:4px">${shown.length > top ? `the ${top} largest of ${shown.length} ${given ? "words" : "inputs"}` : given ? "words" : "inputs"}, largest first (${COLORS})</div><div class="ta-feat">${rows}</div>`;
    main.appendChild(box);
  }

  function predictionBars() {
    const box = document.createElement("div");
    box.className = "ta-bars";
    const truth = s.labels ? s.labels[result.example] : null;
    const head = document.createElement("div");
    head.style.cssText = "color:#666666;font-size:12px;margin-bottom:4px";
    head.textContent = `prediction${truth != null ? ` (true class: ${className(truth)})` : ""}, click to explain a class`;
    box.appendChild(head);
    // Of many classes, the likeliest, and the true and the explained ones wherever they are.
    const all = result.probabilities.map((p, c) => [p, c]);
    const kept = all.length > MANY
      ? all.sort((a, b) => b[0] - a[0]).filter(([, c], i) => i < LIKELIEST || c === truth || c === result.class) : all;
    kept.forEach(([p, c]) => {
      const row = document.createElement("div");
      row.className = "ta-bar" + (c === result.class ? " on" : "");
      row.innerHTML = `<span class="name">${esc(className(c))}</span><span class="track"><span class="fill" style="left:0;width:${p * 100}%;background:${c === result.class ? "#1b64be" : "#949494"}"></span></span><span style="width:42px;text-align:right">${Math.round(p * 100)}%</span>`;
      row.addEventListener("click", () => { target = c; request(); });
      box.appendChild(row);
    });
    if (kept.length < all.length) {
      const rest = document.createElement("div");
      rest.style.cssText = "color:#666666;font-size:12px;margin-top:4px";
      rest.textContent = `the likeliest; the other ${all.length - kept.length} classes have ${Math.round(all.reduce((t, a) => t + (kept.includes(a) ? 0 : a[0]), 0) * 100)}% together`;
      box.appendChild(rest);
    }
    return box;
  }

  function note() {
    const r = result;
    const it = number ? "prediction" : "class score";
    const what = {
      integrated: `Integrated gradients: the gradient of the ${it} averaged along a straight path from a baseline (${esc(state.baseline)}) to this example, times the difference.`,
      gradient_x_input: `Gradient × input: how much the ${it} moves per unit of each input, times the input. A first-order estimate; noisy.`,
      gradient: `Gradient (saliency): how much the ${it} would move if one input changed a little. It says where the network is sensitive, not what this example contains.`,
      occlusion: `${given()} The rest is left as it is, so two ${words ? "words" : "inputs"} that say the same cover for each other and seem to weigh little.`,
    }[r.method];
    let check = "";
    if (r.check != null) {
      check = ` <b>Check</b>: the attributions add up to ${fmt(r.check)}; the ${number ? "prediction" : "score"} went from ${fmt(r.baseline_score)} at the baseline to ${fmt(r.score)}, a change of ${fmt(r.score - r.baseline_score)}.`;
      const change = r.score - r.baseline_score;
      if (Math.abs(r.check - change) > 0.1 * Math.max(Math.abs(change), 0.01)) {
        check += ` <span style="color:#c42b2c">They should be about the same: do not trust these bars.</span> More <code>steps:</code> may do it. If not, a layer has a wrong gradient, as a recurrent one does with Nx before 1.0 (give it <code>unroll: :static</code>).`;
      }
    }
    const score = r.method !== "occlusion" ? "its score before the final softmax or sigmoid" : s.output === "probabilities" ? "its probability" : "its log-odds, log(p / (1 − p)), where 1 multiplies the odds by 2.7";
    if (number) {
      $(".ta-note").innerHTML = `Explaining the prediction${s.of ? ` (output ${s.of.index}${s.of.of ? ` of ${s.of.of}` : ""})` : ""}, <b>${fmt(r.score)}</b>, in the units the model is trained on. ${what}${check}`;
      return;
    }
    $(".ta-note").innerHTML = `Explaining class <b>${esc(className(r.class))}</b>: ${score}. ${what}${check}`;
  }

  // Ids of words, or of things with a name each (a user, a movie).
  const words = s.ids && !s.features && (!!s.texts || s.values[0].length > 3);
  const given = () => (words
    ? `Each word taken out in turn (${esc(state.baseline)}, in its place): how much the prediction moves. ${number ? "Blue, it raised it; red, it lowered it." : "Blue, it spoke for the class; red, against it."}${s.texts ? " Over a word, the prediction without it." : " To see the words instead of their ids, say what each row says with <code>text:</code>."}`
    : `Each input replaced in turn by the baseline (${esc(state.baseline)}): how much the prediction moves.`);

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("epochs", ({ reset, epochs: list }) => {
    const latest = index === Infinity;
    epochs = list;
    if (reset) { index = Infinity; result = null; $(".ta-error").style.display = "none"; if (!epochs.length) draw(); }
    // During training, one request at a time: the newest epoch once the last answer is in.
    if ((latest || reset) && waiting) stale = true;
    else if (latest || reset) request();
    else tools();
  });
  ctx.handleEvent("explained", r => {
    waiting = false;
    result = r;
    $(".ta-error").style.display = "none";
    draw();
    // Ask again for a newer epoch, or for an example picked while this one was computed.
    const moved = r.example !== example;
    if (stale || moved) { stale = false; if (moved || index === Infinity) request(); }
  });
  // An example picked in a linked widget; added to the examples when it was not one.
  ctx.handleEvent("select", ({ example: i, row, added }) => {
    if (added && i === s.indices.length) {
      s.indices.push(row);
      if (s.labels) s.labels.push(added.label);
      if (s.values) s.values.push(added.values);
      if (s.images) s.images.data.push(added.image);
      if (s.texts) s.texts.push(added.text);
      button(row, i);
    }
    if (i >= s.indices.length) return;
    example = i;
    if (!waiting) request();
  });
  ctx.handleEvent("notes", n => { notes = n; tools(); });
  ctx.handleEvent("error", ({ message }) => {
    waiting = false;
    // What was shown is of another example or epoch: it goes.
    result = null;
    draw();
    const err = $(".ta-error");
    err.textContent = `Could not explain: ${message}`;
    err.style.display = "block";
    status();
  });

  if (epochs.length) request(); else draw();
}
