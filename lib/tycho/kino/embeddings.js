// Widget for Tycho.Kino.Embeddings: the samples as seen by one layer, projected on the
// server (PCA in 2D or 3D, t-SNE or UMAP in 2D), epoch by epoch, colored by class.

import { createScene } from "./scene3d.js";
import { pushThinned } from "./history.js";
import { createImages } from "./image.js";
import { sizeCanvas, esc, seriesColor, sequentialCss, mount, clip, num, share } from "./ui.js";

const pct = v => (typeof v === "number" ? share(v) : "-");
const epochName = e => (e == null ? "start" : `epoch ${e + 1}`);
const METHOD_NAMES = { pca: "PCA", tsne: "t-SNE", umap: "UMAP" };
const key = (method, layer) => `${method}/${layer}`;

// Eight colors tell eight classes apart; the next eight come back with another shape.
const SHAPES = [
  (g, x, y, r) => g.arc(x, y, r, 0, Math.PI * 2),
  (g, x, y, r) => g.rect(x - r * 0.9, y - r * 0.9, r * 1.8, r * 1.8),
  (g, x, y, r) => { g.moveTo(x, y - r * 1.2); g.lineTo(x + r * 1.15, y + r * 0.85); g.lineTo(x - r * 1.15, y + r * 0.85); g.closePath(); },
  (g, x, y, r) => { g.moveTo(x, y - r * 1.3); g.lineTo(x + r * 1.3, y); g.lineTo(x, y + r * 1.3); g.lineTo(x - r * 1.3, y); g.closePath(); },
];
const ICONS = [
  '<circle cx="5" cy="5" r="4.5"/>',
  '<rect x="1" y="1" width="8" height="8"/>',
  '<path d="M5 0.5 L9.5 9 L0.5 9 Z"/>',
  '<path d="M5 0 L10 5 L5 10 L0 5 Z"/>',
];
const icon = k => `<svg viewBox="0 0 10 10" fill="${seriesColor(k)}">${ICONS[Math.floor(k / 8) % ICONS.length]}</svg>`;

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .te-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .te-title { font-weight: 600; font-size: 15px; }
      .te-status { color: #666666; }
      .te-tools { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 8px 0 6px; }
      .te-seg button small { color: #949494; font-weight: 400; margin-left: 4px; }
      .te-play { border: 1px solid #d2d2d7; background: white; border-radius: 6px; width: 28px; height: 24px; cursor: pointer; }
      .te-epoch { font-variant-numeric: tabular-nums; color: #3d3d42; min-width: 70px; }
      .te-legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 2px 0 6px; }
      .te-legend span { display: inline-flex; align-items: center; gap: 5px; }
      .te-legend svg { width: 10px; height: 10px; }
      .te-legend span.class { cursor: pointer; }
      .te-legend span.off { opacity: 0.35; }
      .te-layers { flex-wrap: wrap; }
      .te-stage { position: relative; }
      .te-stage canvas { display: block; }
      .te-tip { display: none; }
      .te-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .te-said { color: #666666; font-size: 12px; margin: 0 0 6px; line-height: 1.45; }
      .te-said:empty { display: none; }
      .te-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .te-note { color: #666666; font-size: 12px; margin-top: 4px; line-height: 1.45; }
    </style>
    <div class="te">
      <div class="te-top"><span class="te-title">Hidden layers</span><span class="te-status"></span></div>
      <div class="te-tools">
        <span class="te-seg te-layers tv-seg"></span>
        <span class="te-seg te-methods tv-seg"></span>
        <span class="te-seg te-mode tv-seg"><button data-mode="2d">2D</button><button data-mode="3d">3D</button></span>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <button class="te-play" title="Play the training">▶</button>
          <input type="range" class="te-slider" min="0" max="0" value="0" style="width:200px">
          <span class="te-epoch"></span>
        </span>
      </div>
      <div class="te-said"></div>
      <div class="te-legend"></div>
      <div class="te-error" style="display:none"></div>
      <div class="te-stage">
        <canvas class="te-2d"></canvas>
        <canvas class="te-3d"></canvas>
        <div class="te-tip tv-tip"></div>
        <div class="te-empty">The points appear when training starts.</div>
      </div>
      <canvas class="te-spark"></canvas>
      <div class="te-note"></div>
    </div>`);
  const canvas2d = $(".te-2d"), canvas3d = $(".te-3d"), spark = $(".te-spark");
  const g = canvas2d.getContext("2d");
  const tip = $(".te-tip");
  const HEIGHT = 440;

  const s = state;
  const images = createImages(s.images);
  let notes = state; // nothing, error, left: what to say besides the points
  const rowsSaid = [
    s.n + s.lost < s.rows ? `${s.n + s.lost} of the ${s.rows} rows, evenly spaced (samples: says how many).` : "",
    s.lost ? `${s.lost} ${s.lost === 1 ? "row has" : "rows have"} a NaN or an infinite, and ${s.lost === 1 ? "is" : "are"} left out.` : "",
  ];
  let layer = state.layer;
  let method = "pca";
  let mode = "2d";
  const cache = { [key("pca", layer)]: state.frames }; // frames by method and layer, oldest first
  let index = Infinity; // the frame shown (Infinity: the latest)
  let playing = null;
  let width = 0;
  let shown = null; // the positions on screen, for the transition between frames
  let tween = null;
  let picked = null; // the example picked here or in a linked widget (its position)
  let pickNote = "";
  const scene = createScene(canvas3d);

  // Colors: one per class, or a scale for continuous values.
  const labels = s.labels.values;
  let colorOf, shapeOf = () => 0;
  let scale = ""; // of continuous values, for the legend
  let alone = null; // the class clicked in the legend: the others go gray
  let isAlone = () => false;
  if (s.labels.kind === "classes") {
    const order = new Map((s.classes || []).map((c, k) => [c.id, k]));
    const slot = i => order.get(labels[i]) ?? 0;
    colorOf = i => (alone === null || isAlone(i) ? seriesColor(slot(i)) : "#dedee3");
    isAlone = i => slot(i) === alone;
    shapeOf = i => Math.floor(slot(i) / 8) % SHAPES.length;
  } else {
    const lo = Math.min(...labels), hi = Math.max(...labels);
    const tint = v => sequentialCss(0.15 + 0.85 * ((v - lo) / (hi - lo || 1)));
    const ends = hi > lo ? [lo, hi] : [lo];
    const dot = v => `<svg viewBox="0 0 10 10" fill="${tint(v)}">${ICONS[0]}</svg>${esc(num(v))}`;
    colorOf = i => tint(labels[i]);
    scale = `<span>colored by target value: ${ends.map(dot).join(" to ")}</span>`;
  }
  const className = v => {
    const c = (s.classes || []).find(c => c.id === v);
    return c ? c.name : String(v);
  };

  $(".te-layers").innerHTML = s.layers
    .map(l => `<button data-layer="${esc(l.name)}">${esc(l.name)}<small>${l.units}</small></button>`)
    .join("");
  const methods = s.methods || ["pca"];
  $(".te-methods").innerHTML = methods.map(m => `<button data-method="${m}">${METHOD_NAMES[m] || m}</button>`).join("");
  $(".te-methods").style.display = methods.length > 1 ? "" : "none";

  // Switching layer or method: fetch its frames the first time, from the latest one.
  function show() {
    stop();
    shown = null;
    index = Infinity;
    if (!cache[key(method, layer)]) ctx.pushEvent("history", { layer, method });
    draw();
  }

  ctx.root.querySelectorAll(".te-layers button").forEach(b =>
    b.addEventListener("click", () => { layer = b.dataset.layer; show(); }));
  ctx.root.querySelectorAll(".te-methods button").forEach(b =>
    b.addEventListener("click", () => { method = b.dataset.method; show(); }));
  ctx.root.querySelectorAll(".te-mode button").forEach(b =>
    b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  $(".te-slider").addEventListener("input", e => {
    stop();
    const i = Number(e.target.value);
    index = i >= frames().length - 1 ? Infinity : i;
    draw();
  });
  $(".te-play").addEventListener("click", () => (playing ? stop() : play()));

  function play() {
    const n = frames().length;
    if (n < 2) return;
    let i = 0;
    $(".te-play").textContent = "❚❚";
    playing = setInterval(() => {
      index = i >= n - 1 ? Infinity : i;
      draw();
      if (++i >= n) stop();
    }, Math.max(120, Math.min(400, 8000 / n)));
  }

  function stop() {
    if (playing) clearInterval(playing);
    playing = null;
    $(".te-play").textContent = "▶";
  }

  const frames = () => cache[key(method, layer)] || [];
  // t-SNE and UMAP are drawn in 2D only.
  const view = () => (method === "pca" ? mode : "2d");
  const current = () => {
    const f = frames();
    return f.length ? f[Math.min(index, f.length - 1)] : null;
  };

  // Every frame of a layer is drawn on the same scale, the largest coordinate over the
  // whole training, so the cloud does not jump. A few points far from all the others do not
  // squeeze the cloud: the scale stops at 1.5 times the 99th percentile.
  const reaches = new WeakMap(); // of each frame, once: every step of a transition asks for it
  function reach(f, key) {
    if (!reaches.has(f)) reaches.set(f, {});
    const known = reaches.get(f);
    if (!known[key]) {
      const a = f[key].map(Math.abs).sort((x, y) => x - y);
      known[key] = [a[Math.floor((a.length - 1) * 0.99)] || 0, a[a.length - 1] || 0];
    }
    return known[key];
  }

  function extent(key) {
    let m = 1e-9, top = 1e-9;
    for (const f of frames()) {
      const [most, last] = reach(f, key);
      m = Math.max(m, most);
      top = Math.max(top, last);
    }
    return Math.min(top, 1.5 * m) * 1.04;
  }

  const farNote = () => view() === "2d" && current().p2.some(v => Math.abs(v) > extent("p2"))
    ? " Hollow points are farther away, beyond the edge." : "";

  function draw() {
    const f = current();
    const info = s.layers.find(l => l.name === layer);
    ctx.root.querySelectorAll(".te-layers button").forEach(b => b.classList.toggle("on", b.dataset.layer === layer));
    ctx.root.querySelectorAll(".te-methods button").forEach(b => b.classList.toggle("on", b.dataset.method === method));
    ctx.root.querySelectorAll(".te-mode button").forEach(b => {
      b.classList.toggle("on", b.dataset.mode === view());
      b.disabled = method !== "pca" && b.dataset.mode === "3d";
      b.title = b.disabled ? "t-SNE and UMAP are drawn in 2D" : "";
    });

    const n = frames().length;
    const slider = $(".te-slider");
    slider.max = Math.max(0, n - 1);
    slider.value = Math.min(index, n - 1);
    $(".te-epoch").textContent = f ? epochName(f.epoch) : "";
    $(".te-status").textContent = f
      ? `${s.n} ${s.n === 1 ? "sample" : "samples"} · ${info.name} (${info.units} units) · ` + linearText(f.linear) + pickNote
      : notes.nothing || notes.error ? "" : "waiting for training…";
    $(".te-said").textContent = [...rowsSaid, notes.nothing, notes.left].filter(Boolean).join(" ");
    $(".te-error").textContent = notes.error || "";
    $(".te-error").style.display = notes.error ? "block" : "none";

    $(".te-legend").innerHTML = s.labels.kind === "classes"
      ? (s.classes || []).map((c, k) => `<span class="class${alone === null || alone === k ? "" : " off"}" data-k="${k}" title="click to see it alone">${icon(k)}${esc(c.name)}</span>`).join("")
      : scale + (s.labels.first_of ? `<span class="muted">the first of the ${s.labels.first_of} columns of y</span>` : "");

    $(".te-empty").style.display = f || notes.nothing || notes.error ? "none" : "block";
    $(".te-empty").textContent = method === "pca"
      ? "The points appear when training starts."
      : `The ${METHOD_NAMES[method]} layout appears a moment after each epoch.`;
    canvas2d.style.display = f && view() === "2d" ? "block" : "none";
    canvas3d.style.display = f && view() === "3d" ? "block" : "none";
    width = Math.max(320, ctx.root.querySelector(".te").clientWidth || 640);
    $(".te-note").innerHTML = f ? note(f, info) : "";
    drawSpark();
    if (!f) return;
    if (view() === "2d") animate2d(f); else draw3d(f);
  }

  // What always saying the most common class gets right: a layer that tells nothing has that.
  const common = s.labels.kind === "classes" && labels.length ? Math.max(...labels.reduce((m, c) => m.set(c, (m.get(c) || 0) + 1), new Map()).values()) / labels.length : null;

  function linearText(v) {
    return s.labels.kind === "classes"
      ? `a quick straight cut gets ${pct(v)} of them right here, and always saying the most common class ${pct(common)}`
      : `a quick linear fit explains ${pct(v)} of the target here`;
  }

  // Of several inputs, each is a layer: "photo (input)".
  const itself = info => info.name === "input" ? "the input itself" : `the input ${esc(info.name.replace(/ \(input\)$/, ""))} itself`;

  function note(f, info) {
    if (method !== "pca") return neighborNote(info);
    const k = mode === "2d" ? 2 : 3;
    const carried = mode === "2d" ? f.explained2 : f.explained3;
    const what = info.op === "input" ? `${itself(info)}, the same every epoch: the starting point` : `the output of ${esc(info.name)}`;
    const probe = s.labels.kind === "classes"
      ? "The line below is the accuracy of a linear classifier on this layer's values, each point judged by the one fitted without it: how close the layer is to separating the classes with a straight cut, which is all the layers after it need. The dashed line is what always saying the most common class gets."
      : "The line below is the R² of a linear fit on this layer's values, each point judged by the fit without it.";
    // Least squares in one go, not the best cut there is.
    const least = `It is a quick fit, by least squares${info.units > 128 ? ", on 128 mixtures of the units" : ""}: a low number does not say that no straight cut would do better${s.labels.kind === "classes" ? ", above all with a rare class or with classes in order" : ""}.`;
    const line = frames().length > 1 ? ` ${probe} ${least}` : ` ${least}`;
    if (carried === 0) return `Showing ${what}. Every sample has the same values here, or nearly so next to how large they are, so they are all drawn as one point.${line}`;
    return `Showing ${what}. The ${k} directions drawn (PCA of this epoch) carry ${pct(carried)} of its variance; each epoch is turned to match the previous one and scaled to the same size, so what changes is the shape of the cloud.${farNote()}${sameColors()}${line}`;
  }

  // The shapes that tell classes of one color apart are drawn in 2D only.
  const sameColors = () => view() === "3d" && s.labels.kind === "classes" && (s.classes || []).length > 8
    ? " In 3D every class is a dot, and the eight colors come back after the eighth class: click one above to see it alone." : "";

  function neighborNote(info) {
    const what = info.op === "input" ? itself(info) : `the output of ${esc(info.name)}`;
    const name = METHOD_NAMES[method];
    const latest = (cache[key("pca", layer)] || []).slice(-1)[0];
    const last = frames().slice(-1)[0];
    const behind = latest && last && latest.epoch !== last.epoch
      ? ` The training is at ${epochName(latest.epoch)}: ${name} takes longer than an epoch, so some epochs are skipped.`
      : "";
    return `Showing ${what}, laid out by ${name}: points that are neighbors in this layer mostly stay neighbors in the picture, so groups that PCA flattens into each other can come apart. The distances between groups and their sizes mean little; PCA shows those. Each epoch starts from the previous layout.${farNote()}${behind}`;
  }

  // 2D, with a short transition from the positions on screen to the new ones.
  function animate2d(f) {
    const target = f.p2;
    if (!shown || shown.length !== target.length) { shown = target.slice(); draw2d(); return; }
    const from = shown.slice();
    const start = performance.now();
    if (tween) cancelAnimationFrame(tween);
    const step = now => {
      const t = Math.min(1, (now - start) / 220);
      const e = t * (2 - t);
      for (let i = 0; i < target.length; i++) shown[i] = from[i] + (target[i] - from[i]) * e;
      draw2d();
      if (t < 1) tween = requestAnimationFrame(step);
    };
    tween = requestAnimationFrame(step);
  }

  $(".te-legend").addEventListener("click", e => {
    const el = e.target.closest("span.class");
    if (!el) return;
    alone = alone === Number(el.dataset.k) ? null : Number(el.dataset.k);
    draw();
  });

  let hits = [];
  function draw2d() {
    sizeCanvas(canvas2d, width, HEIGHT);
    g.clearRect(0, 0, width, HEIGHT);

    const m = extent("p2");
    const size = Math.min(width, HEIGHT) - 20;
    const cx = width / 2, cy = HEIGHT / 2;
    // What is beyond the scale is drawn on the edge, hollow.
    const on = v => Math.max(-1, Math.min(1, v / m));
    const X = v => cx + on(v) * (size / 2), Y = v => cy - on(v) * (size / 2);

    g.strokeStyle = "#f2f2f4"; g.lineWidth = 1;
    g.strokeRect(cx - size / 2, cy - size / 2, size, size);
    g.beginPath(); g.moveTo(cx - size / 2, cy); g.lineTo(cx + size / 2, cy); g.moveTo(cx, cy - size / 2); g.lineTo(cx, cy + size / 2); g.stroke();

    hits = [];
    const order = Array.from({ length: shown.length / 2 }, (_, i) => i);
    if (alone !== null) order.sort((a, b) => isAlone(a) - isAlone(b));
    for (const i of order) {
      const x = X(shown[2 * i]), y = Y(shown[2 * i + 1]);
      g.beginPath();
      SHAPES[shapeOf(i)](g, x, y, 3.4);
      const beyond = Math.abs(shown[2 * i]) > m || Math.abs(shown[2 * i + 1]) > m;
      g.fillStyle = beyond ? "white" : colorOf(i); g.fill();
      g.strokeStyle = beyond ? colorOf(i) : "rgba(255,255,255,0.9)"; g.lineWidth = beyond ? 1.6 : 0.8; g.stroke();
      hits.push([x, y, i]);
    }
    if (picked != null && picked < shown.length / 2) {
      g.beginPath();
      g.arc(X(shown[2 * picked]), Y(shown[2 * picked + 1]), 8, 0, Math.PI * 2);
      g.strokeStyle = "#191919"; g.lineWidth = 2; g.stroke();
    }
  }

  function nearest(e) {
    const rect = canvas2d.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 49;
    for (const h of hits) {
      const d = (h[0] - mx) ** 2 + (h[1] - my) ** 2;
      if (d < bestD) { best = h; bestD = d; }
    }
    return { best, mx, my };
  }

  // A point clicked here picks its example in the linked widgets.
  canvas2d.addEventListener("click", e => {
    const { best } = nearest(e);
    if (!best) return;
    picked = best[2];
    pickNote = ` · circled: row ${s.indices[picked]}`;
    if (s.linked) ctx.pushEvent("select", { row: s.indices[picked] });
    draw();
  });

  canvas2d.addEventListener("mousemove", e => {
    const { best, mx, my } = nearest(e);
    canvas2d.style.cursor = best ? "pointer" : "default";
    if (!best) { tip.style.display = "none"; return; }
    const i = best[2];
    const label = s.labels.kind === "classes" ? className(labels[i]) : num(labels[i]);
    const input = s.inputs[i].map((v, c) => (s.input_names ? `${s.input_names[c]} ` : "") + num(v)).join(", ") + (s.inputs[i].length < s.input_width ? ", …" : "");
    tip.innerHTML = images
      ? `<img src="${images.url(i)}" width="56" style="image-rendering:pixelated;display:block;margin-bottom:3px;background:white">row ${s.indices[i]} · <b>${esc(label)}</b>`
      : `row ${s.indices[i]} · <b>${esc(label)}</b>${s.texts ? `<br>${esc(clip(s.texts[i], 200))}` : ` · input (${esc(input)})`}`;
    tip.classList.toggle("texts", !!s.texts);
    tip.style.display = "block";
    tip.style.left = Math.min(mx + 12, width - tip.offsetWidth - 4) + "px";
    tip.style.top = my + 12 + "px";
  });
  canvas2d.addEventListener("mouseleave", () => (tip.style.display = "none"));

  let sized = 0;
  function draw3d(f) {
    if (sized !== width) { scene.resize(width, HEIGHT); sized = width; }
    const m = extent("p3");
    const points = [];
    for (let i = 0; i < f.p3.length / 3; i++) {
      points.push({ p: [f.p3[3 * i], f.p3[3 * i + 1], f.p3[3 * i + 2]], color: colorOf(i), r: i === picked ? 7 : undefined });
    }
    scene.set({
      bounds: { x: [-m, m], y: [-m, m], z: [-m, m] },
      cube: true,
      ticks: false,
      points,
      labels: { x: "direction 1", y: "direction 2", z: "direction 3" },
    });
  }

  // How linearly separable the classes are in this layer, over the epochs.
  function drawSpark() {
    const f = frames();
    const values = f.map(x => x.linear);
    const show = values.length > 1 && values[0] != null;
    spark.style.display = show ? "block" : "none";
    if (!show) return;
    const h = 70;
    const c = sizeCanvas(spark, width, h);
    const left = 160, right = width - 50, top = 10, bottom = h - 16;
    const max = 1;
    const X = i => left + ((right - left) * i) / (values.length - 1);
    const Y = v => bottom - ((bottom - top) * v) / max;
    c.fillStyle = "#666666";
    c.font = "11px Inter, system-ui, sans-serif";
    c.textBaseline = "middle";
    c.fillText(s.labels.kind === "classes" ? "linearly separable" : "linear fit (R²)", 0, (top + bottom) / 2);
    c.textAlign = "left";
    c.fillText(pct(max), right + 6, top);
    c.fillText("0%", right + 6, bottom);
    c.strokeStyle = "#e3e3e6"; c.lineWidth = 1;
    c.beginPath(); c.moveTo(left, bottom); c.lineTo(right, bottom); c.stroke();
    if (common !== null) {
      c.strokeStyle = "#8a8a90"; c.setLineDash([4, 3]);
      c.beginPath(); c.moveTo(left, Y(common)); c.lineTo(right, Y(common)); c.stroke(); c.setLineDash([]);
    }
    c.strokeStyle = "#257de0"; c.lineWidth = 2;
    c.beginPath();
    values.forEach((v, i) => (i ? c.lineTo(X(i), Y(v)) : c.moveTo(X(i), Y(v))));
    c.stroke();
    const at = Math.min(index, values.length - 1);
    c.beginPath(); c.arc(X(at), Y(values[at]), 4, 0, Math.PI * 2);
    c.fillStyle = "#257de0"; c.fill();
    c.textAlign = "center"; c.fillStyle = "#3d3d42";
    c.fillText(`${epochName(f[at].epoch)}`, X(at), h - 6);
  }

  new ResizeObserver(() => {
    const w = ctx.root.querySelector(".te").clientWidth;
    if (w && Math.abs(w - width) > 2) { shown = null; draw(); }
  }).observe(ctx.root.querySelector(".te"));

  // Last: events that arrived before the module loaded are delivered right away.
  // Another training starts over; one that goes on from an epoch keeps those before it.
  ctx.handleEvent("reset", r => {
    for (const k of Object.keys(cache)) {
      cache[k] = r.before == null ? [] : cache[k].filter(f => f.epoch == null || f.epoch < r.before);
    }
    stop();
    index = Infinity;
    shown = null;
    notes = r;
    draw();
  });
  ctx.handleEvent("notes", n => { notes = n; if (!playing) draw(); });
  ctx.handleEvent("frame", ({ method: m = "pca", layers }) => {
    for (const [name, frame] of Object.entries(layers)) {
      // The same budget as the server (Tycho.History), so both keep the same frames.
      const list = cache[key(m, name)];
      if (list && pushThinned(list, frame, s.max) && m === method && name === layer && index !== Infinity) index = Infinity;
    }
    if (!playing) draw();
  });
  ctx.handleEvent("history", ({ layer: name, method: m = "pca", frames }) => {
    cache[key(m, name)] = frames;
    if (name === layer && m === method) draw();
  });
  ctx.handleEvent("select", ({ row }) => {
    const i = s.indices.indexOf(row);
    picked = i < 0 ? null : i;
    pickNote = i < 0 ? ` · row ${row}, picked elsewhere, is not among the ${s.n} projected` : ` · circled: row ${row}`;
    if (!playing) draw();
  });
  draw();
}
