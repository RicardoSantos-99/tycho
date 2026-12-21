// Widget for Tycho.Kino.Landscape: the loss surface over a plane of the weight space,
// in 2D (colors and contour lines, readable) or 3D (scene3d.js, intuitive), with the path
// of each run on it. Everything is computed on the server; this only draws.

import { createScene } from "./scene3d.js";
import { terrain, drawField } from "./contour.js";
import { sizeCanvas, esc, seriesColor, epochName, mount, niceTicks, tickFormat } from "./ui.js";

// Same colors as Tycho.Kino.Compare (Vega's category10 over the sorted run names).
// The surface uses terrain (contour.js): low loss light, high loss dark.

function fmt(v) {
  if (v == null || !isFinite(v)) return "-";
  const a = Math.abs(v);
  if (a !== 0 && (a < 0.001 || a >= 10000)) return v.toExponential(1);
  return String(Number(v.toPrecision(3)));
}

const runName = run => (run == null ? "run" : String(run));

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tl-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tl-title { font-weight: 600; font-size: 15px; }
      .tl-status { color: #666666; }
      .tl-bar { height: 3px; background: #e3e3e6; border-radius: 2px; margin: 6px 0; overflow: hidden; }
      .tl-bar > div { height: 100%; background: #257de0; width: 0; }
      .tl-tools { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 6px 0; }
      .tl-tools label { display: inline-flex; gap: 5px; align-items: center; color: #3d3d42; }
      .tl-play { border: 1px solid #d2d2d7; background: white; border-radius: 6px; width: 28px; height: 24px; cursor: pointer; }
      .tl-epoch { font-variant-numeric: tabular-nums; color: #3d3d42; min-width: 70px; }
      .tl-legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 2px 0 6px; }
      .tl-legend span { display: inline-flex; align-items: center; gap: 5px; }
      .tl-legend i { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
      .tl-legend em { color: #666666; font-style: normal; }
      .tl-stage { position: relative; }
      .tl-stage canvas { display: block; }
      .tl-tip { display: none; }
      .tl-note { color: #666666; font-size: 12px; margin-top: 6px; line-height: 1.45; }
      .tl-said { color: #3d3d42; background: #f5f5f7; border-radius: 6px; padding: 6px 10px; margin: 6px 0; }
      .tl-said:empty { display: none; }
      .tl-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
    </style>
    <div class="tl">
      <div class="tl-top"><span class="tl-title">Loss landscape</span><span class="tl-status"></span></div>
      <div class="tl-bar"><div></div></div>
      <div class="tl-said"></div>
      <div class="tl-tools">
        <span class="tl-seg tl-mode tv-seg"><button data-mode="2d">2D</button><button data-mode="3d">3D</button></span>
        <label>plane <span class="tl-seg tl-plane tv-seg"><button data-plane="pca">PCA</button><button data-plane="random">random</button></span></label>
        <label>origin <select class="tl-center"></select></label>
        <label><input type="checkbox" class="tl-log"> log scale</label>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <button class="tl-play" title="Play the training">▶</button>
          <input type="range" class="tl-slider" min="0" max="0" value="0" style="width:200px">
          <span class="tl-epoch"></span>
        </span>
      </div>
      <div class="tl-legend"></div>
      <div class="tl-stage">
        <canvas class="tl-2d"></canvas>
        <canvas class="tl-3d"></canvas>
        <div class="tl-tip tv-tip"></div>
        <div class="tl-empty">The surface is drawn when a training run ends.</div>
      </div>
      <div class="tl-note"></div>
    </div>`);
  const canvas2d = $(".tl-2d");
  const canvas3d = $(".tl-3d");
  const g = canvas2d.getContext("2d");
  const tip = $(".tl-tip");

  let s = state;
  let mode = "2d";
  let log = true;
  let epochs = []; // the slider's stops: every epoch in any path, the start first
  let upto = Infinity; // the last epoch shown
  let playing = null;
  let width = 0;
  const HEIGHT = 460;

  const scene = createScene(canvas3d, { format: fmt, zFormat: v => fmt(untransform(v)) });

  ctx.root.querySelectorAll(".tl-mode button").forEach(b =>
    b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  // A new plane or origin is computed on the server, with the weights it already has.
  ctx.root.querySelectorAll(".tl-plane button").forEach(b =>
    b.addEventListener("click", () => ctx.pushEvent("options", { plane: b.dataset.plane, center: s.center })));
  $(".tl-center").addEventListener("change", e =>
    ctx.pushEvent("options", { plane: s.plane, center: e.target.value }));
  $(".tl-log").checked = log;
  $(".tl-log").addEventListener("change", e => { log = e.target.checked; draw(); });
  $(".tl-slider").addEventListener("input", e => {
    stop();
    const i = Number(e.target.value);
    upto = i >= epochs.length - 1 ? Infinity : epochs[i];
    draw();
  });
  $(".tl-play").addEventListener("click", () => (playing ? stop() : play()));

  function play() {
    if (epochs.length < 2) return;
    let i = 0;
    $(".tl-play").textContent = "❚❚";
    playing = setInterval(() => {
      upto = i >= epochs.length - 1 ? Infinity : epochs[i];
      draw();
      if (++i >= epochs.length) stop();
    }, Math.max(60, Math.min(250, 6000 / epochs.length)));
  }

  function stop() {
    if (playing) clearInterval(playing);
    playing = null;
    $(".tl-play").textContent = "▶";
  }

  function collectEpochs() {
    const set = new Set();
    for (const r of paths()) for (const p of r.points) set.add(p.epoch == null ? -1 : p.epoch);
    epochs = [...set].sort((a, b) => a - b);
  }

  const paths = () => (s.result ? s.result.runs : []);
  const visible = p => upto === Infinity || (p.epoch == null ? -1 : p.epoch) <= upto;

  function colorOf(run) {
    const names = [...new Set((s.colors || paths().map(r => runName(r.run))))].sort();
    return seriesColor(Math.max(0, names.indexOf(runName(run))));
  }

  // The values drawn: log10 of the loss (or the loss), clipped at the 98th percentile so a
  // corner that explodes does not flatten everything else.
  function transform(v) { return log ? Math.log10(Math.max(v, 1e-12)) : v; }
  function untransform(v) { return log ? Math.pow(10, v) : v; }

  function surface() {
    const r = s.result;
    const zs = r.loss.map(row => row.map(v => (v == null ? null : transform(v))));
    const flat = zs.flat().filter(v => v != null).sort((a, b) => a - b);
    if (!flat.length) return null;
    const lo = flat[0];
    const hi = Math.max(flat[Math.floor((flat.length - 1) * 0.98)], lo + 1e-9);
    const clipped = zs.map(row => row.map(v => (v == null ? null : Math.min(v, hi))));
    return { xs: r.a, ys: r.b, zs: clipped, lo, hi };
  }

  // The surface value at (a, b), bilinear between the grid points.
  function sample(surf, a, b) {
    const { xs, ys, zs } = surf;
    const fx = clamp(((a - xs[0]) / (xs[xs.length - 1] - xs[0])) * (xs.length - 1), 0, xs.length - 1);
    const fy = clamp(((b - ys[0]) / (ys[ys.length - 1] - ys[0])) * (ys.length - 1), 0, ys.length - 1);
    const j = Math.min(xs.length - 2, Math.floor(fx)), i = Math.min(ys.length - 2, Math.floor(fy));
    const tx = fx - j, ty = fy - i;
    const v = [zs[i][j], zs[i][j + 1], zs[i + 1][j], zs[i + 1][j + 1]];
    if (v.some(x => x == null)) return v.find(x => x != null) ?? surf.hi;
    return (v[0] * (1 - tx) + v[1] * tx) * (1 - ty) + (v[2] * (1 - tx) + v[3] * tx) * ty;
  }

  function axisLabel(k) {
    const r = s.result;
    if (r.plane === "pca") {
      const e = r.explained ? ` · ${Math.round(r.explained[k] * 100)}% of the movement` : "";
      return `direction ${k + 1}${e}`;
    }
    return `random direction ${k + 1}`;
  }

  function draw() {
    const r = s.result;
    $(".tl-status").textContent = s.status || "";
    $(".tl-said").textContent = (s.notes || []).join(" ");
    const bar = $(".tl-bar");
    bar.style.visibility = s.progress ? "visible" : "hidden";
    if (s.progress) bar.firstElementChild.style.width = `${(100 * s.progress.done) / s.progress.total}%`;

    ctx.root.querySelectorAll(".tl-mode button").forEach(b => b.classList.toggle("on", b.dataset.mode === mode));
    ctx.root.querySelectorAll(".tl-plane button").forEach(b => b.classList.toggle("on", b.dataset.plane === s.plane));
    const centers = s.centers || [];
    const select = $(".tl-center");
    const options = centers.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
    if (select.dataset.options !== options) { select.innerHTML = options; select.dataset.options = options; }
    select.value = s.center ?? (r ? runName(r.origin.run) : centers[0] || "");
    select.disabled = centers.length < 2;
    const slider = $(".tl-slider");
    slider.max = Math.max(0, epochs.length - 1);
    const at = upto === Infinity ? epochs.length - 1 : epochs.indexOf(upto);
    slider.value = Math.max(0, at);
    const shown = upto === Infinity ? epochs[epochs.length - 1] : upto;
    $(".tl-epoch").textContent = epochs.length ? (shown === -1 ? "start" : `up to epoch ${shown + 1}`) : "";

    $(".tl-legend").innerHTML = paths()
      .map(p => {
        const last = p.points.filter(visible).pop();
        const loss = last && last.loss != null ? ` <em>loss ${fmt(last.loss)}</em>` : "";
        return `<span><i style="background:${colorOf(p.run)}"></i>${esc(runName(p.run))}${loss}</span>`;
      })
      .join("");

    $(".tl-empty").style.display = r ? "none" : "block";
    width = Math.max(320, ctx.root.querySelector(".tl").clientWidth || 640);
    const surf = r && surface();
    canvas2d.style.display = surf && mode === "2d" ? "block" : "none";
    canvas3d.style.display = surf && mode === "3d" ? "block" : "none";
    $(".tl-note").innerHTML = r ? note(r) : "";
    if (!surf) return;
    if (mode === "2d") draw2d(surf); else draw3d(surf);
  }

  function note(r) {
    const origin = `The origin (0, 0) is the last epoch of <b>${esc(runName(r.origin.run))}</b>.`;
    const plane =
      r.plane === "pca"
        ? `The plane is the one along which the weights moved the most during training (PCA)` +
          (r.explained ? `; it captures ${Math.round((r.explained[0] + r.explained[1]) * 100)}% of the movement.` : ".")
        : (s.plane === "pca" ? `A PCA plane needs at least 3 epochs that moved, so this one is random. ` : "") +
          `The plane is made of two random directions scaled to the weights: a narrow valley is a sharp minimum, a wide one a flat minimum. Paths barely show on random directions.`;
    const skipped = r.skipped && r.skipped.length ? ` Left out (different architecture): ${r.skipped.map(x => esc(runName(x))).join(", ")}.` : "";
    const several = new Set((r.broken || []).map(b => b.run)).size > 1;
    const broken = r.broken && r.broken.length
      ? ` <span class="tl-broken">Left out (weights NaN, infinite or too large): ${r.broken.slice(0, 8).map(b => `${several ? esc(runName(b.run)) + " " : ""}${b.epoch == null ? "the start" : epochName(b.epoch)}`).join(", ")}${r.broken.length > 8 ? ` and ${r.broken.length - 8} more` : ""}.</span>`
      : "";
    return `${plane} ${origin} The loss is measured on ${s.samples} samples; the weights are seldom exactly on the plane, so the real loss of an epoch (in the tooltip and the legend) can differ from the surface under it.${skipped}${broken}`;
  }

  // 2D: colors, contour lines, paths.
  const PAD = { left: 56, right: 70, top: 10, bottom: 42 };
  let hit = [];

  function draw2d(surf) {
    sizeCanvas(canvas2d, width, HEIGHT);
    g.clearRect(0, 0, width, HEIGHT);

    const { xs, ys, zs, lo, hi } = surf;
    const pw = width - PAD.left - PAD.right, ph = HEIGHT - PAD.top - PAD.bottom;
    const X = a => PAD.left + ((a - xs[0]) / (xs[xs.length - 1] - xs[0])) * pw;
    const Y = b => PAD.top + ph - ((b - ys[0]) / (ys[ys.length - 1] - ys[0])) * ph;
    drawField(g, surf, { left: PAD.left, top: PAD.top, width: pw, height: ph });
    g.save();
    g.beginPath(); g.rect(PAD.left, PAD.top, pw, ph); g.clip();

    g.strokeStyle = "white"; g.lineWidth = 1.5;
    const ox = X(0), oy = Y(0);
    g.beginPath(); g.moveTo(ox - 5, oy - 5); g.lineTo(ox + 5, oy + 5); g.moveTo(ox + 5, oy - 5); g.lineTo(ox - 5, oy + 5); g.stroke();

    hit = [];
    for (const p of paths()) {
      const pts = p.points.filter(visible);
      if (!pts.length) continue;
      const color = colorOf(p.run);
      const xy = pts.map(q => [X(q.a), Y(q.b)]);
      g.lineJoin = "round"; g.lineCap = "round";
      for (const [style, w] of [["white", 5], [color, 2.5]]) {
        g.strokeStyle = style; g.lineWidth = w;
        g.beginPath(); xy.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
      }
      xy.forEach(([x, y], k) => {
        const first = k === 0, last = k === xy.length - 1;
        g.beginPath();
        g.arc(x, y, last ? 6 : first ? 4.5 : 2.4, 0, Math.PI * 2);
        g.fillStyle = first ? "white" : color; g.fill();
        g.strokeStyle = first ? color : "white"; g.lineWidth = first ? 2.2 : last ? 2 : 1; g.stroke();
        hit.push({ x, y, run: p.run, point: pts[k] });
      });
    }
    g.restore();

    g.fillStyle = "#666666";
    g.font = "11px Inter, system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "top";
    const xt = niceTicks(xs[0], xs[xs.length - 1], 5), xf = tickFormat(xt);
    for (const a of xt) g.fillText(xf(a), X(a), PAD.top + ph + 5);
    g.textAlign = "right"; g.textBaseline = "middle";
    const yt = niceTicks(ys[0], ys[ys.length - 1], 5), yf = tickFormat(yt);
    for (const b of yt) g.fillText(yf(b), PAD.left - 6, Y(b));
    g.fillStyle = "#3d3d42";
    g.font = "600 11px Inter, system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "bottom";
    g.fillText(axisLabel(0), PAD.left + pw / 2, HEIGHT - 4);
    g.save();
    g.translate(13, PAD.top + ph / 2); g.rotate(-Math.PI / 2);
    g.textBaseline = "middle";
    g.fillText(axisLabel(1), 0, 0);
    g.restore();

    const bx = PAD.left + pw + 18, bw = 12;
    for (let y = 0; y < ph; y++) {
      const [r, gg, b] = terrain(1 - y / ph);
      g.fillStyle = `rgb(${r},${gg},${b})`;
      g.fillRect(bx, PAD.top + y, bw, 1.5);
    }
    g.fillStyle = "#666666";
    g.font = "11px Inter, system-ui, sans-serif";
    g.textAlign = "left";
    g.textBaseline = "top"; g.fillText(fmt(untransform(hi)), bx + bw + 4, PAD.top);
    g.textBaseline = "bottom"; g.fillText(fmt(untransform(lo)), bx + bw + 4, PAD.top + ph);
    g.save();
    g.translate(bx + bw + 14, PAD.top + ph / 2); g.rotate(Math.PI / 2);
    g.textAlign = "center"; g.textBaseline = "middle"; g.fillStyle = "#3d3d42";
    g.fillText(log ? "loss (log)" : "loss", 0, 0);
    g.restore();

    draw2d.inverse = { X0: xs[0], X1: xs[xs.length - 1], Y0: ys[0], Y1: ys[ys.length - 1], pw, ph, surf };
  }

  canvas2d.addEventListener("mousemove", e => {
    const inv = draw2d.inverse;
    if (!inv) return;
    const rect = canvas2d.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null, bestD = 64;
    for (const h of hit) {
      const d = (h.x - mx) ** 2 + (h.y - my) ** 2;
      if (d < bestD) { best = h; bestD = d; }
    }
    let html;
    if (best) {
      html = `<b>${esc(runName(best.run))}</b> · ${epochName(best.point.epoch)} · loss ${fmt(best.point.loss)}`;
    } else if (mx >= PAD.left && mx <= PAD.left + inv.pw && my >= PAD.top && my <= PAD.top + inv.ph) {
      const a = inv.X0 + ((mx - PAD.left) / inv.pw) * (inv.X1 - inv.X0);
      const b = inv.Y0 + ((PAD.top + inv.ph - my) / inv.ph) * (inv.Y1 - inv.Y0);
      html = `(${fmt(a)}, ${fmt(b)}) · loss ≈ ${fmt(untransform(sample(inv.surf, a, b)))}`;
    }
    if (!html) { tip.style.display = "none"; return; }
    tip.innerHTML = html;
    tip.style.display = "block";
    tip.style.left = Math.min(mx + 12, width - tip.offsetWidth - 4) + "px";
    tip.style.top = my + 12 + "px";
  });
  canvas2d.addEventListener("mouseleave", () => (tip.style.display = "none"));

  let sized = 0;
  function draw3d(surf) {
    if (sized !== width) { scene.resize(width, HEIGHT); sized = width; }
    const lift = (surf.hi - surf.lo) * 0.015;
    const lines = paths()
      .map(p => ({
        color: colorOf(p.run),
        points: p.points.filter(visible).map(q => [
          clamp(q.a, surf.xs[0], surf.xs[surf.xs.length - 1]),
          clamp(q.b, surf.ys[0], surf.ys[surf.ys.length - 1]),
          sample(surf, q.a, q.b) + lift,
        ]),
      }))
      .filter(l => l.points.length);
    scene.set({
      xs: surf.xs, ys: surf.ys, zs: surf.zs, zRange: [surf.lo, surf.hi + lift],
      colors: terrain, lines,
      labels: { x: "direction 1", y: "direction 2", z: log ? "loss (log)" : "loss" },
    });
  }

  new ResizeObserver(() => {
    const w = ctx.root.querySelector(".tl").clientWidth;
    if (w && Math.abs(w - width) > 2) draw();
  }).observe(ctx.root.querySelector(".tl"));

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("state", next => {
    const wasAtEnd = upto === Infinity || upto >= Math.max(...epochs, -1);
    s = next;
    collectEpochs();
    if (wasAtEnd) upto = Infinity;
    draw();
  });

  collectEpochs();
  draw();
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

// Marching squares: calls segment(a1, b1, a2, b2) for each piece of the level line.
