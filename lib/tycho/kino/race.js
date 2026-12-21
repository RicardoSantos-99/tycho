// Widget for Tycho.Kino.Race: one ball per optimizer rolling down a 2D function, on a
// map (contour.js) or in 3D (scene3d.js), animated step by step, with a scoreboard. The
// race itself is computed on the server; clicks and sliders ask for a new one.

import { createScene } from "./scene3d.js";
import { terrain, drawField } from "./contour.js";
import { sizeCanvas, esc, mount, SERIES } from "./ui.js";

const COLORS = SERIES;

function fmt(v) {
  if (v == null || !isFinite(v)) return "-";
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a < 0.001 || a >= 100000) return v.toExponential(1).replace("e+", "e");
  return String(+v.toPrecision(3));
}

const ordinal = n => n + (n === 1 ? "st" : n === 2 ? "nd" : n === 3 ? "rd" : "th");
const title = s => s.charAt(0).toUpperCase() + s.slice(1);

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .tr-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .tr-title { font-weight: 600; font-size: 15px; }
      .tr-status { color: #666666; }
      .tr-tools { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; margin: 8px 0 6px; }
      .tr-play { border: 1px solid #d2d2d7; background: white; border-radius: 6px; width: 28px; height: 24px; cursor: pointer; }
      .tr-step { font-variant-numeric: tabular-nums; color: #3d3d42; min-width: 90px; }
      .tr-check { display: inline-flex; gap: 4px; align-items: center; color: #3d3d42; }
      .tr-stage { position: relative; }
      .tr-stage canvas { display: block; }
      .tr-busy { position: absolute; top: 8px; right: 8px; background: rgba(255,255,255,.9); border: 1px solid #e3e3e6; border-radius: 6px; padding: 3px 8px; color: #666666; font-size: 12px; display: none; }
      .tr-board { display: grid; grid-template-columns: auto auto 1fr; gap: 4px 14px; align-items: center; margin-top: 8px; font-variant-numeric: tabular-nums; }
      .tr-board .name { display: inline-flex; align-items: center; gap: 6px; font-weight: 600; white-space: nowrap; }
      .tr-board .name i { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
      .tr-board .lr { display: inline-flex; align-items: center; gap: 6px; color: #666666; font-size: 12px; white-space: nowrap; }
      .tr-board .lr input { width: 130px; }
      .tr-board .lr span { min-width: 74px; }
      .tr-board .what { color: #3d3d42; }
      .tr-board .what.reached { color: #13782a; font-weight: 600; }
      .tr-board .what.diverged { color: #c42b2c; font-weight: 600; }
      .tr-board .what.stuck { color: #a86500; font-weight: 600; }
      .tr-functions { flex-wrap: wrap; max-width: 100%; box-sizing: border-box; }
      @media (max-width: 560px) {
        .tr-board { grid-template-columns: auto 1fr; gap: 2px 10px; }
        .tr-board .lr input { width: 96px; }
        .tr-board .lr span { min-width: 0; }
        .tr-board .what { grid-column: 1 / -1; margin: 0 0 6px 17px; }
      }
      .tr-note { color: #666666; font-size: 12px; margin-top: 8px; line-height: 1.45; }
      .tr-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; display: none; }
    </style>
    <div class="tr">
      <div class="tr-top"><span class="tr-title">Optimizer race</span><span class="tr-status"></span></div>
      <div class="tr-tools">
        <span class="tr-seg tr-functions tv-seg"></span>
        <span class="tr-seg tr-mode tv-seg"><button data-mode="2d">Map</button><button data-mode="3d">3D</button></span>
        <label class="tr-check"><input type="checkbox" class="tr-log"> log height</label>
        <span style="display:inline-flex;align-items:center;gap:6px">
          <button class="tr-play" title="Play the race">▶</button>
          <input type="range" class="tr-slider" min="0" max="0" value="0" style="width:200px">
          <span class="tr-step"></span>
        </span>
      </div>
      <div class="tr-error"></div>
      <div class="tr-stage">
        <canvas class="tr-2d"></canvas>
        <canvas class="tr-3d"></canvas>
        <div class="tr-busy">running the race…</div>
      </div>
      <div class="tr-board"></div>
      <div class="tr-note"></div>
    </div>`);
  const canvas2d = $(".tr-2d"), canvas3d = $(".tr-3d");
  const g = canvas2d.getContext("2d");
  const HEIGHT = 440;

  let d = data;
  let mode = "2d";
  let log = d.race ? d.race.log : false;
  let k = 0; // the step shown
  let playing = null;
  let width = 0;
  let heights = null; // the height transform for the current surface
  let board = null; // the scoreboard's rows, rebuilt with each race

  const scene = createScene(canvas3d, { zFormat: v => fmt(heights ? heights.back(v) : v) });

  ctx.root.querySelectorAll(".tr-mode button").forEach(b =>
    b.addEventListener("click", () => { mode = b.dataset.mode; draw(); }));
  $(".tr-log").addEventListener("change", e => { log = e.target.checked; heights = null; draw(); });
  $(".tr-slider").addEventListener("input", e => { stop(); k = Number(e.target.value); draw(); });
  $(".tr-play").addEventListener("click", () => (playing ? stop() : play()));

  function play() {
    const race = d.race;
    if (!race) return;
    if (k >= race.steps) k = 0;
    $(".tr-play").textContent = "❚❚";
    // About six seconds for the whole race, by the clock: a browser that draws fewer
    // frames skips steps instead of slowing down.
    const from = k, t0 = performance.now();
    const tick = now => {
      // The frame's time can be a little before t0, taken outside the frame.
      k = Math.min(race.steps, Math.round(from + (Math.max(0, now - t0) / 6000) * race.steps));
      draw();
      if (k >= race.steps) stop();
      else playing = requestAnimationFrame(tick);
    };
    playing = requestAnimationFrame(tick);
  }

  function stop() {
    if (playing) cancelAnimationFrame(playing);
    playing = null;
    $(".tr-play").textContent = "▶";
  }

  // Heights, on a linear or log scale. The log is taken above the lowest value seen.
  function makeHeights() {
    const flat = d.surface.zs.flat().filter(v => v != null && isFinite(v));
    const seen = d.race.runs.flatMap(r => r.points.map(p => p[2])).filter(v => isFinite(v));
    const lowest = Math.min(...flat, ...seen, ...d.race.minima.map(m => m[2]).filter(v => v != null));
    const highest = Math.max(...flat);
    if (!log) return { T: v => v, back: v => v, lo: Math.min(...flat), hi: highest };
    const delta = Math.max((highest - lowest) * 1e-5, 1e-12);
    const T = v => Math.log10(Math.max(v - lowest, 0) + delta);
    return { T, back: v => 10 ** v - delta + lowest, lo: T(Math.min(...flat)), hi: T(highest) };
  }

  function renderTop() {
    const race = d.race;
    $(".tr-title").textContent = race ? `Optimizer race: ${race.name}` : "Optimizer race";
    $(".tr-functions").style.display = d.choices.length ? "inline-flex" : "none";
    $(".tr-functions").innerHTML = d.choices
      .map(c => `<button data-f="${esc(c)}" class="${c === d.function ? "on" : ""}">${esc(title(c))}</button>`)
      .join("");
    ctx.root.querySelectorAll(".tr-functions button").forEach(b =>
      b.addEventListener("click", () => {
        if (b.dataset.f === d.function) return;
        stop();
        ctx.pushEvent("function", { name: b.dataset.f });
      }));
    $(".tr-log").checked = log;
  }

  function renderBoard() {
    const race = d.race;
    if (!race) { $(".tr-board").innerHTML = ""; board = null; return; }
    $(".tr-board").innerHTML = race.runs
      .map((r, i) => `
        <span class="name"><i style="background:${COLORS[i % COLORS.length]}"></i>${esc(r.name)}</span>
        <span class="lr">lr <input type="range" min="-1.5" max="1.5" step="0.05" value="${Math.log10(r.lr / r.lr0)}" data-i="${i}"><span>${fmt(r.lr)}</span></span>
        <span class="what"></span>`)
      .join("");
    ctx.root.querySelectorAll(".tr-board input").forEach(input => {
      const i = Number(input.dataset.i), r = race.runs[i];
      const lr = () => +(r.lr0 * 10 ** Number(input.value)).toPrecision(2);
      input.addEventListener("input", () => { input.nextElementSibling.textContent = fmt(lr()); });
      input.addEventListener("change", () => { stop(); ctx.pushEvent("lr", { i, lr: lr() }); });
    });
    board = [...ctx.root.querySelectorAll(".tr-board .what")];
  }

  // What the scoreboard says about a run at step k.
  function verdict(r) {
    const race = d.race;
    const last = r.points.length - 1;
    const here = r.points[Math.min(k, last)];
    if (r.status === "reached" && r.at <= k) {
      const place = race.runs.filter(o => o.status === "reached" && o.at < r.at).length + 1;
      return ["reached", `${ordinal(place)}: reached a minimum at step ${r.at}`];
    }
    if (r.status === "diverged" && r.at <= k) return ["diverged", `diverged at step ${r.at}`];
    if (k >= race.steps && r.status === "stuck")
      return ["stuck", `stuck since step ${r.at}, ${r.kind === "saddle" ? "at a saddle" : "in a local minimum"} (f = ${fmt(here[2])})`];
    if (k >= race.steps && r.status === "moving") return ["", `still moving at the end (f = ${fmt(here[2])})`];
    return ["", `f = ${fmt(here[2])}`];
  }

  function draw() {
    const race = d.race;
    const ready = race && d.surface;
    $(".tr-busy").style.display = d.computing ? "block" : "none";
    $(".tr-error").style.display = d.error ? "block" : "none";
    $(".tr-error").textContent = d.error || "";
    ctx.root.querySelectorAll(".tr-mode button").forEach(b => b.classList.toggle("on", b.dataset.mode === mode));
    width = Math.max(320, ctx.root.querySelector(".tr").clientWidth || 640);
    canvas2d.style.display = mode === "2d" ? "block" : "none";
    canvas3d.style.display = mode === "3d" ? "block" : "none";
    if (!ready) return;

    k = Math.min(k, race.steps);
    const slider = $(".tr-slider");
    slider.max = race.steps;
    slider.value = k;
    $(".tr-step").textContent = `step ${k} of ${race.steps}`;
    if (!heights) heights = makeHeights();
    board && race.runs.forEach((r, i) => {
      const [cls, text] = verdict(r);
      board[i].className = "what " + cls;
      board[i].textContent = text;
    });
    $(".tr-status").textContent = d.computing ? "" : `${race.runs.filter(r => r.status === "reached").length} of ${race.runs.length} reach a minimum`;
    if (mode === "2d") draw2d(race); else draw3d(race);
  }

  // The map: square, colors and contours, the minima (×), the start (○), the paths.
  let map = null;
  function draw2d(race) {
    // As tall as the map: on a narrow page the square is smaller than HEIGHT.
    const size = Math.min(width - 80, HEIGHT - 44);
    sizeCanvas(canvas2d, width, size + 44);
    g.clearRect(0, 0, width, size + 44);

    const left = Math.max(46, (width - size) / 2), top = 20;
    map = { left, top, size };
    const [x0, x1] = race.x, [y0, y1] = race.y;
    const X = x => left + ((x - x0) / (x1 - x0)) * size;
    const Y = y => top + size - ((y - y0) / (y1 - y0)) * size;
    const { T, lo, hi } = heights;
    const zs = d.surface.zs.map(row => row.map(v => (v == null ? null : T(v))));
    drawField(g, { xs: d.surface.xs, ys: d.surface.ys, zs, lo, hi }, { left, top, width: size, height: size }, { levels: 18 });

    g.save();
    g.beginPath(); g.rect(left, top, size, size); g.clip();
    for (const [mx, my] of race.minima) cross(X(mx), Y(my), 6, "white", 2.2);
    const [sx, sy] = race.start;
    g.beginPath(); g.arc(X(sx), Y(sy), 6, 0, Math.PI * 2);
    g.strokeStyle = "white"; g.lineWidth = 2.5; g.stroke();

    // Every halo first, then every path, then the balls: a path never hides another.
    const paths = race.runs.map((r, i) => ({
      r, color: COLORS[i % COLORS.length], xy: r.points.slice(0, k + 1).map(p => [X(p[0]), Y(p[1])]),
    })).filter(p => p.xy.length);
    g.lineJoin = "round"; g.lineCap = "round";
    for (const [halo, w] of [[true, 4], [false, 2]]) {
      for (const { xy, color } of paths) {
        g.strokeStyle = halo ? "rgba(255,255,255,0.7)" : color; g.lineWidth = w;
        g.beginPath(); xy.forEach(([x, y], j) => (j ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke();
      }
    }
    for (const { r, xy, color } of paths) {
      const [bx, by] = xy[xy.length - 1];
      if (r.status === "diverged" && r.at <= k) cross(bx, by, 7, color, 3);
      else {
        g.beginPath(); g.arc(bx, by, 6.5, 0, Math.PI * 2);
        g.fillStyle = color; g.fill();
        g.strokeStyle = "white"; g.lineWidth = 2; g.stroke();
      }
    }
    g.restore();

    g.fillStyle = "#666666";
    g.font = "11px Inter, system-ui, sans-serif";
    g.textAlign = "center"; g.textBaseline = "top";
    for (let j = 0; j <= 4; j++) { const x = x0 + ((x1 - x0) * j) / 4; g.fillText(fmt(x), X(x), top + size + 4); }
    g.textAlign = "right"; g.textBaseline = "middle";
    for (let j = 0; j <= 4; j++) { const y = y0 + ((y1 - y0) * j) / 4; g.fillText(fmt(y), left - 6, Y(y)); }
    g.fillStyle = "#3d3d42";
    g.font = "600 11px Inter, system-ui, sans-serif";
    g.textAlign = "left"; g.textBaseline = "top";
    g.fillText("x", left + size + 6, top + size - 6);
    g.textAlign = "center"; g.textBaseline = "bottom";
    g.fillText("y", left, top - 4);
  }

  function cross(x, y, r, color, w) {
    g.save();
    g.lineCap = "round";
    for (const [style, lw] of [["rgba(25, 25, 25,0.6)", w + 2], [color, w]]) {
      g.strokeStyle = style; g.lineWidth = lw;
      g.beginPath();
      g.moveTo(x - r, y - r); g.lineTo(x + r, y + r);
      g.moveTo(x + r, y - r); g.lineTo(x - r, y + r);
      g.stroke();
    }
    g.restore();
  }

  canvas2d.addEventListener("click", e => {
    const race = d.race;
    if (!race || !map) return;
    const u = (e.offsetX - map.left) / map.size, v = (e.offsetY - map.top) / map.size;
    if (u < 0 || u > 1 || v < 0 || v > 1) return;
    const x = race.x[0] + u * (race.x[1] - race.x[0]);
    const y = race.y[1] - v * (race.y[1] - race.y[0]);
    stop();
    ctx.pushEvent("start", { x: +x.toPrecision(4), y: +y.toPrecision(4) });
  });
  canvas2d.addEventListener("mousemove", e => {
    if (!map) return;
    const inside = e.offsetX >= map.left && e.offsetX <= map.left + map.size && e.offsetY >= map.top && e.offsetY <= map.top + map.size;
    canvas2d.style.cursor = inside ? "crosshair" : "default";
  });

  function draw3d(race) {
    if (canvas3d.width !== Math.round(width * (window.devicePixelRatio || 1))) scene.resize(width, HEIGHT);
    const { T, lo, hi } = heights;
    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const [x0, x1] = race.x, [y0, y1] = race.y;
    const at = p => [clamp(p[0], x0, x1), clamp(p[1], y0, y1), clamp(T(p[2]), lo, hi)];
    scene.set({
      xs: d.surface.xs, ys: d.surface.ys,
      zs: d.surface.zs.map(row => row.map(v => (v == null ? null : T(v)))),
      zRange: [lo, hi], colors: terrain,
      lines: race.runs.map((r, i) => ({
        points: r.points.slice(0, k + 1).map(at), color: COLORS[i % COLORS.length], dots: false, width: 2.2,
      })),
      points: race.minima.filter(m => m[2] != null).map(m => ({ p: at(m), color: "white", r: 4 })),
      labels: { x: "x", y: "y", z: log ? "f (log)" : "f" },
    });
  }

  function load(next) {
    const fresh = !d.race || !next.race || next.race.name !== (d.race && d.race.name);
    d = next;
    if (fresh && d.race) log = d.race.log;
    heights = null;
    renderTop();
    renderBoard();
    $(".tr-note").innerHTML = d.race
      ? `× the minima, ○ the start. ${d.choices.length ? "Pick a function, click" : "Click"} the map to start from another point, or move a learning-rate slider: the race runs again. Drag the 3D view to turn it.`
      : "";
    if (d.race && d.surface && !d.computing) { k = 0; play(); } else draw();
  }

  new ResizeObserver(() => {
    if (Math.max(320, ctx.root.querySelector(".tr").clientWidth || 640) !== width) draw();
  }).observe(ctx.root);

  load(data);

  // Registered last: events sent before the module loaded arrive as soon as these are.
  ctx.handleEvent("computing", () => { d.computing = true; draw(); });
  ctx.handleEvent("race", next => load(next));
}
