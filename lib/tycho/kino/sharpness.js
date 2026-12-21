// Widget for Tycho.Kino.Sharpness: the loss around each run's final weights, by
// distance (log-log curves with a band over the random directions), and one run's
// directions as spokes in 3D (scene3d.js).

import { createScene } from "./scene3d.js";
import { sizeCanvas, esc, seriesColor, mount, niceTicks, tickFormat, num } from "./ui.js";

const fmt = v => (v == null ? "-" : Math.abs(v) >= 1e5 ? num(v) : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(2) : Math.abs(v) >= 0.01 ? v.toFixed(3) : v.toExponential(1));
const radius = r => (r == null ? "beyond the largest radius" : r >= 0.1 ? r.toFixed(2) : r.toFixed(3));

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .ts-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ts-title { font-weight: 600; font-size: 15px; }
      .ts-status { color: #666666; }
      .ts-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 8px 0 6px; }
      .ts-stage { position: relative; }
      .ts-stage canvas { display: block; }
      .ts-tip { display: none; line-height: 1.5; }
      .ts-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .ts-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .ts table { border-collapse: collapse; margin-top: 8px; font-variant-numeric: tabular-nums; }
      .ts th, .ts td { padding: 3px 12px 3px 0; text-align: right; }
      .ts th:first-child, .ts td:first-child { text-align: left; }
      .ts th { color: #666666; font-weight: 500; border-bottom: 1px solid #e3e3e6; }
      .ts i.dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 6px; }
      .ts-said { color: #666666; margin-top: 4px; }
      .ts-said:empty { display: none; }
      .ts-note { color: #666666; font-size: 12px; margin-top: 6px; line-height: 1.45; }
    </style>
    <div class="ts">
      <div class="ts-top"><span class="ts-title">Sharpness of the minimum</span><span class="ts-status"></span></div>
      <div class="ts-said"></div>
      <div class="ts-tools">
        <span class="ts-seg ts-view tv-seg"><button data-view="curves">Curves</button><button data-view="3d">3D</button></span>
        <span class="ts-seg ts-runs tv-seg"></span>
      </div>
      <div class="ts-error" style="display:none"></div>
      <div class="ts-stage">
        <canvas class="ts-curves"></canvas>
        <canvas class="ts-3d"></canvas>
        <div class="ts-tip tv-tip"></div>
        <div class="ts-empty">Each run appears here when it ends.</div>
      </div>
      <div class="ts-table"></div>
      <div class="ts-note"></div>
    </div>`);
  const curves = $(".ts-curves"), canvas3d = $(".ts-3d"), tip = $(".ts-tip");
  const HEIGHT = 380;
  const scene = createScene(canvas3d, { format: v => fmt(v) });
  let s = state;
  let view = "curves";
  let selected = null;
  let width = 0;

  // Colors by run name in alphabetical order, as Tycho.Kino.Compare's charts.
  const colorOf = run => {
    const names = s.results.map(r => r.run).sort();
    return seriesColor(Math.max(0, names.indexOf(run)));
  };

  ctx.root.querySelectorAll(".ts-view button").forEach(b =>
    b.addEventListener("click", () => { view = b.dataset.view; draw(); }));

  function draw() {
    const results = s.results;
    if (!selected || !results.some(r => r.run === selected)) selected = results.length ? results[results.length - 1].run : null;
    ctx.root.querySelectorAll(".ts-view button").forEach(b => b.classList.toggle("on", b.dataset.view === view));

    const runs = $(".ts-runs");
    runs.style.display = view === "3d" && results.length > 1 ? "" : "none";
    runs.innerHTML = results.map(r => `<button data-run="${esc(r.run)}" class="${r.run === selected ? "on" : ""}">${esc(r.run)}</button>`).join("");
    runs.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { selected = b.dataset.run; draw(); }));

    let status = "";
    if (s.computing) {
      const [done, total] = s.progress || [0, 1];
      status = `measuring ${esc(s.computing)}: ${done} of ${total} directions`;
      if (s.queued.length) status += ` · then ${s.queued.map(esc).join(", ")}`;
    } else if (results.length) {
      status = `${results.length} run${results.length > 1 ? "s" : ""}, ${results[0].directions.length} random directions each`;
    } else {
      status = s.error ? "" : "waiting for a run to end…";
    }
    $(".ts-status").innerHTML = status;
    $(".ts-said").textContent = (s.notes || []).join(" ");

    const err = $(".ts-error");
    err.style.display = s.error ? "block" : "none";
    err.textContent = s.error ? `Could not measure: ${s.error}` : "";

    $(".ts-empty").style.display = results.length ? "none" : "block";
    curves.style.display = results.length && view === "curves" ? "block" : "none";
    canvas3d.style.display = results.length && view === "3d" ? "block" : "none";
    width = Math.max(320, ctx.root.querySelector(".ts").clientWidth || 640);
    table();
    note();
    if (!results.length) return;
    if (view === "curves") drawCurves(); else draw3d();
  }

  function table() {
    const results = s.results;
    if (!results.length) { $(".ts-table").innerHTML = ""; return; }
    const last = results[0].radii.length - 1;
    const rows = results.map(r => `<tr>
      <td><i class="dot" style="background:${colorOf(r.run)}"></i>${esc(r.run)}</td>
      <td>${r.epoch == null ? "-" : r.epoch + 1}</td>
      <td>${fmt(r.base)}</td>
      <td>${fmt(r.median[Math.floor(last / 2)])}</td>
      <td>${fmt(r.median[last])}</td>
      <td><b>${radius(r.reach)}</b></td></tr>`).join("");
    const radii = results[0].radii;
    $(".ts-table").innerHTML = `<table><tr><th>run</th><th>epoch</th><th>loss at the minimum</th>
      <th>at radius ${radii[Math.floor(last / 2)]}</th><th>at radius ${radii[last]}</th><th>reach</th></tr>${rows}</table>`;
  }

  function note() {
    if (!s.results.length) { $(".ts-note").innerHTML = ""; return; }
    $(".ts-note").innerHTML = view === "curves"
      ? `The loss (median over the directions, with a band from the 10th to the 90th percentile) when the final weights move by a given radius in a random direction; a radius of 0.1 moves every neuron's weights by a tenth of their own size. A curve that stays low further out is a flatter minimum. <b>Reach</b>: the radius at which the median loss has risen by ${s.rise}. Both axes are logarithmic.`
      : `Each spoke is the loss along one random direction from the minimum (at the center), outwards to the largest radius (log scale). A sharp minimum is a narrow funnel whose spokes climb early; a flat one a wide bowl. The angle between spokes means nothing; the height is the loss (log scale), on the same scale for every run. Drag to turn.`;
  }

  // Between two radii the rise above the minimum grows as a power of the radius, as the
  // reach is computed (Tycho.Sharpness): the curve bends with it, so the reach is on it.
  const between = (radii, values, base) => {
    const out = [[radii[0], values[0]]];
    for (let i = 1; i < radii.length; i++) {
      const [r0, r1, v0, v1] = [radii[i - 1], radii[i], values[i - 1], values[i]];
      const power = base != null && v0 != null && v1 != null && v0 > base && v1 > base;
      for (let k = 1; power && k < 12; k++) {
        const t = k / 12;
        out.push([r0 * (r1 / r0) ** t, base + (v0 - base) * ((v1 - base) / (v0 - base)) ** t]);
      }
      out.push([r1, v1]);
    }
    return out;
  };

  // Log-log curves, one per run.
  let layout = null;
  function drawCurves() {
    const g = sizeCanvas(curves, width, HEIGHT);
    g.clearRect(0, 0, width, HEIGHT);

    const results = s.results;
    const radii = results[0].radii;
    const values = results.flatMap(r => [r.base, ...r.low, ...r.high, ...r.median]).filter(v => v != null && v > 0);
    const lo = Math.log10(Math.max(Math.min(...values), 1e-6)) - 0.1;
    const hi = Math.log10(Math.max(...values)) + 0.1;
    const r0 = Math.log10(radii[0]), r1 = Math.log10(radii[radii.length - 1]);
    const left = 56, right = width - 16, top = 12, bottom = HEIGHT - 34;
    const X = r => left + ((Math.log10(r) - r0) / (r1 - r0 || 1)) * (right - left);
    const Y = v => bottom - ((Math.log10(Math.max(v, 10 ** lo)) - lo) / (hi - lo || 1)) * (bottom - top);
    layout = { X, radii, left, right };

    g.font = "11px Inter, system-ui, sans-serif";
    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    // Powers of ten when the losses span a decade or more, else round numbers inside it.
    // Each power of ten with its own digits (0.001, not 0.0010).
    let yt = [];
    for (let e = Math.ceil(lo); e <= Math.floor(hi); e++) yt.push(10 ** e);
    let yf = v => (v >= 1e-4 && v < 1e5 ? String(Number(v.toPrecision(1))) : v.toExponential(0));
    if (yt.length < 2) { yt = niceTicks(10 ** lo, 10 ** hi, 4).filter(v => v > 0); yf = tickFormat(yt); }
    for (const v of yt) {
      const y = Y(v);
      g.beginPath(); g.moveTo(left, y); g.lineTo(right, y); g.stroke();
      g.fillText(yf(v), left - 6, y);
    }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const r of radii) {
      const x = X(r);
      g.beginPath(); g.moveTo(x, top); g.lineTo(x, bottom); g.stroke();
      g.fillText(r, x, bottom + 5);
    }
    g.fillText("radius (each neuron's weights moved by this fraction of their norm)", (left + right) / 2, bottom + 19);
    g.save(); g.translate(12, (top + bottom) / 2); g.rotate(-Math.PI / 2); g.fillText("loss", 0, -6); g.restore();

    for (const r of results) {
      const color = colorOf(r.run);
      const high = between(r.radii, r.high, r.base), low = between(r.radii, r.low, r.base).reverse();
      g.beginPath();
      high.forEach(([x, v], i) => (i ? g.lineTo(X(x), Y(v ?? 10 ** hi)) : g.moveTo(X(x), Y(v ?? 10 ** hi))));
      low.forEach(([x, v]) => g.lineTo(X(x), Y(v ?? 10 ** hi)));
      g.closePath();
      g.globalAlpha = 0.14; g.fillStyle = color; g.fill(); g.globalAlpha = 1;
      g.strokeStyle = color; g.lineWidth = 2.2;
      g.beginPath();
      between(r.radii, r.median, r.base).forEach(([x, v], i) => (i ? g.lineTo(X(x), Y(v ?? 10 ** hi)) : g.moveTo(X(x), Y(v ?? 10 ** hi))));
      g.stroke();
      // The loss at the minimum, dotted across, and the reach.
      g.setLineDash([3, 4]); g.lineWidth = 1;
      g.beginPath(); g.moveTo(left, Y(r.base)); g.lineTo(right, Y(r.base)); g.stroke();
      g.setLineDash([]);
      if (r.reach != null) {
        const y = Y(r.base + s.rise);
        g.beginPath(); g.arc(X(r.reach), y, 5, 0, Math.PI * 2);
        g.fillStyle = "white"; g.fill(); g.strokeStyle = color; g.lineWidth = 2; g.stroke();
      }
    }
  }

  curves.addEventListener("mousemove", e => {
    if (!layout) return;
    const rect = curves.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = 0;
    layout.radii.forEach((r, i) => { if (Math.abs(layout.X(r) - mx) < Math.abs(layout.X(layout.radii[best]) - mx)) best = i; });
    if (mx < layout.left - 10 || mx > layout.right + 10) { tip.style.display = "none"; return; }
    tip.innerHTML = `radius ${layout.radii[best]}<br>` + s.results
      .map(r => `<span style="color:${colorOf(r.run)}">●</span> ${esc(r.run)}: ${fmt(r.median[best])} <span style="opacity:.7">(${fmt(r.low[best])} to ${fmt(r.high[best])})</span>`)
      .join("<br>");
    tip.style.display = "block";
    tip.style.left = Math.min(mx + 12, width - tip.offsetWidth - 4) + "px";
    tip.style.top = Math.max(0, my - tip.offsetHeight - 8) + "px";
  });
  curves.addEventListener("mouseleave", () => (tip.style.display = "none"));

  // One run's directions as spokes; the height scale is shared by every run.
  let sized = 0;
  function draw3d() {
    if (sized !== width) { scene.resize(width, HEIGHT); sized = width; }
    const r = s.results.find(x => x.run === selected);
    const all = s.results.flatMap(x => [x.base, ...x.directions.flat()]).filter(v => v != null && v > 0);
    const floor = Math.max(Math.min(...all), 1e-6);
    const z = v => Math.log10(Math.max(v ?? Math.max(...all), floor));
    const zlo = Math.log10(floor), zhi = Math.log10(Math.max(...all));
    const radii = r.radii;
    const rho = x => 0.12 + (0.88 * (Math.log10(x) - Math.log10(radii[0]))) / (Math.log10(radii[radii.length - 1]) - Math.log10(radii[0]) || 1);
    const color = colorOf(r.run);
    const k = r.directions.length;
    const lines = r.directions.map((losses, i) => {
      const phi = (2 * Math.PI * i) / k;
      return {
        color, width: 1.4, dots: false,
        points: [[0, 0, z(r.base)], ...radii.map((x, j) => [rho(x) * Math.cos(phi), rho(x) * Math.sin(phi), z(losses[j])])],
      };
    });
    const ticks = [];
    for (let e = Math.ceil(zlo); e <= Math.floor(zhi); e++) ticks.push({ v: e, label: fmt(10 ** e) });
    scene.set({
      bounds: { x: [-1, 1], y: [-1, 1], z: [zlo, zhi] },
      cube: true,
      ticks: false,
      lines,
      axisTicks: { z: ticks, x: [], y: [] },
      labels: { x: "", y: "", z: "loss (log)" },
    });
  }

  new ResizeObserver(() => {
    const w = ctx.root.querySelector(".ts").clientWidth;
    if (w && Math.abs(w - width) > 2) draw();
  }).observe(ctx.root.querySelector(".ts"));

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("state", next => { s = next; draw(); });
  ctx.handleEvent("progress", ({ done, total }) => {
    s = { ...s, progress: [done, total] };
    if (s.computing) draw();
  });

  draw();
}
