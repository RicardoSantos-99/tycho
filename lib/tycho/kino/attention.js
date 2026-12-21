// Widget for Tycho.Kino.Attention: a grid of attention maps (layers × heads, plus the
// mean of the heads and the rollout) and one map large, as a matrix with the tokens on
// its axes or as lines from each query token to the keys it attends to.

import { bytes, pixelCanvas } from "./image.js";
import { esc, mount } from "./ui.js";

// t in [0, 1] → white to deep blue.
function blue(t) {
  t = Math.max(0, Math.min(1, t));
  const e = Math.pow(t, 0.75);
  return [255 + (23 - 255) * e, 255 + (37 - 255) * e, 255 + (84 - 255) * e].map(Math.round);
}

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .ta [hidden] { display: none !important; }
      .ta-top { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
      .ta-title { font-weight: 600; font-size: 15px; }
      .ta-status { color: #666666; }
      .ta-tools { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin: 8px 0 8px; }
      .ta-slider { display: flex; align-items: center; gap: 8px; }
      .ta-slider input { width: 220px; }
      .ta-label { color: #666666; }
      .ta-body { display: flex; gap: 24px; align-items: flex-start; flex-wrap: wrap; }
      .ta-grid { display: grid; gap: 4px; align-items: center; }
      .ta-grid .h { color: #666666; font-size: 11px; text-align: center; }
      .ta-grid .r { color: #666666; font-size: 11px; text-align: right; padding-right: 4px; white-space: nowrap; }
      .ta-grid canvas { display: block; border: 2px solid transparent; border-radius: 3px; cursor: pointer; box-shadow: 0 0 0 1px #e3e3e6; }
      .ta-grid canvas.on { border-color: #1b64be; }
      .ta-grid canvas:hover { border-color: #9dc8f7; }
      .ta-detail { position: relative; }
      .ta-dhead { display: flex; gap: 12px; align-items: baseline; margin-bottom: 6px; flex-wrap: wrap; }
      .ta-dtitle { font-weight: 600; }
      .ta-detail canvas { display: block; }
      .ta-tip { display: none; }
      .ta-empty { color: #666666; padding: 40px 0; text-align: center; border: 1px dashed #d2d2d7; border-radius: 8px; }
      .ta-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .ta-said { color: #8a5a00; padding: 6px 10px; border: 1px solid #f0dcb4; background: #fdf8ec; border-radius: 8px; margin: 6px 0; }
      .ta-note { color: #666666; font-size: 12px; margin-top: 8px; line-height: 1.45; max-width: 760px; }
    </style>
    <div class="ta">
      <div class="ta-top"><span class="ta-title">Attention</span><span class="ta-status"></span></div>
      <div class="ta-tools">
        <span class="ta-seg ta-examples tv-seg"></span>
        <span class="ta-slider" hidden><span class="ta-label">epoch</span><input type="range" min="0" value="0" step="1"><span class="ta-epoch"></span></span>
        <span class="ta-seg ta-scale tv-seg"><button data-s="map">Each map to its max</button><button data-s="abs">0 to 1</button></span>
      </div>
      <div class="ta-said" hidden></div>
      <div class="ta-error" hidden></div>
      <div class="ta-empty" hidden></div>
      <div class="ta-body">
        <div class="ta-grid"></div>
        <div class="ta-detail">
          <div class="ta-dhead"><span class="ta-dtitle"></span><span class="ta-seg ta-view tv-seg"><button data-v="matrix">Matrix</button><button data-v="lines">Lines</button></span></div>
          <canvas></canvas><div class="ta-tip tv-tip"></div>
        </div>
      </div>
      <div class="ta-note"></div>
    </div>`);
  const canvas = $(".ta-detail canvas");
  const tip = $(".ta-tip");
  const slider = $(".ta-slider input");

  const tokens = state.tokens;
  let epochs = state.epochs;
  let notes = { nothing: state.nothing, left: state.left };
  let failed = false; // the error box is up
  let example = 0;
  let follow = true; // the slider stays on the newest epoch
  let maps = null; // the last answer of the server
  let sel = { layer: 0, head: 0 }; // head "mean" or layer "rollout" too
  let scale = "map";
  let view = "matrix";
  let busy = false, stale = false, timer = null;
  let geometry = null;

  if (tokens && tokens.length > 1) {
    $(".ta-examples").innerHTML = tokens.map((t, i) => {
      const text = t.slice(0, 6).join(" ") + (t.length > 6 ? " …" : "");
      return `<button data-i="${i}" title="${esc(t.join(" "))}">${esc(text)}</button>`;
    }).join("");
    $(".ta-examples").addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      example = +b.dataset.i;
      request();
    });
  } else {
    $(".ta-examples").hidden = true;
  }

  ctx.root.querySelectorAll(".ta-scale button").forEach(b =>
    b.addEventListener("click", () => { scale = b.dataset.s; draw(); }));
  ctx.root.querySelectorAll(".ta-view button").forEach(b =>
    b.addEventListener("click", () => { view = b.dataset.v; draw(); }));

  slider.addEventListener("input", () => {
    follow = +slider.value === epochs.length - 1;
    $(".ta-epoch").textContent = epochLabel(+slider.value);
    clearTimeout(timer);
    timer = setTimeout(request, 120);
  });

  canvas.addEventListener("mousemove", hover);
  canvas.addEventListener("mouseleave", () => { tip.style.display = "none"; if (view === "lines" && geometry && geometry.hi != null) { geometry.hi = null; drawDetail(); } });

  const epochLabel = i => (epochs[i] && epochs[i].epoch != null ? String(epochs[i].epoch + 1) : state.live ? "start" : "");

  function request() {
    if (!epochs.length) return;
    if (busy) { stale = true; return; }
    busy = true;
    const i = Math.min(+slider.value, epochs.length - 1);
    ctx.pushEvent("view", { example, key: epochs[i].key });
  }

  function syncSlider() {
    const live = state.live && epochs.length > 0;
    $(".ta-slider").hidden = !live;
    slider.max = Math.max(0, epochs.length - 1);
    if (follow) slider.value = slider.max;
    $(".ta-epoch").textContent = epochLabel(+slider.value);
  }

  // The selected map: { data (Uint8Array), max, q, k, title }.
  function current() {
    if (!maps) return null;
    const { q, k } = maps;
    if (sel.layer === "rollout" && maps.rollout) return { ...maps.rollout, q, k, title: "Rollout through the layers" };
    const l = Math.min(sel.layer === "rollout" ? 0 : sel.layer, maps.layers - 1);
    if (sel.head === "mean") return { ...maps.means[l], q, k, title: `Layer ${l + 1} · mean of the heads` };
    const h = Math.min(sel.head, maps.heads - 1);
    return { ...maps.maps[l][h], q, k, title: `Layer ${l + 1} · head ${h + 1}` };
  }

  const decoded = new WeakMap();
  function values(m) {
    if (!decoded.has(m)) decoded.set(m, bytes(m.data));
    return decoded.get(m);
  }
  // The weight at (i, j), and its color value under the chosen scale.
  const weight = (m, px, i, j) => (px[i * m.k + j] / 255) * m.max;
  const shade = (m, px, i, j) => (scale === "map" ? px[i * m.k + j] / 255 : weight(m, px, i, j));

  function thumb(m, size) {
    const px = values(m);
    const c = pixelCanvas(m.k, m.q, (x, y) => blue(shade(m, px, y, x)));
    const s = size / Math.max(m.q, m.k);
    c.style.width = `${Math.round(m.k * s)}px`;
    c.style.height = `${Math.round(m.q * s)}px`;
    c.style.imageRendering = "pixelated";
    return c;
  }

  function said() {
    const text = [notes.left, notes.nothing].filter(Boolean).join(" ");
    $(".ta-said").hidden = !text;
    $(".ta-said").textContent = text;
  }

  function draw() {
    said();
    ctx.root.querySelectorAll(".ta-scale button").forEach(b => b.classList.toggle("on", b.dataset.s === scale));
    ctx.root.querySelectorAll(".ta-view button").forEach(b => b.classList.toggle("on", b.dataset.v === view));
    ctx.root.querySelectorAll(".ta-examples button").forEach(b => b.classList.toggle("on", +b.dataset.i === example));
    syncSlider();

    if (!maps) {
      $(".ta-body").hidden = true;
      $(".ta-empty").hidden = failed || !!notes.nothing;
      $(".ta-empty").textContent = state.live && !epochs.length ? "Waiting for the first epoch…" : "Loading…";
      $(".ta-status").textContent = "";
      return;
    }
    $(".ta-body").hidden = false;
    $(".ta-empty").hidden = true;
    const { layers, heads, q } = maps;
    $(".ta-status").textContent = `${layers} layer${layers > 1 ? "s" : ""} × ${heads} head${heads > 1 ? "s" : ""} · ${q} tokens`;

    const grid = $(".ta-grid");
    const size = Math.max(36, Math.min(88, Math.floor(560 / (heads + 1.6))));
    grid.style.gridTemplateColumns = `auto repeat(${heads + 1}, ${size + 4}px)`;
    grid.innerHTML = `<span></span>` +
      Array.from({ length: heads }, (_, h) => `<span class="h">head ${h + 1}</span>`).join("") +
      `<span class="h">mean</span>`;
    const cell = (m, layer, head) => {
      const c = thumb(m, size);
      if (sel.layer === layer && sel.head === head) c.classList.add("on");
      c.addEventListener("click", () => { sel = { layer, head }; draw(); });
      return c;
    };
    for (let l = 0; l < layers; l++) {
      const label = document.createElement("span");
      label.className = "r"; label.textContent = `layer ${l + 1}`;
      grid.append(label);
      for (let h = 0; h < heads; h++) grid.append(cell(maps.maps[l][h], l, h));
      grid.append(cell(maps.means[l], l, "mean"));
    }
    if (maps.rollout && layers > 1) {
      const label = document.createElement("span");
      label.className = "r"; label.textContent = "rollout";
      grid.append(label);
      grid.append(cell(maps.rollout, "rollout", "rollout"));
    }

    drawDetail();
    const [lo, hi] = maps.sums;
    const sums = Math.abs(lo - 1) < 1e-3 && Math.abs(hi - 1) < 1e-3
      ? "every row adds up to 1. "
      : `here the rows add up to ${lo === hi ? lo.toFixed(3) : `${lo.toFixed(3)} to ${hi.toFixed(3)}`}, not 1: these may be the scores before the softmax, or part of the weight is on positions cut off (beyond the tokens). `;
    $(".ta-note").textContent =
      "Rows are queries (the token that is looking), columns are keys (the tokens it looks at); " + sums +
      (maps.negative ? "Some weights are negative, and are drawn as 0. " : "") +
      (scale === "map" ? "Each map is scaled to its own largest weight (the lines always show the weight itself). " : "The color is the weight itself, from 0 to 1. ") +
      "The rollout multiplies the layers (heads averaged, plus the residual connection): a rough idea of which input tokens each position draws on in the end.";
  }

  const qLabel = i => (tokens && tokens[example] && tokens[example][i] != null ? tokens[example][i] : String(i));
  // Keys have a list per example, or one for all.
  const kLabel = j => {
    const ks = state.keys && (state.keys[example] || state.keys[0]);
    return ks && ks[j] != null ? ks[j] : qLabel(j);
  };

  function drawDetail() {
    const m = current();
    if (!m) return;
    $(".ta-dtitle").textContent = m.title;
    const px = values(m);
    const g0 = canvas.getContext("2d");
    g0.font = "12px Inter, system-ui, sans-serif";
    const widest = n => Math.min(140, Math.max(16, ...Array.from({ length: n }, (_, i) => g0.measureText(n === m.q ? qLabel(i) : kLabel(i)).width)));
    const dpr = window.devicePixelRatio || 1;
    let width, height;

    if (view === "matrix") {
      const cellSize = Math.max(8, Math.min(30, Math.floor(420 / Math.max(m.q, m.k))));
      const left = widest(m.q) + 10, top = widest(m.k) + 10;
      width = left + m.k * cellSize + 4; height = top + m.q * cellSize + 4;
      setSize(width, height, dpr);
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      for (let i = 0; i < m.q; i++) for (let j = 0; j < m.k; j++) {
        const [r, gg, b] = blue(shade(m, px, i, j));
        g.fillStyle = `rgb(${r},${gg},${b})`;
        g.fillRect(left + j * cellSize, top + i * cellSize, cellSize, cellSize);
      }
      g.strokeStyle = "#e3e3e6"; g.strokeRect(left - 0.5, top - 0.5, m.k * cellSize + 1, m.q * cellSize + 1);
      g.font = `${Math.min(12, cellSize)}px Inter, system-ui, sans-serif`;
      g.fillStyle = "#3d3d42";
      if (cellSize >= 9) {
        g.textAlign = "right"; g.textBaseline = "middle";
        for (let i = 0; i < m.q; i++) g.fillText(clip(g, qLabel(i), left - 10), left - 6, top + (i + 0.5) * cellSize);
        g.save();
        g.textAlign = "left";
        for (let j = 0; j < m.k; j++) {
          g.save();
          g.translate(left + (j + 0.5) * cellSize, top - 6);
          g.rotate(-Math.PI / 2);
          g.fillText(clip(g, kLabel(j), top - 10), 0, 0);
          g.restore();
        }
        g.restore();
      }
      geometry = { kind: "matrix", left, top, cellSize, m, px };
    } else {
      const row = Math.max(14, Math.min(22, Math.floor(480 / Math.max(m.q, m.k))));
      const lw = widest(m.q) + 8, rw = widest(m.k) + 8, gap = 200;
      width = lw + gap + rw; height = Math.max(m.q, m.k) * row + 8;
      setSize(width, height, dpr);
      const hi = geometry && geometry.kind === "lines" ? geometry.hi : null;
      geometry = { kind: "lines", lw, gap, row, m, px, hi };
      const g = canvas.getContext("2d");
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, width, height);
      const y = i => 4 + (i + 0.5) * row;
      for (let i = 0; i < m.q; i++) {
        if (hi != null && i !== hi) continue;
        for (let j = 0; j < m.k; j++) {
          // Lines always show the weight itself: scaled to the map's maximum, a nearly
          // uniform map would draw every line at full strength.
          const v = weight(m, px, i, j);
          if (v < 0.01) continue;
          g.strokeStyle = `rgba(37, 125, 224,${Math.min(1, Math.sqrt(v) * (hi != null ? 1 : 0.85))})`;
          g.lineWidth = 0.5 + 3 * v;
          g.beginPath(); g.moveTo(lw, y(i)); g.lineTo(lw + gap, y(j)); g.stroke();
        }
      }
      g.font = "12px Inter, system-ui, sans-serif"; g.textBaseline = "middle";
      for (let i = 0; i < m.q; i++) {
        g.fillStyle = hi === i ? "#1b64be" : "#3d3d42";
        g.textAlign = "right"; g.fillText(clip(g, qLabel(i), lw - 8), lw - 6, y(i));
      }
      g.fillStyle = "#3d3d42";
      for (let j = 0; j < m.k; j++) { g.textAlign = "left"; g.fillText(clip(g, kLabel(j), rw - 8), lw + gap + 6, y(j)); }
    }
  }

  function setSize(w, h, dpr) {
    canvas.width = Math.ceil(w * dpr); canvas.height = Math.ceil(h * dpr);
    canvas.style.width = `${Math.ceil(w)}px`; canvas.style.height = `${Math.ceil(h)}px`;
  }

  function hover(e) {
    if (!geometry) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const { m, px } = geometry;
    if (geometry.kind === "matrix") {
      const { left, top, cellSize } = geometry;
      const j = Math.floor((x - left) / cellSize), i = Math.floor((y - top) / cellSize);
      if (i < 0 || j < 0 || i >= m.q || j >= m.k) { tip.style.display = "none"; return; }
      tip.innerHTML = `<b>${esc(qLabel(i))}</b> (${i}) → <b>${esc(kLabel(j))}</b> (${j}): ${weight(m, px, i, j).toFixed(2)}`;
    } else {
      const i = Math.floor((y - 4) / geometry.row);
      const onLeft = x < geometry.lw + 20;
      const hi = onLeft && i >= 0 && i < m.q ? i : null;
      if (hi !== geometry.hi) { geometry.hi = hi; drawDetail(); }
      if (hi == null) { tip.style.display = "none"; return; }
      const top = Array.from({ length: m.k }, (_, j) => [j, weight(m, px, hi, j)]).sort((a, b) => b[1] - a[1]).slice(0, 3);
      tip.innerHTML = `<b>${esc(qLabel(hi))}</b> (${hi}) looks at ` + top.map(([j, v]) => `${esc(kLabel(j))} (${j}) ${v.toFixed(2)}`).join(", ");
    }
    tip.style.display = "block";
    tip.style.left = Math.min(x + 14, canvas.clientWidth - tip.offsetWidth - 4) + "px";
    tip.style.top = y + 14 + "px";
  }

  function clip(g, text, w) {
    text = String(text);
    if (g.measureText(text).width <= w) return text;
    while (text.length > 1 && g.measureText(text + "…").width > w) text = text.slice(0, -1);
    return text + "…";
  }

  draw();
  request();

  ctx.handleEvent("notes", next => { notes = next; draw(); });
  ctx.handleEvent("epochs", next => {
    if (next.reset) { follow = true; maps = null; failed = false; $(".ta-error").hidden = true; }
    epochs = next.epochs;
    syncSlider();
    draw();
    if (follow) request();
  });
  ctx.handleEvent("maps", answer => {
    busy = false;
    // Every map carries its shape, for drawing and hovering.
    const shape = m => { if (m) { m.q = answer.q; m.k = answer.k; } };
    answer.maps.forEach(row => row.forEach(shape));
    answer.means.forEach(shape);
    shape(answer.rollout);
    maps = answer;
    // The labels are those of the example the maps are of, even when another was picked since.
    example = answer.example;
    failed = false;
    $(".ta-error").hidden = true;
    draw();
    if (stale) { stale = false; request(); }
  });
  ctx.handleEvent("error", ({ message }) => {
    busy = false;
    const el = $(".ta-error"); el.hidden = false; el.textContent = message;
    // The maps of another example or epoch would pass for these.
    failed = true; maps = null; draw();
    if (stale) { stale = false; request(); }
  });
}
