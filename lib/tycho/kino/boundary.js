// Widget for Tycho.Kino.Boundary: the points of two classes and the line a perceptron
// separates them with, at the latest epoch.
import { esc, mount, sizeCanvas, scale, axes, tooltip, num, SERIES, SURFACE, INK } from "./ui.js";

const SIDE = 400;

export function init(ctx, data) {
  const classes = [...new Set(data.points.map(p => p[2]))].sort((a, b) => a - b);
  // Of a problem with one class in the data, the color is still that of its label.
  const color = c => (c > 0 ? SERIES[1] : SERIES[0]);
  let { now, left } = data;
  const $ = mount(ctx, `
    <style>
      .bd-chart { position: relative; width: max-content; }
      .bd-notes div { margin-top: 4px; max-width: 560px; }
    </style>
    <div class="bd">
      <div class="tv-head"><span class="tv-title">Decision boundary</span> <span class="muted bd-epoch"></span> <span class="tv-key">${classes.map(c => `<span><i class="dot" style="background:${color(c)}"></i>${esc(c)}</span>`).join("")}<span><i class="line" style="background:${INK}"></i>where it changes</span></span></div>
      <div class="bd-chart"><canvas></canvas></div>
      <div class="muted bd-notes"></div>
    </div>`);
  const canvas = $("canvas"), tip = tooltip($(".bd-chart"));
  const [x0, x1, y0, y1] = data.box;
  const box = { l: 46, r: 46 + SIDE, t: 8, b: 8 + SIDE };
  const X = scale(x0, x1, box.l, box.r, { nice: false }), Y = scale(y0, y1, box.b, box.t, { nice: false });

  function draw() {
    const g = sizeCanvas(canvas, box.r + 10, box.b + 38);
    axes(g, box, { x: X, y: Y, xLabel: "x1", yLabel: "x2" });
    g.globalAlpha = 0.75;
    for (const [a, b, c] of data.points) {
      g.beginPath(); g.arc(X.scale(a), Y.scale(b), data.points.length > 1000 ? 2 : 3.5, 0, 2 * Math.PI);
      g.fillStyle = color(c); g.fill();
    }
    g.globalAlpha = 1;
    if (now.line.length) {
      // The ring of the surface keeps the line apart from the points under it.
      for (const [style, width] of [[SURFACE, 4], [INK, 2]]) {
        g.strokeStyle = style; g.lineWidth = width;
        g.beginPath(); now.line.forEach(([a, b], i) => (i ? g.lineTo(X.scale(a), Y.scale(b)) : g.moveTo(X.scale(a), Y.scale(b)))); g.stroke();
      }
    }
    $(".bd-epoch").textContent = now.epoch === null ? "" : `epoch ${now.epoch + 1}`;
    $(".bd-notes").innerHTML = [...data.about, now.why, left].filter(Boolean).map(t => `<div>${esc(t)}</div>`).join("");
  }

  canvas.onmousemove = e => {
    const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    let best = null, d = 144;
    for (const p of data.points) {
      const q = (X.scale(p[0]) - mx) ** 2 + (Y.scale(p[1]) - my) ** 2;
      if (q < d) { d = q; best = p; }
    }
    if (best) tip.show(`<b>${esc(best[2])}</b> <span class="m">(${num(best[0])}, ${num(best[1])})</span>`, mx + 12, my - 10);
    else tip.hide();
  };
  canvas.onmouseleave = () => tip.hide();
  ctx.handleEvent("now", s => { ({ now, left } = s); draw(); });
  draw();
}
