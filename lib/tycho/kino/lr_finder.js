// Widget for Tycho.Kino.LRFinder: the loss by learning rate of a range test, as it runs, raw
// (faint) and smoothed, with the suggestion marked at the end.
import { esc, mount, widthOf, ACCENT, STATUS, INK3, SURFACE } from "./ui.js";
import { lineChart, hover } from "./chart.js";

export function init(ctx, data) {
  let state = data, geo = null, later = null;
  const $ = mount(ctx, `
    <style>
      .lf-text { margin: 2px 0 6px; max-width: 720px; }
      .lf-chart { position: relative; }
      .lf-text b { font-weight: 600; }
    </style>
    <div class="lf">
      <div class="tv-head"><span class="tv-title">Learning-rate range test</span> <span class="tv-key"><span><i class="line" style="background:${ACCENT}"></i>loss, smoothed</span><span><i class="line" style="background:${ACCENT};opacity:.3"></i>of each step</span></span></div>
      <div class="lf-text muted"></div>
      <div class="lf-chart"><canvas></canvas><div class="lf-tip" hidden></div></div>
      <div class="muted lf-beside"></div>
    </div>`);
  const canvas = $("canvas");

  function draw() {
    const { points, range, mark } = state;
    // While it runs the average lags; at the end, the one the suggestion was read from.
    const smooth = mark && mark.curve.length ? mark.curve : points.filter(p => p[2] !== null).map(p => [p[0], p[2]]);
    $(".lf-text").textContent = mark ? mark.text : points.length ? `Step ${points.length}, at a rate of ${points[points.length - 1][0].toExponential(1).replace("e+", "e")}` : "";
    $(".lf-beside").textContent = state.beside || "";
    // A spike, cut where the test stops, would squash the rest.
    const raw = points.map(p => [p[0], p[3] ?? p[1]]).filter(p => p[1] !== null);
    const top = raw.reduce((m, p) => Math.max(m, p[1]), -Infinity);
    const chart = lineChart(canvas, {
      width: widthOf(ctx.root, 320, 720), height: 280, xLabel: "learning rate",
      logX: true, xDomain: points.length ? range : null,
      series: [
        { points: raw, color: ACCENT, faint: true },
        { points: smooth.map(p => [p[0], Math.min(p[1], top)]), color: ACCENT },
      ],
      empty: "Waiting for Tycho.LRFinder.run, or for tycho.find_lr in Python.",
    });
    geo = chart && { ...chart, series: [
      { points: smooth, color: ACCENT, label: "smoothed" },
      { points: points.map(p => [p[0], p[1]]), color: "#a8cbf5", label: "of the step" },
    ] };
    if (chart && mark && mark.lr) rule(chart, mark);
  }

  function rule(chart, mark) {
    const g = canvas.getContext("2d"), { box } = chart;
    const x = chart.X(mark.lr), right = x > (box.l + box.r) / 2;
    if (x < box.l || x > box.r) return;
    const color = mark.kind === "suggestion" ? STATUS.good : INK3;
    g.save();
    g.strokeStyle = color; g.lineWidth = 1.5; g.setLineDash([5, 4]);
    g.beginPath(); g.moveTo(x, box.t); g.lineTo(x, box.b); g.stroke();
    // On the side with room for it, and away from the curve.
    const near = mark.curve.reduce((a, p) => (Math.abs(Math.log(p[0] / mark.lr)) < Math.abs(Math.log(a[0] / mark.lr)) ? p : a), mark.curve[0] || [mark.lr, 0]);
    const y = chart.Y(near[1]) > (box.t + box.b) / 2 ? box.t + 10 : box.b - 12;
    g.font = `600 ${g.font}`;
    const w = g.measureText(mark.label).width, from = right ? x - 6 - w : x + 6;
    g.fillStyle = "rgba(255, 255, 255, .85)"; g.fillRect(from - 2, y - 8, w + 4, 16);
    g.fillStyle = mark.kind === "suggestion" ? "#13782a" : "#666666";
    g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(mark.label, from, y);
    // The lowest loss, ten times to its right.
    const low = mark.kind === "suggestion" && mark.curve.find(p => Math.abs(p[0] / (mark.lr * 10) - 1) < 1e-6);
    if (low) {
      g.setLineDash([]); g.lineWidth = 2; g.strokeStyle = SURFACE; g.fillStyle = ACCENT;
      g.beginPath(); g.arc(chart.X(low[0]), chart.Y(low[1]), 4.5, 0, 2 * Math.PI); g.fill(); g.stroke();
    }
    g.restore();
  }

  // A timer and not an animation frame: a page out of sight gets none.
  const redraw = () => { later ||= setTimeout(() => { later = null; draw(); }, 40); };

  hover(canvas, $(".lf-tip"), () => geo, "rate");
  ctx.handleEvent("start", s => { state = { ...s, points: s.points.slice() }; redraw(); });
  // By its place: an event can come twice to a page that opens.
  ctx.handleEvent("point", ({ n, point }) => { if (n <= state.points.length) state.points[n] = point; redraw(); });
  ctx.handleEvent("done", mark => { state.mark = mark; state.running = false; redraw(); });
  ctx.handleEvent("beside", text => { state.beside = text; redraw(); });
  if (window.ResizeObserver) {
    let width = widthOf(ctx.root, 320, 720);
    new ResizeObserver(() => { const w = widthOf(ctx.root, 320, 720); if (w !== width) { width = w; redraw(); } }).observe(ctx.root);
  }
  draw();
}
