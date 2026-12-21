// A small 3D renderer on a 2D canvas, with no dependencies: a shaded surface over a grid
// or a cloud of points, lines on top, a floor with axes, drag to orbit, pinch (or
// ctrl/cmd + wheel) to zoom, double-click to reset. Painter's algorithm: cells and points
// are sorted by depth.
//
//   const scene = createScene(canvas, { format: v => v.toFixed(2) });
//   scene.set({ xs, ys, zs, zRange, colors: t => [r, g, b], lines: [...], labels: { x, y, z } });
//   scene.set({ bounds: { x: [lo, hi], y: [lo, hi], z: [lo, hi] }, cube: true, ticks: false,
//               points: [{ p: [x, y, z], color: "#1f77b4" }], labels });
//
// A line's `dots: false` leaves out the dots between its ends.
// Points can be `hollow` (a ring, for something not finished yet), `faded`, or `ring`ed
// (a highlight); `stems: true` drops a thin line from each point to the floor.
// `axisTicks: { x: [{ v, label }], ... }` replaces the evenly spaced ticks of an axis
// (for log or categorical axes). `pick(x, y)` returns the point drawn under a position
// on the canvas, and `options.onClick(point)` is called on a click that is not a drag.

export function createScene(canvas, options = {}) {
  const ctx = canvas.getContext("2d");
  const format = options.format || (v => String(Math.round(v * 100) / 100));
  const zFormat = options.zFormat || format;
  const initial = { yaw: -0.75, pitch: 0.62, zoom: 1 };
  let view = { ...initial };
  let data = null;
  let width = 0, height = 0, pending = false;

  function set(next) {
    data = next;
    redraw();
  }

  function resize(w, h) {
    const dpr = window.devicePixelRatio || 1;
    width = w; height = h;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    redraw();
  }

  function redraw() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; draw(); });
  }

  // The height of the box (the floor is 2 × 2): flatter for a surface, a cube for points.
  let H = 0.9;

  function bounds() {
    if (data.bounds) return data.bounds;
    const { xs, ys, zRange } = data;
    return { x: [xs[0], xs[xs.length - 1]], y: [ys[0], ys[ys.length - 1]], z: zRange };
  }

  // Data → box coordinates: x and y in [-1, 1], z in [-H/2, H/2].
  function toBox(x, y, z) {
    const { x: [x0, x1], y: [y0, y1], z: [z0, z1] } = bounds();
    return [
      ((x - x0) / (x1 - x0 || 1)) * 2 - 1,
      ((y - y0) / (y1 - y0 || 1)) * 2 - 1,
      ((z - z0) / (z1 - z0 || 1)) * H - H / 2,
    ];
  }

  // Turn around the vertical axis (yaw), tilt (pitch), perspective.
  function turn([X, Y, Z], yaw, pitch) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = X * cy - Y * sy;
    const y = X * sy + Y * cy;
    const depth = y * cp - Z * sp;
    const up = Z * cp + y * sp;
    const persp = 5 / (5 + depth);
    return [x * persp, up * persp, depth];
  }

  // The scale and the middle that keep the whole box and its labels inside the canvas at
  // the first view, however it is turned: so that turning it does not make it breathe.
  let fitted = null;

  function fit() {
    const key = `${width}x${height}:${H}`;
    if (fitted && fitted.key === key) return fitted;
    let side = 0, low = Infinity, high = -Infinity;
    for (let k = 0; k < 24; k++) {
      const yaw = (k / 24) * 2 * Math.PI;
      const corners = [[-1, -1], [-1, 1], [1, -1], [1, 1]];
      const edges = [[0, -1.32], [0, 1.32], [-1.32, 0], [1.32, 0], [1, 1.12], [1.12, 1]];
      for (const at of [...corners.map(([x, y]) => [x, y, H / 2]), ...[...corners, ...edges].map(([x, y]) => [x, y, -H / 2])]) {
        const [x, up] = turn(at, yaw, initial.pitch);
        side = Math.max(side, Math.abs(x)); low = Math.min(low, up); high = Math.max(high, up);
      }
    }
    // The name of the vertical axis sits over the corner at the back, the highest one.
    const back = turn([1, 1, H / 2 + 0.25], Math.PI / 4, initial.pitch);
    high = Math.max(high, back[1]);
    const room = Math.min((height - 28) / (high - low), (width - 60) / (2 * side));
    fitted = { key, scale: Math.max(20, Math.min(Math.min(width, height) * 0.36, room)), middle: (high + low) / 2 };
    return fitted;
  }

  // Box → screen.
  function project(at) {
    const [x, up, depth] = turn(at, view.yaw, view.pitch);
    const { scale, middle } = fit();
    const size = scale * view.zoom;
    return [width / 2 + x * size, height / 2 - (up - middle) * size, depth];
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);
    drawn = [];
    if (!data) return;
    H = data.cube ? 1.6 : 0.9;
    const floorZ = -H / 2;

    drawFloor(floorZ);
    drawBackAxis();
    if (data.zs) drawSurface();
    if (data.points) drawPoints(data.points);
    drawAxes(floorZ);

    // Lines on top of everything, so a path is never hidden behind a hill.
    for (const line of data.lines || []) drawLine(line);
  }

  // Where each point was drawn, nearest last, for pick().
  let drawn = [];

  function drawPoints(points) {
    const shown = points
      .map(pt => {
        const box = toBox(...pt.p);
        const [x, y, depth] = project(box);
        return { x, y, depth, pt, box };
      })
      .sort((a, b) => b.depth - a.depth);

    if (data.stems) {
      ctx.lineWidth = 1;
      for (const { x, y, pt, box } of shown) {
        const [fx, fy] = project([box[0], box[1], -H / 2]);
        ctx.strokeStyle = pt.faded ? "rgba(148, 148, 148,0.25)" : "rgba(148, 148, 148,0.55)";
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(fx, fy); ctx.stroke();
        ctx.fillStyle = "rgba(148, 148, 148,0.45)";
        ctx.beginPath(); ctx.arc(fx, fy, 1.3, 0, Math.PI * 2); ctx.fill();
      }
    }

    for (const { x, y, pt } of shown) {
      const r = pt.r || 3.2;
      ctx.globalAlpha = pt.faded ? 0.35 : 1;
      if (pt.hollow) dotAt(x, y, r, "white", pt.color, 1.8);
      else dotAt(x, y, r, pt.color, "rgba(255,255,255,0.9)", 0.8);
      ctx.globalAlpha = 1;
      if (pt.ring) {
        ctx.beginPath();
        ctx.arc(x, y, r + 4, 0, Math.PI * 2);
        ctx.strokeStyle = pt.ring === true ? "#111827" : pt.ring;
        ctx.lineWidth = 2;
        ctx.stroke();
      }
    }
    drawn = shown.map(({ x, y, pt }) => ({ x, y, r: pt.r || 3.2, pt }));
  }

  function pick(px, py) {
    for (let k = drawn.length - 1; k >= 0; k--) {
      const d = drawn[k];
      if (Math.hypot(d.x - px, d.y - py) <= d.r + 4) return d.pt;
    }
    return null;
  }

  function drawSurface() {
    const { xs, ys, zs, colors } = data;
    // The surface: one quad per grid cell, far to near.
    const cells = [];
    for (let i = 0; i < ys.length - 1; i++) {
      for (let j = 0; j < xs.length - 1; j++) {
        const z = [zs[i][j], zs[i][j + 1], zs[i + 1][j + 1], zs[i + 1][j]];
        if (z.some(v => v == null)) continue;
        const box = [
          toBox(xs[j], ys[i], z[0]), toBox(xs[j + 1], ys[i], z[1]),
          toBox(xs[j + 1], ys[i + 1], z[2]), toBox(xs[j], ys[i + 1], z[3]),
        ];
        const screen = box.map(project);
        const depth = (screen[0][2] + screen[1][2] + screen[2][2] + screen[3][2]) / 4;
        cells.push({ box, screen, depth, t: (z[0] + z[1] + z[2] + z[3]) / 4 });
      }
    }
    cells.sort((a, b) => b.depth - a.depth);

    const light = normalize([-0.45, -0.55, 0.7]);
    const [z0, z1] = data.zRange;
    for (const c of cells) {
      const n = normalize(cross(sub(c.box[1], c.box[0]), sub(c.box[3], c.box[0])));
      const shade = 0.6 + 0.4 * Math.abs(dot(n, light));
      const [r, g, b] = colors((c.t - z0) / (z1 - z0 || 1));
      ctx.beginPath();
      c.screen.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.closePath();
      ctx.fillStyle = `rgb(${r * shade},${g * shade},${b * shade})`;
      ctx.fill();
      ctx.strokeStyle = `rgb(${r * shade * 0.86},${g * shade * 0.86},${b * shade * 0.86})`;
      ctx.lineWidth = 0.6;
      ctx.stroke();
    }
  }

  function drawFloor(floorZ) {
    ctx.strokeStyle = "#e5e7eb";
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const t = -1 + k / 2;
      segment([t, -1, floorZ], [t, 1, floorZ]);
      segment([-1, t, floorZ], [1, t, floorZ]);
    }
  }

  function drawAxes(floorZ) {
    const { labels = {} } = data;
    const { x: [x0, x1], y: [y0, y1], z: zRange } = bounds();
    const ticks = data.ticks !== false;
    ctx.fillStyle = "#6b7280";
    ctx.font = "11px Inter, system-ui, sans-serif";

    // The x ticks on whichever edge of the floor is closer to the viewer, likewise y.
    const nearY = project([0, -1, floorZ])[2] < project([0, 1, floorZ])[2] ? -1 : 1;
    const nearX = project([-1, 0, floorZ])[2] < project([1, 0, floorZ])[2] ? -1 : 1;
    const given = data.axisTicks || {};
    const even = (lo, hi, n, f) => Array.from({ length: n + 1 }, (_, k) => {
      const v = lo + ((hi - lo) * k) / n;
      return { v, label: f(v) };
    });
    const at = (v, lo, hi) => ((v - lo) / (hi - lo || 1)) * 2 - 1;
    // Labels in the same place cannot be read: where the x and y ticks meet, at the corner
    // of the floor, the end of one axis can fall on the end of the other ("0.11.0e-4"), and
    // seen from a side an axis name falls on its ticks. A tick that would touch a label
    // already written is left out; the names of the axes come first, and always.
    const placed = [];
    const write = (s, p, align = "center", always = false) => {
      const [x, y] = project(p);
      const w = ctx.measureText(s).width;
      const left = align === "right" ? x - w : x - w / 2;
      const box = [left - 2, y - 8, left + w + 2, y + 8];
      if (!always && placed.some(b => box[0] < b[2] && b[0] < box[2] && box[1] < b[3] && b[1] < box[3])) return;
      placed.push(box);
      text(s, p, align);
    };
    const corner = backCorner(floorZ);
    const bold = () => { ctx.fillStyle = "#374151"; ctx.font = "600 11px Inter, system-ui, sans-serif"; };
    const plain = () => { ctx.fillStyle = "#6b7280"; ctx.font = "11px Inter, system-ui, sans-serif"; };
    bold();
    const gap = ticks ? 1.32 : 1.14;
    if (labels.x) write(labels.x, [0, nearY * gap, floorZ], "center", true);
    if (labels.y) write(labels.y, [nearX * gap, 0, floorZ], "center", true);
    if (labels.z) write(labels.z, [corner[0], corner[1], H / 2 + 0.25], "center", true);
    plain();
    if (ticks) {
      for (const { v, label } of given.x || even(x0, x1, 4, format))
        write(label, [at(v, x0, x1), nearY * 1.12, floorZ]);
      for (const { v, label } of given.y || even(y0, y1, 4, format))
        write(label, [nearX * 1.12, at(v, y0, y1), floorZ]);
      // The ticks of the vertical axis, at the back corner.
      const [z0, z1] = zRange;
      for (const { v, label } of given.z || even(z0, z1, 2, zFormat))
        write(label, [corner[0] * 1.1, corner[1] * 1.1, ((v - z0) / (z1 - z0 || 1)) * H - H / 2], "right");
    }
  }

  // The corner of the floor farthest from the viewer.
  function backCorner(floorZ) {
    const nearY = project([0, -1, floorZ])[2] < project([0, 1, floorZ])[2] ? -1 : 1;
    const nearX = project([-1, 0, floorZ])[2] < project([1, 0, floorZ])[2] ? -1 : 1;
    return [-nearX, -nearY];
  }

  // Behind the surface, as it is at the back.
  function drawBackAxis() {
    const corner = backCorner(-H / 2);
    ctx.strokeStyle = "#9ca3af";
    ctx.lineWidth = 1;
    segment([corner[0], corner[1], -H / 2], [corner[0], corner[1], H / 2]);
  }

  function drawLine({ points, color, width = 2.5, dots = true }) {
    if (!points.length) return;
    const screen = points.map(([x, y, z]) => project(toBox(x, y, z)));
    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    for (const [style, w] of [["white", width + 3], [color, width]]) {
      ctx.strokeStyle = style;
      ctx.lineWidth = w;
      ctx.beginPath();
      screen.forEach(([x, y], k) => (k ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
      ctx.stroke();
    }
    if (dots) for (const [x, y] of screen.slice(1, -1)) dotAt(x, y, 2.4, color, "white", 1);
    const [sx, sy] = screen[0];
    dotAt(sx, sy, 4.5, "white", color, 2.2);
    const [ex, ey] = screen[screen.length - 1];
    dotAt(ex, ey, 6, color, "white", 2);
  }

  function dotAt(x, y, r, fill, stroke, lw) {
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = stroke;
    ctx.lineWidth = lw;
    ctx.stroke();
  }

  function segment(a, b) {
    const [ax, ay] = project(a), [bx, by] = project(b);
    ctx.beginPath();
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.stroke();
  }

  function text(s, at, align = "center") {
    const [x, y] = project(at);
    ctx.textAlign = align;
    ctx.textBaseline = "middle";
    // A white outline keeps labels readable over the surface.
    ctx.strokeStyle = "rgba(255,255,255,0.85)";
    ctx.lineWidth = 3;
    ctx.lineJoin = "round";
    ctx.strokeText(s, x, y);
    ctx.fillText(s, x, y);
  }

  let drag = null;
  canvas.style.cursor = "grab";
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", e => {
    drag = { x: e.clientX, y: e.clientY, yaw: view.yaw, pitch: view.pitch, moved: false };
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    if (Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 3) drag.moved = true;
    view.yaw = drag.yaw + (e.clientX - drag.x) * 0.008;
    view.pitch = Math.max(0.05, Math.min(1.5, drag.pitch + (e.clientY - drag.y) * 0.008));
    redraw();
  });
  const end = () => { drag = null; canvas.style.cursor = "grab"; };
  canvas.addEventListener("pointerup", e => {
    const click = drag && !drag.moved;
    end();
    if (click && options.onClick) {
      const r = canvas.getBoundingClientRect();
      options.onClick(pick(e.clientX - r.left, e.clientY - r.top));
    }
  });
  canvas.addEventListener("pointercancel", end);
  // Only pinch (which browsers send as ctrl + wheel) or ctrl/cmd + wheel zooms: a plain
  // wheel keeps scrolling the notebook.
  canvas.addEventListener("wheel", e => {
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    view.zoom = Math.max(0.5, Math.min(3, view.zoom * Math.exp(-e.deltaY * 0.01)));
    redraw();
  }, { passive: false });
  canvas.addEventListener("dblclick", () => { view = { ...initial }; redraw(); });

  // A point under the mouse, unless the scene is being turned.
  const pickAt = (px, py) => (drag ? null : pick(px, py));

  return { set, resize, redraw, pick: pickAt };
}

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function normalize(v) {
  const n = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / n, v[1] / n, v[2] / n];
}
