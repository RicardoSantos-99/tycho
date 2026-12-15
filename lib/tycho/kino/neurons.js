// The neuron view of Tycho.Kino.Graph: every unit of a chain of dense layers and the
// connections between them, on a canvas, at any size. Small layers are circles, wide ones
// grids of cells, an image input is the image. The connections drawn are the strongest
// ones into each unit; hovering a unit shows its own.
import { esc, num, sizeCanvas, diverging, divergingCss, rgba, INK, INK2, INK3, GRID, SURFACE, FONT, FONT_FAMILY, ICON, tooltip, scaleKey, widthOf, POSITIVE, NEGATIVE } from "./ui.js";
import { ACTIVATIONS, forward as forwardNetwork } from "./network.js";

const MAX_CIRCLES = 24;
const BOUNDED_01 = new Set(["sigmoid", "softmax", "hard_sigmoid"]);
const BOUNDED_11 = new Set(["tanh", "softsign", "hard_tanh"]);
const EDGE_BUDGET = 1200;

const clamp = t => Math.max(-1, Math.min(1, t));

// Brings activations to [-1, 1] for coloring: bounded functions by their own range,
// unbounded ones (relu, linear...) by the largest |value| in the layer.
function normalize(name, values) {
  if (BOUNDED_01.has(name) || BOUNDED_11.has(name)) return values.map(clamp);
  const m = largest(values);
  return values.map(v => v / m);
}

// The largest |value| of those that are numbers.
function largest(values) {
  let m = 1e-9;
  for (const v of values) { const a = Math.abs(v); if (a > m && a < Infinity) m = a; }
  return m;
}

// Which outputs won. `answers` is what the labels are, when there are some (see
// Tycho.Kino.Graph): "class", one class per row, the largest output; "binary" or "classes",
// each output says yes or no, a sigmoid from 0.5 and the others from 0; "values", numbers to
// come close to, where nothing wins. Without labels, the activation says: a sigmoid is a yes
// or no, the rest the largest; of one output alone, only a sigmoid says something.
export function choose(activation, values, answers) {
  if (answers === "values" || values.some(Number.isNaN)) return new Set();
  const sigmoid = activation === "sigmoid" || activation === "hard_sigmoid";
  if (answers === "binary" || answers === "classes" || (sigmoid && answers !== "class")) {
    const from = sigmoid ? 0.5 : 0;
    return new Set(values.flatMap((v, j) => (v >= from ? [j] : [])));
  }
  if (values.length === 1) return new Set();
  let m = 0;
  values.forEach((v, j) => { if (v > values[m]) m = j; });
  return new Set([m]);
}

// "leaky_relu (alpha 0.3)"
const spoken = ({ activation, options }) =>
  activation + (options ? ` (${Object.entries(options).map(([k, v]) => `${k} ${num(v)}`).join(", ")})` : "");

const ODD = "#c9c9cf";   // a unit whose value is not a number

// Chained layers: stops at the first kernel whose size does not match the previous layer.
function chain(layers) {
  const ok = [];
  for (const l of layers) {
    if (!l.kernel.length || !l.kernel[0].length) break;
    if (ok.length && ok[ok.length - 1].kernel[0].length !== l.kernel.length) break;
    ok.push(l);
  }
  return ok;
}

export class Neurons {
  constructor(host, opts, { maxAbs }) {
    this.host = host;
    this.opts = opts;
    this.maxAbs = maxAbs;
    this.topo = opts.topology;
    this.image = this.topo && this.topo.input.image ? this.topo.input.image : null;
    this.samples = opts.samples && opts.samples.length ? opts.samples : null;
    this.labels = opts.labels || null;
    // Two names for one output are those of both classes.
    this.both = !!this.topo && this.topo.layers[this.topo.layers.length - 1].units === 1 && (opts.outputs || []).length === 2;
    this.answers = opts.answers || (this.both ? "binary" : null);
    this.mode = this.topo ? "activations" : "weights";
    this.snap = null;
    this.hoverUnit = null;   // {l, j}
    this.pinned = null;      // {l, j}
    this.layout = null;
    this.templateCache = new Map();

    const nInputs = this.topo ? this.topo.input.units : (this.samples ? this.samples[0].length : 0);
    this.nInputs = nInputs;
    this.ranges = Array.from({ length: nInputs }, (_, i) => {
      if (this.samples) {
        let a = Infinity, b = -Infinity;
        for (const r of this.samples) { a = Math.min(a, r[i]); b = Math.max(b, r[i]); }
        return a < b ? [a, b] : [a - 1, b + 1];
      }
      return opts.range;
    });
    if (this.image && this.samples) {
      // One range for every pixel, so the image keeps its contrast.
      let a = Infinity, b = -Infinity;
      for (const r of this.samples) for (const v of r) { a = Math.min(a, v); b = Math.max(b, v); }
      this.pixelRange = a < b ? [a, b] : [0, 1];
    } else this.pixelRange = this.image ? [0, 1] : null;
    this.sample = this.samples ? 0 : null;
    this.input = this.samples ? this.samples[0].slice() : this.ranges.map(([a, b]) => (a + b) / 2);
    if (this.image && !this.samples) this.input = new Array(nInputs).fill(this.pixelRange[0]);

    host.innerHTML = `
      <div class="nv-bar tv-bar">
        <span class="tv-seg nv-modes"><button data-mode="activations">Activations</button><button data-mode="weights">Weights</button></span>
        <span class="nv-note muted"></span>
      </div>
      <div class="nv-stage"><canvas class="nv-canvas"></canvas></div>
      <div class="nv-under">
        <div class="nv-inputs"></div>
        <div class="nv-detail"></div>
      </div>
      <div class="tv-key nv-key"></div>
      <div class="tv-caption nv-warning"></div>`;
    const $ = s => host.querySelector(s);
    this.$ = $;
    this.canvas = $(".nv-canvas");
    this.tip = tooltip($(".nv-stage"));

    const modes = [...host.querySelectorAll(".nv-modes button")];
    if (!this.topo) {
      modes[0].disabled = true;
      modes[0].title = "Pass the Axon model to Graph.new/2 to see activations";
    }
    modes.forEach(b => b.addEventListener("click", () => { if (!b.disabled) { this.mode = b.dataset.mode; this.draw(); } }));
    this.modeButtons = modes;

    const unknown = this.topo ? this.topo.layers.map(l => l.activation).filter(a => !(a in ACTIVATIONS) && a !== "softmax" && a !== "log_softmax") : [];
    this.unknown = unknown.length ? `Unknown activation (${[...new Set(unknown)].join(", ")}) drawn as linear.` : "";

    this.buildInputs();
    this.bindPointer();
    this.resizeObserver = typeof ResizeObserver !== "undefined" ? new ResizeObserver(() => { const w = widthOf(this.host, 320, 1100); if (this.layout && Math.abs(w - this.layout.W) > 8) { this.layout = null; this.draw(); } }) : null;
    if (this.resizeObserver) this.resizeObserver.observe(host);
  }

  // ---------- inputs ----------

  buildInputs() {
    const box = this.$(".nv-inputs");
    const o = this.opts;
    const parts = [];
    if (this.samples) {
      const classes = this.classNames();
      const classSelect = this.labels && classes.length > 1 && classes.length <= 200
        ? `<select class="nv-class" title="Only samples of this class"><option value="">any class</option>${classes.map((c, k) => `<option value="${k}">${esc(c)}</option>`).join("")}</select>`
        : "";
      parts.push(`<div class="tv-bar nv-samples">
        <button class="icon nv-prev" title="Previous sample">${ICON.prev}</button>
        <span class="nv-which num"></span>
        <button class="icon nv-next" title="Next sample">${ICON.next}</button>
        <button class="nv-random" title="A random sample">${ICON.dice}Random</button>
        ${this.labels && this.answers !== "values" ? `<button class="nv-mistake" title="The next sample the network gets wrong">Next mistake</button>` : ""}
        ${classSelect}
      </div>`);
    }
    if (this.image) {
      parts.push(`<div class="tv-bar nv-draw">
        <button class="nv-pen" aria-pressed="false" title="Draw on the input image">✎ Draw</button>
        <button class="nv-clear" title="Clear the image">${ICON.eraser}Clear</button>
        <span class="muted nv-draw-hint"></span>
      </div>`);
    }
    const sliders = !this.image && this.nInputs > 0 && this.nInputs <= 12;
    if (sliders) parts.push(`<div class="nv-sliders"></div>`);
    if (!this.image && !this.samples && this.nInputs > 12)
      parts.push(`<div class="muted">Pass <code>inputs:</code> to pick inputs for the ${this.nInputs} units.</div>`);
    box.innerHTML = parts.join("");

    this.sliders = [];
    if (sliders) {
      const grid = box.querySelector(".nv-sliders");
      for (let i = 0; i < this.nInputs; i++) {
        const [a, b] = this.ranges[i];
        const name = (o.inputs && o.inputs[i]) || `x${i + 1}`;
        const row = document.createElement("label");
        row.className = "nv-slider";
        row.innerHTML = `<span class="nm">${esc(name)}</span><input type="range" min="${a}" max="${b}" step="${(b - a) / 200 || 0.01}"><span class="v num"></span>`;
        const slider = row.querySelector("input");
        slider.value = this.input[i];
        slider.addEventListener("input", () => { this.input[i] = Number(slider.value); this.sample = null; this.draw(); });
        grid.append(row);
        this.sliders.push({ slider, value: row.querySelector(".v") });
      }
    }

    const q = s => box.querySelector(s);
    const go = i => { this.pick(i); };
    if (this.samples) {
      q(".nv-prev").onclick = () => go(this.step(-1));
      q(".nv-next").onclick = () => go(this.step(1));
      q(".nv-random").onclick = () => {
        const pool = this.pool();
        go(pool[Math.floor(Math.random() * pool.length)]);
      };
      if (q(".nv-mistake")) q(".nv-mistake").onclick = () => {
        const found = this.nextMistake();
        if (found === null) { this.flash("No mistake among these samples at this epoch."); return; }
        go(found);
      };
      if (q(".nv-class")) q(".nv-class").onchange = () => { const pool = this.pool(); if (pool.length) go(pool[0]); };
    }
    if (this.image) {
      const pen = q(".nv-pen");
      pen.onclick = () => {
        this.drawing = !this.drawing;
        pen.setAttribute("aria-pressed", String(this.drawing));
        pen.classList.toggle("primary", this.drawing);
        q(".nv-draw-hint").textContent = this.drawing ? "Draw on the image; the network answers as you draw." : "";
        this.canvas.style.cursor = this.drawing ? "crosshair" : "";
      };
      q(".nv-clear").onclick = () => {
        this.input = new Array(this.nInputs).fill(this.pixelRange[0]);
        this.sample = null;
        if (!this.drawing) pen.click();
        this.draw();
      };
    }
  }

  classNames() {
    const o = this.opts;
    const n = this.topo ? this.topo.layers[this.topo.layers.length - 1].units : 0;
    if (this.answers === "values") return [];
    if (n === 1) return this.both ? o.outputs : this.labels ? ["0", "1"] : [];
    if (o.outputs && o.outputs.length) return o.outputs;
    if (n > 1) return Array.from({ length: n }, (_, k) => String(k));
    return [];
  }

  pool() {
    const sel = this.$(".nv-class");
    const all = this.samples.map((_, i) => i);
    if (!sel || sel.value === "") return all;
    const k = Number(sel.value);
    const pool = all.filter(i => (Array.isArray(this.labels[i]) ? this.labels[i].includes(k) : this.labels[i] === k));
    return pool.length ? pool : all;
  }

  step(d) {
    const pool = this.pool();
    const at = pool.indexOf(this.sample);
    if (at < 0) return pool[0];
    return pool[(at + d + pool.length) % pool.length];
  }

  pick(i) {
    if (i === undefined || i === null) return;
    this.sample = i;
    this.input = this.samples[i].slice();
    this.sliders.forEach((c, k) => (c.slider.value = this.input[k]));
    this.draw();
  }

  flash(text) {
    const n = this.$(".nv-note");
    n.textContent = text;
    clearTimeout(this.flashTimer);
    this.flashTimer = setTimeout(() => (n.textContent = ""), 3000);
  }

  // What wins among the outputs of a forward pass.
  chosen(acts) {
    return choose(this.st.activations[this.st.activations.length - 1], acts[acts.length - 1], this.answers);
  }

  // Whether those are the right answer of sample i; null when no answer is right or wrong.
  right(i, chosen) {
    const label = this.labels[i];
    if (this.answers === "values") return null;
    if (this.answers === "binary") return chosen.has(0) === (label === 1);
    if (this.answers === "classes") return label.length === chosen.size && label.every(k => chosen.has(k));
    return chosen.has(label);
  }

  nextMistake() {
    const weights = this.weights();
    if (!weights || !weights.every(Boolean) || !this.st.activations) return null;
    const pool = this.pool();
    const start = Math.max(0, pool.indexOf(this.sample));
    for (let k = 1; k <= pool.length; k++) {
      const i = pool[(start + k) % pool.length];
      const acts = forwardNetwork(weights, this.topo.layers, this.samples[i]);
      if (acts[acts.length - 1].some(Number.isNaN)) return null;
      if (!this.right(i, this.chosen(acts))) return i;
    }
    return null;
  }

  // ---------- structure ----------

  set(snap) { this.snap = snap; }

  structure() {
    const topo = this.topo, snap = this.snap;
    if (topo) {
      return {
        sizes: [topo.input.units, ...topo.layers.map(l => l.units)],
        names: topo.layers.map(l => l.name),
        activations: topo.layers.map(l => l.activation),
      };
    }
    if (!snap) return null;
    const ch = chain(snap.layers);
    if (!ch.length) return null;
    return { sizes: [ch[0].kernel.length, ...ch.map(l => l.kernel[0].length)], names: ch.map(l => l.name), activations: null };
  }

  weights() {
    const st = this.st, snap = this.snap;
    if (!st) return null;
    if (!snap) return st.names.map(() => null);
    const byName = new Map(snap.layers.map(l => [l.name, l]));
    return st.names.map((name, l) => {
      const p = byName.get(name);
      if (!p || p.kernel.length !== st.sizes[l] || (p.kernel[0] || []).length !== st.sizes[l + 1]) return null;
      return p;
    });
  }

  inputName(j) { return (this.opts.inputs && this.opts.inputs[j]) || `x${j + 1}`; }
  outputName(j, n) {
    // One output says how much it is the second of the two classes.
    if (this.both) return this.opts.outputs[1];
    return (this.opts.outputs && this.opts.outputs[j]) || (n === 1 ? "ŷ" : this.topo && n > 1 ? String(j) : `ŷ${j + 1}`);
  }

  // Where every unit goes. Columns of circles for small layers, grids of square cells for
  // wide ones, the image for an image input.
  computeLayout(st) {
    const W = widthOf(this.host, 320, 1100);
    const big = Math.max(...st.sizes) > MAX_CIRCLES;
    const H = big ? 440 : 380;
    const functions = st.activations ? (this.opts.activations || false) : false;
    const top = functions ? { plot: 50, name: 36, both: 62 }[functions] : 24;
    const bottom = H - 26;
    const L = st.sizes.length;
    const nOut = st.sizes[L - 1];
    const outText = nOut <= MAX_CIRCLES;
    const useMaps = !!(this.opts.heatmaps && st.activations && this.nInputs >= 2) && !big;
    const inNames = st.sizes[0] <= MAX_CIRCLES && !this.image ? Array.from({ length: st.sizes[0] }, (_, j) => this.inputName(j)) : [];
    let outNames = outText ? Array.from({ length: nOut }, (_, j) => this.outputName(j, nOut)) : [];
    const footers = this.footers(st);
    const measure = (s, font = `12px ${FONT_FAMILY}`) => { g0.font = font; return g0.measureText(s).width; };
    const inW = Math.max(0, ...inNames.map(s => measure(s)));
    const bold = `600 12px ${FONT_FAMILY}`, small = `600 11px ${FONT_FAMILY}`;
    const bounded = !!st.activations && BOUNDED_01.has(st.activations[st.activations.length - 1]);
    const valueW = measure(bounded ? "100.0%" : "-0.000", small);
    // What goes after an output's name, in at most 40% of the width: its bar, its value and
    // the mark of the right answer. In a narrow graph the mark loses its word, then the bar
    // shrinks and goes, then the names are cut; never the value.
    const answers = !this.labels || this.answers === "binary" ? [""] : this.answers === "values" ? ["target -0.000", ""] : ["✓ answer", "✓"];
    const room = W * 0.4 - (useMaps ? 22 : 13) - 10 - 6 - 8 - valueW;
    const tailOf = (bar, answer) => ({ bar, answer, w: (bar ? bar + 6 : 0) + (answer ? 8 + measure(answer, small) : 0) });
    const tails = bounded
      ? [...answers.map(a => [56, a]), [28, answers[answers.length - 1]], [0, answers[answers.length - 1]]]
      : answers.map(a => [0, a]);
    const nameOf = names => Math.max(0, ...names.map(s => measure(s, bold)));
    const fits = tails.map(t => tailOf(...t));
    const tailFit = fits.find(t => nameOf(outNames) + t.w <= room) || fits[fits.length - 1];
    outNames = outNames.map(s => {
      if (measure(s, bold) + tailFit.w <= room) return s;
      let k = s.length;
      while (k > 1 && measure(s.slice(0, k) + "…", bold) + tailFit.w > room) k--;
      return s.slice(0, k) + "…";
    });
    const outW = nameOf(outNames);
    const tail = tailFit.w + valueW;
    const footW = footers.map(s => measure(s, `11px ${FONT_FAMILY}`) / 2 + 4);
    const availH = bottom - top;

    const columns = (left, right) => {
      const gap = L > 1 ? (W - left - right) / (L - 1) : 0;
      const xs = st.sizes.map((_, l) => left + l * gap);
      const maxBoxW = Math.max(24, Math.min(220, gap * 0.5));
      return st.sizes.map((n, l) => {
        if (l === 0 && this.image) {
          const [h, w] = this.image;
          const p = Math.max(1, Math.min(maxBoxW * 1.1 / w, availH / h, 8));
          const bw = w * p, bh = h * p;
          return { kind: "image", n, x: xs[l], x0: xs[l] - bw / 2, y0: top + (availH - bh) / 2, p, w, h, c: this.image[2] || 1, bw, bh, half: bw / 2 };
        }
        if (n <= MAX_CIRCLES) {
          const spacing = Math.min(58, availH / n);
          const r = useMaps ? Math.max(6, Math.min(22, spacing * 0.38)) : Math.max(3, Math.min(13, spacing * 0.3));
          const ys = Array.from({ length: n }, (_, j) => (top + bottom) / 2 + (j - (n - 1) / 2) * spacing);
          return { kind: "circles", n, x: xs[l], ys, r, spacing, half: r };
        }
        // A grid: the number of columns that gives the largest cells in the box.
        let best = { s: 0, C: 1, R: n };
        for (let C = 1; C <= 64; C++) {
          const R = Math.ceil(n / C);
          const s = Math.min(maxBoxW / C, availH / R, 22);
          if (s > best.s + 1e-6) best = { s, C, R };
        }
        const s = Math.max(2, best.s);
        const bw = best.C * s, bh = best.R * s;
        return { kind: "grid", n, x: xs[l], x0: xs[l] - bw / 2, y0: top + (availH - bh) / 2, s, C: best.C, R: best.R, bw, bh, half: bw / 2 };
      });
    };
    // Margins so names, values and footers fit, from a first guess of the columns.
    const margins = cols => {
      const c0 = cols[0], cl = cols[L - 1];
      const left = Math.max(footW[0], c0.half + 6, c0.kind === "circles" && inW ? c0.r + 10 + inW : 0, 8);
      const right = cl.kind === "circles"
        ? Math.max(footW[L - 1], cl.r + 10 + (outText ? outW + 8 + tail : 0) + 6)
        : Math.max(footW[L - 1], cl.half + 12 + (this.topo ? 150 : 0));
      return [Math.min(W * 0.3, left), Math.min(W * 0.4, right)];
    };
    let [left, right] = margins(columns(40, 120));
    let cols = columns(left, right);
    [left, right] = margins(cols);
    cols = columns(left, right);
    return { W, H, top, bottom, xs: cols.map(c => c.x), cols, left, right, functions, outText, outNames, outBar: tailFit.bar, outAnswer: tailFit.answer, valueW, inNames, useMaps, big, footers };
  }

  footers(st) {
    return st.sizes.map((n, l) => {
      if (l === 0) return this.image ? `input · ${this.image[0]}×${this.image[1]}${this.image[2] > 1 ? `×${this.image[2]}` : ""}` : `input · ${n}`;
      return `${st.names[l - 1]}${st.activations ? ` · ${st.activations[l - 1]}` : ""} · ${n}`;
    });
  }

  // Center of unit j of column l.
  pos(l, j) {
    const c = this.layout.cols[l];
    if (c.kind === "circles") return [c.x, c.ys[j]];
    if (c.kind === "grid") return [c.x0 + (j % c.C + 0.5) * c.s, c.y0 + (Math.floor(j / c.C) + 0.5) * c.s];
    const px = Math.floor(j / c.c);
    return [c.x0 + (px % c.w + 0.5) * c.p, c.y0 + (Math.floor(px / c.w) + 0.5) * c.p];
  }

  unitAt(mx, my) {
    const cols = this.layout.cols;
    for (let l = 0; l < cols.length; l++) {
      const c = cols[l];
      if (c.kind === "circles") {
        for (let j = 0; j < c.n; j++) if (Math.hypot(mx - c.x, my - c.ys[j]) <= Math.max(c.r + 4, 9)) return { l, j };
      } else if (c.kind === "grid") {
        if (mx >= c.x0 && mx < c.x0 + c.bw && my >= c.y0 && my < c.y0 + c.bh) {
          const j = Math.floor((my - c.y0) / c.s) * c.C + Math.floor((mx - c.x0) / c.s);
          if (j < c.n) return { l, j };
        }
      } else if (mx >= c.x0 && mx < c.x0 + c.bw && my >= c.y0 && my < c.y0 + c.bh) {
        const px = Math.floor((my - c.y0) / c.p) * c.w + Math.floor((mx - c.x0) / c.p);
        return { l, j: px * c.c };
      }
    }
    return null;
  }

  // ---------- pointer ----------

  bindPointer() {
    const cv = this.canvas;
    let painting = false;
    const local = e => { const r = cv.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    let last = null;
    // Ink along the stroke from the last point, so a fast move leaves no gaps.
    const paint = (mx, my) => {
      const c = this.layout && this.layout.cols[0];
      if (!c || c.kind !== "image") return;
      const to = [(mx - c.x0) / c.p, (my - c.y0) / c.p];
      const from = last || to;
      last = to;
      const steps = Math.max(1, Math.ceil(Math.hypot(to[0] - from[0], to[1] - from[1]) / 0.5));
      for (let k = 1; k <= steps; k++) this.ink(c, from[0] + ((to[0] - from[0]) * k) / steps, from[1] + ((to[1] - from[1]) * k) / steps, steps);
      this.sample = null;
      this.schedule();
    };
    cv.addEventListener("pointerdown", e => {
      const [mx, my] = local(e);
      if (this.drawing) { painting = true; last = null; cv.setPointerCapture(e.pointerId); paint(mx, my); return; }
      const u = this.layout && this.unitAt(mx, my);
      this.pinned = u && !(this.pinned && this.pinned.l === u.l && this.pinned.j === u.j) ? u : null;
      this.draw();
    });
    cv.addEventListener("pointermove", e => {
      const [mx, my] = local(e);
      if (painting) { paint(mx, my); return; }
      if (!this.layout) return;
      const u = this.unitAt(mx, my);
      const same = u && this.hoverUnit && u.l === this.hoverUnit.l && u.j === this.hoverUnit.j;
      if (!same) { this.hoverUnit = u; this.schedule(); }
      if (u && !this.drawing) this.tip.show(this.describe(u), mx, my); else this.tip.hide();
      cv.style.cursor = this.drawing ? "crosshair" : u ? "pointer" : "";
    });
    const end = () => { painting = false; };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
    cv.addEventListener("pointerleave", () => { this.hoverUnit = null; this.tip.hide(); this.schedule(); });
  }

  // One dab of the brush at (fx, fy), in pixels of the image; a stroke of n dabs puts
  // down about as much ink as one.
  ink(c, fx, fy, n) {
    const [lo, hi] = this.pixelRange;
    const R = Math.max(1.2, c.w / 16);
    for (let y = Math.floor(fy - R - 1); y <= Math.ceil(fy + R + 1); y++) for (let x = Math.floor(fx - R - 1); x <= Math.ceil(fx + R + 1); x++) {
      if (x < 0 || y < 0 || x >= c.w || y >= c.h) continue;
      const a = Math.max(0, Math.min(1, 1.3 - Math.hypot(x + 0.5 - fx, y + 0.5 - fy) / R));
      if (a <= 0) continue;
      for (let ch = 0; ch < c.c; ch++) {
        const k = (y * c.w + x) * c.c + ch;
        const t = (this.input[k] - lo) / ((hi - lo) || 1);
        this.input[k] = lo + Math.min(1, t + (a * 0.9) / Math.sqrt(n)) * (hi - lo);
      }
    }
  }

  schedule() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => { this.pending = false; this.draw(); });
  }

  // ---------- the text of a unit ----------

  unitName(l, j) {
    const st = this.st;
    if (l === 0) {
      if (this.image) {
        const [h, w, c] = this.image;
        const px = Math.floor(j / c);
        return `pixel (${Math.floor(px / w)}, ${px % w})${c > 1 ? ` · channel ${j % c}` : ""}`;
      }
      return st.sizes[0] <= MAX_CIRCLES ? this.inputName(j) : `input ${j}`;
    }
    if (l === st.sizes.length - 1 && this.layout.outText) return `${st.names[l - 1]} · ${this.outputName(j, st.sizes[l])}`;
    return `${st.names[l - 1]} · unit ${j}`;
  }

  describe({ l, j }) {
    const st = this.st, d = this.lastDraw;
    let html = `<div class="m">${esc(this.unitName(l, j))}</div>`;
    if (d && d.acts) {
      const v = d.acts[l][j];
      html += `<div><b>${esc(num(v))}</b> <span class="m">${l === 0 ? "input" : esc(spoken(this.topo.layers[l - 1]) + " output")}</span></div>`;
    }
    const w = d && d.weights[l - 1];
    if (l > 0 && w && w.bias) html += `<div class="m">bias ${esc(num(w.bias[j]))}</div>`;
    if (l === 1 && this.image && w) html += `<div style="margin-top:6px"><img src="${this.template(j)}" width="84" height="84" style="image-rendering:pixelated;border-radius:4px;display:block"></div><div class="m">what this unit looks for: blue raises it, red lowers it</div>`;
    if (!this.pinned) html += `<div class="m" style="margin-top:3px">click to keep it highlighted</div>`;
    return html;
  }

  // The incoming weights of a first hidden unit as an image: the pattern it responds to.
  template(j) {
    const key = `${this.snapIndexKey}|${j}`;
    if (this.templateCache.has(key)) return this.templateCache.get(key);
    const w = this.lastDraw.weights[0];
    const [h, wd, c] = this.image;
    const cv = document.createElement("canvas");
    cv.width = wd; cv.height = h;
    const g = cv.getContext("2d");
    const img = g.createImageData(wd, h);
    let m = 1e-9;
    for (let i = 0; i < w.kernel.length; i++) m = Math.max(m, Math.abs(w.kernel[i][j]));
    for (let p = 0; p < h * wd; p++) {
      let s = 0;
      for (let ch = 0; ch < c; ch++) s += w.kernel[p * c + ch][j];
      const [r, gg, b] = diverging(clamp(s / c / m));
      img.data[4 * p] = r; img.data[4 * p + 1] = gg; img.data[4 * p + 2] = b; img.data[4 * p + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    const url = cv.toDataURL();
    if (this.templateCache.size > 400) this.templateCache.clear();
    this.templateCache.set(key, url);
    return url;
  }

  // ---------- drawing ----------

  draw() {
    const st = (this.st = this.structure());
    const g = sizeCanvas(this.canvas, (this.layout && this.layout.W) || widthOf(this.host, 320, 1100), (this.layout && this.layout.H) || 380);
    if (!st) {
      this.layout = null;
      g.fillStyle = INK3; g.textAlign = "center"; g.font = `13px ${FONT_FAMILY}`;
      g.fillText("Waiting for the first epoch…", this.canvas.clientWidth / 2, 180);
      return;
    }
    const key = JSON.stringify(st.sizes) + "|" + widthOf(this.host, 320, 1100);
    if (!this.layout || this.layoutKey !== key) {
      this.layout = this.computeLayout(st);
      this.layoutKey = key;
      this.mapCache = null;
    }
    const lay = this.layout;
    const gg = sizeCanvas(this.canvas, lay.W, lay.H);
    const weights = this.weights();
    const complete = weights.every(Boolean);
    const activations = this.mode === "activations" && st.activations && complete;
    this.modeButtons.forEach(b => b.classList.toggle("active", b.dataset.mode === (activations || (this.mode === "activations" && st.activations) ? "activations" : "weights")));
    this.snapIndexKey = this.snap ? `${this.snap.epoch}|${this.snap.layers.length}` : "none";

    const acts = activations ? forwardNetwork(weights, this.topo.layers, this.input) : null;
    this.lastDraw = { weights, acts };
    const focus = this.pinned || this.hoverUnit;

    this.drawEdges(gg, st, weights, acts, focus);
    this.drawUnits(gg, st, weights, acts, focus);
    this.drawLabels(gg, st, acts);
    if (lay.useMaps && complete) this.drawMaps(gg, st, weights, !!activations);

    this.sliders.forEach((c, i) => (c.value.textContent = num(+this.input[i].toFixed(3))));
    this.updateSampleText(st, acts);
    this.updateDetail(st, weights, acts);
    this.updateKey(st, !!activations, complete);
    const odd = weights.some(w => w && (w.kernel.some(r => !r.every(Number.isFinite)) || (w.bias && !w.bias.every(Number.isFinite))));
    this.$(".nv-warning").textContent = [this.unknown, odd ? "Some weights are NaN or infinite at this epoch: the units they leave without a value are gray." : ""].filter(Boolean).join(" ");
  }

  // The strongest connections, as lines: all of them when there are few, else the k
  // strongest into each unit. A focused unit draws its own on top and dims the rest.
  drawEdges(g, st, weights, acts, focus) {
    const lay = this.layout;
    const thick = Number(this.opts.thickness) > 0 ? Number(this.opts.thickness) : 3;
    const maxAbs = this.maxAbs() || 1;
    g.lineCap = "round";
    for (let l = 0; l < st.sizes.length - 1; l++) {
      const w = weights[l];
      const nIn = st.sizes[l], nOut = st.sizes[l + 1];
      const all = nIn * nOut <= 900;
      const inset = this.opts.edges === "border";
      if (!w) {
        if (!all) continue;
        g.strokeStyle = GRID; g.lineWidth = 0.6;
        g.beginPath();
        for (let i = 0; i < nIn; i++) for (let j = 0; j < nOut; j++) { const [x1, y1] = this.pos(l, i), [x2, y2] = this.pos(l + 1, j); g.moveTo(x1, y1); g.lineTo(x2, y2); }
        g.stroke();
        continue;
      }
      const sig = acts ? (i, j) => w.kernel[i][j] * acts[l][i] : (i, j) => w.kernel[i][j];
      let m = 1e-12;
      const pick = [];
      if (all) {
        for (let i = 0; i < nIn; i++) for (let j = 0; j < nOut; j++) { const s = sig(i, j); if (Number.isFinite(s)) m = Math.max(m, Math.abs(s)); pick.push([i, j, s]); }
      } else {
        const k = Math.max(1, Math.min(6, Math.floor(EDGE_BUDGET / nOut)));
        for (let j = 0; j < nOut; j++) {
          const top = [];
          for (let i = 0; i < nIn; i++) {
            const s = sig(i, j), a = Math.abs(s);
            if (!(a < Infinity)) continue;
            if (top.length < k) { top.push([i, j, s]); if (top.length === k) top.sort((p, q) => Math.abs(p[2]) - Math.abs(q[2])); }
            else if (a > Math.abs(top[0][2])) { top[0] = [i, j, s]; top.sort((p, q) => Math.abs(p[2]) - Math.abs(q[2])); }
          }
          for (const e of top) { m = Math.max(m, Math.abs(e[2])); pick.push(e); }
        }
      }
      const scale = acts ? m : Math.max(m, maxAbs * (all ? 1 : 0));
      const dim = focus ? 0.12 : 1;
      const r0 = lay.cols[l].kind === "circles" ? lay.cols[l].r : 0, r1 = lay.cols[l + 1].kind === "circles" ? lay.cols[l + 1].r : 0;
      const lines = pick.filter(e => Number.isFinite(e[2])).sort((p, q) => Math.abs(p[2]) - Math.abs(q[2]));
      for (const [i, j, s] of lines) {
        const t = s / scale;
        let [x1, y1] = this.pos(l, i), [x2, y2] = this.pos(l + 1, j);
        if (inset) [x1, y1, x2, y2] = endpoints(x1, y1, x2, y2, r0, r1, this.opts.shape === "square");
        g.strokeStyle = rgba(t >= 0 ? POSITIVE : NEGATIVE, dim * (all ? 0.15 + 0.85 * Math.min(1, Math.abs(t)) : 0.08 + 0.6 * Math.min(1, Math.abs(t))));
        g.lineWidth = all ? 0.4 + (thick - 0.4) * Math.min(1, Math.abs(t)) : 0.5 + 1.1 * Math.min(1, Math.abs(t));
        g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      }
      if (focus) this.drawFocusEdges(g, st, weights, l, sig, focus, scale, thick);
    }
  }

  drawFocusEdges(g, st, weights, l, sig, focus, scale, thick) {
    const nIn = st.sizes[l], nOut = st.sizes[l + 1];
    const lines = [];
    if (focus.l === l + 1) for (let i = 0; i < nIn; i++) lines.push([i, focus.j, sig(i, focus.j)]);
    else if (focus.l === l) for (let j = 0; j < nOut; j++) lines.push([focus.j, j, sig(focus.j, j)]);
    else return;
    const keep = lines.filter(e => Number.isFinite(e[2])).sort((p, q) => Math.abs(q[2]) - Math.abs(p[2])).slice(0, 40);
    const m = Math.max(1e-12, ...keep.map(e => Math.abs(e[2])));
    for (const [i, j, s] of keep.reverse()) {
      const t = s / m;
      const [x1, y1] = this.pos(l, i), [x2, y2] = this.pos(l + 1, j);
      g.strokeStyle = rgba(t >= 0 ? POSITIVE : NEGATIVE, 0.25 + 0.75 * Math.abs(t));
      g.lineWidth = 0.8 + (thick - 0.4) * Math.abs(t);
      g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
    }
  }

  drawUnits(g, st, weights, acts, focus) {
    const lay = this.layout;
    const maxAbs = this.maxAbs() || 1;
    const norm = acts ? acts.map((a, l) => {
      if (l === 0) return a.map((v, i) => v / Math.max(Math.abs(this.ranges[i][0]), Math.abs(this.ranges[i][1]), 1e-9));
      return normalize(st.activations[l - 1], a);
    }) : null;
    const chosenOut = acts ? this.chosen(acts) : new Set();

    lay.cols.forEach((c, l) => {
      const valueOf = j => {
        if (norm) return norm[l][j];
        const w = l > 0 ? weights[l - 1] : null;
        return w && w.bias ? w.bias[j] / maxAbs : null;
      };
      if (c.kind === "image") {
        this.drawImage(g, c);
      } else if (c.kind === "grid") {
        g.fillStyle = "#f4f4f6";
        g.fillRect(c.x0 - 1, c.y0 - 1, c.bw + 2, c.bh + 2);
        const gap = c.s >= 6 ? 1 : 0;
        for (let j = 0; j < c.n; j++) {
          const v = valueOf(j);
          const [x, y] = this.pos(l, j);
          g.fillStyle = v === null ? "#ececef" : Number.isNaN(v) ? ODD : divergingCss(clamp(v));
          g.fillRect(x - c.s / 2 + gap / 2, y - c.s / 2 + gap / 2, c.s - gap, c.s - gap);
        }
      } else {
        const square = this.opts.shape === "square";
        for (let j = 0; j < c.n; j++) {
          const v = valueOf(j);
          const [x, y] = this.pos(l, j);
          const t = v === null ? 0 : clamp(v);
          g.beginPath();
          if (square) roundRect(g, x - c.r, y - c.r, 2 * c.r, 2 * c.r, Math.min(4, c.r / 3)); else g.arc(x, y, c.r, 0, 2 * Math.PI);
          g.fillStyle = v === null ? "#f2f2f4" : Number.isNaN(t) ? ODD : divergingCss(t);
          g.fill();
          const won = l === lay.cols.length - 1 && chosenOut.has(j);
          const strong = acts && Math.abs(t) >= 0.5;
          g.lineWidth = won ? 2.5 : strong ? 2 : 1;
          g.strokeStyle = won ? INK : strong ? (t >= 0 ? "#0f4a96" : "#911c1d") : "#a9a9b0";
          g.stroke();
        }
      }
    });

    // The focused unit: a ring.
    if (focus) {
      const c = lay.cols[focus.l];
      const [x, y] = this.pos(focus.l, focus.j);
      const r = c.kind === "circles" ? c.r + 4 : c.kind === "grid" ? c.s / 2 + 3 : c.p / 2 + 3;
      g.lineWidth = 2; g.strokeStyle = INK;
      g.beginPath();
      if (c.kind === "circles" && this.opts.shape !== "square") g.arc(x, y, r, 0, 2 * Math.PI); else g.rect(x - r, y - r, 2 * r, 2 * r);
      g.stroke();
    }
  }

  drawImage(g, c) {
    const [lo, hi] = this.pixelRange;
    const off = document.createElement("canvas");
    off.width = c.w; off.height = c.h;
    const o = off.getContext("2d");
    const img = o.createImageData(c.w, c.h);
    for (let p = 0; p < c.w * c.h; p++) {
      for (let ch = 0; ch < 3; ch++) {
        const v = this.input[p * c.c + (c.c === 3 ? ch : 0)];
        const t = Math.max(0, Math.min(1, (v - lo) / ((hi - lo) || 1)));
        // Ink on paper: high values dark, as a digit is drawn.
        img.data[4 * p + ch] = c.c === 3 ? Math.round(t * 255) : Math.round(250 - t * 225);
      }
      img.data[4 * p + 3] = 255;
    }
    o.putImageData(img, 0, 0);
    g.save();
    g.imageSmoothingEnabled = false;
    g.drawImage(off, c.x0, c.y0, c.bw, c.bh);
    g.restore();
    g.strokeStyle = "#d4d4da"; g.lineWidth = 1;
    g.strokeRect(c.x0 - 0.5, c.y0 - 0.5, c.bw + 1, c.bh + 1);
  }

  drawLabels(g, st, acts) {
    const lay = this.layout;
    g.font = `12px ${FONT_FAMILY}`;
    g.textBaseline = "middle";
    // Input names.
    const c0 = lay.cols[0];
    if (c0.kind === "circles") {
      g.textAlign = "right"; g.fillStyle = INK2;
      lay.inNames.forEach((txt, j) => g.fillText(txt, c0.x - c0.r - 8, c0.ys[j]));
    }
    // Outputs: name, a bar of the value, the value.
    const L = lay.cols.length - 1, cl = lay.cols[L];
    const out = acts ? acts[L] : null;
    const chosen = out ? this.chosen(acts) : new Set();
    const label = this.sample !== null && this.labels ? this.labels[this.sample] : null;
    const correct = j => label !== null && (this.answers === "class" ? label === j : this.answers === "classes" && label.includes(j));
    if (cl.kind === "circles") {
      const bounded = st.activations && (BOUNDED_01.has(st.activations[L - 1]));
      const x0 = cl.x + cl.r + 10;
      const nameW = Math.max(...lay.outNames.map(s => g.measureText(s).width));
      lay.outNames.forEach((txt, j) => {
        const y = cl.ys[j];
        const won = chosen.has(j);
        g.textAlign = "left";
        g.font = `${won ? 600 : 400} 12px ${FONT_FAMILY}`;
        g.fillStyle = won ? INK : INK2;
        g.fillText(txt, x0, y);
        if (out) {
          const v = out[j];
          const bw = lay.outBar, bx = x0 + nameW + 8, vx = bx + (bw ? bw + 6 : 0);
          if (bw) {
            g.fillStyle = "#ececef"; roundRect(g, bx, y - 3, bw, 6, 3); g.fill();
            g.fillStyle = won ? POSITIVE : "#9dc8f7"; roundRect(g, bx, y - 3, Math.max(3, bw * Math.max(0, Math.min(1, v))), 6, 3); g.fill();
          }
          g.font = `${won ? 600 : 400} 11px ${FONT_FAMILY}`;
          g.fillStyle = won ? INK : INK2;
          g.fillText(bounded && Number.isFinite(v) ? `${(v * 100).toFixed(v >= 0.995 || v < 0.001 ? 0 : 1)}%` : num(+v.toFixed(3)), vx, y);
          if (correct(j)) {
            g.fillStyle = "#13782a"; g.font = `600 11px ${FONT_FAMILY}`;
            g.fillText(lay.outAnswer || "✓", vx + lay.valueW + 8, y);
          }
          if (label !== null && this.answers === "values" && lay.outAnswer) {
            g.fillStyle = INK2; g.font = FONT;
            g.fillText(`target ${num(+label[j].toFixed(3))}`, vx + lay.valueW + 8, y);
          }
        }
      });
    } else if (out) {
      // Many outputs: the five highest next to the grid.
      const order = out.map((v, j) => [v, j]).filter(([v]) => !Number.isNaN(v)).sort((a, b) => b[0] - a[0]).slice(0, 5);
      g.textAlign = "left";
      order.forEach(([v, j], k) => {
        const y = cl.y0 + 8 + k * 18;
        g.font = `${chosen.has(j) ? 600 : 400} 12px ${FONT_FAMILY}`;
        g.fillStyle = chosen.has(j) ? INK : INK2;
        g.fillText(`${this.outputName(j, out.length)}  ${num(+v.toFixed(3))}${correct(j) ? "  ✓" : this.answers === "values" && label !== null ? `  target ${num(+label[j].toFixed(3))}` : ""}`, cl.x0 + cl.bw + 12, y);
      });
    }

    // Activation glyphs above the hidden and output columns.
    if (lay.functions && st.activations) {
      st.activations.forEach((a, l) => {
        const c = lay.cols[l + 1];
        const x = c.x, room = c.x - lay.cols[l].x - 4;
        if (lay.functions === "plot" || lay.functions === "both") glyph(g, this.topo.layers[l], x, 6, room);
        if (lay.functions === "name" || lay.functions === "both") pill(g, a, x, lay.functions === "both" ? 38 : 6, room);
      });
    }

    // Footer: what each column is.
    g.font = `11px ${FONT_FAMILY}`;
    g.textAlign = "center"; g.textBaseline = "alphabetic"; g.fillStyle = INK3;
    // Shorter names when the columns are close: first without the activation (drawn
    // above), then the name alone, then in a smaller type, then only those there is room for.
    const short = [s => s, s => s.split(" · ").filter((_, k, all) => k === 0 || k === all.length - 1).join(" · "), s => s.split(" · ")[0]];
    const fits = texts => texts.every((t, l) => l === 0 ||
      lay.cols[l].x - lay.cols[l - 1].x >= (g.measureText(t).width + g.measureText(texts[l - 1]).width) / 2 + 8);
    let footers = short.map(f => lay.footers.map(f)).find(fits);
    if (!footers) {
      footers = lay.footers.map(short[2]);
      g.font = `9px ${FONT_FAMILY}`;
    }
    let end = -Infinity;
    lay.cols.forEach((c, l) => {
      const w = g.measureText(footers[l]).width;
      if (c.x - w / 2 < end + 3) return;
      g.fillText(footers[l], c.x, lay.H - 6);
      end = c.x + w / 2;
    });
  }

  // ---------- heatmaps (two-input networks) ----------

  computeMaps(st, weights) {
    const [a, b] = Array.isArray(this.opts.axes) ? this.opts.axes : [0, 1];
    const fixed = this.input.map((v, i) => (i === a || i === b ? null : v));
    const key = `${this.snapIndexKey}|${JSON.stringify(fixed)}`;
    if (this.mapCache && this.mapCache.key === key) return this.mapCache;
    const N = Math.max(8, Math.min(64, Number(this.opts.resolution) || 24));
    const [a0, a1] = this.ranges[a], [b0, b1] = this.ranges[b];
    const values = st.sizes.map(n => Array.from({ length: n }, () => new Float32Array(N * N)));
    const x = this.input.slice();
    for (let py = 0; py < N; py++) for (let px = 0; px < N; px++) {
      x[a] = a0 + ((px + 0.5) / N) * (a1 - a0);
      x[b] = b1 - ((py + 0.5) / N) * (b1 - b0);
      const acts = forwardNetwork(weights, this.topo.layers, x);
      for (let l = 0; l < acts.length; l++) for (let j = 0; j < acts[l].length; j++) values[l][j][py * N + px] = acts[l][j];
    }
    const images = values.map((layer, l) => layer.map((v, j) => {
      let s;
      if (l === 0) s = Math.max(Math.abs(this.ranges[j][0]), Math.abs(this.ranges[j][1]), 1e-9);
      else { const f = st.activations[l - 1]; s = BOUNDED_01.has(f) || BOUNDED_11.has(f) ? 1 : largest(v); }
      const cv = document.createElement("canvas");
      cv.width = cv.height = N;
      const c = cv.getContext("2d");
      const img = c.createImageData(N, N);
      for (let p = 0; p < N * N; p++) {
        const [r, gg, bb] = Number.isNaN(v[p]) ? [201, 201, 207] : diverging(clamp(v[p] / s));
        img.data[4 * p] = r; img.data[4 * p + 1] = gg; img.data[4 * p + 2] = bb; img.data[4 * p + 3] = 255;
      }
      c.putImageData(img, 0, 0);
      return cv;
    }));
    this.mapCache = { key, images, a, b };
    return this.mapCache;
  }

  drawMaps(g, st, weights, marker) {
    const maps = this.computeMaps(st, weights);
    const [a0, a1] = this.ranges[maps.a], [b0, b1] = this.ranges[maps.b];
    const fx = (this.input[maps.a] - a0) / ((a1 - a0) || 1), fy = (this.input[maps.b] - b0) / ((b1 - b0) || 1);
    const square = this.opts.shape === "square";
    this.layout.cols.forEach((c, l) => {
      if (c.kind !== "circles") return;
      for (let j = 0; j < c.n; j++) {
        const [x, y] = this.pos(l, j);
        g.save();
        g.beginPath();
        if (square) roundRect(g, x - c.r, y - c.r, 2 * c.r, 2 * c.r, Math.min(4, c.r / 3)); else g.arc(x, y, c.r, 0, 2 * Math.PI);
        g.clip();
        g.imageSmoothingEnabled = true;
        g.drawImage(maps.images[l][j], x - c.r, y - c.r, 2 * c.r, 2 * c.r);
        g.restore();
        g.beginPath();
        if (square) roundRect(g, x - c.r, y - c.r, 2 * c.r, 2 * c.r, Math.min(4, c.r / 3)); else g.arc(x, y, c.r, 0, 2 * Math.PI);
        g.lineWidth = 1; g.strokeStyle = "#8d8d95"; g.stroke();
        if (marker) {
          g.beginPath(); g.arc(x - c.r + fx * 2 * c.r, y + c.r - fy * 2 * c.r, Math.max(2, c.r * 0.14), 0, 2 * Math.PI);
          g.fillStyle = "white"; g.fill(); g.lineWidth = 1.2; g.strokeStyle = INK; g.stroke();
        }
      }
    });
  }

  // ---------- text around the canvas ----------

  updateSampleText(st, acts) {
    const which = this.$(".nv-which");
    if (!which) return;
    const n = this.samples.length;
    if (this.sample === null) { which.textContent = this.image ? "your drawing" : "your input"; return; }
    // Of a large set, some rows: which one this is, as Nx counts them.
    const rows = this.opts.rows;
    let text = `sample ${this.sample + 1} of ${n}` + (rows && this.opts.of > n ? ` (row ${rows[this.sample]} of inputs)` : "");
    if (this.labels && acts) {
      const label = this.labels[this.sample];
      if (this.answers === "values") {
        text += ` · target ${label.slice(0, 4).map(num).join(", ")}${label.length > 4 ? "…" : ""}`;
      } else {
        const names = this.classNames();
        const said = k => (names[k] === undefined ? String(k) : names[k]);
        const answer = Array.isArray(label) ? label.map(said).join(", ") || "none" : said(label);
        const odd = acts[acts.length - 1].some(Number.isNaN);
        text += ` · answer ${answer} · ${odd ? "the network gives no number" : this.right(this.sample, this.chosen(acts)) ? "right ✓" : "wrong ✗"}`;
      }
    }
    which.textContent = text;
  }

  updateDetail(st, weights, acts) {
    const box = this.$(".nv-detail");
    const u = this.pinned;
    if (!u) { box.innerHTML = ""; return; }
    const { l, j } = u;
    const rows = [];
    const value = acts ? acts[l][j] : null;
    rows.push(`<div class="tv-panel-title">${esc(this.unitName(l, j))}</div>`);
    if (value !== null) rows.push(`<div><b class="num">${esc(num(value))}</b> <span class="muted">${l === 0 ? "input" : esc(spoken(this.topo.layers[l - 1]))}</span></div>`);
    if (l === 1 && this.image && weights[0]) rows.push(`<img src="${this.template(j)}" width="112" height="112" style="image-rendering:pixelated;border-radius:6px;margin:6px 0;display:block"><div class="muted" style="font-size:11px">its weights: blue raises it, red lowers it</div>`);
    const list = (title, items) => items.length ? `<div class="nv-list"><div class="muted">${title}</div>${items.join("")}</div>` : "";
    const item = (name, v) => `<div class="nv-li"><i style="background:${v >= 0 ? POSITIVE : NEGATIVE}"></i><span>${esc(name)}</span><span class="num muted">${esc(num(+v.toFixed(4)))}</span></div>`;
    if (l > 0 && weights[l - 1] && !(l === 1 && this.image)) {
      const w = weights[l - 1];
      const incoming = Array.from({ length: st.sizes[l - 1] }, (_, i) => [i, acts ? w.kernel[i][j] * acts[l - 1][i] : w.kernel[i][j]])
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
      rows.push(list(acts ? "strongest signals in" : "largest weights in", incoming.map(([i, v]) => item(this.unitName(l - 1, i), v))));
    }
    if (l < st.sizes.length - 1 && weights[l]) {
      const w = weights[l];
      const out = Array.from({ length: st.sizes[l + 1] }, (_, k) => [k, w.kernel[j][k]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
      rows.push(list("its largest weights out", out.map(([k, v]) => item(this.unitName(l + 1, k), v))));
    }
    rows.push(`<button class="nv-unpin" style="margin-top:6px">Unpin</button>`);
    box.innerHTML = rows.join("");
    box.querySelector(".nv-unpin").onclick = () => { this.pinned = null; this.draw(); };
  }

  updateKey(st, activations, complete) {
    const key = this.$(".nv-key");
    const parts = [];
    if (activations) {
      parts.push(scaleKey(diverging, "−", "+", { diverging: true, label: "activation" }));
      parts.push(`<span><i class="line" style="background:${POSITIVE}"></i>signal pushes up</span><span><i class="line" style="background:${NEGATIVE}"></i>pushes down</span>`);
      parts.push(`<span>signal = weight × input; ${this.layout.cols.some(c => c.kind !== "circles") ? "the strongest into each unit are drawn" : "width = its size"}</span>`);
    } else {
      parts.push(`<span><i class="line" style="background:${POSITIVE}"></i>positive weight</span><span><i class="line" style="background:${NEGATIVE}"></i>negative weight</span>`);
      parts.push(`<span>${this.layout.cols.some(c => c.kind !== "circles") ? "the largest into each unit are drawn" : "width = |weight|"} · unit color = bias</span>`);
      if (this.mode === "activations" && st.activations && !complete) parts.push(`<span>activations show up with the first epoch</span>`);
    }
    if (this.layout.useMaps) {
      const [a, b] = Array.isArray(this.opts.axes) ? this.opts.axes : [0, 1];
      parts.push(`<span>inside each unit: its output over the plane of ${esc(this.inputName(a))} (→) and ${esc(this.inputName(b))} (↑)${activations ? "; the dot is the current input" : ""}</span>`);
    }
    key.innerHTML = parts.join("");
  }
}

// A context to measure text before a canvas exists.
const g0 = typeof document !== "undefined" ? document.createElement("canvas").getContext("2d") : { measureText: s => ({ width: String(s).length * 6.6 }), font: "" };

function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// Edge endpoints at the border of the circles (or squares) instead of their centers.
function endpoints(x1, y1, x2, y2, r1, r2, square) {
  const dx = x2 - x1, dy = y2 - y1, d = Math.hypot(dx, dy) || 1;
  const cx = dx / d, cy = dy / d;
  const k = r => (square ? r / Math.max(Math.abs(cx), Math.abs(cy), 1e-9) : r);
  return [x1 + cx * k(r1 + 0.5), y1 + cy * k(r1 + 0.5), x2 - cx * k(r2 + 0.5), y2 - cy * k(r2 + 0.5)];
}

// A small plot of the activation function above a column, in at most `room`.
function glyph(g, { activation: name, options }, cx, y, room) {
  const w = Math.max(16, Math.min(46, room)), h = 26, x0 = cx - w / 2, mid = y + h / 2;
  g.save();
  g.fillStyle = "#f7f7f9"; g.strokeStyle = "#e3e3e6"; g.lineWidth = 1;
  roundRect(g, x0, y, w, h, 6); g.fill(); g.stroke();
  g.strokeStyle = "#e6e6ea";
  g.beginPath(); g.moveTo(x0 + 3, mid); g.lineTo(x0 + w - 3, mid); g.moveTo(cx, y + 3); g.lineTo(cx, y + h - 3); g.stroke();
  g.strokeStyle = "#4a4a52"; g.fillStyle = "#4a4a52"; g.lineWidth = 1.6; g.lineJoin = "round";
  if (name === "softmax" || name === "log_softmax") {
    const k = w / 46;
    [0.15, 0.6, 0.25].forEach((p, i) => { const bh = p * (h - 6); roundRect(g, x0 + (12 + i * 9) * k, y + h - 3 - bh, 6 * k, bh, 1); g.fill(); });
  } else {
    const f = ACTIVATIONS[name] || ACTIVATIONS.linear;
    const zs = Array.from({ length: 41 }, (_, i) => -3 + (6 * i) / 40);
    const vs = zs.map(z => f(z, options || undefined));
    const m = Math.max(1e-9, ...vs.map(Math.abs));
    g.beginPath();
    zs.forEach((z, i) => { const px = cx + (z / 3) * (w / 2 - 4), py = mid - (vs[i] / m) * (h / 2 - 3); i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.stroke();
  }
  g.restore();
}

// The activation's name in a pill above a column, in at most `room`: in a smaller type,
// then cut.
function pill(g, name, cx, y, room) {
  g.save();
  g.font = `11px ${FONT_FAMILY}`;
  const h = 18;
  let w = Math.max(40, g.measureText(name).width + 16);
  if (w > room) {
    w = Math.max(16, room);
    if (g.measureText(name).width + 6 > w) g.font = `9px ${FONT_FAMILY}`;
    if (g.measureText(name).width + 4 > w) {
      let k = name.length;
      while (k > 1 && g.measureText(name.slice(0, k) + "…").width + 4 > w) k--;
      name = name.slice(0, k) + "…";
    }
  }
  g.fillStyle = "#f2f2f4"; g.strokeStyle = "#e3e3e6";
  roundRect(g, cx - w / 2, y, w, h, 9); g.fill(); g.stroke();
  g.fillStyle = INK2; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(name, cx, y + h / 2 + 0.5);
  g.restore();
}

export const NEURONS_CSS = `
  .nv-stage { position: relative; }
  .nv-canvas { touch-action: none; }
  .nv-under { display: flex; gap: 18px; align-items: flex-start; flex-wrap: wrap; margin-top: 4px; }
  .nv-inputs { flex: 1; min-width: 300px; }
  .nv-detail { min-width: 200px; max-width: 300px; font-size: 12px; }
  .nv-detail:empty { display: none; }
  .nv-sliders { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 4px 18px; margin-top: 4px; }
  .nv-slider { display: grid; grid-template-columns: minmax(40px, max-content) 1fr 48px; align-items: center; gap: 8px; font-size: 12px; color: ${INK2}; }
  .nv-slider .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 120px; }
  .nv-slider .v { text-align: right; color: ${INK}; }
  .nv-which { min-width: 150px; color: ${INK2}; font-size: 12px; }
  .nv-list { margin-top: 8px; }
  .nv-li { display: grid; grid-template-columns: 10px 1fr auto; gap: 6px; align-items: center; padding: 1px 0; }
  .nv-li i { width: 10px; height: 2px; border-radius: 1px; display: inline-block; }
  .nv-note { font-size: 12px; }
  .nv-draw button[aria-pressed="true"] { color: white; }
`;
