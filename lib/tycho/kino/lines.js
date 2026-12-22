// The curves of one training (Tycho.Kino.Curves) or of several (Tycho.Kino.Compare), from
// what Tycho.Kino.Lines tells: a chart per metric, by step, by epoch or by time.
import { mount, esc, num, odd, sizeCanvas, scale, axes, niceTicks, tooltip, rgba, seriesColor, LEVEL, INK2, INK3, SURFACE, FONT } from "./ui.js";
import { smooth } from "./chart.js";

// A run's color by its place: the eight hues, then the same eight halfway to white.
const LIGHTER = ["#92bef0", "#fab898", "#80dcca", "#f8d280", "#f6bfd6", "#80c48b", "#b4a6f0", "#f6a2a3"];
const colorOf = i => (i < 8 ? seriesColor(i) : i < 16 ? LIGHTER[i - 8] : "#555555");

const FIRST = ["loss", "accuracy"];
const HEIGHT = 230;

export function panel(ctx, payload, { title, several, below = null, drawn = () => {} }) {
  const $ = mount(ctx, `
    <style>
      .tl [hidden] { display: none !important; }
      .tl-charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(400px, 100%), 1fr)); gap: 14px 22px; }
      .tl-chart { min-width: 0; display: flex; flex-direction: column; }
      .tl-name { flex: 1; display: flex; align-items: baseline; align-content: flex-start; flex-wrap: wrap; gap: 2px 10px; font-size: 12px; color: var(--ink2); font-variant-numeric: tabular-nums; min-height: 19px; }
      .tl-name b { font-weight: 600; font-size: 13px; color: var(--ink); }
      .tl-name .lost { color: #b42318; font-weight: 600; }
      .tl-plot { position: relative; }
      .tl-plot canvas { cursor: crosshair; touch-action: pan-y; }
      .tl-rule, .tl-drag { position: absolute; pointer-events: none; }
      .tl-rule { width: 1px; background: rgba(0,0,0,.18); }
      .tl-drag { background: ${rgba("#257de0", 0.14)}; border: 0 solid var(--accent); border-width: 0 1px; }
      .tl-smooth input { width: 90px; }
      .tl-smooth output { min-width: 28px; font-variant-numeric: tabular-nums; }
      .tl-marks { font-size: 12px; color: var(--ink2); margin-top: 6px; display: grid; gap: 1px; }
      .tl-marks i { font-style: normal; display: inline-block; width: 14px; text-align: center; }
      .tl-marks .over { opacity: .6; }
    </style>
    <div class="tl">
      <div class="tv-head">
        <span class="tv-title">${esc(title)}</span><span class="tv-sub"></span><span class="tv-spacer"></span>
        <button class="tl-all" hidden>Reset zoom</button>
        <span class="tv-seg tl-by"><button data-by="step">step</button><button data-by="epoch">epoch</button><button data-by="time">time</button></span>
        <label class="tl-smooth tv-sub">smoothing <input type="range" min="0" max="0.99" step="0.01"> <output></output></label>
        <label><input type="checkbox" class="tl-log"> log scale</label>
      </div>
      <div class="tv-empty tl-none">Waiting for a training to start.</div>
      <div class="tl-charts"></div>
      <div class="tv-key"></div>
      <div class="tl-marks"></div>
      <div class="tl-notes"></div>
      <div class="tl-below"></div>
    </div>`);
  if (below) $(".tl-below").append(below);

  // key => {about what is said of it, lines: "kind metric" => points}
  const runs = new Map(), gone = new Set(), seen = new Set(), charts = new Map(), off = new Set();
  let by = payload.by, log = false, zoom = null, solo = null, notes = [];
  let alpha = payload.smoothing;
  $(".tl-smooth input").value = alpha;

  // ---------- what it is told ----------

  // Every message once: in the first seconds of a page each comes by two ways.
  function told(msg) {
    if (msg.n <= payload.n || seen.has(msg.n)) return false;
    seen.add(msg.n);
    if (seen.size > 2000) seen.delete(seen.values().next().value);
    take(msg);
    return true;
  }

  function take(msg) {
    for (const key of msg.gone) { runs.delete(key); gone.add(key); }
    for (const about of msg.runs) {
      if (gone.has(about.key)) continue;
      const run = runs.get(about.key);
      if (!run) runs.set(about.key, { about, n: msg.n, lines: new Map() });
      else if (msg.n >= run.n) { run.about = about; run.n = msg.n; }
    }
    for (const { run: key, kind, metric, points, whole } of msg.points) {
      const run = runs.get(key);
      if (!run) continue;
      const id = `${kind} ${metric}`;
      if (whole || !run.lines.has(id)) run.lines.set(id, points.slice());
      else for (const p of points) add(run.lines.get(id), p, kind !== "step");
    }
    if (msg.notes) notes = msg.notes;
  }

  // In the order of the steps. The end of an epoch told again takes the place of the first.
  function add(list, p, once) {
    let i = list.length;
    while (i > 0 && list[i - 1][0] > p[0]) i--;
    if (once && i > 0 && list[i - 1][0] === p[0]) list[i - 1] = p;
    else list.splice(i, 0, p);
  }

  // ---------- where a point goes ----------

  const line = (run, kind, metric) => run.lines.get(`${kind} ${metric}`) || [];
  const stepless = run => run.about.step == null;
  const axis = () => by || ([...runs.values()].some(r => !stepless(r)) || !runs.size ? "step" : "epoch");

  // The epoch that a step is in, as a fraction, by where the epochs ended: 2.5 is halfway
  // through the third. null before the first one ends.
  function epochAt(run, step) {
    const ends = line(run, "ends", "").filter(e => e[1] != null);
    if (!ends.length || step == null) return null;
    let k = 0;
    while (k < ends.length - 1 && ends[k][1] < step) k++;
    const [epoch, end] = ends[k];
    // The length of an epoch: from the end before to this one, or as those around it.
    const [e0, s0] = k > 0 ? ends[k - 1] : epoch === 1 ? [0, 0]
      : ends.length > 1 ? [epoch - 1, end - (ends[1][1] - end) / (ends[1][0] - epoch)] : [epoch - 1, end - end / epoch];
    return end > s0 ? epoch + ((step - end) * (epoch - e0)) / (end - s0) : epoch;
  }

  // The points [x, y] of a metric of a run, and whether they are of its steps.
  function points(run, metric, view) {
    const steps = line(run, "step", metric), epochs = line(run, "epoch", metric);
    if (view === "epoch") {
      if (epochs.length) return { list: epochs.map(p => [p[0], p[3]]), steps: false };
      return { list: steps.map(p => [epochAt(run, p[0]), p[2]]).filter(p => p[0] !== null), steps: true };
    }
    if (steps.length) return { list: steps.map(p => [view === "time" ? p[1] / 1000 : p[0], p[2]]), steps: true };
    return { list: epochs.map(p => [view === "time" ? p[2] / 1000 : p[1] ?? p[0], p[3]]), steps: false };
  }

  // Where something that happened, or the best of a metric, goes.
  function place(run, m, view) {
    if (view === "time") return m.t / 1000;
    if (view === "epoch") return m.epoch_end ? m.epoch : epochAt(run, m.step) ?? m.epoch;
    return m.step ?? m.epoch;
  }

  const metrics = () => {
    if (payload.metrics) return payload.metrics;
    const names = new Set();
    for (const run of runs.values()) for (const id of run.lines.keys()) if (!id.startsWith("ends")) names.add(id.slice(id.indexOf(" ") + 1).replace(/^validation_/, ""));
    const rank = m => (FIRST.includes(m) ? FIRST.indexOf(m) : /loss/.test(m) ? 2 : 3);
    return [...names].sort((a, b) => rank(a) - rank(b) || a.localeCompare(b));
  };

  // In the order the runs came.
  const listed = () => [...runs.values()].sort((a, b) => a.about.color - b.about.color || a.about.key - b.about.key);

  // ---------- drawing ----------

  let later = null;
  // A timer and not an animation frame: a page out of sight gets none.
  const redraw = () => { later ||= setTimeout(() => { later = null; draw(); }, 50); };

  function draw() {
    const view = axis(), names = metrics(), all = listed();
    $(".tl-none").hidden = all.length > 0;
    $(".tl-charts").hidden = !several && !all.length;
    ctx.root.querySelectorAll(".tl-by button").forEach(b => b.setAttribute("aria-pressed", b.dataset.by === view));
    $(".tl-by [data-by=step]").disabled = all.length > 0 && all.every(stepless);
    $(".tl-all").hidden = !zoom;

    if (!several && all.length) {
      const a = all[0].about;
      $(".tv-sub").textContent = [a.name, a.epoch != null ? `epoch ${a.epoch}` : a.step != null ? `step ${a.step}` : "", a.status === "training" ? "" : a.status].filter(Boolean).join(" · ");
    }

    for (const [m, c] of charts) if (!names.includes(m)) { c.el.remove(); charts.delete(m); }
    names.forEach((m, i) => {
      const c = charts.get(m) || chart(m);
      const host = $(".tl-charts");
      if (host.children[i] !== c.el) host.insertBefore(c.el, host.children[i] || null);
    });

    // The runs that come later over those before, and the one picked over all.
    const shown = all.filter(r => !off.has(r.about.name)).sort((a, b) => (a.about.name === solo) - (b.about.name === solo));
    const drawnLines = new Map(names.map(m => [m, series(shown, m, view)]));
    // One axis for all the charts: the same step is at the same place in each.
    let x0 = Infinity, x1 = -Infinity;
    for (const list of drawnLines.values()) for (const s of list) if (s.points.length) { x0 = Math.min(x0, s.points[0][0]); x1 = Math.max(x1, s.points[s.points.length - 1][0]); }
    // And room for what happened after the last point: a loss that became NaN has none there.
    if (x1 >= x0) for (const run of shown) for (const m of run.about.marks) x1 = Math.max(x1, place(run, m, view) ?? x1);
    const domain = zoom || (x1 >= x0 ? (x1 > x0 ? [x0, x1] : [x0 - 0.5, x1 + 0.5]) : null);
    for (const m of names) plot(charts.get(m), drawnLines.get(m), shown, view, domain);

    const smoothable = [...drawnLines.values()].flat().some(s => s.steps && !s.val);
    $(".tl-smooth input").disabled = all.length > 0 && !smoothable;
    $(".tl-smooth output").textContent = alpha.toFixed(2);
    legend([...drawnLines.values()].flat());
    happened(shown, view);
    const said = notes.map(t => `<div class="tv-caption">${esc(t)}</div>`).join("");
    if ($(".tl-notes").innerHTML !== said) $(".tl-notes").innerHTML = said;
    drawn(api);
  }

  function series(shown, metric, view) {
    const out = [];
    for (const run of shown) for (const val of [false, true]) {
      const name = val ? `validation_${metric}` : metric;
      const p = points(run, name, view);
      if (!p.list.length) continue;
      const a = run.about;
      out.push({
        run, val, name, steps: p.steps, raw: p.list,
        points: p.steps && !val && alpha > 0 ? smooth(p.list, alpha, log) : p.list,
        color: several ? colorOf(a.color) : seriesColor(val ? 1 : 0),
        dashed: several && val,
        dim: solo !== null && a.name !== solo,
        label: several ? `${a.name}${val ? " (validation)" : ""}` : val ? "validation" : "training",
        best: val && a.best[name] ? { ...a.best[name], epoch_end: true } : null,
      });
    }
    return out;
  }

  function chart(metric) {
    const el = document.createElement("div");
    el.className = "tl-chart";
    el.innerHTML = `<div class="tl-name"></div><div class="tl-plot"><canvas></canvas><div class="tl-rule" hidden></div><div class="tl-drag" hidden></div></div>`;
    $(".tl-charts").append(el);
    const c = { metric, el, canvas: el.querySelector("canvas"), tip: tooltip(el.querySelector(".tl-plot")), geo: null };
    charts.set(metric, c);
    pointer(c);
    return c;
  }

  function plot(c, list, shown, view, domain) {
    const W = Math.max(280, Math.floor(c.el.clientWidth || 640)), H = HEIGHT;
    const g = sizeCanvas(c.canvas, W, H);
    c.geo = null;
    head(c, list, shown);

    const unit = view === "time" && domain ? (domain[1] >= 7200 ? ["h", 3600] : domain[1] >= 180 ? ["min", 60] : ["s", 1]) : null;
    const inside = domain ? list.flatMap(s => s.points.concat(s.points === s.raw ? [] : s.raw).filter(([x]) => x >= domain[0] && x <= domain[1])) : [];
    if (!inside.length) {
      g.fillStyle = INK3; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(empty(c, list, shown, view), W / 2, H / 2);
      return;
    }

    let y0 = Infinity, y1 = -Infinity;
    for (const [, v] of inside) { if (v < y0) y0 = v; if (v > y1) y1 = v; }
    const logged = log && y0 > 0;
    // The strip over the plot is for what happened.
    const box = { l: 40, r: W - 16, t: 14, b: H - 36 };
    const Y = scale(y0, y1, box.b, box.t, { log: logged, tight: true, n: 5 });
    box.l = Math.max(34, ...Y.ticks.map(t => g.measureText(Y.format(t)).width + 14));

    const div = unit ? unit[1] : 1, whole = view !== "time";
    const X = scale(domain[0], domain[1], box.l, box.r, { nice: false });
    X.ticks = niceTicks(domain[0] / div, domain[1] / div, Math.max(2, Math.round((box.r - box.l) / 75))).filter(t => !whole || Number.isInteger(t)).map(t => t * div);
    X.format = t => num(+(t / div).toPrecision(10));
    const odds = shown.filter(stepless);
    const xLabel = view === "time" ? `time (${unit[0]})` : view === "epoch" || odds.length === shown.length ? "epoch"
      : odds.length ? clipped(g, `step (epoch: ${odds.map(r => r.about.name).join(", ")})`, box.r - box.l) : "step";
    axes(g, box, { x: X, y: Y, xLabel });

    g.save();
    // Room for the dots at both ends, but in a zoom, where the lines go on past them.
    const room = zoom ? 0 : 7;
    g.beginPath(); g.rect(box.l - room, box.t - 7, box.r - box.l + 2 * room, box.b - box.t + 14); g.clip();
    g.lineJoin = "round"; g.lineCap = "round";
    const geo = { X: X.scale, Y: Y.scale, box, view, div, list, invert: px => domain[0] + ((px - box.l) / (box.r - box.l)) * (domain[1] - domain[0]), marks: [] };

    // The best epoch of the validation, when there is one training.
    if (!several) for (const s of list) if (s.best) {
      const x = X.scale(place(s.run, s.best, view));
      g.strokeStyle = "#9a9aa0"; g.lineWidth = 1; g.setLineDash([4, 4]);
      g.beginPath(); g.moveTo(x, box.t); g.lineTo(x, box.b); g.stroke(); g.setLineDash([]);
    }

    for (const s of list) if (s.points !== s.raw) stroke(g, geo, s, s.raw, 1, s.dim ? 0.05 : 0.24, logged);
    for (const s of list) {
      const a = s.dim ? 0.15 : 1;
      stroke(g, geo, s, s.points, 2, a, logged);
      dots(g, geo, s, a, logged, list.length <= 8);
    }
    g.restore();
    marks(g, geo, shown, view, domain);
    c.geo = geo;
  }

  const drawable = (v, logged) => !logged || v > 0;

  function stroke(g, geo, s, pts, width, a, logged) {
    g.strokeStyle = s.color; g.lineWidth = width; g.globalAlpha = a;
    g.setLineDash(s.dashed ? [5, 4] : []);
    g.beginPath();
    let on = false;
    for (const [x, v] of pts) {
      if (!drawable(v, logged)) continue;
      if (on) g.lineTo(geo.X(x), geo.Y(v)); else { g.moveTo(geo.X(x), geo.Y(v)); on = true; }
    }
    g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
  }

  // A dot at each measurement when they can be told apart and the lines are few, always one at the end; a ring on
  // the best of the validation.
  function dots(g, geo, s, a, logged, few) {
    const pts = s.points.filter(([x, v]) => drawable(v, logged) && geo.X(x) >= geo.box.l - 1 && geo.X(x) <= geo.box.r + 1);
    if (!pts.length) return;
    const apart = pts.length > 1 ? (geo.X(pts[pts.length - 1][0]) - geo.X(pts[0][0])) / (pts.length - 1) : 99;
    g.globalAlpha = a; g.fillStyle = s.color;
    for (const [x, v] of few && apart >= 9 ? pts : pts.slice(-1)) {
      g.beginPath(); g.arc(geo.X(x), geo.Y(v), 3, 0, 2 * Math.PI);
      g.lineWidth = 2; g.strokeStyle = SURFACE; g.stroke(); g.fill();
    }
    if (s.best && drawable(s.best.value, logged)) {
      g.beginPath(); g.arc(geo.X(place(s.run, s.best, geo.view)), geo.Y(s.best.value), 5, 0, 2 * Math.PI);
      g.fillStyle = SURFACE; g.fill(); g.lineWidth = 2; g.strokeStyle = s.color; g.stroke();
    }
    g.globalAlpha = 1;
  }

  const inkOf = (run, m) => (several ? colorOf(run.about.color) : m.kind === "alert" ? LEVEL[m.level].color : INK2);

  const where = (m, view) => (view === "step" && m.step != null ? `step ${m.step}` : m.epoch != null ? `epoch ${m.epoch}` : `step ${m.step}`);

  // "Overfitting (3 times since epoch 4, passed)"
  function inWords(m, view) {
    const more = [m.times > 1 ? `${m.times} times since ${where(m.first, view)}` : "", m.over ? "passed" : ""].filter(Boolean);
    return m.text + (more.length ? ` (${more.join(", ")})` : "");
  }

  // What happened, over the plot: a diamond for a change, a triangle for an alert, hollow
  // when it went away.
  function marks(g, geo, shown, view, domain) {
    for (const run of shown) for (const m of run.about.marks) {
      const at = place(run, m, view);
      if (at == null || at < domain[0] || at > domain[1]) continue;
      const x = geo.X(at), y = 7, color = inkOf(run, m);
      g.globalAlpha = solo !== null && run.about.name !== solo ? 0.15 : 1;
      g.fillStyle = m.over ? SURFACE : color; g.strokeStyle = color; g.lineWidth = 1.5;
      g.beginPath();
      if (m.kind === "alert") { g.moveTo(x, y - 4); g.lineTo(x + 4.5, y + 4); g.lineTo(x - 4.5, y + 4); }
      else { g.moveTo(x, y - 4.5); g.lineTo(x + 4.5, y); g.lineTo(x, y + 4.5); g.lineTo(x - 4.5, y); }
      g.closePath(); g.fill(); g.stroke();
      if (!several) {
        g.globalAlpha = m.over ? 0.18 : 0.4; g.lineWidth = 1;
        g.beginPath(); g.moveTo(x, geo.box.t); g.lineTo(x, geo.box.b); g.stroke();
      }
      g.globalAlpha = 1;
      geo.marks.push({ x, text: `${several ? `${run.about.name}: ` : ""}${inWords(m, view)}` });
    }
  }

  function clipped(g, text, width) {
    g.font = FONT;
    if (g.measureText(text).width <= width) return text;
    while (text.length > 5 && g.measureText(`${text}…`).width > width) text = text.slice(0, -1);
    return `${text}…`;
  }

  function empty(c, list, shown, view) {
    if (list.length) return "Nothing in this range.";
    if (!runs.size) return "Waiting for a training to start.";
    if (!shown.length) return "No run is picked.";
    if (view === "epoch" && shown.some(r => line(r, "step", c.metric).length)) return "The first epoch has not ended yet.";
    return `No ${c.metric} yet.`;
  }

  // Over each chart: the metric and, of one training, where it is and its best epoch.
  function head(c, list, shown) {
    const parts = [`<b>${esc(c.metric)}</b>`];
    if (!several && shown.length) {
      const a = shown[0].about, value = v => (typeof v === "string" ? `<span class="lost">${esc(odd(v))}</span>` : num(v));
      const val = `validation_${c.metric}`;
      if (a.last[c.metric] !== undefined) parts.push(`<span>${value(a.last[c.metric])}</span>`);
      if (a.last[val] !== undefined) parts.push(`<span>validation ${value(a.last[val])}</span>`);
      if (a.labels[c.metric]) parts.push(`<span>${esc(a.labels[c.metric])}</span>`);
    }
    if (log && list.some(s => s.points.some(([, v]) => v <= 0))) parts.push(`<span class="faint">not in log scale: it has values at or below 0</span>`);
    const html = parts.join("");
    if (c.head !== html) c.el.querySelector(".tl-name").innerHTML = c.head = html;
  }

  function legend(list) {
    const val = list.some(s => s.val), raw = list.some(s => s.points !== s.raw), items = [];
    if (several) {
      if (val) items.push(`<span><i class="line" style="background:${INK2}"></i>training</span><span><i class="dash" style="border-color:${INK2}"></i>validation, a ring on its best</span>`);
    } else if (val) {
      items.push(`<span><i class="line" style="background:${seriesColor(0)}"></i>training</span><span><i class="line" style="background:${seriesColor(1)}"></i>validation, a ring on its best</span>`);
    }
    if (raw) items.push(`<span class="faint">faint: before smoothing</span>`);
    const html = items.join("");
    if ($(".tv-key").dataset.html !== html) { $(".tv-key").dataset.html = html; $(".tv-key").innerHTML = html; }
  }

  // What is marked over the charts, in words: the latest six.
  function happened(shown, view) {
    const all = shown.flatMap(run => run.about.marks.map(m => ({ run, m }))).sort((a, b) => a.m.t - b.m.t);
    const html = (all.length > 6 ? `<div class="faint">${all.length - 6} before these</div>` : "") + all.slice(-6).map(({ run, m }) =>
      `<div class="${m.over ? "over" : ""}"><i style="color:${inkOf(run, m)}">${m.kind === "alert" ? (m.over ? "△" : "▲") : "◆"}</i> ${several ? `${esc(run.about.name)}, ` : ""}${where(m, view)}: ${esc(inWords(m, view))}</div>`).join("");
    if ($(".tl-marks").dataset.html !== html) { $(".tl-marks").dataset.html = html; $(".tl-marks").innerHTML = html; }
  }

  // ---------- the pointer ----------

  // The point of a line nearest to x.
  function nearest(pts, x) {
    let a = 0, b = pts.length - 1;
    while (b - a > 1) { const m = (a + b) >> 1; if (pts[m][0] < x) a = m; else b = m; }
    return Math.abs(pts[a][0] - x) <= Math.abs(pts[b][0] - x) ? a : b;
  }

  // What is under the pointer: the nearest measurement of any line, and what each has there.
  function under(geo, mx) {
    const at = geo.invert(mx), found = [];
    for (const s of geo.list) {
      const i = nearest(s.points, at);
      found.push({ s, i, x: geo.X(s.points[i][0]) });
    }
    const closest = found.reduce((m, f) => (!m || Math.abs(f.x - mx) < Math.abs(m.x - mx) ? f : m), null);
    if (!closest || Math.abs(closest.x - mx) > 40) return null;
    // A line whose nearest point is far from there had ended, or had not started.
    return { x: closest.x, at: closest.s.points[closest.i][0], rows: found.filter(f => Math.abs(f.x - closest.x) <= 14) };
  }

  function pointer(c) {
    const rule = c.el.querySelector(".tl-rule"), drag = c.el.querySelector(".tl-drag"), canvas = c.canvas;
    let from = null;
    const hide = () => { c.tip.hide(); rule.hidden = true; };
    const inBox = x => Math.max(c.geo.box.l, Math.min(c.geo.box.r, x));

    canvas.addEventListener("pointerdown", e => {
      if (!c.geo || e.button) return;
      from = inBox(e.offsetX);
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", e => {
      const geo = c.geo;
      if (!geo) return hide();
      if (from !== null && Math.abs(e.offsetX - from) > 5) {
        const to = inBox(e.offsetX);
        hide();
        drag.hidden = false;
        drag.style.left = `${Math.min(from, to)}px`; drag.style.width = `${Math.abs(to - from)}px`;
        drag.style.top = `${geo.box.t}px`; drag.style.height = `${geo.box.b - geo.box.t}px`;
        return;
      }
      const u = under(geo, e.offsetX);
      if (!u) return hide();
      rule.hidden = false;
      rule.style.left = `${Math.round(u.x)}px`; rule.style.top = `${geo.box.t}px`; rule.style.height = `${geo.box.b - geo.box.t}px`;
      const rows = u.rows.filter(r => !r.s.dim).map(({ s, i }) => ({ v: s.points[i][1], raw: s.raw[i][1], x: s.points[i][0], s })).sort((a, b) => b.v - a.v);
      const where = geo.view === "time" ? `${num(+(u.at / geo.div).toPrecision(4))} ${geo.div === 3600 ? "h" : geo.div === 60 ? "min" : "s"}` : `${geo.view} ${num(+u.at.toFixed(geo.view === "epoch" ? 2 : 0))}`;
      c.tip.show(`<div class="m">${where}</div>` +
        rows.slice(0, 12).map(({ v, raw, x, s }) => `<div><span class="k" style="${s.dashed ? `background:none;height:0;border-top:2px dashed ${s.color}` : `background:${s.color}`}"></span><b>${num(v)}</b>${s.points !== s.raw ? ` <span class="m">(${num(raw)})</span>` : ""} <span class="m">${esc(s.label)}${geo.view === "step" && x !== u.at ? `, at ${num(x)}` : ""}</span></div>`).join("") +
        (rows.length > 12 ? `<div class="m">and ${rows.length - 12} more</div>` : "") +
        geo.marks.filter(m => Math.abs(m.x - e.offsetX) <= 6).map(m => `<div>${esc(m.text)}</div>`).join(""), u.x, e.offsetY);
    });
    canvas.addEventListener("pointerup", e => {
      const geo = c.geo, start = from;
      from = null;
      drag.hidden = true;
      if (!geo || start === null) return;
      const to = inBox(e.offsetX);
      if (Math.abs(to - start) > 5) {
        zoom = [geo.invert(Math.min(start, to)), geo.invert(Math.max(start, to))];
        draw();
      } else if (several) {
        // A click on a line picks its run out.
        let best = null;
        for (const { s, i } of under(geo, e.offsetX)?.rows || []) {
          const d = Math.abs(geo.Y(s.points[i][1]) - e.offsetY);
          if (d < 10 && (!best || d < best.d)) best = { d, name: s.run.about.name };
        }
        if (best) api.pick(best.name);
      }
    });
    canvas.addEventListener("pointercancel", () => { from = null; drag.hidden = true; hide(); });
    canvas.addEventListener("pointerleave", () => { if (from === null) hide(); });
    canvas.addEventListener("dblclick", () => { zoom = null; draw(); });
  }

  // ---------- the controls ----------

  const api = {
    runs: () => listed().map(r => r.about),
    metrics, off,
    solo: () => solo,
    color: about => colorOf(about.color),
    pick(name) { solo = solo === name ? null : name; draw(); },
    show(name, on) { if (on) off.delete(name); else off.add(name); if (!on && solo === name) solo = null; draw(); },
  };

  $(".tl-by").addEventListener("click", e => {
    const to = e.target.dataset.by;
    if (!to || to === axis()) return;
    by = to; zoom = null;
    draw();
  });
  $(".tl-smooth input").addEventListener("input", e => { alpha = Number(e.target.value); draw(); });
  $(".tl-log").addEventListener("change", e => { log = e.target.checked; draw(); });
  $(".tl-all").addEventListener("click", () => { zoom = null; draw(); });
  // First what there was: the messages that came while the page opened are handed over by
  // handleEvent itself, and go on from it.
  take(payload);
  ctx.handleEvent("new", msg => { if (told(msg)) redraw(); });
  draw();
  let width = $(".tl").clientWidth;
  new ResizeObserver(() => { const w = $(".tl")?.clientWidth; if (w && w !== width) { width = w; redraw(); } }).observe(ctx.root);
  return api;
}
