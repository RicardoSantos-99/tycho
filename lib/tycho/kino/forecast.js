// Widget for Tycho.Kino.Forecast: how the error of a forecast grows with the steps ahead and
// falls with the epochs, against the answers that need no model; the forecasts of one step
// ahead over the actual values; and one forecast with what was known when it was made.
import { esc, mount, note, num, key, player, sizeCanvas, widthOf, axes, scale, tooltip, epochName, SERIES, INK, INK2, INK3, ACCENT, FONT } from "./ui.js";
import { put, pushThinned } from "./history.js";
import { lineChart, hover } from "./chart.js";

const MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(" ");
const DAYS = "Sun Mon Tue Wed Thu Fri Sat".split(" ");
const two = v => String(v).padStart(2, "0");

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .fo-two { display: flex; flex-wrap: wrap; gap: 14px 24px; margin-top: 10px; }
      .fo-cell { position: relative; }
      .fo-part { margin-top: 16px; }
      .fo-part .tv-head { margin-bottom: 2px; }
      .fo-part input[type=range] { width: 170px; }
      .fo-over { touch-action: pan-y; }
    </style>
    <div class="fo">
      <div class="tv-error"></div>
      <div class="muted left" style="font-size:12px"></div>
      <div class="tv-head"><span class="tv-title"></span><span class="tv-sub about"></span></div>
      <div class="tv-time"><button class="play"></button><input type="range" class="epochs" min="0" max="0" value="0" aria-label="Epoch"><span class="tv-sub epoch"></span></div>
      <div class="tv-stats"></div>
      <div class="findings"></div>
      <div class="fo-two">
        <div class="fo-cell by-step"><div class="tv-panel-title">Mean absolute error by step ahead</div><canvas></canvas><div class="tv-tip" hidden></div></div>
        <div class="fo-cell by-epoch"><div class="tv-panel-title">Mean absolute error by epoch</div><canvas></canvas><div class="tv-tip" hidden></div></div>
      </div>
      <div class="tv-key names"></div>
      <div class="fo-part over">
        <div class="tv-head"><span class="tv-title">Predicted and actual</span>
          <span class="ahead"><input type="range" class="step" min="1" max="${data.steps}" value="1" aria-label="Steps ahead"> <span class="tv-sub said"></span></span>
          <span class="tv-spacer"></span>
          <label class="with"><input type="checkbox"><span></span></label>
          <button class="all" style="display:none">Show all</button></div>
        <div class="fo-cell"><canvas class="fo-over"></canvas></div>
        <div class="tv-caption"></div>
      </div>
      <div class="fo-part one">
        <div class="tv-head"><span class="tv-title">One forecast</span><span class="tv-sub when"></span><span class="tv-spacer"></span>
          <button class="earlier">Earlier</button><button class="later">Later</button><button class="worst">Largest error</button></div>
        <div class="fo-cell"><canvas></canvas></div>
      </div>
    </div>`);

  const H = data.steps, R = data.drawn;
  const floats = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
  const truth = floats(data.truth), past = floats(data.past);
  // An answer without a model keeps its color, whichever is the best.
  const others = data.against.map((a, k) => ({ ...a, rows: floats(a.rows), color: SERIES[1 + (k % 7)] }));
  const best = others[0];
  const start = i => data.along[i][0];
  const ok = Number.isFinite;

  let epochs = data.epochs, curve = data.curve, findings = data.findings;
  let at = epochs.length - 1, follow = true;
  let step = 0;       // the step ahead of the chart over time, from 0
  let picked = R - 1; // the forecast shown below it
  let zoom = null;    // [from, to] along the line of time
  let geo = {}, unpacked = null;

  const plural = (k, unit = data.unit) => `${k} ${unit}${k === 1 ? "" : "s"}`;
  const ahead = k => `${plural(k)} ahead`;

  function predictions() {
    const e = epochs[at];
    if (!e) return null;
    if (!unpacked || unpacked.e !== e) unpacked = { e, values: floats(e.predictions) };
    return unpacked.values;
  }

  // ---------- when ----------

  const clock = data.clock, dated = clock && clock.kind !== "text";
  const timeOf = (i, j) => (dated && (clock.step || j === 0) ? clock.at[i] + j * (clock.step || 0) : null);
  // The hours are left out of what is by the day.
  const daily = dated && (clock.kind === "date" || (clock.step && clock.step % 86400000 === 0));
  function when(i, j) {
    const t = timeOf(i, j);
    if (t !== null) {
      const d = new Date(t), hour = `${two(d.getUTCHours())}:${two(d.getUTCMinutes())}`;
      return `${DAYS[d.getUTCDay()]} ${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()} ${d.getUTCFullYear()}${daily ? "" : ` ${hour}`}`;
    }
    const from = clock ? clock.at[i] : `row ${data.first + i}`;
    return j ? `${from}, ${plural(j)} on` : String(from);
  }

  // Marks of time for the rows [from, to] at step j: days when the hours would not fit.
  function marks(rows, j, room) {
    const most = Math.max(2, Math.floor(room / 90));
    if (!dated || timeOf(rows[0], j) === null) {
      const least = rows.length / most, ten = 10 ** Math.floor(Math.log10(Math.max(1, least)));
      const every = Math.max(1, ten * [1, 2, 5, 10].find(m => ten * m >= least));
      return rows.filter(i => (data.first + i) % every === 0).map(i => ({ x: start(i) + j, text: clock ? String(clock.at[i]) : `row ${data.first + i}` }));
    }
    const DAY = 86400000, all = rows.map(i => ({ x: start(i) + j, t: timeOf(i, j) }));
    // The start of each day, which may fall between two forecasts.
    const starts = daily ? all : all.flatMap(({ x, t }, k) => {
      const m = Math.ceil(t / DAY) * DAY, next = all[k + 1];
      if (m === t) return [{ x, t }];
      return next && next.t > m && next.t - t <= DAY ? [{ x: x + ((m - t) / (next.t - t)) * (next.x - x), t: m }] : [];
    });
    const days = starts.length >= 3;
    const of = days ? starts : all;
    const every = Math.max(1, Math.ceil(of.length / most));
    const years = new Set([all[0], all[all.length - 1]].map(p => new Date(p.t).getUTCFullYear())).size > 1;
    return of.filter((_, k) => k % every === 0).map(({ x, t }) => {
      const d = new Date(t), day = `${MONTHS[d.getUTCMonth()]} ${d.getUTCDate()}`;
      return { x, text: days ? (years ? `${day} ${d.getUTCFullYear()}` : day) : `${day} ${two(d.getUTCHours())}:${two(d.getUTCMinutes())}` };
    });
  }

  // ---------- the header ----------

  function header() {
    const e = epochs[at], m = e && e.metrics;
    $(".fo > .tv-head .tv-title").textContent = `Forecast of ${data.target}`;
    $(".about").textContent = `${data.n} forecasts, ${H > 1 ? `${plural(H)} each` : ahead(1)}`;
    const slider = $(".epochs");
    slider.max = Math.max(0, epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? epochName(e.epoch) : data.ended || "waiting for the first epoch…";
    const tile = (v, l) => `<div class="tv-stat"><div class="v">${v}</div><div class="l">${esc(l)}</div></div>`;
    const skill = m && ok(m.skill) && best;
    $(".tv-stats").innerHTML = !m ? "" : !ok(m.mae) ? `<div class="muted">No error to measure: the predictions of this epoch are not all numbers (NaN). Did the training diverge?</div>` : [
      tile(num(m.mae), "mean absolute error"),
      tile(num(m.rmse), "RMSE"),
      tile(`${m.bias > 0 ? "+" : ""}${num(m.bias)}`, "bias (above 0: too much)"),
      skill ? tile(`${Math.abs(m.skill * 100).toFixed(0)}%`, `${m.skill >= 0 ? "less" : "more"} error than ${best.name}`) : "",
    ].join("");
    const old = at < epochs.length - 1 && findings.length;
    $(".findings").innerHTML = (old ? `<div class="muted" style="font-size:12px">at the last epoch, not at the one shown</div>` : "") +
      findings.map(f => note({ level: f.level, title: f.title, text: f.detail, why: f.hint })).join("");
  }

  // ---------- error by step, and by epoch ----------

  function errors(width) {
    const e = epochs[at];
    const by = e && e.metrics.by_step;
    $(".by-step").hidden = H === 1;
    const w = H === 1 || width < 700 ? width : Math.floor((width - 24) / 2);
    const line = values => values.map((v, j) => [j + 1, v]);
    if (H > 1) {
      const canvas = $(".by-step canvas");
      geo.steps = lineChart(canvas, {
        width: w, height: 220, xLabel: `${data.unit}s ahead`, integerX: true, empty: "No epochs yet.",
        series: others.map(o => ({ label: o.name, color: o.color, dashed: true, bare: true, points: line(o.by_step), width: 1.5 }))
          .concat(by ? [{ label: "the model", color: ACCENT, points: line(by) }] : []),
      });
      if (geo.steps) {
        const g = canvas.getContext("2d"), x = Math.round(geo.steps.X(step + 1)) + 0.5;
        g.save(); g.strokeStyle = INK3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, geo.steps.box.t); g.lineTo(x, geo.steps.box.b); g.stroke(); g.restore();
      }
    }
    const x0 = curve.length ? curve[0].epoch + 1 : 1, x1 = Math.max(x0 + 1, curve.length ? curve[curve.length - 1].epoch + 1 : 2);
    const points = curve.map(c => [c.epoch + 1, c.mae]);
    geo.epochs = lineChart($(".by-epoch canvas"), {
      width: w, height: 220, xLabel: "epoch", integerX: true, empty: "No epochs yet.",
      series: (curve.length ? others : []).map(o => ({ label: o.name, color: o.color, dashed: true, bare: true, width: 1.5, points: [...new Set([x0, ...points.map(p => p[0]), x1])].map(x => [x, o.mae]) }))
        .concat([{ label: "the model", color: ACCENT, points }]),
    });
    if (geo.epochs && e && curve.length > 1) {
      const g = $(".by-epoch canvas").getContext("2d"), x = Math.round(geo.epochs.X(e.epoch + 1)) + 0.5;
      g.save(); g.strokeStyle = INK3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, geo.epochs.box.t); g.lineTo(x, geo.epochs.box.b); g.stroke(); g.restore();
    }
    $(".names").innerHTML = key("line", ACCENT, "the model") + others.map(o => key("dash", o.color, o.name)).join("");
  }

  // ---------- lines over time ----------

  // Draws [x, y] points, with a break where y is missing or `gap(k)` says so.
  function path(g, n, X, Y, xy, gap) {
    let open = false;
    g.beginPath();
    for (let k = 0; k < n; k++) {
      const [x, y] = xy(k);
      if (!ok(y)) { open = false; continue; }
      if (open && !(gap && gap(k))) g.lineTo(X(x), Y(y)); else g.moveTo(X(x), Y(y));
      open = true;
    }
    g.stroke();
  }

  function plot(canvas, width, height, x0, x1, lines, xticks, xLabel) {
    const g = sizeCanvas(canvas, width, height);
    let lo = Infinity, hi = -Infinity;
    for (const l of lines) for (let k = 0; k < l.n; k++) {
      const [x, y] = l.xy(k);
      if (ok(y) && x >= x0 && x <= x1) { if (y < lo) lo = y; if (y > hi) hi = y; }
    }
    if (lo > hi) { g.fillStyle = INK3; g.textAlign = "center"; g.fillText("Nothing to draw.", width / 2, height / 2); return null; }
    const box = { l: 52, r: width - 12, t: 10, b: height - (xLabel ? 36 : 26) };
    const Y = scale(lo, hi, box.b, box.t, { n: 5 });
    g.font = FONT;
    box.l = Math.max(34, ...Y.ticks.map(t => g.measureText(Y.format(t)).width + 14));
    if (x1 === x0) { x0 -= 0.5; x1 += 0.5; }
    const X = x => box.l + ((x - x0) / (x1 - x0)) * (box.r - box.l);
    axes(g, box, { x: { ticks: xticks.filter(t => { const half = g.measureText(t.text).width / 2; return t.x >= x0 && t.x <= x1 && X(t.x) - half >= 0 && X(t.x) + half <= width; }), scale: t => X(t.x), format: t => t.text }, y: Y, xLabel });
    g.save();
    g.beginPath(); g.rect(box.l, box.t - 4, box.r - box.l, box.b - box.t + 8); g.clip();
    g.lineJoin = "round";
    for (const l of lines) {
      g.strokeStyle = l.color; g.lineWidth = l.width || 2; g.setLineDash(l.dashed ? [5, 4] : []);
      path(g, l.n, X, Y.scale, l.xy, l.gap);
      // (One point by itself is no line.)
      if (l.dots) for (let k = 0; k < l.n; k++) {
        const [x, y] = l.xy(k);
        if (ok(y)) { g.fillStyle = l.color; g.beginPath(); g.arc(X(x), Y.scale(y), 2.5, 0, 2 * Math.PI); g.fill(); }
      }
    }
    g.restore();
    return { g, box, X, Y: Y.scale, back: px => x0 + ((px - box.l) / (box.r - box.l)) * (x1 - x0), width, height };
  }

  function over(width) {
    const p = predictions(), j = step;
    $(".ahead").hidden = H === 1;
    $(".step").value = j + 1;
    $(".said").textContent = ahead(j + 1);
    $(".all").style.display = zoom ? "" : "none";
    $(".with").style.display = best ? "" : "none";
    if (best) $(".with span").textContent = `and ${best.name}`;
    const from = start(0) + j, to = start(R - 1) + j;
    const [x0, x1] = zoom || [from, to];
    // Rows in sight, with one on each side for the lines to go out by the edges.
    let a = 0, b = R - 1;
    while (a < R - 1 && start(a + 1) + j < x0) a++;
    while (b > 0 && start(b - 1) + j > x1) b--;
    const n = b - a + 1;
    const gap = k => data.along[a + k][1] !== data.along[a + k - 1][1];
    const row = values => k => [start(a + k) + j, values[(a + k) * H + j]];
    const dots = n <= width / 14;
    const lines = [{ n, xy: row(truth), color: INK, width: 1.5, gap, dots }];
    if (best && $(".with input").checked) lines.push({ n, xy: row(best.rows), color: best.color, width: 1.5, dashed: true, gap });
    if (p) lines.push({ n, xy: row(p), color: ACCENT, gap, dots });
    const rows = Array.from({ length: n }, (_, k) => a + k).filter(i => start(i) + j >= x0 && start(i) + j <= x1);
    geo.over = plot($(".fo-over"), width, 240, x0, x1, lines, rows.length ? marks(rows, j, width) : [], "");
    if (geo.over) {
      const { g, box, X, Y } = geo.over, x = start(picked) + j;
      if (x >= x0 && x <= x1) {
        g.strokeStyle = INK3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(x), box.t); g.lineTo(X(x), box.b); g.stroke(); g.setLineDash([]);
        const v = p && p[picked * H + j];
        if (ok(v)) { g.strokeStyle = ACCENT; g.lineWidth = 2; g.beginPath(); g.arc(X(x), Y(v), 5, 0, 2 * Math.PI); g.stroke(); }
      }
    }
    $(".over .tv-caption").innerHTML = `<span class="tv-key" style="margin:0">${key("line", INK, "actual")}${key("line", ACCENT, `predicted ${plural(j + 1)} before`)}<span>drag to zoom in, click for one forecast</span>${R < data.n ? `<span>the last ${R} of ${data.n} forecasts are drawn</span>` : ""}</span>`;
  }

  // ---------- one forecast ----------

  function one(width) {
    const p = predictions(), i = picked, back = data.back;
    $(".when").textContent = `${H > 1 ? "from " : ""}${when(i, 0)}`;
    $(".earlier").disabled = i === 0; $(".later").disabled = i === R - 1;
    const known = k => past[i * back + k];
    let first = 0;
    while (first < back && !ok(known(first))) first++;
    const n = back - first;
    const last = n ? known(back - 1) : NaN;
    // The lines of what comes start at the last value known.
    const after = values => k => (k === 0 ? [0, last] : [k, values[i * H + k - 1]]);
    const lines = [{ n, xy: k => [first + k - back + 1, known(first + k)], color: INK, width: 1.5 }, { n: H + 1, xy: after(truth), color: INK, width: 1.5, dots: H === 1 }];
    if (best) lines.push({ n: H, xy: k => [k + 1, best.rows[i * H + k]], color: best.color, dashed: true, width: 1.5, dots: H === 1 });
    if (p) lines.push({ n: H, xy: k => [k + 1, p[i * H + k]], color: ACCENT, dots: H <= 12 });
    const x0 = Math.min(1 - n, 1), size = H - x0;
    const round = { hour: [1, 2, 3, 6, 12, 24, 48, 72, 168, 336, 720], day: [1, 2, 7, 14, 28, 56, 91, 182, 364] }[data.unit] || [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
    const steps = round.find(s => size / s <= Math.max(3, width / 80)) || Math.ceil(size / 8);
    const ticks = [];
    for (let x = Math.ceil(x0 / steps) * steps; x <= H; x += steps) ticks.push({ x, text: x > 0 ? `+${x}` : x === 0 ? "0" : `−${-x}` });
    geo.one = plot($(".one canvas"), width, 240, x0, H + size * 0.01, lines, ticks, `${data.unit}s from the last value known`);
    if (geo.one && n) {
      const { g, box, X } = geo.one;
      g.strokeStyle = INK3; g.lineWidth = 1; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(0), box.t); g.lineTo(X(0), box.b); g.stroke(); g.setLineDash([]);
      g.fillStyle = INK2; g.font = FONT; g.textBaseline = "top"; g.textAlign = "right"; g.fillText("known", X(0) - 6, box.t);
    }
  }

  let width = 0;
  function draw() {
    width = widthOf(ctx.root, 320, 1200);
    header(); errors(width); over(width); one(width);
  }

  // ---------- controls ----------

  hover($(".by-step canvas"), $(".by-step .tv-tip"), () => geo.steps, `${data.unit}s ahead:`);
  hover($(".by-epoch canvas"), $(".by-epoch .tv-tip"), () => geo.epochs, "epoch");
  $(".by-step canvas").style.cursor = "pointer";
  $(".by-step canvas").onclick = ev => {
    if (!geo.steps) return;
    const x = ev.clientX - ev.target.getBoundingClientRect().left;
    let near = 0;
    for (let j = 1; j < H; j++) if (Math.abs(geo.steps.X(j + 1) - x) < Math.abs(geo.steps.X(near + 1) - x)) near = j;
    step = near; draw();
  };
  $(".step").oninput = ev => { step = Number(ev.target.value) - 1; draw(); };
  $(".with input").onchange = () => over(width);
  $(".all").onclick = () => { zoom = null; over(width); };

  const chart = $(".fo-over"), tip = tooltip(chart.parentNode);
  const pointer = ev => { const r = chart.getBoundingClientRect(); return [ev.clientX - r.left, ev.clientY - r.top]; };
  const nearest = px => {
    let near = -1, least = Infinity;
    for (let i = 0; i < R; i++) { const d = Math.abs(geo.over.X(start(i) + step) - px); if (d < least) { least = d; near = i; } }
    return least <= 30 ? near : -1;
  };
  const values = (i, j, naive) => {
    const p = predictions(), row = (color, v, label) => ok(v) ? `<div><span class="k" style="background:${color}"></span><b>${num(v)}</b> <span class="m">${esc(label)}</span></div>` : "";
    return row("white", truth[i * H + j], "actual") + row(ACCENT, p ? p[i * H + j] : NaN, "predicted") + (naive && best ? row(best.color, best.rows[i * H + j], best.name) : "");
  };
  let from = null; // where a drag started
  chart.onpointerdown = ev => { if (geo.over) { from = pointer(ev)[0]; chart.setPointerCapture?.(ev.pointerId); } };
  chart.onpointermove = ev => {
    if (!geo.over) return;
    const [x, y] = pointer(ev);
    if (from !== null && Math.abs(x - from) > 5) {
      over(width);
      const { g, box } = geo.over, a = Math.max(box.l, Math.min(from, x)), b = Math.min(box.r, Math.max(from, x));
      g.fillStyle = ACCENT; g.globalAlpha = 0.12; g.fillRect(a, box.t, b - a, box.b - box.t); g.globalAlpha = 1;
      tip.hide();
      return;
    }
    const i = nearest(x);
    chart.style.cursor = i < 0 ? "" : "pointer";
    if (i < 0) return tip.hide();
    tip.show(`<div class="m">${esc(when(i, step))}</div>${values(i, step, $(".with input").checked)}<div class="m">row ${data.first + i}</div>`, x, y);
  };
  chart.onpointerup = ev => {
    if (from === null || !geo.over) return;
    const [x] = pointer(ev), a = Math.min(from, x), b = Math.max(from, x);
    from = null;
    if (b - a > 5) {
      const span = [geo.over.back(Math.max(a, geo.over.box.l)), geo.over.back(Math.min(b, geo.over.box.r))];
      // (Two forecasts at least, or there is no line to see.)
      let inside = 0;
      for (let i = 0; i < R; i++) if (start(i) + step >= span[0] && start(i) + step <= span[1]) inside++;
      if (inside >= 2) zoom = span;
      return over(width);
    }
    const i = nearest(x);
    if (i >= 0) { picked = i; over(width); one(width); }
  };
  chart.onpointercancel = () => { from = null; over(width); };
  chart.onpointerleave = () => tip.hide();

  const single = $(".one canvas"), oneTip = tooltip(single.parentNode);
  single.onpointermove = ev => {
    if (!geo.one) return;
    const r = single.getBoundingClientRect(), x = ev.clientX - r.left, k = Math.round(geo.one.back(x));
    if (k > 0 && k <= H) return oneTip.show(`<div class="m">${esc(when(picked, k - 1))}, ${esc(ahead(k))}</div>${values(picked, k - 1, true)}`, x, ev.clientY - r.top);
    const v = k <= 0 && k > -data.back ? past[picked * data.back + data.back - 1 + k] : NaN;
    if (ok(v)) oneTip.show(`<div class="m">${k === 0 ? "the last value known" : `${esc(plural(-k))} before the last value known`}</div><b>${num(v)}</b>`, x, ev.clientY - r.top); else oneTip.hide();
  };
  single.onpointerleave = () => oneTip.hide();

  const show = i => {
    picked = Math.max(0, Math.min(R - 1, i));
    const x = start(picked) + step;
    if (zoom && (x < zoom[0] || x > zoom[1])) zoom = null;
    over(width); one(width);
  };
  $(".earlier").onclick = () => show(picked - 1);
  $(".later").onclick = () => show(picked + 1);
  $(".worst").onclick = () => {
    const p = predictions();
    if (!p) return;
    let worst = picked, most = -1;
    for (let i = 0; i < R; i++) { let s = 0; for (let j = 0; j < H; j++) s += Math.abs(p[i * H + j] - truth[i * H + j]); if (s > most) { most = s; worst = i; } }
    show(worst);
  };

  $(".epochs").oninput = ev => { play.stop(); at = Number(ev.target.value); follow = at === epochs.length - 1; draw(); };
  const play = player($(".play"), first => {
    if (!epochs.length) return false;
    if (at >= epochs.length - 1) { if (!first) { follow = true; return false; } at = 0; } else at++;
    follow = false; draw();
  });

  const complain = message => { $(".tv-error").textContent = message ? `Could not predict: ${message}` : ""; };
  complain(data.error);
  $(".left").textContent = data.left || "";
  draw();
  if (window.ResizeObserver) new ResizeObserver(() => { if (Math.abs(widthOf(ctx.root, 320, 1200) - width) > 2) draw(); }).observe(ctx.root);

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("update", u => {
    complain(u.error);
    const shown = epochs[at];
    for (const e of u.epochs) { put(curve, { epoch: e.epoch, mae: e.metrics.mae }); pushThinned(epochs, e, data.keep); }
    findings = u.findings;
    const still = epochs.indexOf(shown);
    at = (follow && !play.playing()) || still < 0 ? epochs.length - 1 : still;
    draw();
  });
  ctx.handleEvent("left", ({ text }) => { $(".left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });
  ctx.handleEvent("reset", () => {
    play.stop(); complain(""); data.ended = null; $(".left").textContent = "";
    epochs = []; curve = []; findings = []; at = -1; follow = true; unpacked = null; draw();
  });
}
