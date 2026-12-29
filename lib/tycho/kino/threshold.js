// Widget for Tycho.Kino.Threshold: for each threshold, the share of the class it finds and
// the share of its answers that are right, with a line to drag; what the threshold does in
// words and in four counts; and the average precision by epoch.
//
// The counts at the points come with the epoch. Where to put the line for a cost or a share is
// decided by Tycho.Threshold: the page asks for it ("choose") and keeps the answers.
import { esc, sizeCanvas, mount, num, pct, share as part, axes, key, niceTicks, widthOf, SERIES, INK, INK2, INK3, SURFACE, FONT, LEVEL, awaits } from "./ui.js";
import { lineChart, hover } from "./chart.js";
import { pushThinned } from "./history.js";

const FOUND = SERIES[0], RIGHT = SERIES[1];
const H = 270;
const EDGE = 16.6; // the log-odds of the last f32 below 1

const GOALS = {
  hand: "hand: drag the line",
  cost: "what the mistakes cost",
  recall: "the share found, at least",
  precision: "the share right, at least",
  flagged: "the share flagged, at most",
};
const START = { cost: [10, 1], recall: [0.9], precision: [0.5], flagged: [0.01] };

const logit = p => Math.max(-EDGE, Math.min(EDGE, Math.log(p / (1 - p))));
const logistic = z => 1 / (1 + Math.exp(-z));
const whole = v => (typeof v === "number" ? v.toLocaleString("en-US") : "-");
const some = (n, one, many) => `${whole(n)} ${n === 1 ? one : many}`;
const amount = v => (Math.abs(v) >= 1000 ? whole(Math.round(v)) : num(v));

// A share, with more decimals where it is small.
// Never 100% of less than all.
const share = (v, of = v) => part(v, v === 0 || v === 1 ? 0 : of < 0.01 ? 2 : of < 0.1 ? 1 : v > 0.99 ? 1 : 0);

// 95% of the shares that `a` of `n` is compatible with (Wilson), as Tycho.Threshold has it.
function range(a, n) {
  const z = 1.96, z2 = z * z, p = a / n;
  const mid = (p + z2 / (2 * n)) / (1 + z2 / n);
  const half = (z / (1 + z2 / n)) * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  const lo = Math.max(0, mid - half), hi = Math.min(1, mid + half);
  return `${share(lo, hi)} to ${share(hi)}`;
}

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const name = esc(data.class);
  const other = data.others === null ? "any other" : esc(data.others);
  const $ = mount(ctx, `
    <style>
      .tt-bar { display: flex; gap: 8px 12px; align-items: center; flex-wrap: wrap; margin-bottom: 8px; }
      .tt-title { font-weight: 600; font-size: 15px; }
      .tt-muted { color: ${INK2}; font-variant-numeric: tabular-nums; }
      .tt-bar input[type=number] { width: 74px; font: inherit; padding: 2px 6px; border: 1px solid #d5d5da; border-radius: 6px; }
      .tt-values { display: inline-flex; gap: 6px; align-items: center; flex-wrap: wrap; }
      .tt-body { display: grid; gap: 14px 28px; grid-template: "main side" auto "by side" 1fr / auto minmax(260px, 420px); justify-content: start; }
      .tt-cell { grid-area: main; } .tt-by { grid-area: by; } .tt-side { grid-area: side; }
      @media (max-width: 940px) { .tt-body { grid-template: "main" auto "side" auto "by" auto / minmax(0, auto); } .tt-side { max-width: 620px; } }
      .tt-cell { position: relative; }
      .tt-main { cursor: ew-resize; touch-action: none; outline-offset: 2px; }
      .tt-at { font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; line-height: 1.2; }
      .tt-say p { margin: 6px 0; line-height: 1.45; }
      .tt-say .q { color: ${INK2}; }
      .tt-mat { border-collapse: collapse; margin: 10px 0 4px; font-variant-numeric: tabular-nums; }
      .tt-mat th { font-weight: 500; color: ${INK2}; font-size: 12px; padding: 3px 8px; text-align: center; }
      .tt-mat th.r { text-align: right; }
      .tt-mat td { width: 104px; height: 46px; text-align: center; border: 2px solid white; border-radius: 6px; }
      .tt-mat b { display: block; font-size: 15px; }
      .tt-row { display: flex; gap: 8px; align-items: center; margin-top: 10px; }
      .tt-row input { flex: 1; max-width: 420px; }
      .tt-error { color: ${LEVEL.critical.color}; }
      .tt-left:empty, .tt-scores:empty { display: none; }
      .tt-scores { max-width: 860px; margin-bottom: 8px; line-height: 1.45; }
      .tt-scores b { color: ${LEVEL.warning.color}; }
      .tt-left { margin-bottom: 6px; }
    </style>
    <div class="tt">
      <div class="tt-error"></div>
      <div class="muted tt-left"></div>
      <div class="tt-scores"></div>
      <div class="tt-bar"><span class="tt-title">Threshold for “${name}”</span><span class="tt-muted tt-epoch"></span><span class="tt-muted tt-order"></span></div>
      <div class="tt-bar"${ctx.offline ? " hidden style=\"display:none\"" : ""}>
        <label>choose by <select class="tt-goal">${Object.entries(GOALS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("")}</select></label>
        <span class="tt-values"></span>
      </div>
      <div class="tt-body">
        <div class="tt-cell"><span class="tv-key">${key("line", FOUND, `share of “${data.class}” found`)}${key("line", RIGHT, `share of its “${data.class}” answers that are right`)}</span>
          <canvas class="tt-main" tabindex="0" role="slider" aria-label="threshold"></canvas></div>
        <div class="tt-cell tt-by"><div class="tv-panel-title">How well “${name}” comes first, by epoch (average precision)</div><canvas class="tt-ap"></canvas><div class="tv-tip" hidden></div></div>
        <div class="tt-side"><div class="tt-say"></div><table class="tt-mat"></table></div>
      </div>
      <div class="tt-row"><span>epoch</span><input type="range" class="tt-epochs" min="0" max="0" value="0" step="1"><label><input type="checkbox" class="tt-live" checked> live</label></div>
    </div>`);

  const P = data.positives, N = data.n - data.positives;
  const main = $(".tt-main"), slider = $(".tt-epochs"), liveBox = $(".tt-live"), goalBox = $(".tt-goal");
  let at = data.epochs.length - 1;
  let live = true;
  let goal = data.goal ? data.goal[0] : "hand";
  const values = { ...START, ...(data.goal ? { [data.goal[0]]: data.goal[1] } : {}) };
  let hand = 0.5; // where the line was put by hand
  let geo = null, apGeo = null;
  let late = null; // says so when an answer takes too long

  // What was answered to "choose", by epoch, goal and values.
  const answers = new Map();
  const asked = new Set();
  const id = (k, g, v) => JSON.stringify([k, g, v]);
  const keep = e => { if (data.goal && e.chosen !== undefined) answers.set(id(e.key, data.goal[0], data.goal[1]), { chosen: e.chosen }); };
  data.epochs.forEach(keep);

  function answer(e) {
    const k = id(e.key, goal, values[goal]);
    if (answers.has(k)) return answers.get(k);
    if (!asked.has(k)) {
      asked.add(k);
      ctx.pushEvent("choose", { key: e.key, goal, values: values[goal] });
    }
    return null;
  }

  // By hand the line goes from point to point: between two of them there are only more false
  // alarms. At 0.5 it is the model as it is.
  function byHand(e) {
    if (hand === 0.5 && e.current[0] !== null) return e.current;
    return e.points.reduce((best, p) => (p[0] >= hand ? p : best), e.points[0]);
  }

  // ---------- the chart ----------

  function chart(e, point, chosen) {
    const w = Math.min(620, widthOf(ctx.root, 320, 620));
    const g = sizeCanvas(main, w, H);
    const box = { l: 44, r: w - 12, t: 10, b: H - 38 };
    // From the last one found to the first answer, and 0.5.
    const zs = e.points.map(p => logit(Math.min(p[0], 1)));
    let z0 = Math.min(-1, ...zs), z1 = Math.max(1, ...zs);
    const pad = (z1 - z0) * 0.03;
    z0 -= pad; z1 += pad;
    const X = z => box.l + ((z - z0) / (z1 - z0)) * (box.r - box.l);
    const Y = v => box.b - v * (box.b - box.t);

    const label = t => (t > 0.5 ? String(+t.toFixed(7)) : t < 1e-4 ? t.toExponential(0).replace("e-", "e−") : String(+t.toFixed(7)));
    // Round thresholds, as many as fit.
    const round = [0.5];
    for (let k = 1; k <= 7; k++) round.push(10 ** -k, 1 - 10 ** -k);
    const ticks = [];
    for (const t of round.map(t => ({ t, x: X(logit(t)) })).filter(t => t.x >= box.l && t.x <= box.r))
      if (ticks.every(o => Math.abs(X(logit(o)) - t.x) > 8 + 3.4 * (label(o).length + label(t.t).length))) ticks.push(t.t);

    if (chosen && chosen.range) {
      const a = Math.max(box.l, X(logit(chosen.range[0]))), b = Math.min(box.r, X(logit(chosen.range[1])));
      g.fillStyle = "rgba(25, 25, 25, 0.07)";
      if (b > a) g.fillRect(a, box.t, b - a, box.b - box.t);
    }
    axes(g, box, {
      x: { ticks, scale: t => X(logit(t)), format: label },
      y: { ticks: niceTicks(0, 1, 5), scale: Y, format: v => pct(v, 0) },
      xLabel: `answer “${data.class}” from this probability on`,
    });

    g.lineWidth = 2; g.lineJoin = "round";
    // Found: the same from one point down to the next.
    g.strokeStyle = FOUND; g.beginPath();
    e.points.forEach((p, i) => {
      const x = X(zs[i]);
      if (i === 0) { g.moveTo(box.r, Y(0)); g.lineTo(x, Y(0)); return; }
      g.lineTo(x, Y(e.points[i - 1][1] / P)); g.lineTo(x, Y(p[1] / P));
    });
    g.lineTo(box.l, Y(e.points[e.points.length - 1][1] / P));
    g.stroke();
    g.strokeStyle = RIGHT; g.beginPath();
    e.points.slice(1).forEach((p, i) => { const x = X(zs[i + 1]), y = Y(p[1] / (p[1] + p[2])); if (i) g.lineTo(x, y); else g.moveTo(x, y); });
    g.stroke();

    g.font = FONT; g.textBaseline = "top";
    if (e.current[0] !== null) {
      const x = X(0);
      g.strokeStyle = INK3; g.lineWidth = 1; g.setLineDash([4, 3]);
      g.beginPath(); g.moveTo(x, box.t); g.lineTo(x, box.b); g.stroke(); g.setLineDash([]);
    }
    if (point) {
      const x = X(logit(Math.min(point[0], 1)));
      g.strokeStyle = INK; g.lineWidth = 2;
      g.beginPath(); g.moveTo(x, box.t); g.lineTo(x, box.b); g.stroke();
      const dot = (v, color) => { g.fillStyle = color; g.strokeStyle = SURFACE; g.lineWidth = 2; g.beginPath(); g.arc(x, Y(v), 5, 0, 2 * Math.PI); g.fill(); g.stroke(); };
      dot(point[1] / P, FOUND);
      if (point[1] + point[2]) dot(point[1] / (point[1] + point[2]), RIGHT);
      g.fillStyle = INK; g.beginPath(); g.moveTo(x - 6, box.b + 1); g.lineTo(x + 6, box.b + 1); g.lineTo(x, box.b - 8); g.closePath(); g.fill();
      main.setAttribute("aria-valuenow", point[0]);
    }
    geo = { X, box, zs };
  }

  // ---------- in words ----------

  // How many false alarms a miss has to cost for this threshold to be the right one, from the
  // smooth curve of Tycho.Threshold (with b and c not below 0): about, and from where to where.
  function worth(e, t) {
    const [[a, b, c], [aa, ab, ac, bb, bc, cc]] = e.curve;
    const u = Math.log(t), v = -Math.log(1 - t);
    const z = a + b * u + c * v;
    const spread = 1.96 * Math.sqrt(Math.max(0, aa + 2 * u * ab + 2 * v * ac + u * u * bb + 2 * u * v * bc + v * v * cc));
    return [-z, -z - spread, -z + spread].map(Math.exp);
  }

  const times = v => (v >= 1e6 ? "over a million" : v >= 10 ? whole(Number(v.toPrecision(2))) : String(+v.toPrecision(2)));

  // The costs of a miss, in false alarms, at which the counts cannot rule this threshold out: its
  // cost on these examples is not above the lowest by more than 1.96 of its standard error (the
  // rows between the two each cost a false alarm or save a miss). No curve of three numbers
  // follows a model everywhere: on 960 trainings on public data, the range of the curve alone held
  // the true one 74 to 89 times in 100, and joined to this one 91 to 100. From 10^-6 to 10^6, on
  // the points of the epoch.
  function counted(e, found, alarms) {
    let lo = Infinity, hi = -Infinity;
    for (let k = -120; k <= 120; k++) {
      const r = 10 ** (k / 20), cost = (f, a) => r * (P - f) + a;
      let best = e.points[0];
      for (const p of e.points) if (cost(p[1], p[2]) < cost(best[1], best[2])) best = p;
      const d = cost(found, alarms) - cost(best[1], best[2]);
      const spread = r * r * Math.abs(found - best[1]) + Math.abs(alarms - best[2]) - (d * d) / data.n;
      if (d <= 1.96 * Math.sqrt(Math.max(spread, 0))) { lo = Math.min(lo, r); hi = Math.max(hi, r); }
    }
    return [lo, hi];
  }

  // Whether, from some threshold on, it finds far more than as many rows drawn at random: an order
  // that is right at its top and wrong at its bottom has the AUC of chance.
  function ahead(e) {
    const q = P / (P + N);
    return e.points.some(([, found, alarms]) => {
      const n = found + alarms, left = (P + N - n) / Math.max(1, P + N - 1);
      return found >= 5 && found - n * q > 4 * Math.sqrt(n * q * (1 - q) * left);
    });
  }

  function words(e, point, chosen) {
    const [t, found, alarms] = point, flagged = found + alarms;
    const [t0, found0, alarms0] = e.current;
    const out = [`<div class="tt-at">${flagged === 0 ? "never" : `from ${num(t) === "0" ? t : +t.toPrecision(7)} on`}</div>`];

    out.push(`<p>It finds <b>${whole(found)} of the ${whole(P)}</b> “${name}” (${share(found / P)}; ${goal === "hand" ? "over many more like these, " : "give or take, "}${range(found, P)}), with <b>${some(alarms, "false alarm", "false alarms")}</b>` +
      (flagged ? `: of its ${some(flagged, "answer", "answers")}, ${share(found / flagged)} are right (${range(found, flagged)}).` : ".") + `</p>`);

    const asIs = t0 === null ? "As it is, answering the most probable class" : "As it is, at 0.5";
    if (found === found0 && alarms === alarms0) {
      if (t !== t0) out.push(`<p class="q">${asIs}, it does the same.</p>`);
    } else {
      const alarm = d => (Math.abs(d) === 1 ? "false alarm" : "false alarms");
      const more = (d, what) => (d === 0 ? `as many ${what}` : `${whole(Math.abs(d))} ${d > 0 ? "more" : "fewer"} ${what}`);
      const [df, da] = [found - found0, alarms - alarms0];
      out.push(`<p class="q">${asIs}: ${whole(found0)} found and ${some(alarms0, "false alarm", "false alarms")}. Here, ${more(df, "found")} and ${more(da, alarm(da))}.</p>`);
    }

    if (goal === "cost" && chosen) {
      const [miss, alarm] = values.cost;
      out.push(`<p>At ${num(miss)} for each “${name}” missed and ${num(alarm)} for each false alarm, its mistakes cost <b>${amount(chosen.cost)}</b>` +
        (chosen.current_cost !== chosen.cost ? `, and ${amount(chosen.current_cost)} as it is.` : ", the same as it is.") + `</p>`);
      if (chosen.by === "count") out.push(`<p class="q">Counted on these examples: how often each probability is right follows no smooth curve here.</p>`);
      else if (chosen.range) {
        const [lo, hi] = chosen.range.map(v => +v.toPrecision(v > 0.99 ? 7 : 3));
        const where = lo === 0 && hi === 1 ? "anywhere" : hi === 1 ? `anywhere from ${lo} on (the band)` : lo === 0 ? `anywhere up to ${hi} (the band)` : `anywhere from ${lo} to ${hi} (the band)`;
        out.push(`<p class="q">The best one may be ${where}, as far as ${whole(P)} examples of “${name}” can tell.</p>`);
      }
    } else if (flagged) {
      // In false alarms for a miss, or in misses for a false alarm when that is the dearer one.
      let w = worth(e, Math.min(t, 1 - 1e-7)), one = `a missed “${name}”`, other = "false alarm";
      const [lo2, hi2] = counted(e, found, alarms);
      if (lo2 <= hi2) w = [w[0], Math.min(w[1], lo2), Math.max(w[2], hi2)];
      if (w[0] < 1) { w = [1 / w[0], 1 / w[2], 1 / w[1]]; one = "a false alarm"; other = `missed “${name}”`; }
      const [about, lo, hi] = w.map(times);
      const span = w[1] <= 1e-6 && w[2] >= 1e6 ? "any cost" : w[1] <= 1e-6 ? `up to ${hi}` : w[2] >= 1e6 ? `${lo} or more` : lo === hi ? "" : `${lo} to ${hi}`;
      out.push(`<p>It is the right one if ${one} costs <b>${w[0] < 1e6 ? "about " : ""}${about}</b> ${other}${about === "1" || other !== "false alarm" ? "" : "s"}${span ? ` (${span}, as far as ${whole(P)} examples of “${name}” can tell)` : ""}.</p>`);
    }
    // Mann and Whitney's spread of the AUC of an order that says nothing.
    if (typeof e.auc === "number" && 0.5 - e.auc > 3 * Math.sqrt((P + N + 1) / (12 * P * N)))
      out.push(`<p><b>It puts these examples in the opposite order</b> (AUC ${num(e.auc)}, and 0.5 is chance): those of “${name}” tend to get the lower probabilities. Look at the order of the classes, in the labels here, in those of the training and in the columns of the model.</p>`);
    else if (typeof e.auc === "number" && e.auc - 0.5 < 2 * Math.sqrt((P + N + 1) / (12 * P * N)) && ahead(e))
      out.push(`<p>As a whole the order it puts these examples in cannot be told from chance (AUC ${num(e.auc)}), but some of the thresholds get far more right answers than chance does.</p>`);
    else if (typeof e.auc === "number" && e.auc - 0.5 < 2 * Math.sqrt((P + N + 1) / (12 * P * N)))
      out.push(`<p><b>The order it puts these examples in cannot be told from chance</b> (AUC ${num(e.auc)}, and 0.5 is chance): what a threshold gets here beyond ${share(P / data.n)} of right answers may be luck, and may not hold on others.</p>`);
    if (flagged) out.push(`<p class="q">${goal === "hand" ? "Seen" : "Chosen"} on these examples${goal === "hand" ? "" : ", which flatters it: on others expect somewhat less"}. Say what it does on the test set, with <code>Tycho.Threshold.at(probs, y_test, ${+t.toPrecision(7)}${data.index === null ? "" : `, class: ${data.index}`})</code>, or <code>probs${data.index === null ? "" : `[:, ${data.index}]`} &gt;= ${+t.toPrecision(7)}</code> in Python.</p>`);
    $(".tt-say").innerHTML = out.join("");

    const cell = (n, total, ok, label) => {
      const f = total ? n / total : 0;
      const bg = ok ? `rgba(10, 172, 35, ${0.08 + 0.37 * f})` : `rgba(210, 54, 55, ${n ? 0.1 + 0.35 * f : 0.03})`;
      return `<td style="background:${bg}"><b>${whole(n)}</b><small>${label}</small></td>`;
    };
    $(".tt-mat").innerHTML = `<tr><th></th><th>it says ${name}</th><th>it does not</th></tr>
      <tr><th class="r">${name}</th>${cell(found, P, true, "found")}${cell(P - found, P, false, "missed")}</tr>
      <tr><th class="r">${other}</th>${cell(alarms, N, false, "false alarms")}${cell(N - alarms, N, true, "left alone")}</tr>`;
  }

  function controls() {
    goalBox.value = goal;
    const v = values[goal], el = $(".tt-values");
    if (el.dataset.goal === goal) return;
    el.dataset.goal = goal;
    const input = (i, value, label, step) => `<label>${label} <input type="number" data-i="${i}" min="0" step="${step}" value="${value}"></label>`;
    el.innerHTML =
      goal === "hand" ? `<button class="tt-half">back to 0.5</button>`
      : goal === "cost" ? input(0, v[0], `a missed “${name}” costs`, "any") + input(1, v[1], "a false alarm", "any")
      : input(0, +(v[0] * 100).toPrecision(6), "", "any") + "%";
    el.querySelectorAll("input").forEach(box => box.addEventListener("change", () => {
      const n = Number(box.value);
      if (!(n > 0) || (goal !== "cost" && n > 100)) { box.value = goal === "cost" ? values.cost[box.dataset.i] : +(values[goal][0] * 100).toPrecision(6); return; }
      values[goal] = values[goal].map((old, i) => (i === Number(box.dataset.i) ? (goal === "cost" ? n : n / 100) : old));
      draw();
    }));
    const half = el.querySelector(".tt-half");
    if (half) half.onclick = () => { hand = 0.5; draw(); };
  }

  // ---------- all of it ----------

  function draw() {
    controls();
    const e = data.epochs[at];
    $(".tt-scores").innerHTML = e && e.scores ? `<b>These look like scores, not probabilities.</b> ${esc(e.scores)}` : "";
    slider.max = Math.max(0, data.epochs.length - 1);
    slider.value = Math.max(0, at);
    liveBox.checked = live;
    if (!e) {
      $(".tt-epoch").textContent = data.ended || "waiting for the first epoch…";
      $(".tt-order").textContent = "";
      $(".tt-say").innerHTML = ""; $(".tt-mat").innerHTML = "";
      return;
    }
    $(".tt-epoch").textContent = `epoch ${e.epoch + 1} (${at + 1} of ${data.epochs.length})`;
    $(".tt-order").textContent = `${whole(P)} of ${whole(data.n)} examples${data.n < data.rows ? ` (of ${whole(data.rows)})` : ""} · average precision ${num(e.average_precision)} (by chance ${num(+(P / data.n).toPrecision(3))}), AUC ${num(e.auc)}`;

    const ep = data.epochs;
    $(".tt-by").style.display = ep.length > 1 ? "" : "none";
    if (ep.length > 1) apGeo = lineChart($(".tt-ap"), {
      series: [
        { label: "average precision", color: FOUND, points: ep.map(x => [x.epoch + 1, x.average_precision]) },
        { label: "shown", color: INK, points: [[e.epoch + 1, e.average_precision]] },
      ], width: Math.min(620, widthOf(ctx.root, 320, 620)), height: 150, xLabel: "epoch", integerX: true,
    });

    let point = null, chosen = null;
    if (goal === "hand") { clearTimeout(late); point = byHand(e); }
    else {
      const a = answer(e);
      clearTimeout(late);
      // What is drawn stays until the answer comes, which takes a moment.
      if (!a) {
        late = setTimeout(() => {
          $(".tt-mat").innerHTML = "";
          $(".tt-say").innerHTML = `<p class="q">Waiting for the notebook, which works this out: it has to be running.</p>`;
          chart(e, null, null);
        }, 1500);
        return;
      }
      chosen = a.chosen;
      if (chosen) point = chosen.point;
      else {
        $(".tt-mat").innerHTML = "";
        $(".tt-say").innerHTML = `<p>${esc(a.message || (goal === "precision" ? `No threshold gets ${pct(values.precision[0])} of its answers right here.` : "No threshold does it here."))}</p>`;
      }
    }
    chart(e, point, chosen);
    if (point) words(e, point, chosen);
  }
  hover($(".tt-ap"), $(".tt-by .tv-tip"), () => apGeo && { ...apGeo, series: apGeo.series.slice(0, 1) }, "epoch");

  // ---------- by hand ----------

  function put(ev) {
    const e = data.epochs[at];
    if (!e || !geo) return;
    const x = ev.clientX - main.getBoundingClientRect().left;
    // The nearest point, and 0.5 when close to it.
    if (e.current[0] !== null && Math.abs(geo.X(0) - x) < 4) hand = 0.5;
    else {
      let best = 0;
      geo.zs.forEach((z, i) => { if (Math.abs(geo.X(z) - x) < Math.abs(geo.X(geo.zs[best]) - x)) best = i; });
      hand = e.points[best][0];
    }
    goal = "hand";
    draw();
  }
  let dragging = false;
  main.addEventListener("pointerdown", ev => {
    dragging = true;
    put(ev);
    try { main.setPointerCapture(ev.pointerId); } catch { /* the pointer is already gone */ }
  });
  main.addEventListener("pointermove", ev => { if (dragging) put(ev); });
  main.addEventListener("pointerup", () => { dragging = false; });
  main.addEventListener("pointercancel", () => { dragging = false; });
  main.addEventListener("keydown", ev => {
    const step = { ArrowLeft: 1, ArrowDown: 1, ArrowRight: -1, ArrowUp: -1 }[ev.key];
    const e = data.epochs[at];
    if (!step || !e) return;
    ev.preventDefault();
    const now = goal === "hand" ? byHand(e) : (answer(e) || {}).chosen?.point || e.points[0];
    // The next point on that side.
    const side = e.points.filter(p => (step > 0 ? p[0] < now[0] : p[0] > now[0]));
    if (side.length) { hand = (step > 0 ? side[0] : side[side.length - 1])[0]; goal = "hand"; draw(); }
  });

  goalBox.addEventListener("change", () => {
    const e = data.epochs[at];
    // By hand from where the line is.
    if (goalBox.value === "hand" && e) { const a = answer(e); if (a && a.chosen) hand = a.chosen.point[0]; }
    goal = goalBox.value;
    draw();
  });
  slider.addEventListener("input", () => { at = Number(slider.value); live = at === data.epochs.length - 1; draw(); });
  liveBox.addEventListener("change", () => { live = liveBox.checked; if (live) { at = data.epochs.length - 1; draw(); } });

  const complain = message => { $(".tt-error").textContent = message ? `Could not measure: ${message}` : ""; };
  // Before the handlers: an event that came before them is handed over as they are
  // registered, and is newer than the payload.
  complain(data.error);
  $(".tt-left").textContent = data.left || "";
  ctx.handleEvent("epoch", ({ view }) => {
    const shown = data.epochs[at];
    if (pushThinned(data.epochs, view, data.max_history) && !live) at = Math.max(0, data.epochs.indexOf(shown));
    keep(view);
    complain("");
    if (live) at = data.epochs.length - 1;
    draw();
  });
  ctx.handleEvent("chosen", a => { answers.set(id(a.key, a.goal, a.values), a); draw(); });
  ctx.handleEvent("reset", () => { complain(""); data.ended = null; data.epochs = []; answers.clear(); asked.clear(); at = -1; live = true; $(".tt-left").textContent = ""; draw(); });
  ctx.handleEvent("left", ({ text }) => { $(".tt-left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });

  draw();
}
