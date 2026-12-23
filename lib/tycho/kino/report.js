// The top of a Tycho.Report: what the run is (status, configuration, model, data,
// versions), its final and best metrics, and its curves by epoch (training and
// validation) and by step. The widgets of the report follow it, each drawn by its own
// module.
import { esc, mount, seriesColor } from "./ui.js";
import { STATUS, fmt, duration, params, smooth, lineChart, hover } from "./chart.js";

export function init(ctx, data) {
  const r = data.run;
  const [fg, bg] = STATUS[r.status] || STATUS.stopped;
  const row = (k, v) => (v === null || v === undefined || v === "" ? "" : `<dt>${esc(k)}</dt><dd>${v}</dd>`);
  const hyper = Object.entries(r.hyperparams).sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => `${esc(k)} = <b>${esc(v)}</b>`).join(", ");
  const versions = r.versions ? Object.entries(r.versions).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(", ") : null;
  const started = r.started_at ? new Date(r.started_at) : null;
  // Metrics that stopped being numbers (NaN, infinite): what they became, and from when.
  const diverged = r.diverged || {}, lost = r.lost || {};
  const first = Object.entries(diverged).sort(([, a], [, b]) => a.epoch - b.epoch)[0];
  const gone = m => (diverged[m] ? ` <span class="lost">${esc(diverged[m].value)} from epoch ${diverged[m].epoch + 1}</span>` : "");

  const $ = mount(ctx, `
    <style>
      .rp h1 { font-size: 22px; margin: 0 0 4px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
      .rp h2 { font-size: 16px; margin: 22px 0 8px; }
      .rp .chip { font-size: 12px; font-weight: 600; border-radius: 9px; padding: 1px 8px; }
      .rp .tag { display: inline-block; font-size: 11px; border-radius: 9px; padding: 0 6px; margin-right: 3px; background: #f2f2f4; color: #3d3d42; }
      .rp-grid { display: grid; grid-template-columns: max-content 1fr; gap: 3px 16px; margin: 12px 0; }
      .rp-grid dt { color: #666666; }
      .rp-grid dd { margin: 0; overflow-wrap: anywhere; }
      .rp code { font-family: ui-monospace, monospace; font-size: 12px; }
      .rp table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
      .rp th { text-align: left; color: #666666; font-weight: 600; font-size: 12px; padding: 4px 12px 4px 0; border-bottom: 1px solid #e3e3e6; }
      .rp td { padding: 3px 12px 3px 0; border-bottom: 1px solid #f2f2f4; }
      .rp td.num, .rp th.num { text-align: right; }
      .rp-charts { display: flex; flex-wrap: wrap; gap: 12px 24px; }
      .rp-chart { position: relative; }
      .rp-chart .title { font-weight: 600; margin-bottom: 2px; }
      .rp-legend { font-size: 12px; display: flex; gap: 12px; margin-top: 2px; }
      .rp-legend label { margin-left: auto; display: flex; gap: 4px; align-items: center; cursor: pointer; }
      .rp-legend input { margin: 0; }
      .rp-legend .sw { display: inline-block; width: 14px; height: 0; border-top: 2px solid; vertical-align: 3px; }
      .rp-toc a { color: #257de0; text-decoration: none; margin-right: 12px; }
      .rp-changes { margin-top: 10px; font-size: 12px; color: #3d3d42; }
      .rp-changes i { font-style: normal; display: inline-block; width: 14px; }
      .rp .lost { color: #b42318; font-weight: 600; }
      .rp-note { white-space: pre-wrap; background: #f7f7f8; border-left: 3px solid #d2d2d7; padding: 6px 10px; margin: 8px 0; }
    </style>
    <div class="rp">
      <h1>${esc(data.title)} <span class="chip" style="color:${fg};background:${bg}">${esc(r.status || "unknown")}</span>${first ? ` <span class="lost" style="font-size:14px">${esc(first[1].value)} at epoch ${first[1].epoch + 1}</span>` : ""}</h1>
      <div class="muted">${[
        started && esc(started.toLocaleString()),
        r.duration_ms !== null && `took ${duration(r.duration_ms)}`,
        r.epochs !== null && epochs(r),
        r.steps && `${r.steps} steps`,
      ].filter(Boolean).join(" · ")}</div>
      ${r.tags && r.tags.length ? `<div style="margin-top:6px">${r.tags.map(t => `<span class="tag">${esc(t)}</span>`).join("")}</div>` : ""}
      ${r.note ? `<div class="rp-note">${esc(r.note)}</div>` : ""}
      ${data.sections.length ? `<div class="rp-toc" style="margin-top:10px">${data.sections.map(s => `<a href="#${esc(s.id)}">${esc(s.title)}</a>`).join("")}</div>` : ""}
      <dl class="rp-grid">
        ${row("forked from", r.forked_from ? `${esc(r.forked_from.run)}, after epoch ${esc(r.forked_from.epoch + 1)}` : null)}
        ${row("hyperparameters", hyper || null)}
        ${row("model", r.params || r.layers ? `${params(r.params)} parameters${r.layers ? ` · layers ${r.layers.join(" → ")}` : ""}` : null)}
        ${row("data", r.data ? `${esc(r.data.shapes.join(", "))} <span class="muted">fingerprint ${esc(r.data.fingerprint)}</span>` : null)}
        ${row("backend", r.backend ? `<code>${esc(r.backend)}</code>${r.compiler && r.compiler !== "nil" ? ` · <code>${esc(r.compiler)}</code>` : ""}` : null)}
        ${row("versions", versions)}
        ${row("git", r.git ? `<code>${esc(r.git.commit.slice(0, 10))}</code>${r.git.dirty ? " with uncommitted changes" : ""}` : null)}
        ${row("artifacts", r.artifacts.length ? r.artifacts.map(a => `${esc(a.kind)}: <code>${esc(a.path)}</code>`).join("<br>") : null)}
        ${row("recording", r.file ? `<code>${esc(r.file)}</code> <span class="muted">session ${esc(r.session)}${r.sessions > 1 ? ` and the ${r.sessions > 2 ? r.sessions - 1 : "one"} before it` : ""} · ${r.events} events</span>` : null)}
        ${row("report", `written ${esc(new Date(data.generated_at).toLocaleString())} by Tycho`)}
      </dl>
      <div class="rp-metrics"></div>
      <div class="rp-epochs"></div>
      <div class="rp-steps"></div>
      <div class="rp-changes"></div>
    </div>`);
  const changes = data.changes || [];
  const width = () => Math.min(560, Math.max(320, ctx.root.clientWidth - 20));

  const names = [...new Set([...Object.keys(r.metrics), ...Object.keys(r.best), ...Object.keys(diverged), ...Object.keys(lost)])].sort(order(r.directions));
  if (names.length) {
    $(".rp-metrics").innerHTML = `<h2>Metrics</h2><table><tr><th>metric</th><th class="num">final</th><th class="num">best</th><th>at</th></tr>` +
      names.map(m => `<tr><td>${esc(m)}</td><td class="num">${typeof r.metrics[m] !== "number" && lost[m] ? `<span class="lost">${esc(lost[m])}</span>` : fmt(r.metrics[m])}</td><td class="num"><b>${fmt(r.best[m] && r.best[m].value)}</b></td><td class="muted">${r.best[m] ? `epoch ${r.best[m].epoch + 1}${r.directions[m] === "assumed" ? " (the highest)" : ""}` : ""}${gone(m)}</td></tr>`).join("") +
      `</table>`;
  }

  // By epoch: one chart per metric, training and validation together.
  const bases = [...new Set(r.history.flatMap(([, m]) => Object.keys(m)).concat(Object.keys(diverged)).map(k => k.replace(/^validation_/, "")))].sort(order(r.directions));
  if (bases.length) {
    const el = $(".rp-epochs");
    el.innerHTML = `<h2>By epoch</h2><div class="rp-charts"></div>`;
    for (const base of bases) {
      const series = [
        { label: base, color: seriesColor(0), points: points(r.history, base) },
        { label: `validation ${base}`, color: seriesColor(1), dashed: true, points: points(r.history, `validation_${base}`) },
      ].filter(s => s.points.length);
      const note = [base, `validation_${base}`].filter(m => diverged[m]).map(m => `${m === base ? "" : "validation: "}${diverged[m].value} from epoch ${diverged[m].epoch + 1}`).join(", ");
      chart(el.querySelector(".rp-charts"), base, series, "epoch", true, note);
    }
  }

  // By step: each metric smoothed, the raw values faint behind.
  const steps = Object.keys(data.steps).sort(order(r.directions));
  if (steps.length) {
    const el = $(".rp-steps");
    el.innerHTML = `<h2>By step</h2><div class="rp-charts"></div>`;
    steps.forEach((m, i) => {
      const raw = data.steps[m];
      const color = seriesColor(i);
      chart(el.querySelector(".rp-charts"), m, [
        { label: `${m} (raw)`, color, faint: true, points: raw },
        { label: m, color, points: raw, smoothed: true },
      ], "step", false);
    });
  }

  // What was changed while it trained: a mark on every chart, and here in words.
  if (changes.length && (bases.length || steps.length)) {
    $(".rp-changes").innerHTML = (changes.length > 12 ? `<div class="faint">${changes.length - 12} before these</div>` : "") + changes.slice(-12).map(c =>
      `<div><i>◆</i>${[typeof c.at === "number" && `epoch ${Math.max(1, Math.ceil(c.at))}`, typeof c.step === "number" && `step ${c.step}`].filter(Boolean).join(", ")}: ${esc(c.text)}</div>`).join("");
  }

  function marks(canvas, geo, by) {
    const g = canvas.getContext("2d"), { box, X } = geo;
    for (const c of changes) {
      if (typeof c[by] !== "number") continue;
      const x = Math.max(box.l, X(c[by])), y = box.t;
      if (x > box.r + 1) continue;
      g.strokeStyle = g.fillStyle = "#3d3d42"; g.lineWidth = 1; g.globalAlpha = 0.4;
      g.beginPath(); g.moveTo(x, y); g.lineTo(x, box.b); g.stroke();
      g.globalAlpha = 1;
      g.beginPath(); g.moveTo(x, y - 4.5); g.lineTo(x + 4.5, y); g.lineTo(x, y + 4.5); g.lineTo(x - 4.5, y); g.closePath(); g.fill();
    }
  }

  function chart(parent, title, series, xName, integerX, note = "") {
    const box = document.createElement("div");
    box.className = "rp-chart";
    box.innerHTML = `<div class="title">${esc(title)}${note ? ` <span class="lost" style="font-weight:400">${esc(note)}</span>` : ""}</div><canvas></canvas><div class="rp-tip" hidden></div>` +
      `<div class="rp-legend">${series.filter(s => !s.faint).map(s => `<span><span class="sw" style="border-color:${s.color};${s.dashed ? "border-top-style:dashed" : ""}"></span> ${esc(s.label)}</span>`).join("")}${positive(series) ? `<label class="muted"><input type="checkbox" class="rp-log"> log scale</label>` : ""}</div>`;
    parent.appendChild(box);
    const canvas = box.querySelector("canvas"), log = box.querySelector(".rp-log");
    let geo;
    const draw = () => {
      const logged = !!log && log.checked;
      const drawn = series.map(s => (s.smoothed ? { ...s, points: smooth(s.points, data.smoothing, logged) } : s));
      geo = lineChart(canvas, { series: drawn, width: width(), height: 220, xLabel: xName, integerX, log: logged, empty: `No ${title} values.` });
      if (geo) marks(canvas, geo, integerX ? "at" : "step");
    };
    if (log) {
      log.checked = flattened(series);
      log.addEventListener("change", draw);
    }
    draw();
    hover(canvas, box.querySelector(".rp-tip"), () => geo, xName);
  }
}

// "8 epochs", "2 of 20 epochs" (stopped early); a run resumed or forked from an epoch:
// "epochs 3 to 7", of the number planned only when it did not get there.
function epochs(r) {
  const at = r.history.map(([e]) => e).filter(e => typeof e === "number");
  const first = at.length ? at[0] : 0, last = at.length ? at[at.length - 1] : r.epochs - 1;
  const short = r.epochs_planned && last + 1 < r.epochs_planned ? ` of ${r.epochs_planned}` : "";
  if (first > 0) return r.epochs === 1 ? `epoch ${first + 1}${short}` : `epochs ${first + 1} to ${last + 1}${short}`;
  return `${r.epochs}${short} epoch${r.epochs === 1 && !short ? "" : "s"}`;
}

// A log scale draws every value.
const positive = series => series.some(s => s.points.length > 1) && series.every(s => s.points.every(([, v]) => v > 0));

// A few values at the start far above all that came later, which a linear scale draws as a
// flat line although it kept falling.
function flattened(series) {
  if (!positive(series)) return false;
  const of = list => [Math.min(...list), Math.max(...list)];
  const all = [], later = [];
  for (const { points } of series) {
    const skip = Math.max(1, Math.floor(points.length / 5));
    points.forEach(([, v], i) => { all.push(v); if (i >= skip) later.push(v); });
  }
  if (later.length < 2) return false;
  const [lo, hi] = of(all), [a, b] = of(later);
  return b - a < 0.15 * (hi - lo) && b > 1.2 * a;
}

// Epochs count from 1 on the charts, as in the other panels (the events count from 0).
const points = (history, name) => history.filter(([, m]) => typeof m[name] === "number").map(([e, m]) => [e + 1, m[name]]);

// Losses first, then the rest by name.
const order = directions => (a, b) => {
  const side = m => (directions[m] === "min" ? 0 : 1);
  return side(a) - side(b) || a.localeCompare(b);
};
