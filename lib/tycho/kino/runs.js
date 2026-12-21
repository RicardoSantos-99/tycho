// Widget for Tycho.Kino.Runs: the runs of a folder as a table; picked runs overlaid
// by epoch, their hyperparameter differences, one run's details, note and tags.
import { sizeCanvas, esc, seriesColor, mount } from "./ui.js";
import { STATUS, fmt, duration, params, ticks, bestWord } from "./chart.js";

const PREFERRED = ["validation_loss", "validation_accuracy", "loss", "accuracy"];

function when(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  const ago = (Date.now() - d.getTime()) / 1000;
  if (ago < 60) return "just now";
  if (ago < 3600) return `${Math.floor(ago / 60)} min ago`;
  if (ago < 86400) return `${Math.floor(ago / 3600)} h ago`;
  return d.toISOString().slice(0, 16).replace("T", " ");
}

// A hyperparameter as the table shows it: a float drawn by a search has every digit
// (0.0036178211394820557), which says nothing more than four; the whole value is in its tip.
function shortHyper(v) {
  if (v === undefined || v === null) return "-";
  const n = Number(v);
  if (typeof v !== "string" || v.trim() === "" || !isFinite(n) || Number.isInteger(n)) return esc(v);
  const short = String(+n.toPrecision(4));
  return short.length < v.length ? `<span title="${esc(v)}">${esc(short)}</span>` : esc(v);
}

export function init(ctx, payload) {
  const $ = mount(ctx, `
    <style>
      .tr [hidden] { display: none !important; }
      .tr-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 8px; }
      .tr-title { font-weight: 600; font-size: 15px; }
      .tr-sum { color: #666666; }
      .tr-scroll { max-height: 360px; overflow: auto; border: 1px solid #e3e3e6; border-radius: 8px; }
      .tr table { border-collapse: collapse; font-variant-numeric: tabular-nums; width: 100%; }
      .tr th { position: sticky; top: 0; background: #f7f7f8; text-align: left; font-weight: 600; color: #666666; font-size: 12px; padding: 5px 8px; border-bottom: 1px solid #e3e3e6; cursor: pointer; white-space: nowrap; user-select: none; }
      .tr th.num, .tr td.num { text-align: right; }
      .tr th .arrow { color: #191919; }
      .tr td { padding: 4px 8px; border-bottom: 1px solid #f2f2f4; white-space: nowrap; }
      .tr-runs tbody tr { cursor: pointer; }
      .tr-runs tbody tr:hover { background: #f7f7f8; }
      .tr-runs tbody tr.on { background: #eff6ff; }
      .tr td.best { font-weight: 700; }
      .tr .lost { color: #b42318; font-weight: 600; }
      .tr .chip { display: inline-block; font-size: 11px; font-weight: 600; border-radius: 9px; padding: 0 7px; }
      .tr .tag { display: inline-block; font-size: 11px; border-radius: 9px; padding: 0 6px; margin-right: 3px; background: #f2f2f4; color: #3d3d42; }
      .tr .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; }
      .tr-h { font-weight: 600; margin: 14px 0 6px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
      .tr-note { color: #666666; font-size: 12px; }
      .tr-chart { position: relative; }
      .tr-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; margin-top: 4px; }
      .tr-detail { border: 1px solid #e3e3e6; border-radius: 8px; padding: 10px 14px; margin-top: 12px; }
      .tr-grid { display: grid; grid-template-columns: max-content 1fr; gap: 3px 16px; margin: 8px 0; }
      .tr-grid dt { color: #666666; }
      .tr-grid dd { margin: 0; overflow-wrap: anywhere; }
      .tr code { font-family: ui-monospace, monospace; font-size: 12px; }
    </style>
    <div class="tr">
      <div class="tr-top">
        <span class="tr-title">Runs</span><span class="tr-sum"></span>
        <input type="search" class="tr-filter" placeholder="filter: name, tag, note, hyperparameter">
        <select class="tr-status"><option value="">every status</option></select>
        <button class="tr-refresh">Refresh</button>
        <button class="tr-compare">Compare picked</button>
      </div>
      <div class="tr-scroll"><table class="tr-runs"><thead></thead><tbody></tbody></table></div>
      <div class="tr-empty tr-note" hidden></div>
      <div class="tr-overlay" hidden>
        <div class="tr-h">Picked runs, by epoch
          <select class="tr-metric"></select>
          <label><input type="checkbox" class="tr-log"> log scale</label>
        </div>
        <div class="tr-chart"><canvas></canvas><div class="tr-tip tv-tip" hidden></div></div>
        <div class="tr-legend"></div>
        <div class="tr-diff"></div>
      </div>
      <div class="tr-detail" hidden></div>
    </div>`);
  let state = payload;
  let filter = "";
  let status = "";
  let sort = { col: "started", dir: -1 };
  // The 3 most recent runs start picked, so the chart says something at once.
  let picked = state.runs.slice(0, 3).map(r => r.key);
  let detail = null;
  let metric = state.metric;
  let geometry = null;

  const byKey = key => state.runs.find(r => r.key === key);
  const colorOf = key => seriesColor(picked.indexOf(key));

  function allMetrics(runs) {
    const set = new Set();
    for (const r of runs) for (const [, m] of r.history) for (const k of Object.keys(m)) set.add(k);
    return [...set].sort((a, b) => {
      const ia = PREFERRED.indexOf(a), ib = PREFERRED.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || a.localeCompare(b);
    });
  }

  function visible() {
    const q = filter.trim().toLowerCase();
    let runs = state.runs.filter(r => !status || r.status === status);
    if (q) {
      runs = runs.filter(r => [r.name, r.file, r.note, ...(r.tags || []), ...Object.entries(r.hyperparams).map(([k, v]) => `${k}=${v} ${k} ${v}`)]
        .some(t => t && String(t).toLowerCase().includes(q)));
    }
    const key = r => {
      switch (sort.col) {
        case "name": return (r.name || "").toLowerCase();
        case "status": return r.status || "";
        case "started": return r.started_at || "";
        case "duration": return r.duration_ms ?? -Infinity;
        case "epochs": return r.epochs ?? -Infinity;
        default:
          if (sort.col.startsWith("h:")) { const v = r.hyperparams[sort.col.slice(2)]; return v === undefined ? "" : isNaN(+v) ? v : +v; }
          if (sort.col.startsWith("m:")) { const v = r.metrics[sort.col.slice(2)]; return v ?? (sort.dir > 0 ? Infinity : -Infinity); }
          return 0;
      }
    };
    return runs.slice().sort((a, b) => {
      const ka = key(a), kb = key(b);
      return (ka < kb ? -1 : ka > kb ? 1 : 0) * sort.dir;
    });
  }

  function columns(runs) {
    const metrics = allMetrics(runs).filter(m => runs.some(r => r.metrics[m] !== undefined || (r.lost || {})[m])).slice(0, 4);
    const hypers = (state.differences || []).slice(0, 6);
    return { metrics, hypers };
  }

  function drawTable() {
    const statuses = [...new Set(state.runs.map(r => r.status))];
    const sel = $(".tr-status");
    sel.innerHTML = `<option value="">every status</option>` + statuses.map(s => `<option ${s === status ? "selected" : ""}>${esc(s)}</option>`).join("");

    const runs = visible();
    const { metrics, hypers } = columns(state.runs);
    $(".tr-sum").textContent = `${state.runs.length} run${state.runs.length === 1 ? "" : "s"}${runs.length !== state.runs.length ? ` · ${runs.length} shown` : ""}`;

    const th = (col, label, num) =>
      `<th data-col="${esc(col)}" class="${num ? "num" : ""}">${esc(label)}${sort.col === col ? ` <span class="arrow">${sort.dir > 0 ? "▲" : "▼"}</span>` : ""}</th>`;

    $(".tr-runs thead").innerHTML = `<tr><th></th>${th("name", "run")}${th("status", "status")}${th("started", "started")}${th("duration", "duration", true)}${th("epochs", "epochs", true)}` +
      hypers.map(h => th(`h:${h}`, h)).join("") +
      metrics.map(m => th(`m:${m}`, m.replace("validation_", "val "), true)).join("") +
      `<th>tags</th></tr>`;

    // The best final value of each metric column, in bold: none where nothing says which
    // way the metric is better.
    const best = {};
    for (const m of metrics) {
      const vals = runs.map(r => r.metrics[m]).filter(v => typeof v === "number");
      const direction = runs.map(r => r.directions[m]).find(d => d && d !== "assumed");
      if (vals.length > 1 && direction) best[m] = direction === "min" ? Math.min(...vals) : Math.max(...vals);
    }

    $(".tr-runs tbody").innerHTML = runs.map(r => {
      const [fg, bg] = STATUS[r.status] || STATUS.stopped;
      const on = picked.includes(r.key);
      return `<tr data-key="${esc(r.key)}" class="${detail === r.key ? "on" : ""}">
        <td><input type="checkbox" class="tr-pick" ${on ? "checked" : ""}> ${on ? `<span class="sw" style="background:${colorOf(r.key)}"></span>` : ""}</td>
        <td><b>${esc(r.name ?? "(unnamed)")}</b></td>
        <td><span class="chip" style="color:${fg};background:${bg}">${esc(r.status)}</span>${diverged(r)}</td>
        <td>${esc(when(r.started_at))}</td>
        <td class="num">${duration(r.duration_ms)}</td>
        <td class="num"${from(r) ? ` title="epochs ${from(r) + 1} to ${reached(r)}"` : ""}>${r.epochs ?? "-"}${r.epochs_planned && reached(r) < r.epochs_planned ? `<span class="muted">/${r.epochs_planned}</span>` : ""}</td>
        ${hypers.map(h => `<td>${shortHyper(r.hyperparams[h])}</td>`).join("")}
        ${metrics.map(m => `<td class="num ${best[m] !== undefined && r.metrics[m] === best[m] ? "best" : ""}">${r.metrics[m] === undefined && (r.lost || {})[m] ? `<span class="lost">${esc(r.lost[m])}</span>` : fmt(r.metrics[m])}</td>`).join("")}
        <td>${(r.tags || []).map(t => `<span class="tag">${esc(t)}</span>`).join("")}</td>
      </tr>`;
    }).join("");

    $(".tr-empty").hidden = runs.length > 0;
    $(".tr-empty").textContent = state.runs.length ? "No run matches the filter." : "No runs recorded here yet: Tycho.record/2, or Tycho.Axon.attach(record: folder).";
    $(".tr-compare").disabled = picked.length === 0;
    $(".tr-compare").textContent = `Compare picked (${picked.length})`;

    ctx.root.querySelectorAll(".tr-runs thead th[data-col]").forEach(el => el.addEventListener("click", () => {
      const col = el.dataset.col;
      sort = sort.col === col ? { col, dir: -sort.dir } : { col, dir: col === "name" || col.startsWith("h:") ? 1 : -1 };
      drawTable();
    }));
    ctx.root.querySelectorAll(".tr-runs tbody tr").forEach(tr => {
      const key = tr.dataset.key;
      tr.querySelector(".tr-pick").addEventListener("click", e => {
        e.stopPropagation();
        picked = e.target.checked ? [...picked, key] : picked.filter(k => k !== key);
        drawAll();
      });
      tr.addEventListener("click", () => { detail = detail === key ? null : key; drawTable(); drawDetail(); });
    });
  }

  function drawOverlay() {
    const runs = picked.map(byKey).filter(Boolean);
    $(".tr-overlay").hidden = runs.length === 0;
    if (!runs.length) return;

    const metrics = allMetrics(runs);
    if (!metrics.includes(metric)) metric = metrics[0];
    $(".tr-metric").innerHTML = metrics.map(m => `<option ${m === metric ? "selected" : ""}>${esc(m)}</option>`).join("");

    const series = runs.map(r => ({
      run: r,
      color: colorOf(r.key),
      // Epochs count from 1 here, as in the other panels (the events count from 0).
      points: r.history.filter(([, m]) => typeof m[metric] === "number").map(([e, m]) => [e + 1, m[metric]]),
    }));
    const all = series.flatMap(s => s.points);
    const log = $(".tr-log").checked && all.length && all.every(([, v]) => v > 0);
    const canvas = $(".tr-chart canvas");
    const W = Math.min(760, Math.max(360, ctx.root.clientWidth - 10)), H = 260;
    const g = sizeCanvas(canvas, W, H);
    const pad = { l: 56, r: 12, t: 10, b: 28 };
    g.font = "11px Inter, system-ui, sans-serif";

    if (!all.length) {
      g.fillStyle = "#949494";
      g.fillText(`No ${metric} by epoch in these runs.`, pad.l, H / 2);
      geometry = null;
      $(".tr-legend").innerHTML = "";
      drawDiff(runs);
      return;
    }

    const T = v => (log ? Math.log10(v) : v);
    const xs = all.map(p => p[0]), ys = all.map(p => T(p[1]));
    let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
    let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    // One epoch: in the middle, with no second one on the axis.
    if (x1 === x0) { x0 -= 0.5; x1 += 0.5; }
    if (y1 === y0) { y0 -= 0.5; y1 += 0.5; }
    const span = y1 - y0; y0 -= span * 0.05; y1 += span * 0.05;
    const X = x => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const Y = y => pad.t + (1 - (y - y0) / (y1 - y0)) * (H - pad.t - pad.b);

    g.strokeStyle = "#f2f2f4"; g.fillStyle = "#666666"; g.lineWidth = 1;
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const t of ticks(y0, y1)) {
      g.beginPath(); g.moveTo(pad.l, Y(t)); g.lineTo(W - pad.r, Y(t)); g.stroke();
      g.fillText(log ? fmt(Math.pow(10, t)) : fmt(t), pad.l - 6, Y(t));
    }
    g.textAlign = "center"; g.textBaseline = "top";
    for (const t of ticks(x0, x1, 8).filter(Number.isInteger)) g.fillText(String(t), X(t), H - pad.b + 6);
    g.fillText("epoch", W - pad.r - 16, H - 12);

    for (const s of series) {
      g.strokeStyle = s.color; g.fillStyle = s.color; g.lineWidth = 2;
      g.beginPath();
      s.points.forEach(([e, v], i) => (i ? g.lineTo(X(e), Y(T(v))) : g.moveTo(X(e), Y(T(v)))));
      g.stroke();
      if (s.points.length < 40) for (const [e, v] of s.points) { g.beginPath(); g.arc(X(e), Y(T(v)), 2.5, 0, 2 * Math.PI); g.fill(); }
    }
    geometry = { series, X, Y, T };

    $(".tr-legend").innerHTML = series.map(s => {
      const b = s.run.best[metric];
      return `<span><span class="sw" style="background:${s.color}"></span> ${esc(s.run.name ?? "(unnamed)")}` +
        (b ? ` <span class="muted">${bestWord(s.run.directions[metric])} ${fmt(b.value)} at epoch ${b.epoch + 1}</span>` : "") + `</span>`;
    }).join("");
    drawDiff(runs);
  }

  function drawDiff(runs) {
    if (runs.length < 2) { $(".tr-diff").innerHTML = ""; return; }
    const keys = [...new Set(runs.flatMap(r => Object.keys(r.hyperparams)))].sort();
    const differ = keys.filter(k => new Set(runs.map(r => r.hyperparams[k] ?? "-")).size > 1);
    const same = keys.filter(k => !differ.includes(k));
    $(".tr-diff").innerHTML = `<div class="tr-h">Where they differ</div>` +
      (differ.length
        ? `<table style="width:auto"><tr><th></th>${runs.map(r => `<th><span class="sw" style="background:${colorOf(r.key)}"></span> ${esc(r.name ?? "(unnamed)")}</th>`).join("")}</tr>` +
          differ.map(k => `<tr><td>${esc(k)}</td>${runs.map(r => `<td>${shortHyper(r.hyperparams[k])}</td>`).join("")}</tr>`).join("") + `</table>`
        : `<div class="tr-note">Same hyperparameters${keys.length ? "" : " (none recorded)"}: the difference is the seed, the data or the code.</div>`) +
      (same.length && differ.length ? `<div class="tr-note">Same in all: ${same.map(k => `${esc(k)} = ${shortHyper(runs[0].hyperparams[k])}`).join(", ")}</div>` : "");
  }

  // The first epoch where a metric was not a number, beside the status.
  // A run resumed or forked from an epoch counts the epochs it trained, from that one on:
  // it got to the epochs planned when its last epoch is the last of them.
  function from(r) {
    const first = (r.history || []).find(([e]) => typeof e === "number");
    return first && first[0] > 0 ? first[0] : 0;
  }
  function reached(r) {
    const at = (r.history || []).filter(([e]) => typeof e === "number");
    return at.length ? at[at.length - 1][0] + 1 : r.epochs ?? 0;
  }

  function diverged(r) {
    const first = Object.entries(r.diverged || {}).sort(([, a], [, b]) => a.epoch - b.epoch)[0];
    if (!first) return "";
    const all = Object.entries(r.diverged).map(([k, d]) => `${k}: ${d.value} at epoch ${d.epoch + 1}`).join("\n");
    return ` <span class="lost" title="${esc(all)}">${esc(first[1].value)} at epoch ${first[1].epoch + 1}</span>`;
  }

  function drawDetail() {
    const r = detail && byKey(detail);
    const el = $(".tr-detail");
    el.hidden = !r;
    if (!r) return;
    const row = (k, v) => (v === null || v === undefined || v === "" ? "" : `<dt>${esc(k)}</dt><dd>${v}</dd>`);
    const best = Object.entries(r.best).sort(([a], [b]) => a.localeCompare(b))
      .map(([k, b]) => `${esc(k)} <b>${fmt(b.value)}</b> <span class="muted">(${r.directions[k] === "assumed" ? "highest, " : ""}epoch ${b.epoch + 1})</span>`).join(", ");
    const hyper = Object.entries(r.hyperparams).map(([k, v]) => `${esc(k)} = ${esc(v)}`).join(", ");
    const versions = r.versions ? Object.entries(r.versions).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(", ") : null;
    el.innerHTML = `
      <div class="tr-h" style="margin-top:0">${esc(r.name ?? "(unnamed)")}
        <button class="primary tr-open" ${r.analyses.length ? "" : "disabled"}>Open</button>
        <span class="tr-note">${r.analyses.length ? `in ${r.analyses.map(a => a.replace("_", " ")).join(", ")}` : "nothing to open: no epochs or steps"}</span>
      </div>
      <dl class="tr-grid">
        ${row("status", `${esc(r.status)}${r.epochs !== null ? ` after ${r.epochs} epoch${r.epochs === 1 ? "" : "s"}` : ""}${r.steps ? `, ${r.steps} steps` : ""}`)}
        ${row("started", r.started_at ? esc(new Date(r.started_at).toLocaleString()) : null)}
        ${row("duration", duration(r.duration_ms))}
        ${row("best", best || null)}
        ${row("not a number", Object.keys(r.diverged || {}).length ? Object.entries(r.diverged).sort(([a], [b]) => a.localeCompare(b)).map(([k, d]) => `${esc(k)} <span class="lost">${esc(d.value)}</span> <span class="muted">from epoch ${d.epoch + 1}</span>`).join(", ") : null)}
        ${row("hyperparameters", hyper || null)}
        ${row("forked from", r.forked_from ? `${esc(r.forked_from.run)}, after epoch ${r.forked_from.epoch + 1}` : null)}
        ${row("model", r.params || r.layers ? `${params(r.params)} parameters${r.layers ? ` · layers ${r.layers.join(" → ")}` : ""}` : null)}
        ${row("data", r.data ? `${esc(r.data.shapes.join(", "))} <span class="muted">fingerprint ${esc(r.data.fingerprint)}</span>` : null)}
        ${row("backend", r.backend ? `<code>${esc(r.backend)}</code>${r.compiler && r.compiler !== "nil" ? ` · <code>${esc(r.compiler)}</code>` : ""}` : null)}
        ${row("versions", versions)}
        ${row("git", r.git ? `<code>${esc(r.git.commit.slice(0, 10))}</code>${r.git.dirty ? " with uncommitted changes" : ""}` : null)}
        ${row("events", `${r.events} (${esc(r.has.join(", "))})`)}
        ${row("file", `<code>${esc(r.file)}</code> <span class="muted">session ${esc(r.session)}</span>`)}
        ${row("artifacts", r.artifacts.length ? r.artifacts.map(a => `${esc(a.kind)}: <code>${esc(a.path)}</code>`).join("<br>") : null)}
      </dl>
      <div class="tr-note">Note</div>
      <textarea class="tr-note-in">${esc(r.note || "")}</textarea>
      <div style="display:flex;gap:8px;align-items:center;margin-top:6px">
        <input type="text" class="tr-tags-in" placeholder="tags, comma separated" value="${esc((r.tags || []).join(", "))}">
        <button class="tr-save">Save note and tags</button><span class="tr-saved tr-note"></span>
      </div>`;
    el.querySelector(".tr-open").addEventListener("click", () => ctx.pushEvent("open", { key: r.key }));
    el.querySelector(".tr-save").addEventListener("click", () => {
      ctx.pushEvent("annotate", { key: r.key, note: el.querySelector(".tr-note-in").value, tags: el.querySelector(".tr-tags-in").value });
      el.querySelector(".tr-saved").textContent = "saving…";
    });
  }

  function drawAll() { drawTable(); drawOverlay(); drawDetail(); }

  $(".tr-filter").addEventListener("input", e => { filter = e.target.value; drawTable(); });
  $(".tr-status").addEventListener("change", e => { status = e.target.value; drawTable(); });
  $(".tr-refresh").addEventListener("click", () => ctx.pushEvent("refresh", {}));
  $(".tr-compare").addEventListener("click", () => ctx.pushEvent("compare", { keys: picked }));
  $(".tr-metric").addEventListener("change", e => { metric = e.target.value; drawOverlay(); });
  $(".tr-log").addEventListener("change", drawOverlay);

  const canvas = $(".tr-chart canvas"), tip = $(".tr-tip");
  canvas.addEventListener("mousemove", e => {
    if (!geometry) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left, my = e.clientY - rect.top;
    let best = null;
    for (const s of geometry.series) for (const [ep, v] of s.points) {
      const d = Math.hypot(geometry.X(ep) - mx, geometry.Y(geometry.T(v)) - my);
      if (!best || d < best.d) best = { d, s, ep, v };
    }
    if (!best || best.d > 30) { tip.hidden = true; return; }
    tip.hidden = false;
    tip.innerHTML = `<span class="sw" style="background:${best.s.color}"></span> ${esc(best.s.run.name ?? "(unnamed)")} · epoch ${best.ep} · ${esc(metric)} ${fmt(best.v)}`;
    tip.style.left = `${Math.min(mx + 12, canvas.clientWidth - tip.offsetWidth - 4)}px`;
    tip.style.top = `${my + 12}px`;
  });
  canvas.addEventListener("mouseleave", () => (tip.hidden = true));

  ctx.handleEvent("runs", p => {
    state = p;
    picked = picked.filter(k => byKey(k));
    if (detail && !byKey(detail)) detail = null;
    drawAll();
    const saved = ctx.root.querySelector(".tr-saved");
    if (saved) saved.textContent = "saved";
  });

  drawAll();
}
