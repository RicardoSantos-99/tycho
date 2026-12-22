// Widget for Tycho.Kino.WhatIf: the experiments of Tycho.WhatIf on a fork. For each,
// by epoch, the placebo branches as a gray band (where chance alone takes the training
// from that point) with the treatment over it; the verdict; the difference pair by pair
// with its interval; and the examples the change moved, by class.
import { esc, mount, note, key, widthOf, ACCENT, INK, INK2, INK3, POSITIVE, NEGATIVE, niceTicks, tickFormat } from "./ui.js";
import { lineChart, hover } from "./chart.js";

const PLACEBO = "#8a8a94";
const TREAT = ACCENT;
const VERDICT = {
  helped: { level: "good", tag: "helped" },
  hurt: { level: "warning", tag: "made it worse" },
  unclear: { level: "info", tag: "cannot be told from chance" },
};

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .wi { max-width: 920px; }
      .wi-ask { padding: 8px 10px; background: #f7f7f8; border-radius: 10px; }
      .wi-ask .lead { font-weight: 600; color: ${INK}; }
      .wi-tabs { margin: 10px 0 2px; }
      .wi-tabs button { gap: 6px; }
      .wi-tabs button i { width: 7px; height: 7px; border-radius: 50%; display: inline-block; }
      .wi-grid { display: grid; grid-template-columns: minmax(0, 1fr) 250px; gap: 14px 20px; align-items: start; margin-top: 8px; }
      @media (max-width: 760px) { .wi-grid { grid-template-columns: 1fr; } }
      .wi-chart { position: relative; }
      .wi-side .tv-panel-title { margin-top: 2px; }
      .wi-pairs { width: 100%; margin-top: 6px; }
      .wi-pairs td, .wi-pairs th { padding: 2px 6px; }
      .wi-ex { margin-top: 14px; }
      .wi-classes { display: grid; grid-template-columns: max-content 1fr max-content; gap: 3px 10px; align-items: center; font-size: 12px; margin: 6px 0 8px; max-width: 560px; }
      .wi-classes .bar { position: relative; height: 12px; }
      .wi-classes .bar span { position: absolute; top: 0; height: 12px; border-radius: 3px; }
      .wi-classes .mid { position: absolute; left: 50%; top: -2px; bottom: -2px; width: 1px; background: #c2c2c2; }
      .wi-rows { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; margin: 4px 0; font-size: 12px; }
      .wi-rows .lab { color: ${INK2}; min-width: 92px; }
      .wi-rows button { height: 22px; padding: 0 7px; font-size: 11.5px; font-variant-numeric: tabular-nums; }
      .wi-foot { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
    </style>
    <div class="wi">
      <div class="tv-head"><span class="tv-title">What if</span><span class="tv-sub head"></span></div>
      <div class="tv-bar wi-ask">
        <span class="lead">Try</span>
        <select class="change" aria-label="the change"></select>
        <label>for <select class="epochs" aria-label="epochs"></select></label>
        <label>against chance with <select class="seeds" aria-label="pairs of seeds"></select></label>
        <button class="primary go">What if?</button>
        <span class="tv-sub why"></span>
      </div>
      <div class="tv-seg wi-tabs" role="tablist"></div>
      <div class="body"></div>
    </div>`);

  let selected = null; // the experiment shown (its id); null: the latest
  let choice = { change: 0, epochs: data.defaults.epochs, seeds: data.defaults.seeds };
  let geo = null;

  const metricName = m => m.replace(/_/g, " ");
  // Three significant digits, as the verdict's text has them.
  const n3 = v => (typeof v !== "number" || !Number.isFinite(v) ? "-" : v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(2).replace(/\.?0+e/, "e") : String(Number(v.toPrecision(3))));
  const signed = v => (typeof v !== "number" ? "-" : (v > 0 ? "+" : "") + n3(v));

  function ask() {
    const select = $(".change");
    const has = data.changes.length > 0;
    $(".wi-ask").style.display = has ? "" : "none";
    if (!has) return;
    select.innerHTML = data.changes.map((c, i) => `<option value="${i}"${i === choice.change ? " selected" : ""}>${esc(c)}</option>`).join("");
    const epochs = [...new Set([1, 2, 3, 5, 10, choice.epochs])].sort((a, b) => a - b);
    $(".epochs").innerHTML = epochs.map(n => `<option value="${n}"${n === choice.epochs ? " selected" : ""}>${n} epoch${n > 1 ? "s" : ""}</option>`).join("");
    const seeds = [...new Set([2, 3, 5, 8, choice.seeds])].sort((a, b) => a - b);
    $(".seeds").innerHTML = seeds.map(n => `<option value="${n}"${n === choice.seeds ? " selected" : ""}>${n} pairs</option>`).join("");
    const running = data.alive && data.base && data.base.status === "running";
    $(".go").disabled = !running;
    $(".why").textContent = !data.alive ? "the fork process is closed"
      : running ? `${2 * choice.seeds} branches from the end of ${data.base.name}'s current epoch`
      : `an experiment starts from a running training; ${data.base ? data.base.name : "the base"} is ${data.base ? data.base.status : "not running"}`;
  }

  $(".change").onchange = e => { choice.change = Number(e.target.value); };
  $(".epochs").onchange = e => { choice.epochs = Number(e.target.value); };
  $(".seeds").onchange = e => { choice.seeds = Number(e.target.value); ask(); };
  $(".go").onclick = () => {
    ctx.pushEvent("ask", { change: choice.change, epochs: choice.epochs, seeds: choice.seeds });
    selected = null; // show the new one when it comes
    $(".go").disabled = true;
  };

  function tabs(exps) {
    const box = $(".wi-tabs");
    box.style.display = exps.length > 1 ? "" : "none";
    const dot = e => {
      const v = VERDICT[e.verdict];
      return v ? { good: "#0aac23", warning: "#e8a10f", info: INK3 }[v.level] : "#c2c2c2";
    };
    box.innerHTML = exps.map(e => `<button role="tab" data-id="${e.id}" class="${e.id === current(exps).id ? "on" : ""}" title="${esc(e.label)}"><i style="background:${dot(e)}"></i>${e.id} · ${esc(e.label)}${e.epoch != null ? ` @${e.epoch + 1}` : ""}</button>`).join("");
    box.querySelectorAll("button").forEach(b => (b.onclick = () => { selected = Number(b.dataset.id); draw(); }));
  }

  const current = exps => exps.find(e => e.id === selected) || exps[exps.length - 1];

  function head(exps) {
    const b = data.base;
    const parts = [];
    if (b) parts.push(`${b.name} ${b.status === "running" ? `at epoch ${(b.epoch ?? -1) + 1}` : b.status}`);
    if (exps.length) parts.push(`${exps.length} experiment${exps.length > 1 ? "s" : ""}`);
    if (!data.alive) parts.push("closed");
    $(".head").textContent = parts.join(" · ");
  }

  function verdictNote(e) {
    const v = e.verdict === "unclear" && e.n === 0 ? { level: "info", tag: "nothing to compare" } : VERDICT[e.verdict];
    const title = `${e.label}${e.epoch != null ? ` from epoch ${e.epoch + 1}` : ""}`;
    if (v) return note({ level: v.level, tag: v.tag, title: "", text: e.text, why: e.warnings.join(" ") });
    const tag = e.status === "waiting" ? "waiting" : e.status === "missed" ? "did not start" : `epoch ${e.reached != null ? e.reached - e.epoch : 0} of ${e.epochs}`;
    return `<div class="tv-note" style="border-color:#e3e3e6;border-left-color:#c2c2c2;background:#fafafb"><span class="lv" style="color:${INK2}">${esc(tag)}</span><b>${esc(title)}</b><div>${esc(e.text)}</div>${e.warnings.length ? `<div class="why">${esc(e.warnings.join(" "))}</div>` : ""}</div>`;
  }

  function stats(e) {
    if (e.diff == null) return "";
    const [lo, hi] = e.interval || [null, null];
    const k = e.reached - e.epoch;
    const stat = (v, l) => `<div class="tv-stat"><div class="v num">${v}</div><div class="l">${l}</div></div>`;
    return `<div class="tv-stats">${[
      stat(esc(signed(e.diff)), `treatment − placebo, ${esc(metricName(e.metric))} after ${k} epoch${k > 1 ? "s" : ""}`),
      stat(lo == null ? "-" : `${esc(n3(lo))} to ${esc(n3(hi))}`, "95% interval"),
      stat(`${e.wins} of ${e.n}`, "pairs where the change did better"),
      stat(esc(n3(e.spread)), "placebo spread (chance)"),
    ].join("")}</div>`;
  }

  // Every curve starts at the value the branches forked from. Epochs counted from 1.
  function chart(e, canvas) {
    const start = e.origin != null ? [[e.epoch + 1, e.origin]] : [];
    const line = (pick, key2) => start.concat(e.curve.filter(p => p[key2]).map(p => [p.epoch + 1, p[key2][pick]]));
    const band = key2 => (e.origin != null ? [[e.epoch + 1, e.origin, e.origin]] : []).concat(e.curve.filter(p => p[key2]).map(p => [p.epoch + 1, p[key2].min, p[key2].max]));
    const perSeed = role => e.seeds.map(s => start.concat(e.curve.map(p => {
      const hit = p.seeds.find(([seed, r]) => seed === s && r === role);
      return hit ? [p.epoch + 1, hit[2]] : null;
    }).filter(Boolean)));
    const base = start.concat(e.curve.filter(p => typeof p.base === "number").map(p => [p.epoch + 1, p.base]));
    const series = [
      ...perSeed("placebo").map(points => ({ color: PLACEBO, faint: true, points })),
      ...perSeed("treatment").map(points => ({ color: TREAT, faint: true, points })),
      { label: "placebo (mean)", color: PLACEBO, band: band("placebo"), points: line("mean", "placebo") },
      { label: `${e.label} (mean)`, color: TREAT, band: band("treatment"), points: line("mean", "treatment") },
    ];
    if (base.length > 1) series.push({ label: "the training itself", color: INK, dashed: true, width: 1.5, points: base });
    const width = Math.max(320, Math.min(640, widthOf(ctx.root, 360, 920) - 290));
    return lineChart(canvas, { series, width, height: 250, xLabel: "epoch", integerX: true, empty: e.status === "waiting" ? `Starts at the end of an epoch of ${e.from}.` : e.status === "missed" ? (e.error ? `${e.from} did not run it: ${e.error}.` : `${e.from} ended before the epoch asked.`) : nothing(e) || "Waiting for the first epoch of the branches." });
  }

  // Why there is no curve and no pair, when it is not that the branches are still to train.
  const nothing = e => e.unreported ? `No branch reports "${e.metric}".`
    : e.verdict === "unclear" && e.n === 0 ? "No pair has a value to compare." : "";

  // The difference of each pair, the interval of their mean, and zero.
  function pairsSvg(e) {
    const pairs = e.pairs.filter(p => typeof p.treatment === "number" && typeof p.placebo === "number");
    if (!pairs.length) return "";
    const diffs = pairs.map(p => p.treatment - p.placebo);
    const [lo, hi] = e.interval || [Math.min(...diffs), Math.max(...diffs)];
    const ext = Math.max(...diffs.map(Math.abs), Math.abs(lo), Math.abs(hi), e.spread || 0) * 1.15 || 1;
    const W = 250, H = 92, L = 12, R = W - 12, T = 16;
    const X = v => L + ((v + ext) / (2 * ext)) * (R - L);
    const ticks = niceTicks(-ext, ext, 4), f = tickFormat(ticks);
    const better = e.lower ? "left" : "right";
    let s = `<svg width="${W}" height="${H}" role="img" aria-label="difference of each pair">`;
    // Chance: half the placebo's spread each side of zero.
    s += `<text x="${better === "left" ? L : R}" y="10" font-size="10.5" fill="${INK2}" text-anchor="${better === "left" ? "start" : "end"}">${better === "left" ? "← the change does better" : "the change does better →"}</text>`;
    if (e.spread) s += `<rect x="${X(-e.spread / 2)}" y="${T + 4}" width="${Math.max(1, X(e.spread / 2) - X(-e.spread / 2))}" height="48" fill="${PLACEBO}" opacity=".16" rx="3"><title>placebo spread: ${esc(n3(e.spread))}, centered on 0</title></rect>`;
    s += `<line x1="${X(0)}" x2="${X(0)}" y1="${T}" y2="${T + 56}" stroke="#9a9aa2" stroke-dasharray="2 2"/>`;
    if (e.interval) s += `<line x1="${X(lo)}" x2="${X(hi)}" y1="${T + 42}" y2="${T + 42}" stroke="${INK}" stroke-width="2" stroke-linecap="round"><title>95% interval of the mean: ${esc(n3(lo))} to ${esc(n3(hi))}</title></line><line x1="${X(e.diff)}" x2="${X(e.diff)}" y1="${T + 35}" y2="${T + 49}" stroke="${INK}" stroke-width="2"/>`;
    diffs.forEach((d, i) => { s += `<circle cx="${X(d)}" cy="${T + 12 + (i % 4) * 6}" r="4.5" fill="${TREAT}" stroke="white" stroke-width="1.5"><title>seed ${pairs[i].seed}: ${esc(signed(d))}</title></circle>`; });
    for (const t of ticks) if (Math.abs(t) <= ext) s += `<text x="${X(t)}" y="${H - 4}" font-size="10" fill="${INK3}" text-anchor="middle">${esc(f(t))}</text>`;
    return s + `</svg>`;
  }

  function pairsTable(e) {
    const rows = e.pairs.filter(p => p.treatment != null || p.placebo != null);
    if (!rows.length) return "";
    return `<table class="tv wi-pairs"><tr><th>seed</th><th class="n">placebo</th><th class="n">change</th><th class="n">diff.</th></tr>${rows.map(p =>
      `<tr><td>${p.seed}</td><td class="n">${esc(n3(p.placebo))}</td><td class="n">${esc(n3(p.treatment))}</td><td class="n">${typeof p.treatment === "number" && typeof p.placebo === "number" ? esc(signed(p.treatment - p.placebo)) : "-"}</td></tr>`).join("")}</table>`;
  }

  function examples(e) {
    const x = e.examples;
    if (!data.examples) return "";
    if (!x) return e.status === "done" ? "" : `<div class="wi-ex tv-sub">The examples it moved come when every branch has ended.</div>`;
    if (x.state === "computing") return `<div class="wi-ex tv-sub">Running the ${2 * e.seeds.length} branches on the examples…</div>`;
    if (x.state === "failed") return `<div class="wi-ex tv-sub">The examples could not be computed with the model given.</div>`;
    const up = x.kind === "class" ? "became right" : "closer", down = x.kind === "class" ? "became wrong" : "further";
    let html = `<div class="wi-ex"><div class="tv-panel-title">The examples it moved</div><div class="tv-caption" style="margin-top:0">${esc(x.text)}</div>`;
    if (x.by_class && x.by_class.length) {
      // Bars are shares of each class: a class of 50 with 1 moved is a short bar.
      const share = c => Math.max(c.improved, c.worsened) / Math.max(1, c.total);
      const max = Math.max(0.1, ...x.by_class.map(share));
      html += `<div class="wi-classes">${x.by_class.map(c => `
        <span>${esc(c.name)}</span>
        <span class="bar" title="${esc(c.name)}: ${c.improved} ${up}, ${c.worsened} ${down}, of ${c.total}">
          <span style="right:50%;width:${(50 * c.worsened) / Math.max(1, c.total) / max}%;background:${NEGATIVE}"></span>
          <span style="left:50%;width:${(50 * c.improved) / Math.max(1, c.total) / max}%;background:${POSITIVE}"></span>
          <i class="mid"></i>
        </span>
        <span class="tv-sub">${c.worsened ? `−${c.worsened}` : "0"} / +${c.improved} of ${c.total}</span>`).join("")}</div>`;
      html += `<div class="tv-key" style="margin:0 0 6px">${key("box", NEGATIVE, down)}${key("box", POSITIVE, up)}</div>`;
    }
    const rows = (label, list) => (list.length ? `<div class="wi-rows"><span class="lab">${label}</span>${list.slice(0, 16).map(r => `<button data-row="${r}" title="pick row ${r} in the linked widgets">${r}</button>`).join("")}${list.length > 16 ? `<span class="tv-sub">+${list.length - 16}</span>` : ""}</div>` : "");
    html += rows(up, x.rows.improved) + rows(down, x.rows.worsened);
    return html + `</div>`;
  }

  function continueFoot(e, running) {
    const own = data.source === "events";
    const what = e.adopted ? `${esc(e.from)} went on with ${esc(e.label)}`
      : !running ? "the training it came from has ended"
      : own ? `${esc(e.from)} goes on with ${esc(e.label)} from the end of its current epoch`
      : `forks ${esc(e.from)} with ${esc(e.label)} at the end of its current epoch, to train on to the end`;
    const off = e.adopted || !running ? " disabled" : "";
    return `<div class="wi-foot"><button class="continue"${off}>${e.adopted ? "Continued" : "Continue with it"}</button><span class="tv-sub">${what}</span></div>`;
  }

  function draw() {
    const exps = data.experiments || [];
    head(exps);
    ask();
    tabs(exps);
    const body = $(".body");
    if (!exps.length) {
      const how = !data.askable && data.source === "events" ? "The training asks its own (<code>run.what_if</code> in Python; with <code>train=</code> and <code>state=</code> in <code>run.start()</code>, it is asked from here too):"
        : data.changes.length ? "Pick a change and press <b>What if?</b>:" : "Ask one with <code>Tycho.WhatIf.ask/3</code>:";
      body.innerHTML = `<div class="tv-empty">No experiment yet. ${how} branches with the change and as many without it start from the same state, and the ones without it show how far chance alone goes.</div>`;
      geo = null;
      return;
    }
    const e = current(exps);
    const running = data.alive && data.base && data.base.status === "running";
    body.innerHTML = `
      ${verdictNote(e)}
      ${stats(e)}
      <div class="wi-grid">
        <div class="wi-chart"><div class="tv-panel-title">${esc(metricName(e.metric))}, by epoch</div><canvas class="chart"></canvas><div class="wi-tip tv-tip" hidden></div>
          <div class="tv-key">${key("box", "rgba(138,138,148,.35)", "placebo: chance alone (min to max)")}${key("box", "rgba(37,125,224,.3)", "with the change")}${key("line", TREAT, "means")}${key("dash", INK, "the training itself")}</div>
        </div>
        <div class="wi-side">
          <div class="tv-panel-title">Pair by pair</div>
          <div class="tv-sub">same batches, same dropout: only the change differs</div>
          ${pairsSvg(e) || `<div class="tv-sub" style="padding:10px 0">${esc(nothing(e) || "no pair has an epoch yet")}</div>`}
          ${e.interval ? `<div class="tv-sub">dots: each pair · bar: the 95% interval of their mean · gray: the placebo's spread</div>` : ""}
          ${pairsTable(e)}
        </div>
      </div>
      ${examples(e)}
      ${e.verdict !== "pending" && data.askable ? continueFoot(e, running) : ""}`;
    geo = chart(e, body.querySelector(".chart"));
    hover(body.querySelector(".chart"), body.querySelector(".wi-tip"), () => geo, "epoch");
    body.querySelectorAll("[data-row]").forEach(b => (b.onclick = () => ctx.pushEvent("select", { row: Number(b.dataset.row) })));
    const cont = body.querySelector(".continue");
    if (cont) cont.onclick = () => { ctx.pushEvent("continue", { id: e.id }); cont.disabled = true; cont.textContent = data.source === "events" ? "Asked" : "Forked"; };
  }

  draw();

  // Last: Livebook hands over an event that came early inside this call.
  ctx.handleEvent("update", next => { data = next; draw(); });
}
