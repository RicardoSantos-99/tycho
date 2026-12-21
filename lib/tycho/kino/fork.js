// Widget for Tycho.Kino.Fork: a metric by epoch with a line per branch (each starts
// where it forked from its parent), the branches with Stop / Keep only this, and a Fork
// button per set of variants.
import { esc, seriesColor, mount } from "./ui.js";
import { fmt, bestWord, lineChart, hover } from "./chart.js";

const STATUS = {
  waiting: ["#949494", "waiting"],
  starting: ["#949494", "starting"],
  running: ["#0aac23", "running"],
  completed: ["#257de0", "done"],
  halted: ["#d23637", "stopped"],
  failed: ["#c42b2c", "failed"],
};

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .fk-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 6px; }
      .fk button.stop { color: #c42b2c; border-color: #f3c9c9; }
      .fk-cell { position: relative; display: inline-block; }
      .fk table { border-collapse: collapse; margin-top: 8px; font-size: 12px; }
      .fk th, .fk td { padding: 3px 9px; text-align: left; border-bottom: 1px solid #f2f2f4; }
      .fk td.n { text-align: right; font-variant-numeric: tabular-nums; }
      .fk tr.best td.v { font-weight: 700; }
      .fk-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 5px; }
      .fk-forks { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    </style>
    <div class="fk">
      <div class="fk-bar"><b>Forks</b><label class="muted">metric <select class="metric"></select></label><label class="muted"><input type="checkbox" class="log"> log scale</label><span class="muted summary"></span></div>
      <div class="fk-cell"><canvas class="chart"></canvas><div class="fk-tip tv-tip" hidden></div></div>
      <div class="muted" style="font-size:12px">each branch starts at its parent's value where it forked · dashed: stopped · bold in the table: the <span class="word">best</span> now</div>
      <div class="table"></div>
      <div class="fk-forks"></div>
    </div>`);
  let metric = data.metric, geo = null, from = null, log = null; // null: chosen from the values

  $(".metric").onchange = e => { metric = e.target.value; log = null; draw(); };
  $(".log").onchange = e => { log = e.target.checked; draw(); };

  const color = i => seriesColor(i);
  const value = (b, e) => { const h = b.history.find(([x]) => x === e); return h ? h[1][metric] : undefined; };
  const last = b => { for (let i = b.history.length - 1; i >= 0; i--) { const v = b.history[i][1][metric]; if (typeof v === "number") return [b.history[i][0], v]; } return null; };

  function draw() {
    const sel = $(".metric");
    const opts = data.metrics.length ? data.metrics : [metric];
    sel.innerHTML = opts.map(m => `<option${m === metric ? " selected" : ""}>${esc(m)}</option>`).join("");

    const bs = data.branches;
    const byName = Object.fromEntries(bs.map(b => [b.name, b]));
    // A fork process that is gone (closed, or replaced by a cell evaluated again): what
    // it showed last, without the buttons.
    const open = data.alive !== false;
    const running = open ? bs.filter(b => b.status === "running").length : 0;
    $(".summary").textContent = (bs.length ? `${bs.length} branch${bs.length > 1 ? "es" : ""}, ${running} running` : "") + (open ? "" : " · closed");

    // Each branch's line starts at its parent's point at the epoch it forked. Epochs are
    // counted from 1 here, and from 0 in the events (and in at: of Tycho.Fork.fork/3).
    const series = bs.map((b, i) => {
      const pts = b.history.map(([e, m]) => [e + 1, m[metric]]);
      const parent = byName[b.parent];
      if (parent && b.forked_at != null) {
        const v = value(parent, b.forked_at);
        if (typeof v === "number") pts.unshift([b.forked_at + 1, v]);
      }
      // A stopped branch, dashed: it ends where it was stopped.
      return { label: b.name, color: color(i), dashed: b.status === "halted" || b.status === "failed", points: pts };
    });
    // A log scale when the values span a wide range (a loss that fell a lot before the
    // forks), so that the branches, close to each other, can be told apart.
    const values = series.flatMap(s => s.points.map(p => p[1])).filter(v => typeof v === "number" && isFinite(v));
    const positive = values.length && values.every(v => v > 0);
    const useLog = positive && (log ?? Math.max(...values) / Math.min(...values) > 4);
    $(".log").checked = !!useLog;
    $(".log").disabled = !positive;
    geo = lineChart($(".chart"), { series, width: 620, height: 260, xLabel: "epoch", integerX: true, log: useLog, empty: "No epochs yet: the forks start when the base run reaches their epoch." });

    // The best branch by its last value.
    const direction = data.directions[metric];
    $(".word").textContent = bestWord(direction);
    const better = (a, b) => (direction === "min" ? a < b : a > b);
    let best = null;
    for (const b of bs) { const l = last(b); if (l && (!best || better(l[1], best[1]))) best = [b.name, l[1]]; }

    $(".table").innerHTML = bs.length ? `<table>
      <tr><th></th><th>branch</th><th>state</th><th>forked at</th><th>epoch</th><th>${esc(metric)}</th><th></th></tr>
      ${bs.map((b, i) => {
        const [c, text] = STATUS[b.status] || STATUS.waiting;
        const l = last(b), live = open && b.status === "running";
        return `<tr class="${best && best[0] === b.name ? "best" : ""}">
          <td><span style="color:${color(i)}">■</span></td>
          <td>${esc(b.name)}</td>
          <td><span class="fk-dot" style="background:${c}"></span>${text}</td>
          <td class="n">${b.forked_at == null ? "-" : b.forked_at + 1}</td>
          <td class="n">${b.epoch == null ? "-" : b.epoch + 1}</td>
          <td class="n v">${l ? fmt(l[1]) : "-"}</td>
          <td><button class="stop" data-stop="${esc(b.name)}"${live ? "" : " disabled"}>Stop</button>
              <button data-keep="${esc(b.name)}"${live && running > 1 ? "" : " disabled"}>Keep only this</button></td>
        </tr>`;
      }).join("")}</table>` : `<div class="muted">No branch yet.</div>`;

    ctx.root.querySelectorAll("[data-stop]").forEach(btn => (btn.onclick = () => ctx.pushEvent("stop", { name: btn.dataset.stop })));
    ctx.root.querySelectorAll("[data-keep]").forEach(btn => (btn.onclick = () => ctx.pushEvent("keep", { name: btn.dataset.keep })));

    const live = open ? bs.filter(b => b.status === "running") : [];
    if (!live.some(b => b.name === from)) from = live.length ? live[0].name : null;
    // A branch forks from a running one: with none running, the row says so instead of
    // offering an empty choice.
    $(".fk-forks").innerHTML = !data.variants.length ? "" : live.length ? `
      <span class="muted">fork from</span>
      ${live.length > 1 ? `<select class="from">${live.map(b => `<option${b.name === from ? " selected" : ""}>${esc(b.name)}</option>`).join("")}</select>` : `<b>${esc(from)}</b>`}
      ${data.variants.map((v, i) => `<button data-set="${i}">Fork: ${esc(v)}</button>`).join("")}
      <span class="muted">at the end of its current epoch</span>` : `
      ${data.variants.map(v => `<button disabled>Fork: ${esc(v)}</button>`).join("")}
      <span class="muted">a fork starts from a running branch; none is running now</span>`;
    const fromSel = $(".from");
    if (fromSel) fromSel.onchange = e => (from = e.target.value);
    ctx.root.querySelectorAll("[data-set]").forEach(btn => (btn.onclick = () => ctx.pushEvent("fork", { set: Number(btn.dataset.set), from })));
  }

  hover($(".chart"), $(".fk-tip"), () => geo, "epoch");
  draw();

  // Last: Livebook hands over an event that came early inside this call. The metric
  // picked stays, unless it was the default one.
  ctx.handleEvent("update", next => {
    if (metric === data.metric || !next.metrics.includes(metric)) metric = next.metric;
    data = next;
    draw();
  });
}
