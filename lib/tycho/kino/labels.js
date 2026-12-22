// Widget for Tycho.Kino.Labels: how well each label of several is told, in one table; and one
// of them up close: what each threshold finds and how much of it is right, its average precision
// by epoch, and the rows where the model is most surely wrong.
import { esc, mount, note, num, pct, share, key, player, widthOf, said, epochName, awaits, ACCENT, INK, INK3, SURFACE, SERIES } from "./ui.js";
import { pushThinned } from "./history.js";
import { lineChart, hover } from "./chart.js";

const BEST = SERIES[1];

export function init(ctx, data) {
  if (awaits(ctx, data, init)) return;
  const $ = mount(ctx, `
    <style>
      .lb-scroll { max-height: 460px; overflow: auto; border: 1px solid var(--line); border-radius: 10px; }
      .lb-scroll table { width: 100%; }
      .lb-scroll th { position: sticky; top: 0; background: white; z-index: 1; padding: 0 !important; }
      .lb-scroll th button { border: 0; box-shadow: none; background: none; height: 28px; width: 100%; padding: 0 10px; color: var(--ink2); }
      .lb-scroll th.n button { justify-content: flex-end; }
      .lb-scroll th:not(.n) button { justify-content: flex-start; }
      .lb-scroll th[aria-sort=ascending] button, .lb-scroll th[aria-sort=descending] button { color: var(--ink); }
      .lb-name { max-width: 240px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
      .lb-ap { display: flex; align-items: center; justify-content: flex-end; gap: 8px; }
      .lb-bar { position: relative; width: 90px; height: 8px; border-radius: 4px; background: #efeff1; flex: none; }
      .lb-bar i { position: absolute; left: 0; top: 0; height: 8px; border-radius: 4px; background: ${ACCENT}; }
      .lb-bar b { position: absolute; top: -2px; width: 2px; height: 12px; background: ${INK}; }
      .lb-scroll svg { display: block; }
      .lb-part { margin-top: 18px; }
      .lb-two { display: flex; flex-wrap: wrap; gap: 14px 24px; margin: 8px 0; }
      .lb-cell { position: relative; }
      .lb-rows { overflow-x: auto; }
      .lb-tags { display: flex; flex-wrap: wrap; gap: 3px; }
      .lb-tags .this { background: #eaf3fd; color: var(--accent-ink); }
    </style>
    <div class="lb">
      <div class="tv-error"></div>
      <div class="muted left" style="font-size:12px"></div>
      <div class="tv-head"><span class="tv-title">Labels</span><span class="tv-sub about"></span></div>
      <div class="tv-time"><button class="play"></button><input type="range" class="epochs" min="0" max="0" value="0" aria-label="Epoch"><span class="tv-sub epoch"></span></div>
      <div class="tv-stats"></div>
      <div class="findings"></div>
      <div class="tv-bar find"><input type="search" placeholder="Find a label" aria-label="Find a label"></div>
      <div class="lb-scroll"><table class="tv-table"></table></div>
      <div class="tv-caption all"></div>
      <div class="lb-part one">
        <div class="tv-head"><span class="tv-title name"></span><span class="tv-sub what"></span></div>
        <div class="muted advice"></div>
        <div class="lb-two">
          <div class="lb-cell curve"><div class="tv-panel-title">What each threshold finds, and how much of it is right</div><canvas></canvas><div class="tv-tip" hidden></div><div class="tv-key"></div></div>
          <div class="lb-cell by-epoch"><div class="tv-panel-title">Average precision by epoch</div><canvas></canvas><div class="tv-tip" hidden></div><div class="tv-key"></div></div>
        </div>
        <div class="lb-rows"></div>
      </div>
    </div>`);

  const K = data.names.length, N = data.n;
  const ok = Number.isFinite;
  let epochs = data.epochs, last = data.last;
  let at = epochs.length - 1, follow = true;
  // The label up close: the one that most rows have, until another is chosen.
  let picked = data.there.indexOf(Math.max(...data.there));
  let sort = ["there", -1], query = "", row = null;
  let geo = {}, width = 0;

  const some = (n, what) => `${n} ${what}${n === 1 ? "" : "s"}`;
  const ratio = (a, b) => (b ? a / b : null);
  const chance = k => data.there[k] / N;
  const floats = s => new Float32Array(Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer);
  const at3 = t => String(+t.toPrecision(3));

  // What epoch e says of label k.
  function of(e, k) {
    const there = data.there[k], [count, found, ap, auc] = e ? e.labels[k] : [null, null, null, null];
    return {
      k, name: data.names[k], there, said: count, found, ap, auc,
      recall: ratio(found, count === null ? 0 : there), precision: ratio(found, count),
      f1: count === null ? null : ratio(2 * found, count + there),
    };
  }

  // ---------- all the labels ----------

  function header() {
    const e = epochs[at], m = e && e.metrics;
    $(".about").textContent = `${some(K, "label")}, ${N} rows${N < data.rows ? ` of ${data.rows}` : ""}`;
    const slider = $(".epochs");
    slider.max = Math.max(0, epochs.length - 1); slider.value = Math.max(0, at);
    $(".epoch").textContent = e ? epochName(e.epoch) : data.ended || "waiting for the first epoch…";
    const tile = (v, l) => `<div class="tv-stat"><div class="v">${v}</div><div class="l">${esc(l)}</div></div>`;
    $(".tv-stats").innerHTML = !m ? "" : !ok(m.right) ? `<div class="muted">Nothing to measure: the predictions of this epoch are not all numbers (NaN). Did the training diverge?</div>` : [
      tile(num(m.average_precision), "average precision, mean of the labels"),
      tile(num(m.f1), "F1 of all the answers"),
      tile(num(m.macro_f1), "F1, mean of the labels"),
      tile(pct(m.right), `answers right (${pct(m.always)} with always the more common)`),
      tile(pct(m.rows_right), "rows with every label right"),
    ].join("");
    const findings = (last && last.findings) || [];
    const old = at < epochs.length - 1 && findings.length;
    $(".findings").innerHTML = (old ? `<div class="muted" style="font-size:12px">at the last epoch, not at the one shown</div>` : "") +
      findings.map(f => note({ level: f.level, title: f.title, text: f.detail, why: f.hint })).join("");
  }

  const COLUMNS = [
    ["name", "label", ""], ["there", "rows with it", "How many of the rows have the label"],
    ["ap", "average precision", "How well the rows with the label come first. The mark is what it would be by chance"],
    ["recall", "found", "The share of the rows with the label where it is answered"],
    ["precision", "right", "The share of its answers that are right"],
    ["f1", "F1", "The harmonic mean of the two"], ["", "by epoch", "The average precision of each epoch, from 0 to 1"],
  ];

  function spark(k) {
    const w = 84, h = 20, ps = epochs.map((e, i) => [epochs.length > 1 ? 2 + (i / (epochs.length - 1)) * (w - 4) : w / 2, e.labels[k][2]]).filter(p => ok(p[1]));
    if (!ps.length) return "";
    const y = v => h - 2 - v * (h - 4), here = ps.find(p => epochs.length > 1 ? Math.abs(p[0] - (2 + (at / (epochs.length - 1)) * (w - 4))) < 1e-6 : true);
    return `<svg width="${w}" height="${h}" aria-hidden="true"><polyline fill="none" stroke="${ACCENT}" stroke-width="1.5" points="${ps.map(p => `${p[0].toFixed(1)},${y(p[1]).toFixed(1)}`).join(" ")}"/>${here ? `<circle cx="${here[0].toFixed(1)}" cy="${y(here[1]).toFixed(1)}" r="2.5" fill="${ACCENT}"/>` : ""}</svg>`;
  }

  function table() {
    const e = epochs[at], [by, way] = sort;
    $(".find").style.display = K > 20 ? "" : "none";
    const rows = data.names.map((_, k) => of(e, k)).filter(r => r.name.toLowerCase().includes(query));
    // What is not known goes last, either way.
    rows.sort((a, b) => {
      const [u, v] = [a[by], b[by]];
      if (by === "name") return way * u.localeCompare(v);
      return ok(u) && ok(v) ? way * (u - v) || a.k - b.k : ok(v) - ok(u) || a.k - b.k;
    });
    const box = $(".lb-scroll"), top = box.scrollTop;
    const bar = r => !ok(r.ap) ? `<span class="muted">-</span>` : `<div class="lb-ap">${num(+r.ap.toFixed(3))}<span class="lb-bar" title="by chance ${num(+chance(r.k).toPrecision(2))}"><i style="width:${(100 * r.ap).toFixed(1)}%"></i><b style="left:${(100 * chance(r.k)).toFixed(1)}%"></b></span></div>`;
    $(".lb-scroll table").innerHTML = `<thead><tr>${COLUMNS.map(([id, text, tip]) => {
      const cls = id === "name" || id === "" ? "" : ` class="n"`;
      if (!id) return `<th${cls} title="${tip}"><button disabled style="opacity:1;cursor:default">${text}</button></th>`;
      const on = id === by;
      return `<th${cls}${on ? ` aria-sort="${way > 0 ? "ascending" : "descending"}"` : ""}><button data-by="${id}" title="${tip}">${text}${on ? (way > 0 ? " ↑" : " ↓") : ""}</button></th>`;
    }).join("")}</tr></thead><tbody>${rows.map(r => `<tr class="row${r.k === picked ? " picked" : ""}" data-k="${r.k}" tabindex="0" aria-selected="${r.k === picked}">
      <td><div class="lb-name" title="${esc(r.name)}">${esc(r.name)}</div></td><td class="n">${r.there}</td><td class="n">${bar(r)}</td>
      <td class="n">${r.said === null || !r.there ? "-" : `${r.found} <span class="muted">(${share(r.recall)})</span>`}</td>
      <td class="n">${r.said === null ? "-" : r.said === 0 ? `<span class="muted">never answered</span>` : `${share(r.precision)} <span class="muted">of ${r.said}</span>`}</td>
      <td class="n">${ok(r.f1) ? num(+r.f1.toFixed(3)) : "-"}</td><td>${spark(r.k)}</td></tr>`).join("")}</tbody>`;
    box.scrollTop = top;
    if (!rows.length) $(".lb-scroll tbody").innerHTML = `<tr><td colspan="7" class="muted">No label with that in its name.</td></tr>`;
    for (const b of box.querySelectorAll("button[data-by]")) b.onclick = () => {
      const id = b.dataset.by;
      sort = [id, id === by ? -way : id === "name" ? 1 : -1];
      table();
      const again = box.querySelector(`button[data-by="${id}"]`);
      if (again) again.focus();
    };
    for (const tr of box.querySelectorAll("tr.row")) {
      const choose = () => { picked = Number(tr.dataset.k); draw(); };
      tr.onclick = choose;
      tr.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); choose(); box.querySelector(`tr[data-k="${picked}"]`).focus(); } };
    }
    const same = data.thresholds.every(t => t === data.thresholds[0]);
    $(".all").textContent = `A label is answered from a probability of ${same ? at3(data.thresholds[0]) : "its own threshold"} on. Click a label to look at it up close.`;
  }

  // ---------- one of them ----------

  const best = () => (last && at === epochs.length - 1 ? last.best[picked] : null);

  function one() {
    const e = epochs[at], r = of(e, picked), t = data.thresholds[picked];
    $(".name").textContent = r.name;
    $(".what").textContent = !e || r.said === null ? "" : `${r.there} of the ${N} rows have it · found in ${r.found}, with ${some(r.said - r.found, "false alarm")}${ok(r.ap) ? ` · average precision ${num(+r.ap.toFixed(3))} (by chance ${num(+chance(picked).toPrecision(2))}), AUC ${num(+r.auc.toFixed(3))}` : ""}`;
    const b = best();
    $(".advice").textContent = b && b.f1 > (r.f1 || 0) + 0.005
      ? `From ${at3(b.threshold)} on in place of ${at3(t)}, it would find ${b.found} of the ${r.there}, with ${some(b.alarms, "false alarm")}: F1 ${num(+b.f1.toFixed(3))} in place of ${num(+(r.f1 || 0).toFixed(3))}. Tycho.Labels.thresholds/3 has one for each label.`
      : "";

    const w = width < 700 ? width : Math.floor((width - 24) / 2);
    for (const cell of [".curve", ".by-epoch"]) $(cell).style.width = `${w}px`;
    const flat = e ? floats(e.points[picked]) : [];
    const points = [];
    for (let i = 0; i < flat.length; i += 3) points.push({ t: flat[i], found: flat[i + 1], alarms: flat[i + 2] });
    const spots = points.filter(p => p.found + p.alarms > 0).map(p => ({ ...p, x: p.found / r.there, y: p.found / (p.found + p.alarms) }));
    const now = r.said && ok(r.ap) ? { x: r.recall, y: r.precision, t, found: r.found, alarms: r.said - r.found } : null;
    const then = b && b.found + b.alarms > 0 ? { x: b.recall, y: b.precision, t: b.threshold, found: b.found, alarms: b.alarms } : null;
    // The curve is thinned: the two marks are on it.
    const drawn = spots.concat([now, then].filter(Boolean)).sort((a, b) => a.found - b.found || a.alarms - b.alarms);
    const canvas = $(".curve canvas");
    const by = ok(r.ap) ? chance(picked) : null;
    geo.curve = lineChart(canvas, {
      width: w, height: 240, xLabel: "share of its rows found", xDomain: [0, 1], yDomain: [0, 1],
      empty: !e ? "No epochs yet." : data.there[picked] ? "Nothing to tell apart: every row has it." : "None of these rows has it.",
      series: [{ label: "by chance", color: INK3, dashed: true, bare: true, width: 1.5, points: spots.length && by !== null ? [[0, by], [1, by]] : [] },
        { label: "right", color: ACCENT, bare: true, points: drawn.map(p => [p.x, p.y]) }],
    });
    if (geo.curve) {
      const g = canvas.getContext("2d");
      const dot = (p, color, hollow) => {
        g.beginPath(); g.arc(geo.curve.X(p.x), geo.curve.Y(p.y), 5, 0, 2 * Math.PI);
        g.fillStyle = hollow ? SURFACE : color; g.strokeStyle = hollow ? color : SURFACE; g.lineWidth = 2; g.fill(); g.stroke();
      };
      if (now) dot(now, INK);
      if (then) dot(then, BEST, true);
      geo.curve.spots = [now, then].filter(Boolean).concat(spots);
    }
    $(".curve .tv-key").innerHTML = !geo.curve ? "" : key("line", ACCENT, "share of its answers right") + key("dash", INK3, "by chance") +
      (now ? key("dot", INK, `from ${at3(t)} on, as it is`) : `<span>never answered from ${at3(t)} on</span>`) + (then ? key("ring", BEST, `from ${at3(b.threshold)} on, the best F1 to expect`) : "");

    const line = f => epochs.map(x => [x.epoch + 1, f(x)]).filter(p => ok(p[1]));
    geo.epochs = lineChart($(".by-epoch canvas"), {
      width: w, height: 240, xLabel: "epoch", integerX: true, empty: "No average precision yet.",
      series: [{ label: "mean of the labels", color: INK3, bare: true, width: 1.5, points: line(x => x.metrics.average_precision) }, { label: r.name, color: ACCENT, points: line(x => x.labels[picked][2]) }],
    });
    if (geo.epochs && e && epochs.length > 1) {
      const g = $(".by-epoch canvas").getContext("2d"), x = Math.round(geo.epochs.X(e.epoch + 1)) + 0.5;
      g.save(); g.strokeStyle = INK3; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(x, geo.epochs.box.t); g.lineTo(x, geo.epochs.box.b); g.stroke(); g.restore();
    }
    $(".by-epoch .tv-key").innerHTML = geo.epochs ? key("line", ACCENT, r.name) + key("line", INK3, "mean of the labels") : "";
    lists();
  }

  function lists() {
    const box = $(".lb-rows"), w = last && last.wrong[picked];
    if (!w) { box.innerHTML = ""; return; }
    const name = data.names[picked];
    const tags = ks => ks.length ? `<div class="lb-tags">${ks.slice(0, 12).map(k => `<span class="tv-chip${k === picked ? " this" : ""}">${esc(data.names[k])}</span>`).join("")}${ks.length > 12 ? `<span class="muted">and ${ks.length - 12} more</span>` : ""}</div>` : `<span class="muted">none</span>`;
    const part = (title, rows, none) => `<tr><td colspan="${data.text ? 5 : 4}" style="padding-top:12px"><b>${esc(title)}</b>${rows.length ? "" : ` <span class="muted">${esc(none)}</span>`}</td></tr>` +
      rows.map(r => `<tr class="row${r.row === row ? " picked" : ""}" data-row="${r.row}"><td class="n">${r.row}</td>${data.text ? `<td>${said(r.text)}</td>` : ""}<td class="n">${num(+r.p.toPrecision(3))}</td><td>${tags(r.labels)}</td><td>${tags(r.said)}</td></tr>`).join("");
    box.innerHTML = `<div class="tv-panel-title">Where it is most surely wrong${at < epochs.length - 1 ? ` <span class="muted" style="font-weight:400">at the last epoch</span>` : ""}</div>
      <table class="tv-table"><tr><th class="n">row</th>${data.text ? "<th>text</th>" : ""}<th class="n">probability</th><th>its labels</th><th>answered</th></tr>
      ${part(`Have “${name}”, and it was missed`, w.missed, "none")}${part(`Do not have “${name}”, and it was answered`, w.alarms, "none")}</table>`;
    for (const tr of box.querySelectorAll("tr.row")) tr.onclick = () => {
      row = Number(tr.dataset.row);
      if (data.linked) ctx.pushEvent("select", { row });
      lists();
    };
  }

  // ---------- all of it ----------

  function draw() {
    width = widthOf(ctx.root, 320, 1100);
    header(); table(); one();
  }

  hover($(".by-epoch canvas"), $(".by-epoch .tv-tip"), () => geo.epochs, "epoch");
  {
    const canvas = $(".curve canvas"), tip = $(".curve .tv-tip");
    canvas.onmousemove = ev => {
      const g = geo.curve, rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      let near = null, d = 900;
      for (const p of (g && g.spots) || []) { const dd = (g.X(p.x) - mx) ** 2 + (g.Y(p.y) - my) ** 2; if (dd < d) { d = dd; near = p; } }
      if (!near) { tip.hidden = true; return; }
      tip.innerHTML = `<div>from <b>${at3(near.t)}</b> on</div><div>finds <b>${near.found}</b> of ${data.there[picked]} (${share(near.x)}), with <b>${near.alarms}</b> ${near.alarms === 1 ? "false alarm" : "false alarms"}</div><div>${share(near.y)} of its answers right, F1 ${num(+((2 * near.found) / (near.found + near.alarms + data.there[picked])).toFixed(3))}</div>`;
      tip.hidden = false;
      tip.style.left = `${Math.max(0, Math.min(canvas.offsetLeft + mx + 14, canvas.offsetLeft + rect.width - tip.offsetWidth))}px`;
      tip.style.top = `${canvas.offsetTop + my + 14}px`;
    };
    canvas.onmouseleave = () => { tip.hidden = true; };
  }

  $(".find input").oninput = ev => { query = ev.target.value.trim().toLowerCase(); table(); };
  $(".epochs").oninput = ev => { play.stop(); at = Number(ev.target.value); follow = at === epochs.length - 1; draw(); };
  const play = player($(".play"), first => {
    if (!epochs.length) return false;
    if (at >= epochs.length - 1) { if (!first) { follow = true; return false; } at = 0; } else at++;
    follow = false; draw();
  });

  const complain = message => { $(".tv-error").textContent = message ? `Could not measure: ${message}` : ""; };
  complain(data.error);
  $(".left").textContent = data.left || "";
  draw();
  if (window.ResizeObserver) new ResizeObserver(() => { if (Math.abs(widthOf(ctx.root, 320, 1100) - width) > 2) draw(); }).observe(ctx.root);

  // Last: events that arrived before the module loaded are delivered right away.
  ctx.handleEvent("update", u => {
    const shown = epochs[at];
    for (const e of u.epochs) pushThinned(epochs, e, data.keep);
    last = u.last;
    complain(u.error);
    const still = epochs.indexOf(shown);
    at = (follow && !play.playing()) || still < 0 ? epochs.length - 1 : still;
    draw();
  });
  ctx.handleEvent("select", s => { row = s.row; lists(); });
  ctx.handleEvent("left", ({ text }) => { $(".left").textContent = text; });
  ctx.handleEvent("error", ({ message }) => complain(message));
  // The training ended before the end of its first epoch: said in place of waiting for it.
  ctx.handleEvent("ended", text => { data.ended = text; draw(); });
  ctx.handleEvent("reset", () => {
    play.stop(); complain(""); data.ended = null; $(".left").textContent = "";
    epochs = []; last = null; at = -1; follow = true; draw();
  });
}
