// Widget for Tycho.Kino.Flight: the loss spikes of a training. For each, the loss of
// the steps before it and of the spike; the examples of its batch by their share of the
// step's gradient (one long bar: one example carried it); and the layers it went to.
import { esc, mount, note, key, widthOf, ACCENT, INK2, INK3, POSITIVE, NEGATIVE, STATUS } from "./ui.js";
import { lineChart, hover } from "./chart.js";

const SPIKE = STATUS.serious;
const SHOWN = 12;

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .fl { max-width: 920px; }
      .fl-tabs { margin: 8px 0 2px; flex-wrap: wrap; max-width: 100%; box-sizing: border-box; }
      .fl-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 14px 24px; align-items: start; margin-top: 8px; }
      @media (max-width: 760px) { .fl-grid { grid-template-columns: 1fr; } }
      .fl-chart { position: relative; }
      .fl-shares { display: grid; grid-template-columns: max-content 1fr 3.4em; gap: 3px 8px; align-items: center; font-size: 12px; margin-top: 6px; }
      .fl-shares .lab { color: ${INK2}; font-variant-numeric: tabular-nums; }
      .fl-shares .bar { position: relative; height: 12px; }
      .fl-shares .bar span { position: absolute; top: 0; height: 12px; border-radius: 3px; }
      .fl-shares .zero { position: absolute; top: -2px; bottom: -2px; width: 1px; background: #c2c2c2; }
      .fl-shares .v { text-align: right; font-variant-numeric: tabular-nums; }
      .fl-rows { width: 100%; margin-top: 10px; }
      .fl-rows td, .fl-rows th { padding: 2px 6px; }
      .fl-layers { display: grid; grid-template-columns: max-content 1fr 3.4em; gap: 3px 8px; align-items: center; font-size: 12px; margin-top: 6px; max-width: 520px; }
      .fl-layers .bar span { display: block; height: 10px; border-radius: 3px; background: ${INK3}; }
      .fl-layers .v { text-align: right; font-variant-numeric: tabular-nums; }
      .fl-sec { margin-top: 14px; }
    </style>
    <div class="fl">
      <div class="tv-head"><span class="tv-title">Loss spikes</span><span class="tv-sub head"></span></div>
      <div class="tv-seg fl-tabs" role="tablist"></div>
      <div class="body"></div>
    </div>`);

  let selected = null; // the spike shown (its index); null: the latest that kept its batch
  let geo = null;

  const n3 = v => (typeof v !== "number" || !Number.isFinite(v) ? "-" : v === 0 ? "0" : Math.abs(v) >= 1e4 || Math.abs(v) < 1e-3 ? v.toExponential(2).replace(/\.?0+e/, "e") : String(Number(v.toPrecision(3))));
  const pct = v => (typeof v === "number" ? `${Math.round(v * 100)}%` : "-");
  const answer = v => (typeof v === "number" ? n3(v) : v == null ? "-" : String(v));
  const current = spikes => spikes.find(s => s.i === selected) || spikes.filter(s => s.kept).pop() || spikes[spikes.length - 1];

  function head(spikes) {
    const parts = [];
    if (data.run) parts.push(data.run);
    parts.push(spikes.length ? `${spikes.length} spike${spikes.length > 1 ? "s" : ""}` : "no spike yet");
    if (!data.live) parts.push("from a recording");
    $(".head").textContent = parts.join(" · ");
  }

  function tabs(spikes) {
    const box = $(".fl-tabs");
    box.style.display = spikes.length > 1 ? "" : "none";
    const on = current(spikes);
    box.innerHTML = spikes.map(s => `<button role="tab" data-i="${s.i}" class="${on && s.i === on.i ? "on" : ""}">step ${s.step} · ×${esc(n3(s.ratio))}</button>`).join("");
    box.querySelectorAll("button").forEach(b => (b.onclick = () => { selected = Number(b.dataset.i); draw(); }));
  }

  function verdict(s) {
    const x = s.explain;
    const title = `Step ${s.step}, epoch ${s.epoch + 1}: ${n3(s.ratio)}× the median loss`;
    if (x && x.state === "model") return note({ level: "warning", tag: "spike", title, text: "Give the widget model: and loss: to see which examples carried this step." });
    if (!x) return note({ level: "warning", tag: "spike", title, text: "Waiting to take this step apart." });
    if (x.state === "computing") return note({ level: "warning", tag: "spike", title, text: "Computing the gradient of each example of the batch…" });
    if (x.state === "failed") return note({ level: "warning", tag: "spike", title, text: "The examples could not be taken apart with the model and loss given." });
    return note({ level: "warning", tag: "spike", title: "", text: x.text });
  }

  function stats(s) {
    const x = s.explain && s.explain.state === "done" ? s.explain : null;
    const stat = (v, l) => `<div class="tv-stat"><div class="v num">${v}</div><div class="l">${l}</div></div>`;
    return `<div class="tv-stats">${[
      stat(esc(n3(s.loss)), "the loss of the step"),
      stat(esc(n3(s.median)), `median of the ${s.window.length} steps before`),
      stat(`×${esc(n3(s.ratio))}`, "the jump"),
      x ? stat(`${x.carry.k} of ${x.n}`, "examples carry half its gradient") : "",
    ].join("")}</div>`;
  }

  function chart(s, canvas) {
    const first = s.step - s.window.length;
    const before = s.window.map((v, k) => [first + k, v]);
    const series = [
      { label: "the steps before", color: ACCENT, points: before.concat([[s.step, s.loss]]) },
      { label: "the spike", color: SPIKE, points: [[s.step, s.loss]] },
      { label: "median before", color: INK3, dashed: true, width: 1.5, points: [[first, s.median], [s.step, s.median]] },
    ];
    const width = Math.max(300, Math.min(520, (widthOf(ctx.root, 360, 920) - 24) / 2));
    return lineChart(canvas, { series, width, height: 220, xLabel: "step", integerX: true });
  }

  // Each example's share of the step's gradient: right of zero with the step, left
  // against it. The largest in size (those against it too), with the step first; the
  // rest summed.
  function shares(x) {
    const top = [...x.examples].sort((a, b) => Math.abs(b.share) - Math.abs(a.share)).slice(0, SHOWN).sort((a, b) => b.share - a.share);
    const rest = x.examples.length > SHOWN ? x.n - SHOWN : 0;
    const restShare = 1 - top.reduce((a, e) => a + e.share, 0);
    const lo = Math.min(0, ...top.map(e => e.share)), hi = Math.max(0.05, ...top.map(e => e.share));
    const X = v => (100 * (v - lo)) / (hi - lo);
    const row = (label, v, tip, color) => `
      <span class="lab">${label}</span>
      <span class="bar" title="${esc(tip)}"><span style="left:${Math.min(X(0), X(v))}%;width:${Math.max(0.6, Math.abs(X(v) - X(0)))}%;background:${color}"></span><i class="zero" style="left:${X(0)}%"></i></span>
      <span class="v">${esc(pct(v))}</span>`;
    let html = `<div class="fl-shares">${top.map(e => row(who(e), e.share,
      `${who(e)}: loss ${n3(e.loss)}, target ${answer(e.target)}, predicted ${answer(e.prediction)}; its own gradient's length ${n3(e.norm)}`,
      e.share >= 0 ? POSITIVE : NEGATIVE)).join("")}`;
    if (rest > 0) html += `<span class="lab">${rest} others</span><span class="tv-sub">together</span><span class="v">${esc(pct(restShare))}</span>`;
    return html + `</div><div class="tv-key" style="margin-top:6px">${key("box", POSITIVE, "with the step")}${key("box", NEGATIVE, "against it")}</div>`;
  }

  // The first input values of an example, enough to find it in the data.
  const input = v => (Array.isArray(v) ? v.slice(0, 4).map(n3).join(", ") + (v.length > 4 ? ", …" : "") : "-");

  // An example by its index in the data when the training gave it, else its row.
  const who = e => (e.index != null ? `example ${e.index}` : `row ${e.row}`);

  function rows(s, x) {
    const top = x.examples.slice(0, 6);
    const indexed = top.some(e => e.index != null);
    const where = indexed
      ? "Examples are numbered by their index in the data, as the training gave it."
      : s.batch != null
      ? `Rows are positions in batch ${s.batch} (counted from 0) of epoch ${s.epoch + 1}: if the data is not shuffled, row r is row ${s.batch} × the batch size + r of the data.`
      : "Rows are positions in the batch.";
    return `<table class="tv fl-rows"><tr><th>${indexed ? "example" : "row"}</th><th class="n">loss</th><th class="n">target</th><th class="n">predicted</th><th class="n">share</th><th>input</th></tr>${top.map(e =>
      `<tr><td>${indexed ? esc(e.index) : e.row}</td><td class="n">${esc(n3(e.loss))}</td><td class="n">${esc(answer(e.target))}</td><td class="n">${esc(answer(e.prediction))}</td><td class="n">${esc(pct(e.share))}</td><td class="tv-sub">${esc(input(e.input))}</td></tr>`).join("")}</table>
      <div class="tv-sub">The median example of the batch has a loss of ${esc(n3(x.median_loss))}. ${esc(where)}</div>`;
  }

  // The length of the step's gradient in each layer, as a share of its square.
  function layers(x) {
    if (!x.layers || x.layers.length < 2) return "";
    const total = x.layers.reduce((a, l) => a + l.norm * l.norm, 0) || 1;
    const max = Math.max(...x.layers.map(l => (l.norm * l.norm) / total));
    return `<div class="fl-sec"><div class="tv-panel-title">Where the step went, by layer</div><div class="fl-layers">${x.layers.map(l => {
      const v = (l.norm * l.norm) / total;
      return `<span>${esc(l.name)}</span><span class="bar" title="${esc(l.name)}: gradient length ${esc(n3(l.norm))}"><span style="width:${Math.max(0.6, (100 * v) / max)}%"></span></span><span class="v">${esc(pct(v))}</span>`;
    }).join("")}</div><div class="tv-sub">share of the squared length of the step's gradient</div></div>`;
  }

  function side(s) {
    const x = s.explain;
    if (x && x.state === "model") return `<div class="tv-sub">Give the widget <code>model:</code> and <code>loss:</code> to take this step apart.</div>`;
    if (!x || x.state === "computing") return `<div class="tv-sub">Taking the step apart…</div>`;
    if (x.state === "none") return `<div class="tv-sub">No batch to take apart for this spike.</div>`;
    if (x.state !== "done") return `<div class="tv-sub">The examples could not be taken apart.</div>`;
    return `<div class="tv-panel-title">Who carried the step</div><div class="tv-sub">each example's share of the step's gradient</div>${shares(x)}${rows(s, x)}`;
  }

  function draw() {
    const spikes = data.spikes || [];
    head(spikes);
    tabs(spikes);
    const body = $(".body");
    if (!spikes.length) {
      body.innerHTML = `<div class="tv-empty">${data.live
        ? "No spike yet. A step whose loss is far above the steps before it (4 times their median, and 4 times their usual change from one step to the next) shows here, with the examples that carried it. Attach with <code>flight: true</code> and train on <code>Tycho.Flight.batches(data)</code>."
        : "The recording has no spike."}</div>`;
      geo = null;
      return;
    }
    const s = current(spikes);
    const x = s.explain && s.explain.state === "done" ? s.explain : null;
    body.innerHTML = `
      ${verdict(s)}
      ${stats(s)}
      <div class="fl-grid">
        <div class="fl-chart"><div class="tv-panel-title">loss, by step</div><canvas class="chart"></canvas><div class="fl-tip tv-tip" hidden></div>
          <div class="tv-key">${key("line", ACCENT, "the loss of each step")}${key("box", SPIKE, "the spike")}${key("dash", INK3, "median before")}</div>
        </div>
        <div class="fl-side">${side(s)}</div>
      </div>
      ${x ? layers(x) : ""}`;
    geo = chart(s, body.querySelector(".chart"));
    hover(body.querySelector(".chart"), body.querySelector(".fl-tip"), () => geo, "step");
  }

  draw();

  // Last: Livebook hands over an event that came early inside this call.
  ctx.handleEvent("update", next => { data = next; draw(); });
}
