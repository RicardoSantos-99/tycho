// Widget for Tycho.Kino.Diagnosis: every finding of every analysis of a training, most
// serious first, with where it comes from and which widget shows it.
import { esc, LEVEL, mount } from "./ui.js";

const LEVELS = { ...LEVEL, good: { color: "#0aac23", bg: "#eef8f0", label: "good" } };
const ORDER = ["critical", "warning", "info", "good"];
const SOURCES = { health: "health", performance: "performance", calibration: "calibration", regression: "regression", slices: "slices", data: "data", what_if: "what if" };

export function init(ctx, data) {
  const $ = mount(ctx, `
    <style>
      .dg { max-width: 920px; }
      .dg-head { display: flex; gap: 10px; align-items: baseline; flex-wrap: wrap; margin-bottom: 8px; }
      .dg-head .headline { font-weight: 600; font-size: 14px; }
      .dg-chip { border-radius: 9px; padding: 1px 9px; font-size: 12px; }
      .dg-filter { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 8px; }
      .dg-list { display: flex; flex-direction: column; gap: 6px; }
      .dg-item { border-left: 3px solid; padding: 5px 10px; border-radius: 3px; }
      .dg-item.past { opacity: 0.55; }
      .dg-item .t { font-weight: 600; }
      .dg-item .hint { font-style: italic; color: #55555c; margin-top: 2px; }
      .dg-item .where { font-size: 11px; color: #666666; margin-top: 2px; }
      .dg-left { color: #666666; margin: 2px 0 6px; }
      .dg-left:empty { display: none; }
      .dg-src { font-size: 11px; background: white; border: 1px solid #e3e3e6; border-radius: 8px; padding: 0 6px; margin-right: 6px; color: #3d3d42; }
    </style>
    <div class="dg">
      <div class="dg-head"><span class="headline"></span><span class="counts"></span></div>
      <div class="dg-left"></div>
      <div class="dg-filter"></div>
      <div class="dg-list"></div>
    </div>`);
  let only = null; // a source, or all

  function draw() {
    const findings = data.findings || [];
    $(".dg-left").textContent = data.left || "";
    $(".headline").textContent = data.headline + (data.epoch !== null && data.epoch !== undefined ? ` (as of epoch ${data.epoch + 1})` : "");
    $(".counts").innerHTML = ORDER.filter(l => data.counts && data.counts[l] > 0)
      .map(l => `<span class="dg-chip" style="background:${LEVELS[l].bg};color:${LEVELS[l].color}">${data.counts[l]} ${LEVELS[l].label}</span>`).join(" ");
    const sources = [...new Set(findings.map(f => f.source))];
    if (only && !sources.includes(only)) only = null;
    $(".dg-filter").innerHTML = sources.length > 1
      ? [`<button data-s="" class="${only ? "" : "on"}">all</button>`, ...sources.map(s => `<button data-s="${esc(s)}" class="${only === s ? "on" : ""}">${esc(SOURCES[s] || s)} ${findings.filter(f => f.source === s).length}</button>`)].join("")
      : "";
    ctx.root.querySelectorAll(".dg-filter button").forEach(b => (b.onclick = () => { only = b.dataset.s || null; draw(); }));
    const shown = findings.filter(f => !only || f.source === only);
    $(".dg-list").innerHTML = shown.length ? shown.map(f => {
      const l = LEVELS[f.level] || LEVELS.info;
      const where = [f.epoch !== null && f.epoch !== undefined ? `as of epoch ${f.epoch + 1}` : null, f.active ? null : "went away", f.widget ? `shown by ${f.widget}` : null].filter(x => x);
      return `<div class="dg-item${f.active ? "" : " past"}" style="border-color:${l.color};background:${l.bg}">
        <div><span class="dg-src">${esc(SOURCES[f.source] || f.source)}</span><span class="t" style="color:${l.color}">${esc(f.title)}</span></div>
        <div>${esc(f.detail)}</div>
        ${f.hint ? `<div class="hint">${esc(f.hint)}</div>` : ""}
        ${where.length ? `<div class="where">${esc(where.join(" · "))}</div>` : ""}
      </div>`;
    }).join("") : `<div class="muted">Nothing found yet: the health checks read every event; calibration, slices and the data checks add theirs when they run.</div>`;
  }

  ctx.handleEvent("update", u => { Object.assign(data, u); draw(); });
  draw();
}
