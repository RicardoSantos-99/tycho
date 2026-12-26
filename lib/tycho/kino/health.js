// Widget for Tycho.Kino.Health: the list of alerts sent by the server.
import { esc, LEVEL, mount } from "./ui.js";

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tq-top { display: flex; align-items: baseline; gap: 10px; margin-bottom: 8px; }
      .tq-title { font-weight: 600; font-size: 15px; }
      .tq-sum { color: #666666; }
      .tq-ok { color: #13782a; padding: 10px 12px; border: 1px solid #cfe9d5; background: #eef8f0; border-radius: 8px; }
      .tq-halt { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin-bottom: 8px; font-weight: 600; }
      .tq-left { color: #666666; margin-bottom: 8px; }
      .tq-alert { border-left: 4px solid; border-radius: 6px; padding: 8px 12px; margin-bottom: 8px; }
      .tq-alert.old { opacity: .55; }
      .tq-head { display: flex; gap: 8px; align-items: baseline; flex-wrap: wrap; }
      .tq-badge { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .03em; }
      .tq-name { font-weight: 600; }
      .tq-when { color: #666666; margin-left: auto; font-size: 12px; font-variant-numeric: tabular-nums; }
      .tq-detail { margin-top: 3px; }
      .tq-hint { margin-top: 3px; color: #55555c; }
      .tq-hint::before { content: "→ "; }
    </style>
    <div class="tq">
      <div class="tq-top"><span class="tq-title">Training health</span><span class="tq-sum"></span></div>
      <div class="tq-body"></div>
    </div>`);
  let s = state;
  ctx.handleEvent("state", next => { s = next; draw(); });

  function draw() {
    const active = s.alerts.filter(a => a.active);
    const counts = ["critical", "warning", "info"].map(l => [l, active.filter(a => a.level === l).length]).filter(([, n]) => n);
    $(".tq-sum").textContent = s.checks
      ? (s.run != null ? `${s.run} · ` : "") + `${s.checks.toLocaleString()} ${s.checks === 1 ? "event" : "events"} checked` + (counts.length ? ` · ${counts.map(([l, n]) => `${n} ${l}`).join(", ")}` : "")
      : "waiting for training…";

    let html = s.halted ? `<div class="tq-halt">${esc(s.halted)}</div>` : "";
    if (s.shown) html += `<div class="tq-left">${esc(s.shown)}</div>`;
    if (s.left) html += `<div class="tq-left">${esc(s.left)}</div>`;
    if (!s.alerts.length) {
      html += s.checks ? `<div class="tq-ok">No problems found so far.</div>` : "";
    }
    for (const a of s.alerts) {
      const L = LEVEL[a.level] || LEVEL.info;
      const when = a.since === a.last ? `since ${a.since}` : `since ${a.since} · last ${a.last}`;
      html += `
        <div class="tq-alert ${a.active ? "" : "old"}" style="border-color:${L.color};background:${a.active ? L.bg : "white"}">
          <div class="tq-head">
            <span class="tq-badge" style="color:${L.color}">${a.active ? L.label : "resolved"}</span>
            <span class="tq-name">${esc(a.title)}</span>
            <span class="tq-when">${esc(when)}${a.count > 1 ? ` · seen ${a.count}×` : ""}</span>
          </div>
          <div class="tq-detail">${esc(a.detail)}</div>
          ${a.active ? `<div class="tq-hint">${esc(a.hint)}</div>` : ""}
        </div>`;
    }
    if (s.not_looked && s.not_looked.length && !s.halted) html += `<div class="tq-left">Not looked for: ${esc(s.not_looked.join("; "))}.</div>`;
    $(".tq-body").innerHTML = html;
  }

  draw();
}
