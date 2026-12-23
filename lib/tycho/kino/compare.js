// Widget for Tycho.Kino.Compare: the metrics of several trainings, a chart each, and the
// table of the runs.
import { panel } from "./lines.js";
import { esc, num, odd } from "./ui.js";
import { bestWord, shortHyper } from "./chart.js";

export function init(ctx, payload) {
  const runs = table();
  panel(ctx, payload, { title: "Compare", several: true, below: runs.el, drawn: runs.draw });
}

// The runs as a table that keeps its rows while the numbers in them change: a click lands on
// the row that was there when it began.
function table() {
  const el = document.createElement("div");
  el.innerHTML = `<style>
      .tc-scroll { overflow-x: auto; margin-top: 12px; border: 1px solid var(--line); border-radius: 8px; }
      .tc-scroll table.tv-table { width: 100%; }
      .tc-scroll table.tv-table th { cursor: pointer; user-select: none; background: var(--plane); }
      .tc-scroll table.tv-table td { white-space: nowrap; }
      .tc-scroll table.tv-table tr:last-child td { border-bottom: 0; }
      .tc-scroll .arrow { color: var(--ink); }
      .tc-scroll tr.off td:not(:first-child) { opacity: .45; }
      .tc-scroll td.best { font-weight: 700; }
      .tc-scroll .lost { color: #b42318; font-weight: 600; }
      .tc-scroll .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; vertical-align: -1px; }
      .tc-scroll input[type=checkbox] { margin: 0 6px 0 0; }
    </style>
    <div class="tc-scroll" hidden><table class="tv-table"><thead></thead><tbody></tbody></table></div>
    <div class="tc-same tv-caption"></div>`;
  const $ = s => el.querySelector(s);
  const rows = new Map();
  let sort = null, head = "", p = { runs: () => [] };

  const value = v => (typeof v === "string" ? `<span class="lost">${esc(odd(v))}</span>` : num(v));
  const at = b => (b.epoch != null ? `epoch ${b.epoch}` : b.step != null ? `step ${b.step}` : "");

  // {id, label, n (a number), key(run) to sort by, html(run), says: which way is better, fair(run):
  // whether its value can be compared, and so be the best of the column, in bold}
  function columns(runs) {
    const names = [...new Set(runs.flatMap(r => r.hyper.map(([k]) => k)))].sort();
    const hyper = (r, k) => (r.hyper.find(([name]) => name === k) || [])[1];
    const differ = names.filter(k => new Set(runs.map(r => hyper(r, k))).size > 1);
    const same = names.filter(k => !differ.includes(k));
    const cols = [
      { id: "run", label: "run", key: r => r.name.toLowerCase(), html: r => `<b>${esc(r.name)}</b>${r.status === "stopped" || r.status === "failed" ? ` <span class="muted">${r.status}</span>` : ""}` },
      ...differ.map(k => ({ id: `h:${k}`, label: k, key: r => { const v = hyper(r, k); return v === undefined ? "" : v !== "" && isFinite(Number(v)) ? Number(v) : v; }, html: r => shortHyper(hyper(r, k)) })),
      { id: "epochs", label: "epochs", n: true, key: r => r.epochs, html: r => String(r.epochs) },
    ];
    for (const metric of p.metrics()) for (const name of [metric, `validation_${metric}`]) {
      if (!runs.some(r => r.last[name] !== undefined)) continue;
      const says = runs.map(r => r.directions[name]).find(d => d && d !== "assumed") || "assumed";
      const label = name === metric ? metric : `val ${metric}`;
      const number = v => (typeof v === "number" ? v : null);
      // Of the epochs, where one gave it. What a run in its first epoch has is of a step, a
      // few rows: it is shown, and not compared with the others.
      const ended = r => r.final[name] !== undefined, ends = runs.some(ended);
      const last = r => (ended(r) ? r.final[name] : r.last[name]);
      const best = r => (ended(r) || !ends ? r.best[name] : undefined);
      const word = ends ? bestWord(says) : says === "min" ? "lowest step" : "highest step";
      const early = html => `<span class="muted" title="of a step: no epoch gave it yet">${html}</span>`;
      cols.push({ id: `l:${name}`, label: `${label} (last)`, n: true, says, fair: ended, key: r => number(last(r)), html: r => (ended(r) || last(r) === undefined ? value(last(r)) : early(value(last(r)))) });
      cols.push({ id: `b:${name}`, label: `${label} (${word})`, n: true, says, fair: ended, key: r => (best(r) ? best(r).value : null), html: r => (best(r) ? `<span title="${esc(at(best(r)))}">${num(best(r).value)}</span>` : "-") });
    }
    return { cols, same: same.map(k => `${esc(k)} = ${shortHyper(hyper(runs.find(r => hyper(r, k) !== undefined), k))}`) };
  }

  function draw(panel) {
    p = panel;
    const runs = p.runs();
    $(".tc-scroll").hidden = runs.length === 0;
    const { cols, same } = columns(runs);
    if (sort && !cols.some(c => c.id === sort.id)) sort = null;

    const html = `<tr>${cols.map(c => `<th data-id="${esc(c.id)}" class="${c.n ? "n" : ""}">${esc(c.label)}${sort && sort.id === c.id ? ` <span class="arrow">${sort.dir > 0 ? "▲" : "▼"}</span>` : ""}</th>`).join("")}</tr>`;
    if (html !== head) $("thead").innerHTML = head = html;

    const by = sort && cols.find(c => c.id === sort.id);
    // In the order they came, or by a column: what has no value goes last, either way.
    const sorted = !by ? runs : runs.slice().sort((a, b) => {
      const ka = by.key(a), kb = by.key(b);
      if (ka === null || kb === null) return (ka === null) - (kb === null);
      return (ka < kb ? -1 : ka > kb ? 1 : 0) * sort.dir;
    });

    const best = cols.map(c => {
      if (!c.says || c.says === "assumed" || runs.length < 2) return null;
      const all = runs.filter(c.fair).map(c.key).filter(v => v !== null);
      return all.length ? (c.says === "min" ? Math.min(...all) : Math.max(...all)) : null;
    });

    const body = $("tbody");
    for (const [name, row] of rows) if (!runs.some(r => r.name === name)) { row.tr.remove(); rows.delete(name); }
    sorted.forEach((r, i) => {
      let row = rows.get(r.name);
      if (!row) {
        const tr = document.createElement("tr");
        tr.className = "row";
        tr.dataset.name = r.name;
        rows.set(r.name, (row = { tr, cells: [] }));
      }
      if (body.children[i] !== row.tr) body.insertBefore(row.tr, body.children[i] || null);
      const off = p.off.has(r.name);
      row.tr.className = `row${off ? " off" : ""}${p.solo() === r.name ? " picked" : ""}`;
      while (row.tr.children.length > cols.length) { row.tr.lastChild.remove(); row.cells.pop(); }
      cols.forEach((c, k) => {
        const box = k ? "" : `<input type="checkbox" class="tc-on" title="in the charts" ${off ? "" : "checked"}><span class="sw" style="background:${p.color(r)}"></span> `;
        const inner = box + c.html(r);
        const cls = `${c.n ? "n" : ""}${best[k] !== null && c.fair(r) && c.key(r) === best[k] ? " best" : ""}`;
        const td = row.tr.children[k] || row.tr.appendChild(document.createElement("td"));
        if (td.className !== cls) td.className = cls;
        if (row.cells[k] !== inner) td.innerHTML = row.cells[k] = inner;
      });
    });

    const names = [...new Set(runs.flatMap(r => r.names.map(n => n.replace(/^validation_/, ""))))].sort();
    const none = names.length && !p.metrics().some(m => names.includes(m));
    const says = [];
    if (same.length && runs.length) says.push(`${runs.length > 1 ? "Same in all: " : ""}${same.join(", ")}`);
    if (none) says.push(`No run reports ${esc(p.metrics().join(" or "))}. To draw what they report: <code>metrics: [${names.map(n => esc(JSON.stringify(n))).join(", ")}]</code>.`);
    const text = says.map(s => `<div>${s}</div>`).join("");
    if ($(".tc-same").dataset.text !== text) { $(".tc-same").dataset.text = text; $(".tc-same").innerHTML = text; }
  }

  $("thead").addEventListener("click", e => {
    const th = e.target.closest("th");
    if (!th) return;
    const id = th.dataset.id, first = id === "run" || id.startsWith("h:") ? 1 : first_dir(id);
    // Once, the other way, and back to the order they came in.
    sort = !sort || sort.id !== id ? { id, dir: first } : sort.dir === first ? { id, dir: -first } : null;
    draw(p);
  });
  // The best first.
  const first_dir = id => {
    const c = columns(p.runs()).cols.find(col => col.id === id);
    return c && c.says === "min" ? 1 : -1;
  };
  $("tbody").addEventListener("click", e => {
    const tr = e.target.closest("tr");
    if (!tr) return;
    if (e.target.classList.contains("tc-on")) p.show(tr.dataset.name, e.target.checked);
    else p.pick(tr.dataset.name);
  });
  return { el, draw };
}
