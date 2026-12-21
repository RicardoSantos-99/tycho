// Widget for Tycho.Kino.Graph: the network as neurons (a chain of dense layers, at any
// size) or as a map of its layers (any Axon model), with one epoch slider for both.
import { mount, player, esc } from "./ui.js";
import { numbers } from "./network.js";
import { pushThinned, budget, budgetFor } from "./history.js";
import { Neurons, NEURONS_CSS } from "./neurons.js";
import { NetMap, NETMAP_CSS } from "./netmap.js";

// The snapshots of the weights kept at least, as in Tycho.Kino.Graph.
const LEAST = 3;

export function init(ctx, payload) {
  const opts = payload.opts;
  const history = payload.history.map(numbers);   // weight snapshots, for the neurons
  const stats = payload.stats || [];  // layer statistics, for the map
  const hasNeurons = opts.neurons !== false;
  const hasMap = !!opts.map;
  let view = opts.view || (hasNeurons ? "neurons" : "map");
  let follow = true;

  let notes = payload;   // nothing, error, left: what to say besides the drawing

  let maxAbs = 0;
  const maxOf = snap => {
    let m = 0;
    const see = w => { const a = Math.abs(w); if (a > m && a < Infinity) m = a; };
    for (const l of snap.layers) {
      for (const row of l.kernel) row.forEach(see);
      if (l.bias) l.bias.forEach(see);
    }
    return m;
  };
  history.forEach(s => (maxAbs = Math.max(maxAbs, maxOf(s))));
  // The first epoch is 1.
  const number = (s, i) => (s.epoch ?? i) + 1;

  const $ = mount(ctx, `
    <style>
      .gr { max-width: 1100px; }
      .gr [hidden] { display: none !important; }
      .gr-error { color: #c42b2c; padding: 8px 12px; border: 1px solid #f3c9c9; background: #fdf1f1; border-radius: 8px; margin: 6px 0; }
      .gr-nothing { padding: 8px 12px; border: 1px solid #e3e3e6; background: #f7f7f8; border-radius: 8px; margin: 6px 0; }
      .gr-left { color: #666666; font-size: 12px; margin-top: 6px; line-height: 1.45; max-width: 760px; }
      ${NEURONS_CSS}
      ${NETMAP_CSS}
    </style>
    <div class="gr">
      <div class="tv-head">
        <span class="tv-title">Network</span>
        <span class="tv-sub gr-what"></span>
        <span class="tv-spacer"></span>
        <span class="tv-seg gr-views" ${hasNeurons && hasMap ? "" : "hidden"}>
          <button data-view="neurons" title="Every unit and its connections">Neurons</button>
          <button data-view="map" title="The layers and how they connect">Map</button>
        </span>
      </div>
      <div class="gr-error" hidden></div>
      <div class="gr-nothing" hidden></div>
      <div class="gr-neurons"></div>
      <div class="gr-map"></div>
      <div class="tv-time">
        <button class="gr-play"></button>
        <input type="range" class="gr-epochs" min="0" max="0" value="0" step="1">
        <span class="tv-sub gr-at"></span>
        <label title="Show each new epoch as it arrives"><input type="checkbox" class="gr-follow" checked>follow training</label>
      </div>
      <div class="gr-left"></div>
    </div>`);

  const neurons = hasNeurons ? new Neurons($(".gr-neurons"), opts, { maxAbs: () => maxAbs }) : null;
  const map = hasMap ? new NetMap($(".gr-map"), opts.map, { stats: () => stats }) : null;
  const index = { neurons: history.length - 1, map: stats.length - 1 };
  const list = () => (view === "neurons" ? history : stats);

  const slider = $(".gr-epochs");
  const play = player($(".gr-play"), start => {
    const n = list().length;
    if (n < 2) return false;
    if (start && index[view] >= n - 1) index[view] = -1;
    if (index[view] >= n - 1) return false;
    index[view]++;
    follow = false;
    $(".gr-follow").checked = false;
    draw();
    return index[view] < n - 1;
  }, 500);

  slider.addEventListener("input", () => {
    index[view] = Number(slider.value);
    follow = index[view] === list().length - 1;
    $(".gr-follow").checked = follow;
    draw();
  });
  $(".gr-follow").addEventListener("change", e => {
    follow = e.target.checked;
    if (follow) { index.neurons = history.length - 1; index.map = stats.length - 1; draw(); }
  });
  ctx.root.querySelectorAll(".gr-views button").forEach(b => b.addEventListener("click", () => {
    const from = list()[index[view]];
    view = b.dataset.view;
    // Keep the same epoch when switching, or the closest one: each view keeps its own.
    if (from) {
      const to = list();
      const far = s => Math.abs((s.epoch ?? 0) - (from.epoch ?? 0));
      index[view] = follow ? to.length - 1 : to.reduce((best, s, k) => (best < 0 || far(s) < far(to[best]) ? k : best), -1);
    }
    draw();
  }));

  // Options that only the neurons use, where there are none.
  const unused = (opts.unused || []).map(k => `${k}:`).join(", ");
  const alone = unused && `${unused} ${opts.unused.length > 1 ? "are" : "is"} for the neurons, drawn of a model that is a chain of dense layers.`;

  function draw() {
    $(".gr-error").hidden = !notes.error;
    $(".gr-error").textContent = notes.error || "";
    $(".gr-nothing").hidden = !notes.nothing;
    $(".gr-nothing").textContent = notes.nothing || "";
    $(".gr-left").textContent = [notes.left, alone].filter(Boolean).join(" ");
    ctx.root.querySelectorAll(".gr-views button").forEach(b => b.classList.toggle("active", b.dataset.view === view));
    $(".gr-neurons").hidden = view !== "neurons";
    $(".gr-map").hidden = view !== "map";
    const items = list();
    const i = Math.min(index[view], items.length - 1);
    slider.max = Math.max(0, items.length - 1);
    slider.value = Math.max(0, i);
    slider.disabled = items.length < 2;
    const at = items[i];
    $(".gr-at").textContent = at ? `epoch ${number(at, i)}` + (items.length > 1 ? ` · ${i + 1} of ${items.length}` : "") : "before training";
    if (view === "neurons") {
      const st = opts.topology;
      $(".gr-what").textContent = st ? `${[st.input.units, ...st.layers.map(l => l.units)].join(" → ")} units` : "";
      neurons.set(at || null);
      neurons.draw();
    } else {
      const n = new Set(opts.map.nodes.filter(n => n.layer).map(n => n.layer)).size;
      $(".gr-what").textContent = `${n} layer${n === 1 ? "" : "s"} with parameters`;
      map.setEpoch(i);
    }
  }

  // An event that arrives while init runs finds everything defined; a burst becomes one draw.
  let scheduled = false;
  const schedule = () => {
    if (scheduled) return;
    scheduled = true;
    setTimeout(() => { scheduled = false; draw(); }, 30);
  };

  // Another training, or the same one again from an epoch (`before`): what it had until
  // there stays.
  ctx.handleEvent("reset", r => {
    const kept = s => r.before != null && s.epoch != null && s.epoch < r.before;
    for (const [list, k] of [[history, "neurons"], [stats, "map"]]) {
      const shown = list[index[k]];
      list.splice(0, list.length, ...list.filter(kept));
      index[k] = follow || !list.includes(shown) ? list.length - 1 : list.indexOf(shown);
    }
    maxAbs = history.reduce((m, s) => Math.max(m, maxOf(s)), 0);
    notes = r;
    schedule();
  });
  ctx.handleEvent("notes", n => { notes = n; schedule(); });
  // The epoch shown stays the one shown, or the first after it when it was thinned away.
  const arrived = (list, k, item, max) => {
    const shown = list[index[k]];
    pushThinned(list, item, max);
    if (follow || !shown) index[k] = list.length - 1;
    else {
      const at = list.indexOf(shown);
      index[k] = at >= 0 ? at : Math.max(0, list.findIndex(s => s.epoch >= shown.epoch));
    }
    schedule();
  };
  ctx.handleEvent("snapshot", snap => {
    numbers(snap);
    maxAbs = Math.max(maxAbs, maxOf(snap));
    arrived(history, "neurons", snap, budgetFor(snap, LEAST));
  });
  ctx.handleEvent("stats", s => arrived(stats, "map", s, budget(32 * Object.keys(s.layers).length)));

  draw();
}

export { esc };
