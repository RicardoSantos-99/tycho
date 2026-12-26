import { mount, reading, short } from "./ui.js";
// Widget for Tycho.Kino.Progress: progress, timing, latest metrics and the
// pause / stop buttons. The server sends ready values; the browser only ticks the clock.

const fmtTime = ms => {
  if (ms == null) return "-";
  const s = Math.round(ms / 1000), h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}` : `${m}:${String(r).padStart(2, "0")}`;
};
const fmtNum = v => (Math.abs(v) >= 1000 || (Math.abs(v) < 1e-3 && v !== 0) ? v.toExponential(2) : Math.abs(v) < 1 && Math.abs(+v.toFixed(4)) === 1 ? String(+short(v, 4)) : v.toFixed(4));
const label = k => k.replace(/^validation_/, "val ");
const fmtLr = v => (v >= 0.01 && v < 100 ? +v.toPrecision(3) + "" : v.toExponential(2));
const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

const STATUS = {
  waiting: ["#949494", "waiting for training…"],
  running: ["#0aac23", "running"],
  paused: ["#a86500", "paused"],
  pausing: ["#a86500", "pausing…"],
  stopping: ["#d23637", "stopping…"],
  stopped: ["#d23637", "stopped"],
  failed: ["#c42b2c", "failed"],
  done: ["#257de0", "done"],
  quiet: ["#a86500", "no news"],
};

export function init(ctx, state) {
  const $ = mount(ctx, `
    <style>
      .tp { border: 1px solid #e3e3e6; border-radius: 10px; padding: 12px 14px; }
      .tp-top { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
      .tp-dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
      .tp-status { font-weight: 600; }
      .tp-run { color: #666666; }
      .tp-shown { color: #666666; font-size: 12px; margin-top: 4px; }
      .tp-shown:empty { display: none; }
      .tp-quiet { color: #a86500; }
      .tp-quiet:empty { display: none; }
      .tp-buttons { margin-left: auto; display: flex; gap: 6px; }
      .tp button.tp-stop { color: #c42b2c; border-color: #f3c9c9; }
      .tp-bar { height: 8px; background: #f2f2f4; border-radius: 4px; margin: 10px 0 6px; overflow: hidden; }
      .tp-fill { height: 100%; background: #257de0; }
      .tp-line { display: flex; gap: 18px; flex-wrap: wrap; color: #55555c; font-variant-numeric: tabular-nums; }
      .tp-line b { color: #191919; font-weight: 600; }
      .tp-metrics { margin-top: 6px; }
      .tp .lost { color: #c42b2c; }
      .tp-tune { display: none; align-items: center; gap: 8px; margin-top: 10px; padding-top: 8px; border-top: 1px solid #f2f2f4; flex-wrap: wrap; }
      .tp-tune input[type=range] { width: 160px; }
      .tp-lr { font-variant-numeric: tabular-nums; min-width: 64px; font-weight: 600; }
      .tp button.tp-small { padding: 1px 7px; }
      .tp-ckpt-info { color: #666666; }
      .tp-changes { margin-top: 6px; color: #55555c; font-size: 12px; }
      .tp-changes div { padding: 1px 0; }
      .tp-changes .tp-at { color: #949494; margin-right: 6px; }
      .tp-changes .tp-err { color: #c42b2c; }
    </style>
    <div class="tp">
      <div class="tp-top">
        <span class="tp-dot"></span><span class="tp-status"></span><span class="tp-run"></span>
        <span class="tp-buttons">
          <button class="tp-pause">Pause</button>
          <button class="tp-stop">Stop</button>
        </span>
      </div>
      <div class="tp-bar"><div class="tp-fill" style="width:0"></div></div>
      <div class="tp-shown"></div>
      <div class="tp-quiet"></div>
      <div class="tp-line tp-times"></div>
      <div class="tp-line tp-metrics"></div>
      <div class="tp-tune">
        <span class="tp-lr-box">learning rate
          <button class="tp-small tp-half" title="halve the learning rate">÷2</button>
          <input type="range" class="tp-slider" min="-100" max="100" step="1" value="0">
          <button class="tp-small tp-double" title="double the learning rate">×2</button>
          <span class="tp-lr"></span>
        </span>
        <button class="tp-ckpt" title="keep the training's state now">Checkpoint</button>
        <span class="tp-ckpt-info"></span>
      </div>
      <div class="tp-changes"></div>
    </div>`);
  let s = state, receivedAt = Date.now();

  $(".tp-pause").addEventListener("click", () => {
    ctx.pushEvent("control", { action: s.control === "pause" ? "resume" : "pause" });
  });
  $(".tp-stop").addEventListener("click", () => ctx.pushEvent("control", { action: "stop" }));

  // The slider spans 1/100 to 100 times the learning rate the run started with.
  let base = s.learning_rate;
  const toSlider = lr => Math.round(50 * Math.log10(lr / base));
  const fromSlider = v => base * Math.pow(10, v / 50);
  const setLr = lr => ctx.pushEvent("learning_rate", { value: lr });
  $(".tp-slider").addEventListener("input", e => { $(".tp-lr").textContent = fmtLr(fromSlider(+e.target.value)); });
  $(".tp-slider").addEventListener("change", e => setLr(fromSlider(+e.target.value)));
  $(".tp-half").addEventListener("click", () => setLr(s.learning_rate / 2));
  $(".tp-double").addEventListener("click", () => setLr(s.learning_rate * 2));
  $(".tp-ckpt").addEventListener("click", () => ctx.pushEvent("checkpoint", {}));

  // How long the training has been silent, once that is longer than it uses to be; else null.
  // (Held, it is not said to be: the server knows whether it still is.)
  function silent() {
    if (s.status !== "running" || s.quiet == null) return null;
    const ms = s.quiet + Date.now() - receivedAt;
    return ms > s.patience ? ms : null;
  }

  function status() {
    if (silent() != null) return "quiet";
    if (s.status === "running" && s.control === "pause") return s.holding ? "paused" : "pausing";
    if (s.status === "running" && s.control === "stop") return "stopping";
    return s.status;
  }

  function draw() {
    const st = status();
    const [color, text] = STATUS[st] || STATUS.waiting;
    $(".tp-dot").style.background = color;
    const quiet = silent();
    $(".tp-status").textContent = quiet == null ? text : `no news for ${fmtTime(quiet)}`;
    $(".tp-quiet").textContent = quiet == null ? "" : "It may be at something long, or have ended without saying so (an error, or early_stop without Tycho.Axon.run): see the cell that trains.";
    $(".tp-run").textContent = s.run ? `· ${s.run}` : "";
    $(".tp-shown").textContent = s.shown || "";

    const active = s.status === "running";
    $(".tp-pause").disabled = !active || s.control === "stop";
    $(".tp-pause").textContent = s.control === "pause" ? "Resume" : "Pause";
    $(".tp-stop").disabled = !active || s.control === "stop";

    const frac = s.total ? Math.min(1, s.completed / s.total) : 0;
    $(".tp-fill").style.width = `${(s.status === "done" ? 1 : frac) * 100}%`;
    $(".tp-fill").style.background = color;

    // The clock keeps ticking between events until the end, paused too: the time paused is
    // in what the server counts. What is left waits.
    const ticking = active && s.control === "run";
    const elapsed = quiet != null ? s.elapsed - s.quiet : s.elapsed + (active ? Date.now() - receivedAt : 0);
    const eta = s.eta != null && ticking ? Math.max(0, s.eta - (Date.now() - receivedAt)) : s.eta;

    const parts = [];
    if (s.epoch != null) parts.push(`epoch <b>${s.completed}</b>${s.total ? ` / ${s.total}` : ""}${s.total ? ` (${Math.floor(frac * 100 + 1e-9)}%)` : ""}`);
    if (s.step) parts.push(`step <b>${s.step.toLocaleString()}</b>`);
    if (s.rate && quiet == null) parts.push(`<b>${s.rate >= 10 ? Math.round(s.rate) : s.rate.toFixed(1)}</b> steps/s`);
    parts.push(`elapsed <b>${fmtTime(elapsed)}</b>${quiet == null ? "" : " at the last event"}`);
    if (eta != null && quiet == null) parts.push(`left ≈ <b>${fmtTime(eta)}</b>`);
    $(".tp-times").innerHTML = parts.map(p => `<span>${p}</span>`).join("");

    $(".tp-metrics").innerHTML = (s.metrics || []).map(([k, v]) => `<span>${label(k)} <b>${reading(v, fmtNum)}</b></span>`).join("");

    // Changes while it trains: shown for a run that can take them (an Axon loop).
    const tunable = s.learning_rate != null;
    $(".tp-tune").style.display = active || tunable || s.checkpoints ? "flex" : "none";
    $(".tp-lr-box").style.display = tunable ? "" : "none";
    if (tunable) {
      if (document.activeElement !== $(".tp-slider")) $(".tp-slider").value = toSlider(s.learning_rate);
      $(".tp-lr").textContent = fmtLr(s.learning_rate);
    }
    $(".tp-half").disabled = $(".tp-double").disabled = $(".tp-slider").disabled = !active;
    $(".tp-ckpt").disabled = !active;
    const last = s.last_checkpoint;
    $(".tp-ckpt-info").textContent = s.checkpoints
      ? `${s.checkpoints} kept · last at epoch ${last.epoch + 1} (${last.reason}; epoch: ${last.epoch} in Tycho.Checkpoint)`
      : "";
    $(".tp-changes").innerHTML = (s.changes || []).map(c =>
      `<div><span class="tp-at">${esc(c.at)}</span><span class="${c.error ? "tp-err" : ""}">${esc(c.text)}</span></div>`).join("");
  }

  setInterval(() => { if (s.status === "running") draw(); }, 1000);
  draw();

  // Last: Livebook hands over an event that came early inside this call.
  ctx.handleEvent("state", next => {
    const started = next.status === "running" && s.status !== "running";
    if (next.learning_rate != null && (base == null || started)) base = next.learning_rate;
    s = next; receivedAt = Date.now(); draw();
  });
}
