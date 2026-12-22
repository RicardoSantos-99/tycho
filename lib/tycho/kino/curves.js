// Widget for Tycho.Kino.Curves: the metrics of one training, a chart each.
import { panel } from "./lines.js";

export function init(ctx, payload) {
  panel(ctx, payload, { title: "Curves", several: false });
}
