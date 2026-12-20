// Network math shared by the Tycho widgets.

// ---------- activation functions ----------

const sigmoid = z => 1 / (1 + Math.exp(-z));
const softplus = z => Math.log1p(Math.exp(-Math.abs(z))) + Math.max(z, 0);
const bounded = (z, lo, hi) => Math.max(lo, Math.min(hi, z));

// Abramowitz and Stegun 7.1.26: within 1.5e-7 of the exact one.
function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}

const hardSigmoid = (z, { alpha = 0.2, beta = 0.2 } = {}) => bounded(alpha * z + beta, 0, 1);

// As Axon has them, with its defaults; the second argument is the options of the layer's
// activation ({alpha: 0.3}), when it has any.
export const ACTIVATIONS = {
  linear: z => z,
  relu: z => Math.max(0, z),
  relu6: z => bounded(z, 0, 6),
  leaky_relu: (z, { alpha = 0.01 } = {}) => (z > 0 ? z : alpha * z),
  elu: (z, { alpha = 1 } = {}) => (z > 0 ? z : alpha * Math.expm1(z)),
  celu: (z, { alpha = 1 } = {}) => (z > 0 ? z : alpha * Math.expm1(z / alpha)),
  selu: (z, { alpha = 1.6732632423543772, gamma = 1.0507009873554805 } = {}) => gamma * (z > 0 ? z : alpha * Math.expm1(z)),
  gelu: z => 0.5 * z * (1 + erf(z / Math.SQRT2)),
  silu: z => z * sigmoid(z),
  mish: z => z * Math.tanh(softplus(z)),
  sigmoid: z => sigmoid(z),
  hard_sigmoid: (z, o) => hardSigmoid(z, o),
  hard_silu: (z, o) => z * hardSigmoid(z, o),
  hard_tanh: z => bounded(z, -1, 1),
  log_sigmoid: z => -softplus(-z),
  softplus: z => softplus(z),
  softsign: z => z / (1 + Math.abs(z)),
  tanh: z => Math.tanh(z),
  exp: z => Math.exp(z),
};

export function activate(name, z, options) {
  if (name === "softmax" || name === "log_softmax") {
    const m = Math.max(...z);
    const e = z.map(v => Math.exp(v - m));
    const s = e.reduce((a, b) => a + b, 0);
    return name === "softmax" ? e.map(v => v / s) : z.map(v => v - m - Math.log(s));
  }
  const f = ACTIVATIONS[name] || ACTIVATIONS.linear;
  return z.map(v => f(v, options || undefined));
}

// Forward pass through a chain of dense layers: the weights, [{kernel, bias}], and the
// topology's layers, [{activation, options}].
// Returns the activations of every layer, starting with the input itself.
export function forward(weights, layers, x) {
  const acts = [x.slice()];
  for (let l = 0; l < weights.length; l++) {
    const { kernel, bias } = weights[l];
    const previous = acts[l];
    const n = kernel[0].length;
    const z = new Array(n);
    for (let j = 0; j < n; j++) {
      let s = bias ? bias[j] : 0;
      for (let i = 0; i < previous.length; i++) s += previous[i] * kernel[i][j];
      z[j] = s;
    }
    acts.push(activate(layers[l].activation, z, layers[l].options));
  }
  return acts;
}

// The output of the network over the plane of two of its inputs, `a` and `b`, the others kept
// as in `x`: what those add to the first layer is the same at every point, so it is added once
// (with 784 inputs, a map of 100 × 100 takes milliseconds instead of more than a second).
export function plane(weights, layers, x, a, b) {
  const { kernel, bias } = weights[0];
  const rest = kernel[0].map((_, j) => {
    let s = bias ? bias[j] : 0;
    for (let i = 0; i < x.length; i++) if (i !== a && i !== b) s += x[i] * kernel[i][j];
    return s;
  });
  const ka = kernel[a], kb = kernel[b], next = weights.slice(1), after = layers.slice(1);
  return (va, vb) => {
    const z = rest.map((s, j) => s + va * ka[j] + vb * kb[j]);
    const acts = forward(next, after, activate(layers[0].activation, z, layers[0].options));
    return acts[acts.length - 1];
  };
}

// What is not a finite number travels as text: back to what it is, in place.
const SPOKEN = { nan: NaN, infinity: Infinity, neg_infinity: -Infinity };
export function numbers(snap) {
  const fix = row => row.forEach((v, i) => { if (typeof v !== "number") row[i] = v in SPOKEN ? SPOKEN[v] : NaN; });
  for (const l of snap.layers || []) {
    l.kernel.forEach(fix);
    if (l.bias) fix(l.bias);
  }
  return snap;
}

// The weights of each topology layer, taken from a snapshot; null when missing or mismatched.
export function weightsFromTopology(topo, snap) {
  if (!snap) return topo.layers.map(() => null);
  const byName = new Map(snap.layers.map(l => [l.name, l]));
  const sizes = [topo.input.units, ...topo.layers.map(l => l.units)];
  return topo.layers.map((layer, l) => {
    const p = byName.get(layer.name);
    if (!p || p.kernel.length !== sizes[l] || (p.kernel[0] || []).length !== sizes[l + 1]) return null;
    return p;
  });
}

// ---------- snapshot history ----------

// Same rule as Tycho.History: past `max`, halve the older half (keeping the first
// snapshot), so the epoch slider still covers the whole training with bounded memory.
// Returns true when it thinned.
export function pushThinned(history, snap, max) {
  history.push(snap);
  if (history.length <= max) return false;
  const half = Math.floor(history.length / 2);
  const old = history.slice(0, half).filter((_, i) => i % 2 === 0);
  history.splice(0, history.length, ...old, ...history.slice(half));
  return true;
}

// How many snapshots of `numbers` numbers to keep, as Tycho.History.budget/3.
export function budget(numbers, least = 20) {
  return Math.min(500, Math.max(least, Math.trunc(4000000 / Math.max(numbers, 1))));
}

// The same, of a snapshot of weights.
export function budgetFor(snap, least = 20) {
  let n = 0;
  for (const l of snap.layers || []) n += (l.kernel ? l.kernel.length * (l.kernel[0]?.length || 1) : 0) + (l.bias ? l.bias.length : 0);
  return budget(n, least);
}
