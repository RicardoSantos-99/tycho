// The epochs that a widget keeps.

// Adds an epoch to `list`, in order. A page that opens during a training can be told again of
// an epoch that it already has: that one takes the place of the one there. Epochs without a
// number go last, unless they are the same as one there.
export function put(list, item, key = item => item.epoch) {
  const k = key(item);
  if (k == null) {
    const text = JSON.stringify(item);
    if (!list.slice(-20).some(other => key(other) == null && JSON.stringify(other) === text)) list.push(item);
    return;
  }
  let i = list.length;
  while (i > 0 && key(list[i - 1]) > k) i--;
  const there = i > 0 && key(list[i - 1]) === k;
  list.splice(there ? i - 1 : i, there ? 1 : 0, item);
}

// Same rule as Tycho.History: past `max`, halve the older half (keeping the first
// snapshot), so the epoch slider still covers the whole training with bounded memory.
// Returns true when it thinned.
export function pushThinned(history, snap, max) {
  put(history, snap);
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
