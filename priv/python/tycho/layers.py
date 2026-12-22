"""What each layer of a PyTorch model gets and how much it moves, a few numbers a layer: the
norm of its gradient and of its weights, how much of them an epoch changed, and how both are
distributed. The weights and the gradients stay where they are."""

import math
import struct
import warnings

__all__ = ["Layers", "check_model"]

# Of a layer with more weights than this, the change is told from this many of them: a copy of
# a large model would not fit next to it.
_SAMPLE = 65536

# And its percentiles are of this many: sorting takes longer than all the rest.
_SORTED = 16384


class Layers:
    """The layers of `model` with a weight of two dimensions or more (linear, convolution,
    embedding, recurrent, attention), as `Tycho.Kino.GradientFlow` has them for Axon.

    The gradients are read as the optimizers took them, right after their step (clipped, if
    they are; a trainer computes them inside the step), at the first step of an epoch and
    every `every` steps from there: the root mean square of the norms. How they are
    distributed is that of the first one.

    Of every step it keeps one number, `first_nan`: the sum of the gradient of the first
    parameter (a small one of the first, when that is a large table). On the way back a NaN
    reaches all that comes before the layer it was born in, so that one has it."""

    def __init__(self, model, optimizers, every, clock=None):
        self.model, self.every, self.clock = model, every, clock
        self.paused = False
        self.squares, self.counts, self.spreads = {}, {}, {}
        self.before, self.places = {}, {}
        self.step, self.watched, self.marks = 0, {}, []
        self.hooks = []
        self._safely(self._keep, self._layers())
        for optimizer in optimizers:
            # Accelerate wraps the optimizer, and steps the one inside.
            optimizer = getattr(optimizer, "optimizer", optimizer)
            if hasattr(optimizer, "register_step_post_hook"):  # PyTorch 2.0
                self.hooks.append(optimizer.register_step_post_hook(self._on_step))

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks, self.model, self.before = [], None, {}

    def forget(self):
        """Starts the epoch's gradients over."""
        self.squares, self.counts, self.spreads = {}, {}, {}

    def take(self):
        """The layers at the end of an epoch, and the names of those that are frozen; `None`
        when they cannot be measured."""
        found = self._safely(self._take)
        self.forget()
        return found

    def _safely(self, work, *args):
        if self.model is None:
            return None
        try:
            return work(*args)
        except Exception as error:  # the training goes on without it
            warnings.warn("Tycho stopped measuring the layers of the model: %s: %s"
                          % (type(error).__name__, error), RuntimeWarning, stacklevel=3)
            self.close()
            return None

    def _layers(self):
        """`[(name, [parameter])]`, in the order of the model. Asked again every epoch: a
        training can unfreeze a layer, or give it its shape at the first batch."""
        from torch.nn.parameter import is_lazy

        seen, layers = set(), []
        for path, module in self.model.named_modules():
            own = []
            for name, p in module.named_parameters(recurse=False):
                if id(p) in seen or is_lazy(p) or p.dim() < 2 or not p.is_floating_point():
                    continue
                seen.add(id(p))  # tied weights are of the first layer that has them
                own.append((name, p))
            path = _clean(path)
            if path:
                if path.split(".")[-1].isdigit():
                    # "3 (Linear)": in a Sequential, the number alone says little.
                    path = "%s (%s)" % (path, type(module).__name__)
                if own:
                    layers.append((path, [p for _, p in own]))
            else:
                layers.extend((name, [p]) for name, p in own)
        return layers

    def _on_step(self, optimizer, args, kwargs):
        if self.paused or self.model is None:
            return
        self._safely(self._mark, optimizer)
        n = self.counts[id(optimizer)] = self.counts.get(id(optimizer), 0) + 1
        if (n - 1) % self.every == 0:
            if self.clock is not None:
                self.clock.to("compute")
            self._safely(self._measure, optimizer)
            if self.clock is not None:
                self.clock.to("overhead")

    def first_nan(self):
        """The first step since the last time it was asked whose gradient was not finite, by
        how many steps had been told (`step`) when the optimizer took it; or None."""
        marks, self.marks = self.marks, []
        values = self._safely(_floats, [value for _, value in marks]) or []
        return next((step for (step, _), v in zip(marks, values) if not math.isfinite(v)), None)

    def _mark(self, optimizer):
        import torch

        p = self.watched.get(id(optimizer))
        if p is None or p.grad is None:
            own = {id(q) for group in optimizer.param_groups for q in group["params"]}
            there = [q for q in self.model.parameters() if id(q) in own and q.grad is not None
                     and not q.grad.is_sparse and q.is_floating_point()]
            if not there:
                return
            p = there[0]
            if p.numel() > 1_000_000:
                p = min(there[:len(there) // 4 + 1], key=lambda q: q.numel())
            self.watched[id(optimizer)] = p
        self.marks.append((self.step, p.grad.detach().sum(dtype=torch.float32)))
        if len(self.marks) > 200:  # nobody asks: what a mean of the steps would hide is in it
            self.marks = self.marks[-100:]

    def _measure(self, optimizer):
        import torch

        with torch.no_grad():
            for group in optimizer.param_groups:
                for p in group["params"]:
                    # (Without a gradient, the step had no use for it.)
                    if p.dim() < 2 or not p.requires_grad or p.grad is None:
                        continue
                    g = p.grad.coalesce().values() if p.grad.is_sparse else p.grad
                    total, times = self.squares.get(id(p), (0.0, 0))
                    square = _norm(g) ** 2
                    self.squares[id(p)] = (total + square, times + 1)
                    if times == 0:
                        self.spreads[id(p)] = self._spread(g, square)

    def _take(self):
        import torch

        layers = self._layers()
        with torch.no_grad():
            numbers, places, spreads = [], [], []
            for name, params in layers:
                for p in params:
                    places.append((name, p))
                    numbers.append(self.squares.get(id(p), (None, 0))[0])
                    square = _norm(p) ** 2
                    numbers.append(square)
                    numbers.extend(self._change(p))
                    spreads.append((name, "weights", self._spread(p, square)))
                    spreads.append((name, "gradients", self.spreads.get(id(p))))
            numbers = _floats(numbers)
            spreads = _spreads(spreads)
        rows, i = {}, 0
        for name, p in places:
            gradient, weight, change, size = numbers[i:i + 4]
            i += 4
            row = rows.setdefault(name, {"gradient": None, "weight": 0.0, "change": None,
                                         "size": 0.0})
            if gradient is not None:
                gradient /= self.squares[id(p)][1]
                row["gradient"] = (row["gradient"] or 0.0) + gradient
            row["weight"] += weight
            if change is not None:
                row["change"] = (row["change"] or 0.0) + change
                row["size"] += size
        self._keep(layers)
        out = [
            {
                "name": name,
                "gradient": _root(row["gradient"]),
                "weight": _root(row["weight"]),
                "update": _ratio(row["change"], row["size"]),
                **spreads.get(name, {}),
            }
            for name, row in rows.items()
        ]
        frozen = [name for name, params in layers if not any(p.requires_grad for p in params)]
        return out, frozen

    def _change(self, p):
        """`(|now - before|², |now|²)` of the weights kept, for all the weights there are."""
        shape, before = self.before.get(id(p), (None, None))
        if before is None or shape != p.shape:
            return None, None
        now = self._some(p)
        times = p.numel() / max(now.numel(), 1)
        return _norm(now - before.to(now.device)) ** 2 * times, _norm(now) ** 2 * times

    def _keep(self, layers):
        import torch

        with torch.no_grad():
            self.before = {id(p): (p.shape, self._some(p).clone())
                           for _, params in layers for p in params}

    def _some(self, p, most=_SAMPLE):
        import torch

        flat = p.detach().reshape(-1)
        n = flat.numel()
        if n <= most:
            return flat
        key = (n, most, flat.device)
        if key not in self.places:
            # A generator of its own: the training's random numbers are the same with it.
            own = torch.Generator().manual_seed(17)
            self.places[key] = torch.randint(n, (most,), generator=own).to(flat.device)
        return flat[self.places[key]]

    def _spread(self, t, square):
        """`(how many, their mean, the mean of their squares, the smallest, the largest and
        the percentiles, from 0 to 100)`, the last ones in one tensor."""
        import torch

        n = t.numel()
        if n == 0:
            return None
        low, high = torch.aminmax(t.detach())
        ordered = self._some(t, _SORTED).to(torch.float32).sort().values
        key = (ordered.numel(), ordered.device)
        if key not in self.places:
            at = [round(i * (key[0] - 1) / 100) for i in range(101)]
            self.places[key] = torch.tensor(at, device=key[1])
        ends = [t.detach().mean(dtype=torch.float32), square / n, low, high]
        ends = torch.stack([x.to(torch.float32) for x in ends])
        return n, torch.cat([ends, ordered[self.places[key]]])


def check_model(model):
    if not (hasattr(model, "named_modules") and hasattr(model, "named_parameters")):
        raise TypeError("model: a PyTorch module, whose layers are measured each epoch, got: %r"
                        % (model,))
    return model


def _clean(path):
    """The name of a layer without those of what wraps the model (torch.compile,
    DistributedDataParallel).

    >>> _clean("module._orig_mod.layer1.0.conv1"), _clean("_orig_mod")
    ('layer1.0.conv1', '')
    """
    parts = path.split(".")
    while parts and parts[0] in ("module", "_orig_mod"):
        parts = parts[1:]
    return ".".join(p for p in parts if p != "_orig_mod")


def _norm(t):
    import torch

    # Half precision overflows at 65504 (256 squared).
    dtype = t.dtype if t.dtype == torch.float64 else torch.float32
    return torch.linalg.vector_norm(t.detach(), dtype=dtype)


def _floats(xs):
    """The numbers of 0-d tensors (on any device) and floats, with a copy from each device."""
    import torch

    out, devices = list(xs), {}
    for i, x in enumerate(xs):
        if isinstance(x, torch.Tensor):
            devices.setdefault(x.device, []).append(i)
    for places in devices.values():
        # (There are no float64 on some devices.)
        values = torch.stack([xs[i].to(xs[places[0]].dtype) for i in places]).tolist()
        for i, v in zip(places, values):
            out[i] = v
    return out


def _spreads(found):
    """`{layer: {"weights": ..., "gradients": ...}}`, of `[(layer, kind, spread)]`."""
    import torch

    found, devices = [f for f in found if f[2] is not None], {}
    for i, (_, _, (_, t)) in enumerate(found):
        devices.setdefault(t.device, []).append(i)
    rows = [None] * len(found)
    for places in devices.values():
        values = torch.stack([found[i][2][1] for i in places]).tolist()
        for i, v in zip(places, values):
            rows[i] = v
    parts, out = {}, {}
    for (name, kind, (n, _)), row in zip(found, rows):
        parts.setdefault((name, kind), []).append((n, row))
    for (name, kind), of in parts.items():
        out.setdefault(name, {})[kind] = _distribution(of)
    return out


def _distribution(parts):
    """How the values of a layer are distributed, given `(how many, [mean, mean of the
    squares, smallest, largest, percentiles...])` of each of its tensors. The percentiles are
    101 numbers of two bytes, as parts of the largest absolute value.

    >>> d = _distribution([(4, [0.5, 1.25, -1.0, 2.0] + [i / 50 - 0.5 for i in range(101)])])
    >>> d["mean"], d["sd"], struct.unpack("<101e", d["percentiles"])[50::50]
    (0.5, 1.0, (0.25, 1.0))
    """
    n = sum(m for m, _ in parts)
    mean = sum(m * row[0] for m, row in parts) / n
    square = sum(m * row[1] for m, row in parts) / n
    low, high = min(row[2] for _, row in parts), max(row[3] for _, row in parts)
    most = max(abs(low), abs(high))
    if not all(math.isfinite(x) for _, row in parts for x in row):
        # A comparison with a NaN is always false: which one min and max give is chance.
        low = high = most = mean = square = math.nan
    of = parts[0][1][4:]
    if len(parts) > 1:
        of, passed = [], 0.0
        points = sorted((x, m / 101) for m, row in parts for x in row[4:])
        for x, m in points:
            passed += m
            while len(of) < 101 and passed >= n * len(of) / 100 - 1e-6 * n:
                of.append(x)
        of += [high] * (101 - len(of))
    of = [low] + of[1:-1] + [high]  # those of all the values, not of the ones sorted
    return {
        "n": n,
        "mean": mean,
        "sd": math.sqrt(max(square - mean * mean, 0.0)) if square == square else math.nan,
        "low": low,
        "high": high,
        "percentiles": struct.pack("<101e", *(x / most if most > 0 else 0.0 for x in of))
        if most == most else None,
    }


def _root(x):
    return None if x is None else x if x != x else math.sqrt(x)


def _ratio(change, size):
    if change is None:
        return None
    if not (math.isfinite(change) and math.isfinite(size)):
        return math.nan
    return math.sqrt(change / size) if size > 0 else None
