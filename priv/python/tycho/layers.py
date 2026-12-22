"""What each layer of a PyTorch model gets and how much it moves, a few numbers a layer: the
norm of its gradient and of its weights, and how much of them an epoch changed. The weights
and the gradients stay where they are."""

import math
import warnings

__all__ = ["Layers", "check_model"]

# Of a layer with more weights than this, the change is told from this many of them: a copy of
# a large model would not fit next to it.
_SAMPLE = 65536


class Layers:
    """The layers of `model` with a weight of two dimensions or more (linear, convolution,
    embedding, recurrent, attention), as `Tycho.Kino.GradientFlow` has them for Axon.

    The gradients are read as the optimizers took them, right after their step (clipped, if
    they are; a trainer computes them inside the step), at the first step of an epoch and
    every `every` steps from there: the root mean square of the norms."""

    def __init__(self, model, optimizers, every, clock=None):
        self.model, self.every, self.clock = model, every, clock
        self.paused = False
        self.squares, self.counts = {}, {}
        self.before, self.places = {}, {}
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
        self.squares, self.counts = {}, {}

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
        n = self.counts[id(optimizer)] = self.counts.get(id(optimizer), 0) + 1
        if (n - 1) % self.every == 0:
            if self.clock is not None:
                self.clock.to("compute")
            self._safely(self._measure, optimizer)
            if self.clock is not None:
                self.clock.to("overhead")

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
                    self.squares[id(p)] = (total + _norm(g) ** 2, times + 1)

    def _take(self):
        import torch

        layers = self._layers()
        with torch.no_grad():
            numbers, places = [], []
            for name, params in layers:
                for p in params:
                    places.append((name, p))
                    numbers.append(self.squares.get(id(p), (None, 0))[0])
                    numbers.append(_norm(p) ** 2)
                    numbers.extend(self._change(p))
            numbers = _floats(numbers)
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

    def _some(self, p):
        import torch

        flat = p.detach().reshape(-1)
        n = flat.numel()
        if n <= _SAMPLE:
            return flat
        key = (n, flat.device)
        if key not in self.places:
            # A generator of its own: the training's random numbers are the same with it.
            own = torch.Generator().manual_seed(17)
            self.places[key] = torch.randint(n, (_SAMPLE,), generator=own).to(flat.device)
        return flat[self.places[key]]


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


def _root(x):
    return None if x is None else x if x != x else math.sqrt(x)


def _ratio(change, size):
    if change is None:
        return None
    if not (math.isfinite(change) and math.isfinite(size)):
        return math.nan
    return math.sqrt(change / size) if size > 0 else None
