"""The flight recorder of a training in Python: loss spikes, found at the step they
happen, and taken apart example by example (as `Tycho.Flight` does for Axon)."""

import math

from .etf import Atom

_A = Atom
_DEFAULTS = {"factor": 4.0, "window": 50, "keep": 5}
_KEYS = {"factor", "window", "keep", "model", "loss", "classes"}


def options(flight):
    """`flight=` of `Run.start`: None, True, or a dict of `factor`, `window`, `keep`,
    `model` and `loss` (with `classes`)."""
    if flight is None or flight is False:
        return None
    if flight is True:
        flight = {}
    if not isinstance(flight, dict):
        raise TypeError("flight: True, or a dict such as {\"model\": model, \"loss\": loss_fn}")
    unknown = sorted(set(flight) - _KEYS)
    if unknown:
        raise ValueError("flight: unknown keys %s (it takes %s)"
                         % (", ".join(unknown), ", ".join(sorted(_KEYS))))
    f = dict(_DEFAULTS, **flight)
    if (f.get("model") is None) != (f.get("loss") is None):
        raise ValueError("flight: model and loss go together (to take the spikes apart)")
    if f.get("loss") is not None and not callable(f["loss"]):
        raise TypeError("flight: loss is a function of (prediction, target), as loss_fn")
    if not (isinstance(f["factor"], (int, float)) and f["factor"] > 1):
        raise ValueError("flight: factor must be a number above 1, got: %r" % (f["factor"],))
    for k, least in (("window", 20), ("keep", 0)):
        if not (isinstance(f[k], int) and not isinstance(f[k], bool) and f[k] >= least):
            raise ValueError("flight: %s must be an integer >= %d, got: %r" % (k, least, f[k]))
    f.update(losses=[], kept=0, last=None, steps=[])
    return f


def spike(f, step, loss):
    """`(median, before)` when `loss` is a spike: `factor` times the median of the
    losses of the steps before, and `factor` times the usual change from one step to the
    next (its 80th percentile) above that median, from the 21st step on, 4 steps at
    least after the previous spike, while that median is above 0 (a multiple of a negative loss means nothing); else
    None. Then counts the step."""
    losses = f["losses"]
    found = None
    if len(losses) >= 20:
        median = _quantile(losses, 0.5)
        changes = [abs(b - a) for a, b in zip(losses, losses[1:])]
        far = (loss > f["factor"] * median
               and loss - median > f["factor"] * _quantile(changes, 0.8))
        if median > 0 and far and (f["last"] is None or step - f["last"] > 3):
            found = (median, list(losses))
    losses.append(loss)
    del losses[:-f["window"]]
    return found


def finding(steps, step, ratio, before):
    """The finding of the diagnosis, as Tycho.Axon reports a spike."""
    title = ("Loss spike at step %d" % step if steps == [step]
             else "%d loss spikes, the last at step %d" % (len(steps), step))
    detail = "The loss of step %d was %.1f× the median of the %d steps before it" % (
        step, ratio, before)
    detail += "." if steps == [step] else "; spikes at steps %s." % ", ".join(
        str(s) for s in steps[-8:])
    return {
        _A("id"): "loss_spike",
        _A("level"): "warning",
        _A("title"): title,
        _A("detail"): detail,
        _A("hint"): "Tycho.Kino.Flight shows which examples of its batch carry the "
                    "step's gradient.",
    }


# The examples whose own gradient's length is measured, the largest shares in size first:
# as many as Tycho.Kino.Flight draws as bars.
_NORMS = 12


def explain(model, loss_fn, batch, classes=None):
    """Each example's share of the step's gradient: its gradient projected on the sum of
    the batch's, over that sum's length squared (the shares add up to 1), with the
    weights as they are, in inference mode (no dropout), without touching the
    parameters' `.grad`. `batch` is `(x, y)` (tensors, one row per example), or `(x, y,
    index)` with each row's index in the data.

    The projections of all the examples come from one forward-mode derivative (the
    per-example losses along the step's gradient: a few forward passes), and the
    lengths of the largest ones' own gradients from a backward pass each; a model that
    forward mode cannot go through takes a backward pass per example instead."""
    import torch

    x, y, index = _batch(batch)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    tensors = [p for _, p in named]
    # Each module's own mode, put back after: a module the training keeps in eval mode
    # (a frozen batch norm) stays so.
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        with torch.enable_grad():
            out = model(x)
            losses = [loss_fn(out[i:i + 1], y[i:i + 1]) for i in range(len(out))]

            def grad(of):
                gs = torch.autograd.grad(of, tensors, retain_graph=True, allow_unused=True)
                return [torch.zeros_like(p) if g is None else g.detach()
                        for g, p in zip(gs, tensors)]

            def dot(a, b):
                return sum(float((u * v).sum()) for u, v in zip(a, b))

            total = grad(sum(losses))
            length2 = dot(total, total)
            if not math.isfinite(length2):
                raise ValueError("the step's gradient is not finite, or too large to "
                                 "measure: no example has a share of it")
            try:
                dots = _along(model, named, loss_fn, x, y, total)
                largest = sorted(range(len(losses)), key=lambda i: -abs(dots[i]))[:_NORMS]
                norms = {i: math.sqrt(dot(g, g)) for i in largest for g in [grad(losses[i])]}
            except Exception:
                dots, norms = [], {}
                for i, loss in enumerate(losses):
                    g = grad(loss)
                    dots.append(dot(g, total))
                    norms[i] = math.sqrt(dot(g, g))
            one = _one_answer(y)
            examples = [{
                _A("row"): i,
                _A("index"): None if index is None else index[i],
                _A("loss"): float(loss.detach()),
                _A("share"): dots[i] / length2 if length2 > 0 else 0.0,
                _A("norm"): norms.get(i),
                _A("target"): _answer(y, i, classes, out) if one else None,
                _A("prediction"): _answer(out.detach(), i, classes) if one else None,
                _A("input"): _input(x, i),
            } for i, loss in enumerate(losses)]
    finally:
        for m, training in modes:
            m.training = training

    layers = {}
    for (name, _), t in zip(named, total):
        layer = name.split(".")[0]
        layers[layer] = layers.get(layer, 0.0) + float((t * t).sum())
    per_loss = sorted(e[_A("loss")] for e in examples)
    return {
        _A("n"): len(examples),
        _A("examples"): examples,
        _A("median_loss"): per_loss[len(per_loss) // 2] if per_loss else None,
        _A("layers"): [{_A("name"): k, _A("norm"): math.sqrt(v)} for k, v in layers.items()],
    }


def _along(model, named, loss_fn, x, y, direction):
    """The derivative of each example's loss along `direction` (its gradient's dot
    product with it), all at once, in forward mode."""
    import torch
    from torch.func import functional_call, jvp

    params = {n: p.detach() for n, p in named}
    tangents = {n: d for (n, _), d in zip(named, direction)}

    def per_example(ps):
        out = functional_call(model, ps, (x,))
        return torch.stack([loss_fn(out[i:i + 1], y[i:i + 1]).reshape(())
                            for i in range(len(out))])

    _, dots = jvp(per_example, (params,), (tangents,))
    return [float(d) for d in dots]


def _batch(batch):
    if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
        raise TypeError("batch: (x, y), or (x, y, index) with each row's index in the data")
    x, y = batch[0], batch[1]
    index = batch[2] if len(batch) == 3 else None
    if index is not None:
        index = [int(i) for i in (index.tolist() if hasattr(index, "tolist") else index)]
        if len(index) != len(x):
            raise ValueError("batch: %d indices for %d rows" % (len(index), len(x)))
    return x, y, index


def _one_answer(y):
    """Several labels, or several numbers, a row are not one answer: one-hot rows are."""
    if y.dim() < 2 or y[0].numel() == 1:
        return True
    rows = y.detach().float().reshape(len(y), -1)
    return bool((rows >= 0).all()) and bool(((rows.sum(1) - 1).abs() < 0.01).all())


def _answer(t, i, classes, out=None):
    """A class (by name, given classes) when the tensor has a column per class, or the
    target is the index of one; else a number."""
    row = t[i]
    if row.dim() >= 1 and row.numel() > 1:
        c = int(row.argmax())
    elif out is not None and out.dim() == 2 and out.shape[1] > 1 and not row.is_floating_point():
        c = int(row)
    else:
        return float(row.reshape(-1)[0])
    return str(classes[c]) if classes and c < len(classes) else c


def _input(x, i):
    try:
        return [float(v) for v in x[i].reshape(-1)[:8]]
    except Exception:
        return None


def _quantile(xs, p):
    """Between the two nearest values (as NumPy's default): the median at 0.5."""
    s = sorted(xs)
    at = p * (len(s) - 1)
    i = int(at)
    return s[i] + (at - i) * (s[min(i + 1, len(s) - 1)] - s[i])
