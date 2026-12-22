"""The learning-rate range test of a PyTorch training: which rate to start with."""
import html
import math
import sys

from .etf import Atom as _A
from .run import _integer, _is_first_process, _Pythonx
from .state import State

__all__ = ["find_lr", "LRRange"]

_BETA = 0.98


def find_lr(model, optimizer, loss, batches, low=1e-6, high=10.0, steps=100, stop_factor=4,
            pid=None, name="lr"):
    """The learning-rate range test (Leslie Smith; the "LR finder" of fastai): trains for
    `steps` steps while the learning rate grows from `low` to `high`, and looks at the loss.
    Too small, nothing happens; too big, it explodes; the suggestion is a tenth of the rate of
    the lowest loss.

        result = tycho.find_lr(model, optimizer, lambda b: loss_fn(model(b[0]), b[1]), loader)
        print(result)          # Suggested learning rate: 3.2e-02, ...
        result.suggestion      # 0.0321...
        result.save("lr.html") # the chart (a notebook shows it by itself)

    `loss` takes a batch and returns its loss, before `backward()`: what your training does
    with one, moving it to the GPU included. `batches` is the training's loader, gone over
    again when it is shorter than the test.

    The model, the optimizer and the random generators are put back as they were (the
    gradients are cleared): the training after it is the one there would have been. It starts
    from the weights the model has, so it can also be asked in the middle of a training, or
    before fine-tuning. Parameter groups keep the proportion of their rates to that of the
    first, which is the one suggested.

    It stops when the loss, smoothed, passes `stop_factor` times its lowest. In a distributed
    training every process calls it, and they stop together. Inside Livebook, `pid=` (that of
    `Tycho.Python.listen/1`) draws it as it runs in `Tycho.Kino.LRFinder`.
    """
    if not (hasattr(model, "state_dict") and hasattr(model, "modules")):
        raise TypeError("model: a PyTorch module, got: %r" % (model,))
    if not hasattr(optimizer, "param_groups"):
        raise TypeError("optimizer: a PyTorch optimizer (with param_groups), got: %r" % (optimizer,))
    if not callable(loss):
        raise TypeError("loss: a function of a batch that returns its loss, such as "
                        "lambda batch: loss_fn(model(batch[0]), batch[1]), got: %r" % (loss,))
    for what, n in (("low", low), ("high", high), ("stop_factor", stop_factor)):
        if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n):
            raise ValueError("%s: a number, got: %r" % (what, n))
    if not 0 < low < high:
        raise ValueError("low and high: 0 < low < high, got: %r and %r" % (low, high))
    if not _integer(steps) or steps < 10:
        raise ValueError("steps: 10 or more, got: %r" % (steps,))
    if stop_factor <= 1:
        raise ValueError("stop_factor: a multiple of the lowest loss, above 1, got: %r"
                         % (stop_factor,))

    sink = _Pythonx(pid, name) if pid is not None and _is_first_process() else None

    def tell(kind, measurements=None, **meta):
        if sink is not None:
            meta = {_A(k): v for k, v in meta.items()}
            meta.update({_A("type"): _A(kind), _A("run"): str(name), _A("language"): "python"})
            sink.emit((0, measurements or {}, meta))

    groups = optimizer.param_groups
    first = float(groups[0]["lr"])
    shares = [float(g["lr"]) / first if first > 0 else 1.0 for g in groups]
    kept = State(model=model, optimizer=optimizer)
    modes = [(m, m.training) for m in model.modules()]
    points, average, best = [], 0.0, None
    tell("lr_range_start", min=float(low), max=float(high))
    try:
        if not model.training:  # else, a layer kept in eval() (a frozen batch norm) stays so
            model.train()
        stream = _cycle(batches)
        for n in range(steps):
            rate = low * (high / low) ** (n / (steps - 1))
            for group, share in zip(groups, shares):
                if hasattr(group["lr"], "fill_"):
                    group["lr"].fill_(rate * share)  # a tensor (capturable=True)
                else:
                    group["lr"] = rate * share
            optimizer.zero_grad()
            value = loss(next(stream))
            if not hasattr(value, "backward"):
                raise TypeError("loss: has to return the loss as a tensor, for its backward(), "
                                "got: %r" % (value,))
            number = _mean_of_processes(value)
            if not math.isfinite(number):
                if not points:
                    raise ValueError(
                        "the loss was %r from the first step, at a learning rate of %g: nothing to "
                        "measure. Look for NaN in the data, or a loss that cannot be computed on "
                        "it" % (number, low))
                break
            average = _BETA * average + (1 - _BETA) * number
            smooth = average / (1 - _BETA ** (n + 1))
            best = smooth if best is None else min(best, smooth)
            points.append((rate, number, smooth))

            def above(v):
                return v + (stop_factor - 1) * _unit(points, v)

            tell("lr_range", {"lr": rate, "loss": number, "smooth": smooth,
                              # A spike would squash the rest of the chart.
                              "shown": min(number, above(points[0][2]))}, step=n + 1)
            if n >= 10 and smooth > above(best):
                break
            value.backward()
            optimizer.step()
    finally:
        optimizer.zero_grad()
        kept.restore()
        for module, training in modes:
            module.training = training
    result = LRRange([(rate, number) for rate, number, _ in points])
    tell("lr_range_done", result={
        _A("points"): [{_A("lr"): r, _A("loss"): v} for r, v in result.points],
        _A("suggestion"): result.suggestion, _A("clear"): result.clear,
        _A("lowest_at_end"): result.lowest_at_end, _A("steepest"): result.steepest})
    return result


class LRRange:
    """What `find_lr` measured:

    * `suggestion`: a tenth of the rate of the lowest loss. The lowest loss is right before the
      explosion, and a training needs a margin;
    * `clear`: whether the loss fell by more than the noise from batch to batch. When it is
      False the suggestion is chance: more `steps`, a larger `high`, or a smaller `low` if the
      loss rose from the first rates;
    * `lowest_at_end`: whether the lowest loss is among the last rates of the test, which then
      did not see where they are too big: a training at the suggestion may diverge;
    * `steepest`: the rate where the loss fell fastest (None when it never fell);
    * `points`: the `(rate, loss)` of each step.

    Printed, it says it in a sentence; a notebook draws the chart, and `save` writes it.

    The points of a test done elsewhere can be read too: `LRRange([(rate, loss), ...])`.
    """

    def __init__(self, points):
        self.points = sorted((float(r), float(v)) for r, v in points
                             if math.isfinite(r) and r > 0 and math.isfinite(v))
        self.curve = _centered(self.points)
        self.suggestion = self.steepest = None
        self.clear = self.lowest_at_end = False
        n = len(self.points)
        # The first values are only a few noisy batches.
        skip = max(1, n // 10)
        usable = self.curve[skip:] if n > skip + 1 else self.curve
        if not usable:
            return
        at = min(range(len(usable)), key=lambda i: usable[i][1])
        lowest = usable[at][0]
        # Only up to the lowest: after it the loss is already climbing.
        upto, beyond = usable[:at + 1], len(usable) - at - 1
        self.suggestion = lowest / 10
        self.steepest = _steepest(upto, max(5, n // 5))
        self.clear = _clear(self.points, lowest)
        self.lowest_at_end = beyond < max(2, n // 20)

    def __repr__(self):
        return "LRRange(suggestion=%s, clear=%r, lowest_at_end=%r, steepest=%s, steps=%d)" % (
            _short(self.suggestion), self.clear, self.lowest_at_end, _short(self.steepest),
            len(self.points))

    def __str__(self):
        s = _short(self.suggestion)
        if self.suggestion is None:
            return "No suggestion: the loss was a number at too few rates."
        if not self.clear:
            return ("No clear suggestion: the loss did not fall by more than the noise from batch "
                    "to batch, and %s is chance. More steps= tell more, or a larger high=; if the "
                    "loss rose from the first rates, a smaller low=." % s)
        if self.lowest_at_end:
            return ("%s may diverge: the loss was at its lowest at the end of the test, which did "
                    "not see where the rates are too big. Take a smaller rate, or test up to a "
                    "larger high=." % s)
        text = "Suggested learning rate: %s, a tenth of the rate of the lowest loss." % s
        return text + (" It fell fastest at %s." % _short(self.steepest) if self.steepest else "")

    def _repr_html_(self):
        return ('<div style="max-width:640px;font:13px system-ui,sans-serif;color:#191919;'
                'background:#fff"><p>%s</p>%s</div>' % (html.escape(str(self)), self.svg()))

    def save(self, path):
        """Writes the chart to `path`: an SVG image when it ends in .svg, a page otherwise."""
        path = str(path)
        if path.lower().endswith(".svg"):
            text = self.svg()
        else:
            text = ('<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
                    "<title>Learning-rate range test</title></head><body>%s</body></html>\n"
                    % self._repr_html_())
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def svg(self, width=640, height=300):
        """The chart as SVG: the loss of each step (faint), smoothed, and the suggestion."""
        start = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" width="%d" '
                 'height="%d" font-family="system-ui, sans-serif" font-size="11">'
                 '<rect width="100%%" height="100%%" fill="#fff"/>' % (width, height, width, height))
        if len(self.points) < 2:
            return start + "</svg>"
        left, right, top, bottom = 48, width - 14, 12, height - 36
        # What explodes would squash the rest: cut at 4 times the first losses (or what they
        # differ by, for one below zero).
        first = self.curve[0][1]
        values = [v for _, v in self.points]
        lowest = min(v for _, v in self.curve)
        cap = min(max(values), max(4 * first, 0) if lowest >= 0 else first + 3 * (first - lowest))
        if cap <= max(first, lowest):
            cap = max(values)
        low, high = min(min(values), cap), cap
        if lowest >= 0:
            low = min(0.0, low)
        if high <= low:
            low, high = low - 0.5, low + 0.5
        a, b = math.log10(self.points[0][0]), math.log10(self.points[-1][0])
        b = b if b > a else a + 1

        def x(rate):
            return left + (math.log10(rate) - a) / (b - a) * (right - left)

        def y(v):
            return bottom - (min(v, high) - low) / (high - low) * (bottom - top)

        out = [start]
        for tick in _ticks(low, high):
            out.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#ececec"/>'
                       '<text x="%d" y="%.1f" text-anchor="end" fill="#666">%s</text>'
                       % (left, right, y(tick), y(tick), left - 6, y(tick) + 4, "%g" % tick))
        out.append('<line x1="%d" x2="%d" y1="%d" y2="%d" stroke="#c2c2c2"/>'
                   % (left, right, bottom, bottom))
        for k in range(math.ceil(a - 1e-9), math.floor(b + 1e-9) + 1):
            out.append('<text x="%.1f" y="%d" text-anchor="middle" fill="#666">%s</text>'
                       % (x(10.0 ** k), bottom + 16, "%g" % 10.0 ** k))
        out.append('<text x="%d" y="%d" text-anchor="end" fill="#666">learning rate</text>'
                   % (right, bottom + 31))
        for points, style in ((self.points, 'stroke-width="1" stroke-opacity=".28"'),
                              (self.curve, 'stroke-width="2"')):
            out.append('<polyline fill="none" stroke="#257de0" stroke-linejoin="round" %s '
                       'points="%s"/>'
                       % (style, " ".join("%.1f,%.1f" % (x(r), y(v)) for r, v in points)))
        if self.suggestion is not None and self.suggestion >= self.points[0][0]:
            good = self.clear and not self.lowest_at_end
            s, color = x(self.suggestion), "#0aac23" if good else "#949494"
            label = ("suggested %s" % _short(self.suggestion) if good else
                     "%s may diverge" % _short(self.suggestion) if self.clear else "no clear fall")
            far = s > (left + right) / 2
            near = min(self.curve, key=lambda p: abs(math.log(p[0] / self.suggestion)))
            at = top + 10 if y(near[1]) > (top + bottom) / 2 else bottom - 8
            out.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-width="1.5" '
                       'stroke-dasharray="5 4"/><text x="%.1f" y="%d" text-anchor="%s" '
                       'font-weight="600" fill="%s">%s</text>'
                       % (s, s, top, bottom, color, s - 6 if far else s + 6, at,
                          "end" if far else "start", "#13782a" if good else "#666", label))
        return "".join(out) + "</svg>"


def _short(rate):
    return "None" if rate is None else "%.1e" % rate


def _cycle(batches):
    while True:
        some = False
        for batch in batches:
            some = True
            yield batch
        if not some:
            raise ValueError("batches: has no batches, or gives them only once (a generator): give "
                             "the training's loader, or a list")


def _mean_of_processes(value):
    """The loss as a number: in a distributed training, the mean of that of every process, so
    that all stop at the same step."""
    value = value.detach()
    distributed = getattr(sys.modules.get("torch"), "distributed", None)
    if (distributed is not None and distributed.is_available() and distributed.is_initialized()
            and distributed.get_world_size() > 1):
        value = value.clone()
        distributed.all_reduce(value)
        value = value / distributed.get_world_size()
    return float(value)


def _unit(points, value):
    """What a multiple of the loss is measured in: the loss itself, or, when it is close to 0,
    what the first batches differ by, as 4 times almost nothing is reached by chance. Once it
    has been below zero, how far it has moved."""
    losses, first = [p[1] for p in points], points[0][2]
    apart = max(losses[:10]) - min(losses[:10])
    if value > 0 and min(losses) >= 0:
        return max(value, apart)
    return max(abs(first), abs(first - value), apart)


def _half(n):
    return max(1, n // 30)


def _centered(points):
    """A moving average that does not lag, as that of the live curve does."""
    n, half = len(points), _half(len(points))
    curve = []
    for i, (rate, _) in enumerate(points):
        around = [v for _, v in points[max(0, i - half):min(n, i + half + 1)]]
        curve.append((rate, sum(around) / len(around)))
    return curve


def _steepest(points, size):
    # The slope between two neighbors is mostly noise: the line goes through `size` points.
    found = None
    for i in range(len(points) - size + 1):
        part = points[i:i + size]
        xs = [math.log10(r) for r, _ in part]
        mx, my = sum(xs) / size, sum(v for _, v in part) / size
        slope = (sum((u - mx) * (v - my) for u, (_, v) in zip(xs, part))
                 / sum((u - mx) ** 2 for u in xs))
        if slope < 0 and (found is None or slope < found[0]):
            found = (slope, math.sqrt(part[0][0] * part[-1][0]))
    return found and found[1]


def _clear(points, lowest):
    """The lowest mean against that of the first quarter, whose rates are too small to do
    anything, in standard errors: it is the lowest of many, hence more than the usual 2."""
    losses, half = [v for _, v in points], _half(len(points))
    first = losses[:max(5, len(losses) // 4)]
    i = next(k for k, (rate, _) in enumerate(points) if rate == lowest)
    around = losses[max(0, i - half):i + half + 1]
    if i - half < len(first) or len(around) < 2:
        return False
    noise = _variance(first)
    error = math.sqrt(noise / len(first) + max(noise, _variance(around)) / len(around))
    return sum(first) / len(first) - sum(around) / len(around) > 3.5 * error


def _variance(values):
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def _ticks(low, high):
    raw = (high - low) / 5
    size = 10.0 ** math.floor(math.log10(raw))
    step = next(k * size for k in (1, 2, 2.5, 5, 10) if raw <= k * size * (1 + 1e-9))
    return [round(k * step, 12) for k in range(math.ceil(low / step - 1e-9),
                                               math.floor(high / step + 1e-9) + 1)]
