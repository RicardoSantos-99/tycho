"""The answers of a model to a fixed set of rows, for the widgets that look at predictions
(`Tycho.Kino.Confusion`, `Calibration`, `Threshold`, `Slices`, `Regression`, `Labels`)."""

import array
import decimal
import math
import sys
import warnings
import zlib

from . import several
from .labels import Labels
from .positions import Positions

__all__ = ["Predictions"]

# Rows sent at each epoch, unless `samples=` says; fewer of many classes, and more of two
# classes when one of them is rare (300 of it, for a threshold).
_ROWS, _FEWEST, _MOST, _NUMBERS, _RARE = 2000, 200, 20000, 200000, 300
# The rows of x are sent once, in at most this many bytes: images get smaller to fit.
_BYTES = 8_000_000
_TEXT = 5000
# A column of texts with more different ones than this says who the row is, not of which kind.
_CATEGORIES, _NAME = 100, 60


class Predictions:
    """What a run sends of its predictions: which rows, the same at every epoch, and their
    inputs, once."""

    def __init__(self):
        self.known, self.rows, self.given, self.warned = None, None, None, False
        self.shown = False

    def of(self, labels, probs=None, logits=None, values=None, index=None, inputs=None,
           samples=None, classes=None, features=None, task=None):
        """`(the event's predictions, the metrics of all the rows, the baseline)`: no metrics and
        `None` for numbers."""
        if isinstance(labels, Positions):
            return self._of_positions(labels, classes, inputs)
        given = [(k, v) for k, v in (("probs", probs), ("logits", logits), ("values", values))
                 if v is not None]
        if len(given) != 1:
            raise ValueError("give probs= or logits= (of classes), or values= (numbers predicted)")
        if samples is not None and not (isinstance(samples, int) and samples > 0):
            raise ValueError("samples: a number of rows, got: %r" % (samples,))
        (kind, out), = given
        if task not in (None, "labels") or (task and kind == "values"):
            raise ValueError("task: \"labels\" for several labels a row, with their probs= or "
                             "logits=, got: %r" % (task,))
        if kind != "values" and task is None:
            positions = Positions(kind, samples)
            if positions.add(out, labels):
                return self._of_positions(positions, classes, inputs)
        out, labels = _plain(out), _plain(labels)
        n = len(labels)
        if len(out) != n:
            raise ValueError("%d rows of %s for %d labels" % (len(out), kind, n))
        if n == 0:
            raise ValueError("no rows: predictions of nothing")
        if index is not None:
            index = [int(i) for i in _lists(index)]
            if len(index) != n:
                raise ValueError("index: %d rows for %d predictions" % (len(index), n))
            if min(index) < 0:
                raise ValueError("index: rows of the data, from 0 on")

        _check_rank(out, kind)
        k = _width(out)
        found, metrics, baseline = {"task": "classification"}, {}, None
        marks = None if kind == "values" else several.columns(labels, out, k, task == "labels")
        if marks is not None:
            found["task"] = "labels"
            answers = several.probabilities(out, kind)
            rows = self._pick(None, n, samples, k)
            metrics = several.metrics(answers, marks)
            y, outputs = several.rows(marks, rows), several.rows(answers, rows)
        elif kind == "values":
            if k != 1:
                raise ValueError("values: one number for each row, got %d: give one column at a "
                                 "time" % k)
            found["task"] = "regression"
            rows = self._pick(labels, n, samples, None)
            y = [_number(v) for v in _take(labels, rows)]
            outputs = [_number(v) for v in _take(out, rows)]
        else:
            y = [_class(v, k) for v in _lists(labels)]
            rows = self._pick(y, n, samples, k)
            metrics = {"accuracy": _accuracy(out, y, kind, k)}
            baseline = Labels(y).baseline()
            y = [y[i] for i in rows]
            outputs = _probabilities(_take(out, rows), kind)
        found.update(
            shape=[len(rows), len(outputs) // len(rows)],
            outputs=_f32(outputs),
            y=_f32(y) if marks is None else several.marks(y),
            index=_bytes(array.array("i", rows if index is None else [index[i] for i in rows])),
            rows=n if index is None else max(max(index) + 1, n),
        )
        self._known(found, None if kind == "values" else classes)
        if inputs is not None and not self.shown:
            if callable(inputs):
                inputs, n, rows = inputs(list(rows)), len(rows), range(len(rows))
            if inputs is not None:
                self.shown = True
                found.update(_inputs(inputs, n, rows, features))
        return found, metrics, baseline

    def _known(self, found, classes):
        """What each row is does not change with the epochs: the names are sent once."""
        sent = zlib.crc32(found["y"], zlib.crc32(found["index"]))
        if sent != self.given:
            if self.given is not None and not self.warned:
                self.warned = True
                warnings.warn("Tycho: the rows of these predictions are not those of the epoch "
                              "before (a loader that shuffles?): give the same ones, in the same "
                              "order, for the epochs to be compared", RuntimeWarning, stacklevel=4)
            self.given, self.shown = sent, False
            names = _names(classes)
            if names:
                found["classes"] = names

    def _of_positions(self, positions, classes, inputs):
        """Of an answer for each position: the metrics count all of them, and some are sent as
        the rows."""
        if inputs is not None and not self.shown:
            self.shown = True
            warnings.warn("Tycho: inputs= are not sent with an answer for each position",
                          RuntimeWarning, stacklevel=4)
        at, y, out = positions.picked()
        outputs = _probabilities(out, positions.kind)
        found = {
            "task": "classification",
            "shape": [len(at), len(outputs) // len(at)],
            "outputs": _f32(outputs),
            "y": _f32(y),
            "index": _bytes(array.array("i", at)),
            "rows": positions.n,
        }
        self._known(found, classes)
        return found, positions.metrics(), positions.baseline()

    def _pick(self, labels, n, samples, k):
        """The rows to send, evenly spaced as Tycho takes them: the same while there are as
        many of them, whatever the labels are read as."""
        asked = (n, samples, k)
        if self.known == asked:
            return self.rows
        most = samples or _ROWS
        if samples is None and k is not None:
            most = min(most, max(_FEWEST, _NUMBERS // k))
            if k <= 2 and labels is not None:
                rare = min(sum(labels), n - sum(labels))
                if rare > 0:
                    most = min(_MOST, max(most, math.ceil(_RARE * n / rare)))
        self.known, self.rows = asked, _evenly(n, most)
        return self.rows


def _evenly(n, count):
    if n <= count:
        return list(range(n))
    if count == 1:
        return [0]
    # Half away from zero, as Elixir rounds.
    return [(2 * i * (n - 1) + count - 1) // (2 * (count - 1)) for i in range(count)]


# Tensors, arrays and lists


def _plain(x):
    """A tensor on the CPU, an array or a list."""
    if hasattr(x, "detach"):
        x = x.detach()
        if hasattr(x, "is_floating_point") and x.is_floating_point():
            x = x.float()  # half precisions, which NumPy may not have
        return x.cpu()
    if hasattr(x, "to_numpy"):  # a column or a table of pandas
        return x.to_numpy()
    if hasattr(x, "shape") and hasattr(x, "__getitem__"):
        return x
    return [_lists(v) if hasattr(v, "tolist") else v for v in x]


def _lists(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
    if hasattr(x, "tolist"):
        x = x.tolist()
    return x


def _take(x, rows):
    """These rows, as a flat list or a list of lists."""
    if isinstance(x, list):
        return [x[i] for i in rows]
    return _lists(x[rows])


def _check_rank(out, kind):
    shape = getattr(out, "shape", None)
    first = out[0]
    deep = (len(shape) > 2 if shape is not None else
            isinstance(first, (list, tuple)) and any(isinstance(v, (list, tuple)) for v in first))
    if deep:
        raise ValueError(
            "%s: one answer for each row, got %s: %s"
            % (kind, "shape %s" % (tuple(shape),) if shape is not None else "rows of rows",
               "the positions (pixels, tokens) are to be given as rows" if kind == "values" else
               "those of positions (pixels, tokens) are to be tensors or arrays, and their labels"))


def _width(out):
    shape = getattr(out, "shape", None)
    if shape is not None:
        return shape[1] if len(shape) > 1 else 1
    widths = {len(r) if isinstance(r, (list, tuple)) else 1 for r in out}
    if len(widths) != 1:
        raise ValueError("the rows of the predictions have different sizes: %s" % sorted(widths))
    return widths.pop()


def _number(v):
    while isinstance(v, (list, tuple)):
        if len(v) != 1:
            raise ValueError("one number for each row, got %d" % len(v))
        v = v[0]
    return float(v)


def _class(v, k):
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    if isinstance(v, (list, tuple)):
        if min(v) < 0 or abs(sum(v) - 1) > 0.01:
            raise ValueError("labels: %d columns that are not one-hot (several labels a row, or "
                             "several numbers): give one label at a time" % len(v))
        v = max(range(len(v)), key=lambda j: v[j])
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if not isinstance(v, int):
        raise ValueError("labels: class indices (0, 1, 2...) or one-hot rows, got: %r" % (v,))
    if not 0 <= v < max(k, 2):
        raise ValueError("label %d out of the %d classes of a row" % (v, max(k, 2)))
    return int(v)


def _accuracy(out, y, kind, k):
    # An answer with a NaN in it says no class: argmax would give one, often the first.
    if k == 1:
        cut = 0.0 if kind == "logits" else 0.5
        said = [int(v > cut) if v == v else None for v in map(_number, _lists(out))]
    elif isinstance(out, list):
        said = [max(range(k), key=row.__getitem__) if all(v == v for v in row) else None
                for row in out]
    else:
        lost = _lists((out != out).any(1))
        said = [None if nan else c for c, nan in zip(_lists(out.argmax(1)), lost)]
    return sum(a == b for a, b in zip(said, y)) / len(y)


def _probabilities(rows, kind):
    rows = [r if isinstance(r, (list, tuple)) else [r] for r in rows]
    out = []
    if kind == "logits":
        for r in rows:
            # One column is the logit of a sigmoid.
            out.extend([_sigmoid(r[0])] if len(r) == 1 else _softmax(r))
        return out
    if any(not 0 <= v <= 1 for r in rows for v in r if v == v):
        raise ValueError("probs= are between 0 and 1: give logits as logits=, and of another "
                         "score, such as an error, score / (score + 1)")
    for r in rows:
        total = sum(r)
        # Rounded, or of a sigmoid per class: as shares.
        out.extend([v / total for v in r] if len(r) > 1 and total > 0 and abs(total - 1) > 1e-3
                   else r)
    return out


def _sigmoid(v):
    if v >= 0:
        return 1 / (1 + math.exp(-v))
    e = math.exp(v) if v == v else v
    return e / (1 + e)


def _softmax(row):
    top = max(row)
    if any(v != v for v in row) or math.isinf(top):
        return [math.nan] * len(row)
    e = [math.exp(v - top) for v in row]
    total = sum(e)
    return [v / total for v in e]


# As Erlang reads them


def _f32(xs):
    try:
        return _bytes(array.array("f", xs))
    except OverflowError:  # no such number in 32 bits
        return _bytes(array.array("f", [v if abs(v) < 3.4e38 else math.copysign(math.inf, v)
                                        for v in xs]))


def _bytes(a):
    if sys.byteorder != "little":
        a.byteswap()
    return a.tobytes()


def _names(names):
    if names is None:
        return None
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    return [_text(v) for v in names]


def _text(v):
    # The strings of an Elixir cell are bytes in a Python one.
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


# The rows themselves


def _inputs(x, n, rows, features):
    """`texts`, or `inputs`, the names of their columns, and what the numbers of each one
    stand for (`categories`: a list of names for a column of texts, None for the others)."""
    if len(x) != n:
        raise ValueError("inputs: %d rows for %d predictions" % (len(x), n))
    categories = []
    if hasattr(x, "columns") and hasattr(x, "select_dtypes"):  # a table of pandas
        x = x.iloc[list(rows)]
        rows = range(len(x))
        only = x.iloc[:, 0] if len(x.columns) == 1 else None
        if only is not None and _words(only) and _different(only) > min(_CATEGORIES, len(x) // 2):
            x = only  # the texts themselves
        else:
            x, features, categories = _table(x, features)
            if x is None:
                return {}
    x = _plain(x)
    if isinstance(x, list) and any(isinstance(v, (str, bytes)) for v in x):
        return {"texts": [_text(x[i])[:_TEXT] for i in rows]}
    if not isinstance(x, list) and getattr(getattr(x, "dtype", None), "kind", "") in ("O", "U", "S"):
        return {"texts": [_text(v)[:_TEXT] for v in _take(x, rows)]}
    x = _take_rows(x, list(rows))
    shape = _shape(x)
    if len(shape) == 1:
        shape = shape + [1]
    if len(shape) > 4:
        warnings.warn("Tycho: inputs of shape %s are not shown: rows of numbers, series or images "
                      "are" % (tuple(shape),), RuntimeWarning, stacklevel=5)
        return {}
    x, shape = _smaller(x, shape)
    kind, data = _packed(x, len(shape))
    if len(data) > _BYTES:
        warnings.warn("Tycho: the inputs of %d rows are %d MB, and are not sent: give fewer "
                      "columns, or fewer rows (samples=)" % (len(rows), len(data) // 1_000_000),
                      RuntimeWarning, stacklevel=5)
        return {}
    found = {"inputs": {"shape": shape, "type": kind, "data": data}}
    names = _names(features)
    if names:
        found["features"] = names
    if any(categories):
        found["categories"] = categories
    return found


def _words(column):
    """Whether a column of pandas holds texts or categories, and not numbers as objects."""
    if getattr(column.dtype, "kind", "O") != "O":
        return False
    return hasattr(column.dtype, "categories") or not all(
        isinstance(v, (int, float, decimal.Decimal)) for v in column[column.notna()])


def _different(column):
    return len({_text(v) for v in column[column.notna()]})


def _table(x, features):
    """The columns of a table of pandas as numbers, their names, and what the numbers of each
    one stand for."""
    if features is not None and len(features) != len(x.columns):
        raise ValueError("features: %d names for %d columns" % (len(features), len(x.columns)))
    import numpy

    columns, names, categories, left = [], [], [], []
    for i in range(len(x.columns)):
        column, name = x.iloc[:, i], str(x.columns[i] if features is None else features[i])
        kind, of = getattr(column.dtype, "kind", "O"), None
        if _words(column):
            there = column.notna().tolist()
            texts = [_text(v)[:_NAME] if ok else None for v, ok in zip(column.tolist(), there)]
            if hasattr(column.dtype, "categories"):  # in the order it was given
                known = set(texts)
                of = [_text(c)[:_NAME] for c in column.dtype.categories]
                of = [c for c in dict.fromkeys(of) if c in known]
            else:
                of = sorted({t for t in texts if t is not None})
            if not of or len(of) > _CATEGORIES:
                left.append(name)
                continue
            at = {t: j for j, t in enumerate(of)}
            values = [at.get(t, math.nan) for t in texts]
        elif kind in "biufO":
            values = column.to_numpy(dtype="float32", na_value=math.nan)
        else:  # dates
            left.append(name)
            continue
        columns.append(numpy.asarray(values, dtype="float32"))
        names.append(name)
        categories.append(of)
    if left:
        more = " and %d more" % (len(left) - 5) if len(left) > 5 else ""
        warnings.warn("Tycho: not shown with the predictions, the columns %s%s: those of numbers "
                      "are, and those of texts with at most %d different ones"
                      % (", ".join(left[:5]), more, _CATEGORIES), RuntimeWarning, stacklevel=6)
    if not columns:
        return None, None, None
    return numpy.column_stack(columns), names, categories


def _take_rows(x, rows):
    if isinstance(x, list):
        return [_lists(x[i]) for i in rows]
    x = x[rows]
    try:
        return x.numpy() if hasattr(x, "numpy") else x
    except (TypeError, RuntimeError):  # no NumPy
        return x.tolist()


def _shape(x):
    if hasattr(x, "shape"):
        return [int(d) for d in x.shape]
    shape = []
    while isinstance(x, (list, tuple)):
        shape.append(len(x))
        x = x[0] if x else None
    return shape


def _smaller(x, shape):
    """Images with their channels last, one pixel in so many when they are too large."""
    if isinstance(x, list) or len(shape) < 3:
        return x, shape
    if len(shape) == 4 and shape[1] in (1, 3) and shape[3] not in (1, 3):
        x = x.transpose(0, 2, 3, 1)
    elif len(shape) == 4 and shape[3] not in (1, 3):
        return x, shape
    shape = _shape(x)
    if len(shape) == 3 and (min(shape[1:]) < 16 and max(shape[1:]) > 2 * min(shape[1:])):
        return x, shape  # a series
    size = 1
    for d in shape:
        size *= d
    step = max(1, math.ceil(math.sqrt(size / _BYTES)))
    x = x[:, ::step, ::step]
    return x, _shape(x)


def _packed(x, rank):
    if isinstance(x, list):
        flat = _flat(x)
        if all(isinstance(v, int) for v in flat) and all(abs(v) < 2**31 for v in flat):
            return "s32", _bytes(array.array("i", [int(v) for v in flat]))
        return "f32", _f32([float(v) for v in flat])
    import numpy as np

    x = np.ascontiguousarray(x)
    if x.dtype == np.uint8:
        return "u8", x.tobytes()
    if rank == 4:
        # An image is drawn between its lowest value and its highest.
        x = np.nan_to_num(x.astype("float32"), posinf=0.0, neginf=0.0)
        low, high = float(x.min()), float(x.max())
        x = (x - low) * (255.0 / (high - low) if high > low else 0.0)
        return "u8", np.rint(x).astype("uint8").tobytes()
    if x.dtype.kind in "iu" and (x.size == 0 or abs(x).max() < 2**31):
        return "s32", x.astype("<i4").tobytes()
    return "f32", x.astype("<f4").tobytes()


def _flat(x):
    return [v for row in x for v in _flat(row)] if x and isinstance(x[0], (list, tuple)) else list(x)
