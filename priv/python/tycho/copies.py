"""How a model copies its input (an autoencoder), for `Tycho.Kino.Anomaly`: the error of each row
and of each column, and the few rows looked at up close, in place of all the rows and copies."""

import array
import math
import sys
import warnings
import zlib

from .predictions import _ROWS, _bytes, _evenly, _names, _plain
from .several import _precision_array

__all__ = ["Copies"]

# Rows sent at each epoch, unless `samples=` says: more when it takes them for 300 anomalies.
_MOST, _RARE = 50000, 300
# Rows looked at up close, by the values of each: as many as Tycho.Anomaly.listed/1 takes.
_LISTED, _PIXELS = 12, 400000
# The rows that are shuffled, and those that a model is asked at once.
_SHUFFLED, _BATCH = 1000, 1024


class Copies:
    """What a run sends of the copies: which rows, the same at every epoch, and how each one is
    copied."""

    def __init__(self):
        self.asked, self.fixed, self.warned = None, None, False

    def of(self, x, copies, anomalies=None, features=None, index=None, samples=None):
        """`(the event's predictions, the metrics of all the rows)`."""
        try:
            import numpy as np
        except ImportError:
            raise ValueError("the copies of a model are measured with NumPy, which is not "
                             "installed") from None

        if samples is not None and not (isinstance(samples, int) and samples > 0):
            raise ValueError("samples: a number of rows, got: %r" % (samples,))
        rows = _numbers(x, "x")
        if rows.ndim == 1:
            raise ValueError("x: rows of values, got shape %s" % (rows.shape,))
        n, k = len(rows), int(np.prod(rows.shape[1:]))
        if n == 0 or k == 0:
            raise ValueError("no rows: copies of nothing")
        shape, flat = rows.shape, rows.reshape(n, k)
        fixed = self._fixed(flat, shape, x, anomalies, features, index, samples)

        model = copies if callable(copies) else None
        said = _numbers(_ask(model, x) if model is not None else copies, "copies")
        if said.size != flat.size or len(said) != n:
            raise ValueError("copies: a copy has every value of its row: x has shape %s, and the "
                             "copies %s. A model that gives one score a row is for predictions()"
                             % (tuple(shape), tuple(said.shape)))
        said = said.reshape(n, k)
        with np.errstate(all="ignore"):
            squares = (said - flat) ** 2
            errors = squares.mean(axis=1, dtype="float64").astype("float32")

        picked, marks, y = fixed["picked"], fixed["marks"], fixed["y"]
        ours = errors[picked]
        whole = bool(np.isfinite(ours).all())
        found = {"shape": [len(picked)] + [int(d) for d in shape[1:]],
                 "varies": fixed["varies"], "distances": fixed["distances"],
                 "usual": None, "odd": None, "shuffled": None}
        worst = best = picked[:0]
        if whole:
            squares = squares if len(picked) == n else squares[picked]
            normal = slice(None) if y is None else y == 0
            found["usual"] = _f32(squares[normal].mean(axis=0, dtype="float64"))
            if y is not None:
                found["odd"] = _f32(squares[y == 1].mean(axis=0, dtype="float64"))
            worst, best = _listed(ours, y, k)
            if model is not None and fixed["shuffled"] is not None:
                found["shuffled"] = self._shuffled(model, ours, fixed)
        close = picked[np.array(list(dict.fromkeys([*worst.tolist(), *best.tolist()])), dtype=int)]
        found.update(worst=_s32(worst), best=_s32(best), x=_f32(flat[close]),
                     copied=_f32(said[close]))

        metrics = {}
        if marks is not None and bool(np.isfinite(errors).all()):
            metrics = {"auc": _auc(errors[marks == 1], errors[marks == 0]),
                       "average_precision": _precision_array(errors, marks)}
        sent = {
            "task": "copies",
            "shape": [len(picked), 1],
            "outputs": _f32(ours),
            "y": None if y is None else y.astype("uint8").tobytes(),
            "index": fixed["index"],
            "rows": fixed["rows"],
            "copies": found,
        }
        if fixed["features"]:
            sent["features"] = fixed["features"]
        return sent, metrics

    def _fixed(self, flat, shape, x, anomalies, features, index, samples):
        """What does not change with the epochs, for these rows."""
        import numpy as np

        marks = _marks(anomalies, len(flat))
        if index is not None:
            index = _ints(index, len(flat))
        given = zlib.crc32(np.ascontiguousarray(flat))
        asked = (shape, given, None if marks is None else marks.tobytes(), index, samples,
                 None if features is None else tuple(map(str, features)))
        if asked == self.asked:
            return self.fixed
        if self.asked is not None and asked[:2] != self.asked[:2] and not self.warned:
            self.warned = True
            warnings.warn("Tycho: these rows are not those of the epoch before (a loader that "
                          "shuffles?): give the same ones, in the same order, for the epochs to "
                          "be compared", RuntimeWarning, stacklevel=5)
        if not bool(np.isfinite(flat).all()):
            raise ValueError("x: some values are NaN or infinite, and a row has to have them all")

        n, k = flat.shape
        most = samples
        if most is None:
            most = _ROWS if marks is None else max(_ROWS, math.ceil(_RARE * n / int(marks.sum())))
            most = min(most, _MOST)
        picked = np.array(_evenly(n, most))
        rows = flat if len(picked) == n else flat[picked]
        y = None if marks is None else marks[picked]
        if y is not None and int(y.sum()) in (0, len(y)):
            raise ValueError("anomalies: %d of the %d rows that are sent are: ask for more of "
                             "them, with samples=" % (int(y.sum()), len(y)))
        normal = rows if y is None else rows[y == 0]
        means = normal.mean(axis=0, dtype="float64").astype("float32")
        away = (rows - means) ** 2
        names = features
        if names is None and hasattr(x, "columns"):
            names = [str(c) for c in x.columns]
        names = _names(names)
        groups = k if len(shape) == 2 else shape[-1]
        if features is not None and len(names) != groups:
            raise ValueError("features: %d names for %d columns" % (len(names), groups))

        fixed = {
            "picked": picked, "marks": marks, "y": y, "features": names, "shuffled": None,
            "varies": _f32((away if y is None else away[y == 0]).mean(axis=0, dtype="float64")),
            "distances": _f32(away.mean(axis=1, dtype="float64")),
            "index": _s32(picked if index is None else np.array(index)[picked]),
            "rows": n if index is None else max(max(index) + 1, n),
        }
        if len(shape) == 2 and k > 1:
            # Each column with the values of other rows, the same ones at every epoch.
            some = np.array(_evenly(len(rows), _SHUFFLED))
            order = np.random.default_rng(1)
            mixed = np.stack([column[order.permutation(len(some))] for column in rows[some].T], 1)
            far = ((mixed - means) ** 2).mean(axis=1, dtype="float64").astype("float32")
            real = away[some].mean(axis=1, dtype="float64").astype("float32")
            fixed["shuffled"] = {"some": some, "rows": mixed, "like": _like(mixed, x),
                                 "by_mean": _auc(far, real)}
        self.asked, self.fixed = asked, fixed
        return fixed

    def _shuffled(self, model, errors, fixed):
        """How often a shuffled row is copied worse than a real one, and is further from the
        mean."""
        import numpy as np

        shuffled = fixed["shuffled"]
        said = _numbers(_ask(model, shuffled["like"]), "copies").reshape(shuffled["rows"].shape)
        with np.errstate(all="ignore"):
            theirs = ((said - shuffled["rows"]) ** 2).mean(axis=1, dtype="float64")
        if not bool(np.isfinite(theirs).all()):
            return None
        return [_auc(theirs.astype("float32"), errors[shuffled["some"]]), shuffled["by_mean"]]


def _numbers(x, name):
    import numpy as np

    several = isinstance(x, tuple) or (isinstance(x, list) and x and hasattr(x[0], "detach")
                                       and x[0].ndim > 1)
    if several and name == "copies":
        raise ValueError("%s: the model gives %d things, and the copies are one of them: give a "
                         "function, such as lambda x: model(x)[0]" % (name, len(x)))
    try:
        x = np.asarray(_plain(x), dtype="float32")
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("%s: rows of numbers, all of the same size (%s)" % (name, error)) from None
    if x.ndim == 0:
        raise ValueError("%s: rows of numbers, got one number" % name)
    return x


def _marks(anomalies, n):
    import numpy as np

    if anomalies is None:
        return None
    marks = np.asarray(_plain(anomalies)).reshape(-1)
    if len(marks) != n:
        raise ValueError("anomalies: says it of %d rows, and x has %d" % (len(marks), n))
    if marks.dtype.kind not in "biuf" or not bool(((marks == 0) | (marks == 1)).all()):
        raise ValueError("anomalies: 1 for each row that is one and 0 for the others")
    marks = marks.astype("uint8")
    there = int(marks.sum())
    if there in (0, n):
        raise ValueError("anomalies: %d of the %d rows are, and it takes some that are and some "
                         "that are not. Leave it out when that is not known" % (there, n))
    return marks


def _ints(index, n):
    index = tuple(int(i) for i in _plain(index))
    if len(index) != n:
        raise ValueError("index: %d rows for %d copies" % (len(index), n))
    if min(index) < 0:
        raise ValueError("index: rows of the data, from 0 on")
    return index


def _like(rows, x):
    """The rows as `x` is, for the model that takes it."""
    if hasattr(x, "detach"):
        import torch

        return torch.as_tensor(rows, dtype=x.dtype, device=x.device)
    if hasattr(x, "columns") and hasattr(x, "iloc"):
        return type(x)(rows, columns=x.columns)
    return rows.astype(x.dtype) if hasattr(x, "dtype") else rows.tolist()


def _ask(model, x):
    """The copies of `x`, some rows at a time, by a model that is not training."""
    import numpy as np

    rows = x.iloc if hasattr(x, "iloc") else x
    busy = [m for m in model.modules() if m.training] if hasattr(model, "modules") else []
    torch = sys.modules.get("torch")
    if busy:
        model.eval()
    try:
        ask = lambda: [_numbers(model(rows[i:i + _BATCH]), "copies")
                       for i in range(0, len(x), _BATCH)]
        if torch is not None and hasattr(torch, "no_grad"):
            with torch.no_grad():
                return np.concatenate(ask())
        return np.concatenate(ask())
    finally:
        for module in busy:
            module.training = True


def _listed(errors, y, k):
    """The rows copied worst, from the worst one, and the anomalies copied best: in the order in
    which Elixir has those with the same error."""
    import numpy as np

    count = max(2, min(_LISTED, _PIXELS // (6 * k)))
    at = np.arange(len(errors))
    marks = np.zeros(len(errors)) if y is None else y
    worst = np.lexsort((at, marks, errors))[::-1][:count]
    if y is None:
        return worst, worst[:0]
    odd = at[y == 1]
    return worst, odd[np.lexsort((-odd, errors[odd]))][:count]


def _auc(some, others):
    """How often one of `some` is above one of the others, of all the pairs: a tie is a half."""
    import numpy as np

    others = np.sort(others)
    places = np.searchsorted(others, some, "left") + np.searchsorted(others, some, "right")
    return float(places.mean() / (2 * len(others)))


def _f32(x):
    import numpy as np

    return np.ascontiguousarray(x, dtype="<f4").tobytes()


def _s32(x):
    return _bytes(array.array("i", [int(i) for i in x]))
