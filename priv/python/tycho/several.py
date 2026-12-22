"""Several labels a row (the genres of a film): a column of 0 and 1 for each, a probability of
its own, and how well they are told."""

import array
import math

__all__ = ["columns", "probabilities", "metrics"]


def columns(labels, out, k, asked):
    """The labels as `n` rows of 0 and 1 (an array of NumPy, or lists), or None when they are of
    something else. `asked`: they were said to be labels, though each row may have only one."""
    y = _array(labels)
    if isinstance(y, list):
        rows = [list(r) if isinstance(r, (list, tuple)) else [r] for r in y]
        wide = {len(r) for r in rows}
        width = wide.pop() if len(wide) == 1 else 0
        marks = width > 0 and all(v in (0, 1) for r in rows for v in r)
        alone = marks and all(sum(r) == 1 for r in rows)
    else:
        rows = y.reshape(len(y), 1) if y.ndim == 1 else y
        width = rows.shape[1] if rows.ndim == 2 else 0
        marks = width > 0 and rows.dtype.kind in "biuf" and bool(((rows == 0) | (rows == 1)).all())
        alone = marks and bool((rows.sum(axis=1) == 1).all())
    if asked and not marks:
        raise ValueError("labels: a column of 0 and 1 for each label, with task=\"labels\"")
    if not asked and (not marks or width == 1 or alone):
        return None
    if width != k:
        raise ValueError("labels: %d labels a row (columns that are not one-hot), and the "
                         "predictions have %d: a column for each label" % (width, k))
    if isinstance(rows, list):
        return [[int(v) for v in r] for r in rows]
    return rows.astype("uint8")


def probabilities(out, kind):
    """The probability of each label, on its own: they need not add up to 1."""
    out = _array(out)
    if isinstance(out, list):
        out = [[float(v) for v in (r if isinstance(r, (list, tuple)) else [r])] for r in out]
        if kind == "logits":
            return [[_sigmoid(v) for v in r] for r in out]
        wrong = any(not 0 <= v <= 1 for r in out for v in r if v == v)
    else:
        import numpy as np

        out = out.reshape(len(out), -1).astype("float32")
        if kind == "logits":
            with np.errstate(over="ignore"):
                return 1 / (1 + np.exp(-out))
        wrong = bool(((out < 0) | (out > 1)).any())
    if wrong:
        raise ValueError("probs= are between 0 and 1: give logits as logits=, and of another "
                         "score, such as an error, score / (score + 1)")
    return out


def metrics(p, y):
    """The F1 of all the answers (from a half on), and the average precision, the mean of the
    labels that some rows have and others do not. Nothing with a NaN."""
    if isinstance(p, list):
        if any(v != v for r in p for v in r):
            return {}
        pairs = [(v >= 0.5, t) for r, s in zip(p, y) for v, t in zip(r, s)]
        found = sum(1 for said, t in pairs if said and t)
        both = sum(said for said, _ in pairs) + sum(t for _, t in pairs)
        each = [_precision([r[j] for r in p], [s[j] for s in y]) for j in range(len(p[0]))]
    else:
        if bool((p != p).any()):
            return {}
        said, there = p >= 0.5, y == 1
        found, both = int((said & there).sum()), int(said.sum()) + int(there.sum())
        each = [_precision_array(p[:, j], y[:, j]) for j in range(p.shape[1])]
    each = [v for v in each if v is not None]
    result = {"f1": 2 * found / both} if both else {}
    if each:
        result["average_precision"] = sum(each) / len(each)
    return result


def _precision(p, y):
    there = sum(y)
    if there in (0, len(y)):
        return None
    rows = sorted(zip(p, y), key=lambda r: -r[0])
    total, found, new = 0.0, 0, 0
    for i, (v, t) in enumerate(rows):
        new += t
        # Those with the same probability come all at once.
        if i + 1 == len(rows) or rows[i + 1][0] != v:
            found += new
            total += new * found / (i + 1)
            new = 0
    return total / there


def _precision_array(p, y):
    import numpy as np

    there = int(y.sum())
    if there in (0, len(y)):
        return None
    order = np.argsort(-p, kind="stable")
    p = p[order]
    ends = np.append(np.flatnonzero(p[1:] != p[:-1]), len(p) - 1)
    found = np.cumsum(y[order], dtype="int64")[ends]
    return float((np.diff(found, prepend=0) * found / (ends + 1)).sum() / there)


def rows(x, picked):
    """These rows, one after the other."""
    if isinstance(x, list):
        return [v for i in picked for v in x[i]]
    return x[picked].reshape(-1).tolist()


def marks(y):
    """As bytes, one for each."""
    return array.array("B", y).tobytes()


def _array(x):
    if hasattr(x, "numpy"):
        try:
            return x.numpy()
        except (TypeError, RuntimeError):  # no NumPy
            return x.tolist()
    if hasattr(x, "shape"):
        return x
    return [v.tolist() if hasattr(v, "tolist") else v for v in x]


def _sigmoid(v):
    if v != v:
        return v
    if v >= 0:
        return 1 / (1 + math.exp(-v))
    return math.exp(v) / (1 + math.exp(v))
