"""How often always saying the most common class is right: what `Tycho.Health` compares the
validation accuracy with."""

__all__ = ["Labels"]

# What PyTorch's losses leave out (ignore_index).
_IGNORED = -100
_MOST_CLASSES = 1000


class Labels:
    """Counts the classes of labels given whole or a batch at a time: indices, 0 and 1 in one
    column, one-hot rows, or an answer for each position (the pixels of a mask, the tokens
    of a text; -100 is left out).

    >>> Labels([0, 0, 1, 0]).baseline()
    {'rows': 4, 'accuracy': 0.75}
    >>> Labels([[0, 1], [1, 0], [0, 1]]).baseline()
    {'rows': 3, 'accuracy': 0.6666666666666666}
    >>> Labels([[2, 2, -100], [2, 5]]).baseline()
    {'rows': 4, 'accuracy': 0.75, 'positions': True}
    >>> Labels([0.5, 1.2]).baseline() is None
    True
    """

    def __init__(self, labels=None):
        self.counts, self.positions, self.classes = {}, False, True
        if labels is not None:
            self.add(labels)

    def add(self, labels):
        if not self.classes:
            return
        found = _count(labels)
        if found is None:
            self.classes = False
            return
        counts, positions = found
        for k, n in counts.items():
            self.counts[k] = self.counts.get(k, 0) + n
        self.positions = self.positions or positions
        self.classes = len(self.counts) <= _MOST_CLASSES

    def baseline(self):
        """`None` for labels that are not classes."""
        total = sum(self.counts.values())
        if not self.classes or total == 0:
            return None
        found = {"rows": total, "accuracy": max(self.counts.values()) / total}
        return dict(found, positions=True) if self.positions else found


def _count(y):
    """`({class: how many}, whether they are of positions)`, or `None`."""
    if hasattr(y, "detach"):
        y = y.detach().cpu()
        try:
            y = y.numpy()
        except (TypeError, RuntimeError):  # no NumPy, or a type it does not have
            y = y.tolist()
    if hasattr(y, "dtype") and hasattr(y, "shape"):
        return _count_array(y)
    if hasattr(y, "tolist"):
        y = y.tolist()
    return _count_lists(list(y))


def _count_array(y):
    import numpy as np

    y = np.asarray(y)
    if y.dtype == bool:
        y = y.astype("uint8")
    if y.dtype.kind not in "iuf" or y.size == 0:
        return None
    if y.dtype.kind == "f" and not (np.isfinite(y).all() and (y == np.floor(y)).all()):
        return None
    if y.ndim == 0:
        y = y.reshape(1)
    # A column of 0 and 1, or a mask with one channel.
    if y.ndim in (2, 4) and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim in (2, 4):
        two = y.min() >= 0 and y.max() <= 1
        if two and (y.sum(axis=1) == 1).all():
            counts = y.sum(axis=(0,) + tuple(range(2, y.ndim)))
            return {k: int(n) for k, n in enumerate(counts) if n > 0}, y.ndim > 2
        if two or y.ndim == 4:
            return None  # several labels a row
    positions = y.ndim > 1
    values, counts = np.unique(y[y != _IGNORED], return_counts=True)
    if len(values) and values[0] < 0 or len(values) > _MOST_CLASSES:
        return None
    return {int(v): int(n) for v, n in zip(values, counts)}, positions


def _count_lists(y):
    if any(hasattr(v, "tolist") for v in y):
        y = [v.tolist() if hasattr(v, "tolist") else v for v in y]
    rows = [v for v in y if isinstance(v, (list, tuple))]
    if rows and len(rows) != len(y):
        return None
    positions = False
    if rows:
        wide = {len(r) for r in rows}
        if any(isinstance(v, (list, tuple)) for r in rows for v in r):
            y, positions = _flat(rows), True
        elif wide == {1}:
            y = [r[0] for r in rows]
        elif len(wide) == 1 and all(v in (0, 1) for r in rows for v in r):
            if any(sum(r) != 1 for r in rows):
                return None  # several labels a row
            y = [list(r).index(1) for r in rows]
        else:
            y, positions = _flat(rows), True
    counts = {}
    for v in y:
        if isinstance(v, float) and not v.is_integer() or not isinstance(v, (int, float)):
            return None
        if v == _IGNORED:
            continue
        if v < 0:
            return None
        counts[int(v)] = counts.get(int(v), 0) + 1
    return (counts, positions) if len(counts) <= _MOST_CLASSES else None


def _flat(rows):
    out = []
    for r in rows:
        if isinstance(r, (list, tuple)):
            out.extend(_flat(r))
        else:
            out.append(r)
    return out
