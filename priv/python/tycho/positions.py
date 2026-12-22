"""The answers of a model that gives one for each position of a row (the pixels of a mask, the
tokens of a text): how often they are right, of all of them, and some of them to be sent."""

__all__ = ["Positions"]

# What marks a position that has no answer, besides the numbers below 0 (ignore_index=-100).
_VOID = 255
# A vocabulary is no list of classes: the table of a class for each word would not fit.
_MOST_CLASSES = 1000
# Positions sent: enough for the rarest class to have some 100, within so many numbers.
_ROWS, _FEWEST, _MOST, _NUMBERS, _RAREST = 2000, 200, 20000, 100000, 100
# Read at a time, for the memory.
_AT_ONCE = 4_000_000


class Positions:
    """Counts them a batch at a time, and keeps some, spread over all of them: the same ones at
    every epoch, however the rows come in batches."""

    def __init__(self, kind, samples=None):
        self.samples, self.kind, self.k, self.table, self.masks = samples, kind, None, None, False
        # Kept: where each one is among those that have an answer, its class, and the answer.
        self.n, self.share, self.kept = 0, 1 << 32, []

    def add(self, out, labels):
        """False when these are not an answer for each position. `ValueError` when they are, and
        cannot be read."""
        found = _shaped(out, labels, self.kind)
        if found is None:
            return False
        out, y, axis = found
        k = 2 if axis is None else int(out.shape[axis])
        if k > _MOST_CLASSES:
            raise ValueError("%d classes for each position: up to %d are looked at" % (k, _MOST_CLASSES))
        if self.k not in (None, k):
            raise ValueError("%d classes, and %d before" % (k, self.k))
        self.k, self.masks = k, self.masks or len(y.shape) > 2
        each = 1
        for size in out.shape[1:]:
            each *= int(size)
        rows = max(1, _AT_ONCE // max(each, 1))
        for i in range(0, len(y), rows):
            self._count(out[i:i + rows], y[i:i + rows], axis)
        return True

    def _count(self, out, y, axis):
        k, cut = self.k, 0.0 if self.kind == "logits" else 0.5
        said = out > cut if axis is None else out.argmax(axis)
        lost = out != out
        if bool(lost.any()):
            # An answer with a NaN in it says no class: argmax would give one, often the first.
            lost = lost if axis is None else lost.any(axis)
            said = said * ~lost + lost * k
        there, truth, table = _table(y, said, k)
        self.table = table if self.table is None else self.table + table
        if len(there) == 0:
            return
        at = _arange(self.n, len(there), there)
        self.n += len(there)
        while self.n * self.share >> 32 > 2 * self._most():
            self.share //= 2
            self.kept = [tuple(v[_spread(part[0]) < self.share] for v in part)
                         for part in self.kept]
        keep = _spread(at) < self.share
        if bool(keep.any()):
            self.kept.append((at[keep], truth[keep], _answers(out, there[keep], y.shape, axis)))

    def _most(self):
        return self.samples or min(_MOST, max(_FEWEST, _NUMBERS // self.k))

    def picked(self):
        """`(where they are, their classes, the answers)` of those to be sent, as lists."""
        if self.n == 0:
            raise ValueError("no position has a class: all of the labels are to be ignored")
        most = self.samples
        if most is None:
            rarest = min(c for c in self.in_class() if c > 0)
            most = min(self._most(), max(_ROWS, -(-_RAREST * self.n // rarest)))
        at, truth, out = (_join(v) for v in zip(*self.kept))
        if len(at) > most:
            some = _spread(at).argsort()[:most]
            some = some[at[some].argsort()]
            at, truth, out = at[some], truth[some], out[some]
        return at.tolist(), truth.tolist(), out.tolist()

    def in_class(self):
        return self.table.sum(1).tolist()

    def metrics(self):
        table, said = self.table.tolist(), self.table.sum(0).tolist()
        right, there = [table[c][c] for c in range(self.k)], self.in_class()  # (the last: NaN)
        found = {"accuracy": sum(right) / self.n}
        if self.masks:
            # Of each class: what is of it and said to be, in all that is or is said to be.
            of = [(r, t + s - r) for r, t, s in zip(right, there, said)]
            overlaps = [r / union for r, union in of if union > 0]
            found["iou"] = sum(overlaps) / len(overlaps)
        return found

    def baseline(self):
        return {"rows": self.n, "accuracy": max(self.in_class()) / self.n, "positions": True}


def _shaped(out, labels, kind):
    """`(out, labels, the axis of the classes)`: the pixels of a mask, `(n, classes, h, w)` as
    PyTorch has them or `(n, h, w, classes)`, or the tokens of a text, `(n, tokens, classes)` or
    `(n, classes, tokens)`. The axis is None for the one column of a sigmoid."""
    if len(getattr(out, "shape", ())) < 3 or not hasattr(labels, "shape"):
        return None
    if hasattr(out, "detach") and hasattr(labels, "detach"):
        out, y = out.detach(), labels.detach()
    else:
        import numpy as np

        out, y = (np.asarray(v.detach().cpu() if hasattr(v, "detach") else v)
                  for v in (out, labels))
    shapes = "%s of shape %s, and labels of shape %s" % (kind, tuple(out.shape), tuple(y.shape))
    if len(y.shape) == len(out.shape) and 1 in (y.shape[1], y.shape[-1]):  # a mask's one channel
        y = y[:, 0] if y.shape[1] == 1 else y[..., 0]
    of = tuple(y.shape)
    if len(of) == len(out.shape) - 1 and 1 in (out.shape[1], out.shape[-1]):
        for one in (out[:, 0] if out.shape[1] == 1 else None,
                    out[..., 0] if out.shape[-1] == 1 else None):
            if one is not None and tuple(one.shape) == of:
                return one, y, None
    first, last = (out.shape[0],) + tuple(out.shape[2:]), tuple(out.shape[:-1])
    # Where both fit: the tokens of a text come before their classes, those of a picture after.
    if of == last and (len(of) == 2 or of != first):
        return out, y, len(of)
    if of == first:
        return out, y, 1
    raise ValueError("%s: of an answer for each position (pixels, tokens), the labels are the "
                     "class of each, with the shape of the predictions without their classes"
                     % shapes)


def _table(y, said, k):
    """`(the positions that have an answer, their classes, how many of each class were said to
    be of each, and of none)`."""
    if hasattr(y, "detach"):
        import torch

        y, said = y.cpu().reshape(-1), said.cpu().reshape(-1).long()
        whole = y.long()
        count = torch.bincount
    else:
        import numpy as np

        y, said = y.reshape(-1), said.reshape(-1).astype("int64")
        whole = y.astype("int64")
        count = np.bincount
    if bool((y != whole).any()):
        raise ValueError("labels: class indices (0, 1, 2...), got numbers that are not whole")
    keep = whole >= 0
    if k <= _VOID:
        keep = keep & (whole != _VOID)
    there = keep.nonzero()
    there = there[:, 0] if hasattr(y, "detach") else there[0]
    truth = whole[there]
    if len(there) > 0 and int(truth.max()) >= k:
        raise ValueError("label %d out of the %d classes of a position" % (int(truth.max()), k))
    return there, truth, count(truth * (k + 1) + said[there],
                               minlength=k * (k + 1)).reshape(k, k + 1)


def _arange(start, n, like):
    if hasattr(like, "detach"):
        import torch

        return torch.arange(start, start + n)
    import numpy as np

    return np.arange(start, start + n)


def _spread(at):
    """A number below 2^32 for each place, those of any stretch evenly spread: with every so many
    places, the picks could all be of one column of the pictures."""
    return (at % (1 << 32)) * 2654435769 % (1 << 32)


def _answers(out, there, shape, axis):
    if hasattr(there, "to"):
        there = there.to(out.device)
    places = []
    for size in reversed(shape):
        places.append(there % size)
        there = there // size
    places.reverse()
    if axis == 1 and len(shape) > 1:
        places.insert(1, slice(None))
    found = out[tuple(places)]
    return found.float().cpu() if hasattr(found, "detach") else found


def _join(parts):
    if hasattr(parts[0], "detach"):
        import torch

        return torch.cat(parts)
    import numpy as np

    return np.concatenate(parts)
