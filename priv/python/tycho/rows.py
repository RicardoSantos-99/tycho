"""The rows a model was evaluated on, out of a batch or of a dataset, for the callbacks: what
`Run.predictions` sends as `inputs`."""

import math
import warnings

__all__ = ["Kept", "asked", "light", "of_batch", "of_items", "tokenizer"]

_TENSORS = ("pixel_values", "inputs", "input", "x", "image", "images", "img", "features")
_IDS = "input_ids"

# What the rows of the first evaluation may take until it is known which are sent, and what one
# image may, in numbers: they are drawn small.
_BYTES, _IMAGE = 512_000_000, 40_000


def asked(inputs):
    if not isinstance(inputs, bool):
        raise ValueError("inputs: True to send the validation rows, or False, got: %r" % (inputs,))
    return inputs


def tokenizer(*owners):
    """The first tokenizer there is: one of these, or the `tokenizer` of one."""
    for owner in owners:
        for found in (owner, getattr(owner, "tokenizer", None)):
            if callable(getattr(found, "batch_decode", None)):
                return found
    return None


def of_batch(batch, tokenizer=None):
    """The inputs of a batch, `(inputs, labels)` or a dict: a list of texts or a tensor. None when
    it does not say which they are."""
    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
        batch = batch[0] if hasattr(batch[0], "keys") else {"x": batch[0]}
    if not hasattr(batch, "keys"):
        return None
    texts = [k for k in batch.keys() if _texts(batch[k])]
    if len(texts) == 1:
        return list(batch[texts[0]])
    for key in _TENSORS:
        if key in batch and hasattr(batch[key], "shape"):
            x = batch[key]
            if _tokens(x):
                return _read(tokenizer, x)
            return x
    if _IDS in batch and hasattr(batch[_IDS], "shape"):
        return _read(tokenizer, batch[_IDS])
    return None


def of_items(items, tokenizer=None):
    """`(the inputs of these rows of a dataset, why not)`."""
    first = items[0]
    texts = [k for k in first.keys() if all(isinstance(item.get(k), str) for item in items)]
    if len(texts) == 1:
        return [item[texts[0]] for item in items], None
    if _IDS in first and tokenizer is not None:
        return _read(tokenizer, [item[_IDS] for item in items]), None
    if texts:
        return ["\n".join("%s: %s" % (k, item[k]) for k in texts) for item in items], None
    for key in _TENSORS:
        if key in first:
            return _stack([item[key] for item in items]), None
    if _IDS in first:
        return None, "its tokens need a tokenizer (processing_class= of the Trainer) to be read"
    return None, "no text, tokens or images in %s" % sorted(first.keys())


class Kept:
    """The inputs of an evaluation, batch by batch. Which rows are sent is known when it ends:
    all are kept until then, as many as fit, or else those rows alone at the next one."""

    def __init__(self):
        self.parts, self.at, self.size = [], 0, 0
        self.wanted, self.full, self.over, self.last = None, False, False, None

    def add(self, x, n):
        if self.over:
            return
        first, self.at = self.at, self.at + n
        if self.wanted is not None:
            mine = [i - first for i in self.wanted if first <= i < first + n]
            if not mine:
                return
        elif self.full:
            return
        x = x() if callable(x) else x
        if x is None or len(x) != n:
            self.over, self.parts = True, []
            warnings.warn("Tycho: the validation rows are not sent: %s. validation_step can return "
                          "them as \"inputs\"" % (
                              "no inputs found in the batch" if x is None else
                              "%d inputs for %d labels" % (len(x), n)), RuntimeWarning, stacklevel=4)
            return
        if self.wanted is not None:
            x = [x[i] for i in mine] if isinstance(x, (list, tuple)) else x[mine]
        x = _small(x)
        if self.wanted is None:
            self.size += _bytes(x)
            if self.size > _BYTES:
                self.full, self.parts = True, []
                return
        self.parts.append(x)

    def end(self):
        self.last = None if self.full and self.wanted is None else self.parts
        self.parts, self.at, self.size = [], 0, 0

    def rows(self, rows):
        """These rows, or None: not found, or to be kept at the next evaluation."""
        parts, self.last = self.last, None
        if self.over or not parts:
            self.wanted = rows
            return None
        self.over = True
        x = _join(parts)
        if self.wanted is not None:
            return x if len(x) == len(rows) else None
        return [x[i] for i in rows] if isinstance(x, list) else x[rows]


def _texts(x):
    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(v, str) for v in x)


def _tokens(x):
    """Whole numbers in two dimensions: positions in a vocabulary, more often than a table."""
    return len(x.shape) == 2 and hasattr(x, "is_floating_point") and not x.is_floating_point()


def _read(tokenizer, ids):
    if tokenizer is None:
        return None
    ids = [v.tolist() if hasattr(v, "tolist") else list(v) for v in ids]
    return tokenizer.batch_decode(ids, skip_special_tokens=True)


def light(item):
    """A row of a dataset, its image small."""
    return {k: _small(v[None])[0] if len(getattr(v, "shape", ())) == 3 else v
            for k, v in item.items()}


def _small(x):
    """On the CPU, an image with one pixel in so many when it is large."""
    shape = getattr(x, "shape", ())
    if len(shape) == 4 and (shape[1] in (1, 3) or shape[3] in (1, 3)):
        step = 1
        while math.prod(shape[1:]) / step**2 > _IMAGE:
            step += 1
        x = x[:, :, ::step, ::step] if shape[1] in (1, 3) else x[:, ::step, ::step]
    # A copy: a slice of a batch would hold all of it.
    if hasattr(x, "detach"):
        return x.detach().cpu().clone()
    return x.copy() if hasattr(x, "dtype") else x


def _bytes(x):
    if hasattr(x, "element_size"):
        return x.numel() * x.element_size()
    return sum(len(v) for v in x) if _texts(x) else getattr(x, "nbytes", 0)


def _join(parts):
    if isinstance(parts[0], (list, tuple)):
        return [v for part in parts for v in part]
    if hasattr(parts[0], "detach"):
        import torch

        return torch.cat(parts)
    import numpy as np

    return np.concatenate(parts)


def _stack(xs):
    if hasattr(xs[0], "detach"):
        import torch

        return torch.stack(xs)
    import numpy as np

    return np.stack([np.asarray(x) for x in xs])
