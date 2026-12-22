"""What a model produces while it trains, for `Tycho.Kino.Samples` without the model."""

import math

from .predictions import _lists, _shape, _text

__all__ = ["Samples"]

# Samples sent each time, the characters of a text, and the bytes of the images: larger ones
# are made smaller.
_MOST, _TEXT, _BYTES = 64, 2000, 500_000
# Two images are the same one when they are closer than this (in standard deviations of their
# pixels), as in Tycho.Samples.
_SAME = 0.5


class Samples:
    """What a run sends of its samples: it keeps the scale the images are drawn on."""

    def __init__(self):
        self.fixed = None

    def of(self, outputs, inputs=None, expected=None):
        images = _images(outputs)
        if images is not None:
            if inputs is not None or expected is not None:
                raise ValueError("inputs and expected go with texts, not with images")
            return self._packed(images)
        texts = _texts(outputs, "samples")
        found = {"texts": texts}
        for name, given in (("inputs", inputs), ("expected", expected)):
            if given is not None:
                n = 1 if isinstance(given, (str, bytes)) else len(given)
                own = 1 if isinstance(outputs, (str, bytes)) else len(outputs)
                if n != own:
                    raise ValueError("%s: %d for %d samples" % (name, n, own))
                found[name] = _texts(given, name)
        return found

    def _packed(self, x):
        import numpy as np

        low, high = float(x.min()), float(x.max())
        whole = x.dtype.kind in "iub"
        fixed = _scale(low, high, whole)
        # One that goes from -1 to 1 may once give nothing below 0.
        if self.fixed == (-1, 1) and fixed == (0, 1):
            fixed = self.fixed
        self.fixed = fixed
        a, b = fixed or (low, high)
        size = x.size
        step = max(1, math.ceil(math.sqrt(size / _BYTES)))
        x = x.astype("float32")
        if step > 1:  # the mean of so many pixels
            n, h, w, c = x.shape
            h, w = h // step, w // step
            x = x[:, :h * step, :w * step].reshape(n, h, step, w, step, c).mean((2, 4))
        x = (x - a) * (255.0 / (b - a) if b > a else 0.0)
        x = np.clip(np.rint(x), 0, 255).astype("uint8")
        return {"images": {"shape": [int(d) for d in x.shape], "type": "u8",
                           "data": np.ascontiguousarray(x).tobytes()},
                "range": [low, high], "fixed": list(fixed) if fixed else None,
                "distinct": _distinct(x)}


def _scale(low, high, whole):
    if low >= 0 and high <= 1:
        return (0, 1)
    # (A model of diffusion goes a little over.)
    if low >= -1.1 and high <= 1.1:
        return (-1, 1)
    if whole and low >= 0 and high <= 255:
        return (0, 255)
    return None


def _distinct(x):
    """How many of the images are not the same as one before them."""
    import numpy as np

    x = x.reshape(len(x), -1).astype("float32")
    x = x - x.mean()
    near = (_SAME * float(x.std())) ** 2 * x.shape[1]
    products = x @ x.T
    squares = np.diag(products)
    apart = squares[:, None] + squares[None] - 2 * products
    kept = []
    for i in range(len(x)):
        if all(apart[i, j] > near for j in kept):
            kept.append(i)
    return len(kept)


def _images(x):
    """These samples as an array `(n, h, w, c)`, or None when they are not images."""
    if isinstance(x, (str, bytes)):
        return None
    if isinstance(x, (list, tuple)):
        if not x or isinstance(x[0], (str, bytes, int, float)):
            return None
        import numpy as np

        if hasattr(x[0], "convert"):  # images of PIL
            x = x[:_MOST]
            mode = "L" if all(i.mode in ("L", "1") for i in x) else "RGB"
            x = [np.asarray(i.convert(mode)) for i in x]
        elif not hasattr(x[0], "shape") or len(x[0].shape) < 2:
            return None
        else:
            x = [_array(i) for i in x[:_MOST]]
        if len({i.shape for i in x}) != 1:
            raise ValueError("the images have different sizes: %s" % sorted({i.shape for i in x}))
        x = np.stack(x)
    elif hasattr(x, "convert"):
        return _images([x])
    elif hasattr(x, "shape"):
        if len(x.shape) < 3:
            return None
        x = _array(x[:_MOST])
    else:
        return None
    shape = _shape(x)
    if len(shape) == 3:
        x = x[..., None]
    elif len(shape) == 4 and shape[3] not in (1, 3) and shape[1] in (1, 3):
        x = x.transpose(0, 2, 3, 1)
    elif len(shape) != 4 or shape[3] not in (1, 3):
        raise ValueError("samples of shape %s: images are (n, h, w), (n, h, w, c) or "
                         "(n, c, h, w), with 1 or 3 channels" % (tuple(shape),))
    if not x.size:
        raise ValueError("no samples: shape %s" % (tuple(shape),))
    if x.dtype.kind == "f":
        import numpy as np

        if not np.isfinite(x).all():
            raise ValueError("the images have NaN or infinite pixels")
    return x


def _array(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu()
        x = (x.float() if x.is_floating_point() else x).numpy()
    import numpy as np

    return np.asarray(x)


def _texts(x, name):
    if isinstance(x, (str, bytes)):
        x = [x]
    if isinstance(x, dict):
        raise ValueError("%s: a list, got a dict" % name)
    x = [_text(_lists(v))[:_TEXT] for v in list(x)[:_MOST]]
    if not x:
        raise ValueError("%s: none given" % name)
    return x
