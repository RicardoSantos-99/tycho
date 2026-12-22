"""Erlang's external term format, the format of Tycho's recordings.

Only what the recordings and their control frames hold: atoms, integers, floats,
binaries (Python str and bytes), lists, tuples and maps.
"""

import math
import struct
import zlib

__all__ = ["Atom", "encode", "decode", "frame", "read_frames", "ending"]

VERSION = 131


class Atom(str):
    """An Erlang atom: `Atom("epoch")` is `:epoch` in Elixir. Equal to its name as a str."""

    def __repr__(self):
        return ":" + str.__str__(self)


# Floats that Erlang does not have: Tycho writes them as these atoms.
_NAN = Atom("nan")
_INF = Atom("infinity")
_NEG_INF = Atom("neg_infinity")


def encode(term, compress=None):
    """The term as `:erlang.term_to_binary/1` writes it (compressed when `compress`, or
    when larger than a kilobyte with `compress=None`).

    >>> encode(Atom("epoch"))
    b'\\x83w\\x05epoch'
    >>> decode(encode({"loss": 0.5, "epochs": [1, 2]}))
    {'loss': 0.5, 'epochs': [1, 2]}
    """
    out = bytearray()
    _encode(term, out)
    body = bytes(out)
    if compress or (compress is None and len(body) > 1024):
        return bytes([VERSION, 80]) + struct.pack(">I", len(body)) + zlib.compress(body, 6)
    return bytes([VERSION]) + body


def _encode(t, out):
    if t is None:
        _atom("nil", out)
    elif t is True:
        _atom("true", out)
    elif t is False:
        _atom("false", out)
    elif isinstance(t, Atom):
        _atom(t, out)
    elif isinstance(t, int):
        _integer(t, out)
    elif isinstance(t, float):
        _float(t, out)
    elif isinstance(t, str):
        # What UTF-8 has no bytes for (a file name that was not text) becomes "?".
        _binary(t.encode("utf-8", "replace"), out)
    elif isinstance(t, (bytes, bytearray)):
        _binary(bytes(t), out)
    elif isinstance(t, tuple):
        n = len(t)
        if n < 256:
            out += bytes([104, n])
        else:
            out += bytes([105]) + struct.pack(">I", n)
        for x in t:
            _encode(x, out)
    elif isinstance(t, list):
        if t:
            out += bytes([108]) + struct.pack(">I", len(t))
            for x in t:
                _encode(x, out)
        out.append(106)
    elif isinstance(t, dict):
        out += bytes([116]) + struct.pack(">I", len(t))
        for k, v in t.items():
            _encode(k, out)
            _encode(v, out)
    elif hasattr(t, "item") and callable(t.item):
        # A NumPy scalar or a one-element tensor.
        _encode(t.item(), out)
    elif hasattr(t, "__float__"):
        _float(float(t), out)
    else:
        raise TypeError("cannot write %r to a Tycho recording" % (t,))


def _atom(name, out):
    data = str(name).encode("utf-8")
    if len(data) < 256:
        out += bytes([119, len(data)]) + data
    else:
        out += bytes([118]) + struct.pack(">H", len(data)) + data


def _integer(n, out):
    if 0 <= n < 256:
        out += bytes([97, n])
    elif -(2**31) <= n < 2**31:
        out += bytes([98]) + struct.pack(">i", n)
    else:
        sign = 1 if n < 0 else 0
        n = abs(n)
        digits = bytearray()
        while n:
            digits.append(n & 0xFF)
            n >>= 8
        if len(digits) < 256:
            out += bytes([110, len(digits), sign])
        else:
            out += bytes([111]) + struct.pack(">I", len(digits)) + bytes([sign])
        out += digits


def _float(x, out):
    if math.isnan(x):
        _atom(_NAN, out)
    elif math.isinf(x):
        _atom(_INF if x > 0 else _NEG_INF, out)
    else:
        out += bytes([70]) + struct.pack(">d", x)


def _binary(data, out):
    out += bytes([109]) + struct.pack(">I", len(data)) + data


def decode(data):
    """The term of `:erlang.term_to_binary/2` (compressed or not). Binaries become str
    when they are UTF-8, bytes otherwise; atoms become `Atom`, nil None, true/false bools."""
    data = bytes(data)
    if not data or data[0] != VERSION:
        raise ValueError("not an Erlang term")
    if len(data) > 1 and data[1] == 80:
        (size,) = struct.unpack(">I", data[2:6])
        body = zlib.decompress(data[6:])
        if len(body) != size:
            raise ValueError("bad compressed term")
        term, _ = _decode(body, 0)
        return term
    term, _ = _decode(data, 1)
    return term


def _decode(b, i):
    tag = b[i]
    i += 1
    if tag == 97:
        return b[i], i + 1
    if tag == 98:
        return struct.unpack(">i", b[i : i + 4])[0], i + 4
    if tag == 70:
        return struct.unpack(">d", b[i : i + 8])[0], i + 8
    if tag == 99:
        return float(b[i : i + 31].split(b"\0")[0]), i + 31
    if tag in (100, 118):
        (n,) = struct.unpack(">H", b[i : i + 2])
        return _atom_value(b[i + 2 : i + 2 + n]), i + 2 + n
    if tag in (115, 119):
        n = b[i]
        return _atom_value(b[i + 1 : i + 1 + n]), i + 1 + n
    if tag in (104, 105):
        if tag == 104:
            n, i = b[i], i + 1
        else:
            (n,) = struct.unpack(">I", b[i : i + 4])
            i += 4
        items = []
        for _ in range(n):
            x, i = _decode(b, i)
            items.append(x)
        return tuple(items), i
    if tag == 106:
        return [], i
    if tag == 107:
        (n,) = struct.unpack(">H", b[i : i + 2])
        return list(b[i + 2 : i + 2 + n]), i + 2 + n
    if tag == 108:
        (n,) = struct.unpack(">I", b[i : i + 4])
        i += 4
        items = []
        for _ in range(n):
            x, i = _decode(b, i)
            items.append(x)
        tail, i = _decode(b, i)
        if tail != []:
            items.append(tail)
        return items, i
    if tag == 109:
        (n,) = struct.unpack(">I", b[i : i + 4])
        raw = b[i + 4 : i + 4 + n]
        try:
            return raw.decode("utf-8"), i + 4 + n
        except UnicodeDecodeError:
            return raw, i + 4 + n
    if tag in (110, 111):
        if tag == 110:
            n, i = b[i], i + 1
        else:
            (n,) = struct.unpack(">I", b[i : i + 4])
            i += 4
        sign = b[i]
        value = int.from_bytes(b[i + 1 : i + 1 + n], "little")
        return (-value if sign else value), i + 1 + n
    if tag == 116:
        (n,) = struct.unpack(">I", b[i : i + 4])
        i += 4
        m = {}
        for _ in range(n):
            k, i = _decode(b, i)
            v, i = _decode(b, i)
            m[_hashable(k)] = v
        return m, i
    raise ValueError("cannot read the Erlang term with tag %d" % tag)


def _atom_value(raw):
    name = raw.decode("utf-8")
    if name == "nil":
        return None
    if name == "true":
        return True
    if name == "false":
        return False
    return Atom(name)


def _hashable(k):
    if isinstance(k, list):
        return tuple(_hashable(x) for x in k)
    if isinstance(k, dict):
        return tuple(sorted((repr(a), repr(b)) for a, b in k.items()))
    return k


def frame(term):
    """A frame of a recording: a 4-byte big-endian length, then the term."""
    data = encode(term)
    return struct.pack(">I", len(data)) + data


def ending(path):
    """Where the whole frames of a recording end, by their lengths: `(offset, size)`, the
    same number unless the last frame is not all there (the process that wrote it was
    killed, or the disk was full). Raises ValueError for a file that is not a recording, or
    is damaged before its end: nothing could be read after what is appended to it.

    >>> import os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "x.tycho")
    >>> ending(path)
    (0, 0)
    >>> with open(path, "wb") as f:
    ...     _ = f.write(frame((Atom("tycho_recording"), 2, {})) + frame((1, {}, {}))[:-1])
    >>> whole, size = ending(path)
    >>> size - whole == len(frame((1, {}, {}))) - 1
    True
    """
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return 0, 0
    with f:
        size = f.seek(0, 2)
        offset = 0
        while offset < size:
            f.seek(offset)
            head = f.read(5)
            (n,) = struct.unpack(">I", head[:4].ljust(4, b"\0"))
            if offset == 0 and not _is_header(head, f.read(min(n, size) - 1) if n else b""):
                raise ValueError("%s is not a recording of Tycho: record to another file" % path)
            cut = len(head) < 5 or offset + 4 + n > size
            if len(head) == 5 and (head[4] != VERSION or cut and not _starts(f, offset + 4, size)):
                raise ValueError("%s is damaged at byte %d, and nothing can be read after it: "
                                 "record to another file" % (path, offset))
            if cut:
                break
            offset += 4 + n
        return offset, size


def _starts(f, at, size):
    """Whether a last frame that is not all there is one: what follows it is cut away, and in a
    damaged file one byte in 256 is a 131 by chance. All of them are tuples of three."""
    f.seek(at)
    head = f.read(512)
    if head[1:2] == b"P":  # compressed
        try:
            head = head[:1] + zlib.decompressobj().decompress(head[6:], 2)
        except zlib.error:
            head = b""
    # Of less than that there is too little to tell, and to lose.
    return head[1:3] == b"h\x03" or size - at < 512


def _is_header(head, rest):
    try:
        tag = decode(head[4:] + rest)[0]
    except Exception:
        return False
    return tag in ("tycho_recording", "train_viz_recording")


def read_frames(path, offset):
    """The whole frames of the file from `offset`: ([data, ...], next offset). A frame
    still being written stays for the next read."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except FileNotFoundError:
        return [], offset
    frames, i = [], 0
    while len(data) - i >= 4:
        (n,) = struct.unpack(">I", data[i : i + 4])
        if len(data) - i - 4 < n:
            break
        frames.append(data[i + 4 : i + 4 + n])
        i += 4 + n
    return frames, offset + i
