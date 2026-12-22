"""Where the time of a training goes: the steps, the wait for the next batch, Tycho's own
work, and what comes after the last step of each epoch (`Tycho.Performance` reads it)."""

import sys
import time

__all__ = ["Clock", "memory"]


class Clock:
    """Every moment belongs to one kind of work: `to(kind)` gives it what went by since the
    last call.

    On a GPU the training only queues the work, and Python runs ahead of it: a wait for a
    batch counts as one only if the device had nothing left to do when the batch came."""

    def __init__(self):
        self.restart(None)

        # Whether a trainer says itself when its steps end.
        self.outside = False

    def restart(self, device):
        self.mark = time.perf_counter()
        # The first step, kept apart; whether the wait for data is told from the steps.
        self.first, self.split = None, False
        self.interval, self.epoch = _zero(), _zero()
        self.fence = _event(device)

    def to(self, kind):
        now = time.perf_counter()
        took, self.mark = now - self.mark, now
        self.interval[kind] += took
        self.epoch[kind] += took

    def before_data(self, kind="compute"):
        self.to(kind)
        if self.fence is not None:
            self.fence.record()

    def after_data(self):
        self.to("data" if self.fence is None or self.fence.query() else "compute")

    def step(self):
        """The end of a step."""
        self.to("compute")
        if self.first is None:
            # With what comes before it: the weights are moved, the kernels chosen (or
            # compiled, by torch.compile).
            self.first = self.epoch["compute"]
            self.interval["compute"] = self.epoch["compute"] = 0.0
            self.epoch["first"] = self.first
        else:
            self.interval["steps"] += 1
            self.epoch["steps"] += 1

    def take_interval(self):
        t, self.interval = self.interval, _zero()
        return self._steps(t)

    def take_epoch(self, device):
        t, self.epoch = self.epoch, _zero()
        used, of = memory(device)
        return dict(
            self._steps(t),
            seconds=t["first"] + t["compute"] + t["data"] + t["overhead"],
            rest=t["rest"],
            validation=t["validation"] or None,
            params=t["params"] or None,
            memory=used,
            memory_of=of,
        )

    def _steps(self, t):
        return {
            "steps": t["steps"],
            "compute": t["compute"],
            "data": t["data"] if self.split else None,
            "overhead": t["overhead"],
            "first_step": self.first,
        }


def _zero():
    return {"steps": 0, "compute": 0.0, "data": 0.0, "overhead": 0.0, "first": 0.0,
            "rest": 0.0, "validation": 0.0, "params": 0.0, "held": 0.0}


def _event(device):
    torch = sys.modules.get("torch")
    kind = getattr(device, "type", None)
    try:
        if kind == "cuda":
            return torch.cuda.Event()
        if kind == "mps":
            return torch.mps.event.Event()
    except Exception:
        pass
    return None


def memory(device):
    """`(bytes, of what)`: the most the GPU has held at once, or the process."""
    torch = sys.modules.get("torch")
    kind = getattr(device, "type", None)
    try:
        if kind == "cuda":
            return int(torch.cuda.max_memory_allocated(device)), "peak GPU memory"
        if kind == "mps":
            return int(torch.mps.driver_allocated_memory()), "GPU memory"
        import resource  # not on Windows

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Bytes on macOS, kilobytes elsewhere.
        return int(peak * (1 if sys.platform == "darwin" else 1024)), "peak memory"
    except Exception:
        return None, None
