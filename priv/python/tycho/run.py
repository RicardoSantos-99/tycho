"""A training in Python, as Tycho sees it: the events of `Tycho.Axon.attach/2`
(start, steps, epochs, done), written to a recording or sent to Elixir through
Pythonx, and the requests that come back (pause, stop, a learning rate)."""

import datetime
import math
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings

from . import flight as _flight
from .clock import Clock
from .copies import Copies
from .etf import Atom, decode, encode, ending, frame, read_frames
from .labels import Labels
from .layers import Layers, check_model
from .predictions import Predictions
from .samples import Samples
from .state import State, check as _check_state, random_state, seed_all, set_random_state

__all__ = ["Run", "metric_name"]

_A = Atom
_FORMAT = 2
_CONTROL_POLL = 0.25
# The requests of TrainViz, as Tycho was named before, read the same.
_CONTROL = ("tycho_control", "train_viz_control")
# How long the end of an epoch waits for Tycho's decision on it (a breakpoint, an
# experiment asked): Tycho.Diagnosis takes 5 s at most.
_DECISION_WAIT = 10.0
# The validation loss of each row is told in this many parts, with this many rows or more.
_PARTS, _ROWS_OF_PARTS = 10, 50
# The first loss of a training counts with batches of this many rows or more.
_FIRST_ROWS = 8
_STATUSES = ("completed", "halted", "failed")


class Run:
    """One training run.

        run = tycho.Run("resnet", path="runs/resnet.tycho", hyperparams={"lr": 1e-3})
        run.start(epochs=10, steps_per_epoch=len(loader), optimizer=optimizer)
        for epoch in range(10):
            for x, y in loader:
                ...
                if not run.step(loss=loss):   # False once Stop is pressed
                    break
            if not run.epoch(validation_loss=val_loss, validation_accuracy=val_acc):
                break                         # and so is this
        run.done()

    `path` writes Tycho's recording format: a notebook follows it with
    `Tycho.Remote.tail/2`, and its Pause / Stop / learning rate come back through
    `<path>.control`. Of the processes of a distributed training, each given its Run, the
    first one writes (its loss is the one recorded) and reads the requests; through
    torch.distributed's store, every process applies each one at the same step. `pid` (the
    pid of `Tycho.Python.listen/1`, inside Livebook) sends the events to Elixir through
    Pythonx. Both can be given.

    Options: `hyperparams` (a dict), `modes` (which way a metric of yours is better, when
    its name does not say: `modes={"regret": "min"}`; it holds for `val_regret` too, and
    decides what the curves, the runs table and the reports call the best), `every` (a step event every this many steps,
    default 10), `note`, `tags`, `git` (save the commit of the current folder, default
    True), `on_checkpoint` (a function of the reason, called when a checkpoint is asked:
    the bridge keeps none itself).
    """

    def __init__(
        self,
        name,
        path=None,
        pid=None,
        hyperparams=None,
        modes=None,
        every=10,
        note=None,
        tags=None,
        git=True,
        on_checkpoint=None,
        _parent=None,
    ):
        if path is None and pid is None and _parent is None:
            raise ValueError(
                "give path= (a recording to write) or pid= (Tycho.Python.listen/1, in Livebook)"
            )
        if name is None or str(name) == "":
            raise ValueError("a run needs a name, as tycho.Run(\"mlp\", ...): Tycho's widgets "
                             "find it by its name")
        self.name = str(name)
        if not (_integer(every) and every >= 1):
            raise ValueError("every: a number of steps, 1 or more, got: %r" % (every,))
        self.every = int(every)
        if hyperparams is not None and not isinstance(hyperparams, dict):
            raise TypeError("hyperparams: a dict, such as {\"lr\": 1e-3}, got: %r" % (hyperparams,))
        self.hyperparams = _plain(hyperparams or {})
        self.modes = _modes(modes)
        if on_checkpoint is not None and not callable(on_checkpoint):
            raise TypeError("on_checkpoint: a function of the reason a checkpoint is asked, got: "
                            "%r" % (on_checkpoint,))
        self.on_checkpoint = on_checkpoint
        self.status = "run"
        self.stopped = False
        self._refused = 0  # the epochs that ended after a Stop
        # In a branch of what_if: its change ({} in a placebo), its role and its seed.
        self.change, self.role, self.seed = {}, None, None
        self.steps = 0
        self.current_epoch = 0
        self.optimizer = None
        self.schedulers = []
        self._started = None
        self._held = 0.0
        self._done = False
        self._interval = []
        self._epoch_losses, self._epoch_extra = [], {}
        self._extra = {}
        self._steps_per_epoch = None
        self._ended_epoch = False
        self._last_metrics = None
        self._forked_from = None
        # What branches of this training train with, when Tycho asks (start()), or
        # what makes them, for a trainer that trains them itself (the callbacks of
        # Lightning and the Hugging Face Trainer).
        self._train, self._state = None, None
        self._branches = None
        # The experiments and changes asked from Tycho, waiting for an epoch to end.
        self._asked = []
        self._used, self._reserved = set(), set()
        self._at_epoch_end = False
        # The loss spikes (start(flight=)), and the steps of the epoch so far.
        self._flight = None
        self._epoch_step = 0
        # The events Tycho decides on before the training goes on, numbered.
        self._decisions = 0
        # Where the time goes, what each layer gets, and how often the most common class of
        # the validation rows is the answer.
        self._clock, self._layers, self._baseline = Clock(), None, None
        # What was sent of the predictions, and how many of this epoch's are right.
        self._predictions, self._copies, self._answered = Predictions(), Copies(), {}
        self._samples = Samples()
        self._device = None
        self._first_loss, self._rows = None, None
        # The last loss that was a number, the step the first NaN was told at, and whether
        # the steps are told before the optimizer's or after it (_first_nan).
        self._finite, self._nan_told, self._order, self._fresh = None, None, None, 0
        # In a distributed training, how its processes agree on the step a request
        # applies at (_Sync), and how many steps apart they may be (gradient accumulation).
        self._sync, self._lag = None, 1
        self._sinks = []
        if _parent is not None:
            # A branch: its events go where the training's go.
            self._sinks = [sink.branch(self.name) for sink in _parent._sinks]
        if path is not None:
            if os.path.isdir(os.path.expanduser(str(path))):
                raise ValueError("path: a file to write the recording to, got a folder: %s" % path)
            self._sinks.append(_File(path, note, tags, git))
        if pid is not None:
            self._sinks.append(_Pythonx(pid, self.name))

    # Lifecycle

    def start(self, epochs=None, steps_per_epoch=None, optimizer=None, scheduler=None,
              hyperparams=None, epoch=0, train=None, state=None, flight=None, model=None,
              validation_labels=None, step=None):
        """The start of the training: how many epochs and steps per epoch (for the
        progress and the time left), the optimizer (its learning rate shows, and can be
        changed while it trains; a scheduler's base learning rates follow the change; of a
        list, as in a GAN, those of the first one).

        `epoch`: the one it starts from (counted from 0), when it goes on from a checkpoint:
        `epochs` more are trained. `step`: how many steps it had done, when the checkpoint is
        not of the end of an epoch. In the file of the training that it goes on from, and
        with its name, both are one run.

        `model` (a PyTorch module) has each epoch say what every layer got: the norm of its
        gradient, as the optimizers take it, how much of its weights changed, and how both
        are distributed, for `Tycho.Kino.GradientFlow`, `Tycho.Kino.Histograms` and the alerts of `Tycho.Health` (gradients that vanish or
        explode, layers that stopped, weights that are NaN). A few numbers a layer cross,
        and no weights.

        `validation_labels`, the labels that the validation accuracy is measured with (class
        indices, one-hot rows, or masks), let `Tycho.Health` say that a classifier is no
        better than always giving the most common class.

        `train` and `state` let Tycho ask this training what if (the What if widget, a
        breakpoint of Tycho.Diagnosis), as `what_if` does: `train(run)` trains one
        epoch and returns its metrics, `state` is the dict of the objects to keep (see
        `what_if`). The experiments asked run at the end of an epoch, before the next
        one starts.

        `flight=True` is the flight recorder for loss spikes: a step whose loss is
        `factor` (4) times the median of the `window` (50) steps before it, and above
        it by `factor` times their usual change from one step to the next, is a spike
        event and a finding of the diagnosis, decided before the next step (a
        breakpoint pauses right there). With `flight={"loss": loss_fn}`, the `model` (or
        another, `flight={"model": model, "loss": loss_fn}`) and
        `run.step(loss=loss, batch=(x, y))`, the first `keep` (5) spikes are also taken
        apart, example by example (PyTorch): give the step before `optimizer.step()`, so
        that the weights are those the step started from."""
        if train is not None and not callable(train):
            raise TypeError("train: a function that trains one epoch of a run")
        if state is not None and not isinstance(state, dict):
            raise TypeError("state: a dict of the objects to keep, such as "
                            "{\"model\": model, \"optimizer\": optimizer}")
        if (train is None) != (state is None):
            raise ValueError("train= and state= go together: what a branch trains, and "
                             "what it starts from")
        if state is not None:
            _check_state(state)  # now rather than when asked
        self._train, self._state = train, state
        if model is not None:
            check_model(model)
            if isinstance(flight, dict) and flight.get("loss") and flight.get("model") is None:
                flight = dict(flight, model=model)
        self._flight = _flight.options(flight)
        if not _is_first_process():
            # Only the first process writes: the others would take spikes apart for nothing.
            self._flight = None
        self._epoch_step = 0
        for what, n in (("epochs", epochs), ("steps_per_epoch", steps_per_epoch)):
            if n is not None and not (_integer(n) and n >= 1):
                raise ValueError("%s: a number, 1 or more (None when it is not known), got: %r"
                                 % (what, n))
        if step is not None and not (_integer(step) and step >= 0):
            raise ValueError("step: how many steps were done before, 0 or more, got: %r" % (step,))
        optimizers = [o for o in _as_list(optimizer) if o is not None]
        optimizer = optimizers[0] if optimizers else None
        if any(not hasattr(o, "param_groups") for o in optimizers):
            raise TypeError("optimizer: a PyTorch optimizer (with param_groups), whose learning "
                            "rate shows and can be changed, got: %r" % (optimizers,))
        if hyperparams:
            self.hyperparams.update(_plain(hyperparams))
        if self._started is not None and int(epoch) == 0:
            # Started again: from the first step.
            self.steps = 0
            self._interval, self._extra = [], {}
            self._epoch_losses, self._epoch_extra = [], {}
            self._ended_epoch = self._at_epoch_end = False
        elif self._started is None and self.steps == 0 and int(epoch) > 0 and steps_per_epoch:
            # It goes on in another process: from the steps there were.
            self.steps = int(epoch) * int(steps_per_epoch)
        if step is not None:
            self.steps = int(step)
        self.current_epoch = int(epoch)
        self.optimizer = optimizer
        self.schedulers = [s for s in _as_list(scheduler) if s is not None]
        self._steps_per_epoch = int(steps_per_epoch) if steps_per_epoch else None
        self._started = time.monotonic()
        self._held = 0.0
        self._done = False
        self.status, self.stopped = "run", False
        for sink in self._sinks:
            sink.start(self)
        self._sync = _Sync.open(self.name)
        self._close_layers()
        self._device = _device(optimizer, model)
        self._clock.restart(self._device)
        self._first_loss = None
        self._finite, self._nan_told, self._order, self._fresh = None, None, None, 0
        self._predictions, self._copies, self._answered = Predictions(), Copies(), {}
        self._samples = Samples()
        if validation_labels is not None:
            self._baseline = Labels(validation_labels).baseline()
        if model is not None and _is_first_process():
            self._layers = Layers(model, optimizers, self.every, self._clock)
        self._clock.to("held")

        meta = self._meta("start")
        meta[_A("epochs")] = self.current_epoch + int(epochs) if epochs else None
        meta[_A("iterations")] = int(steps_per_epoch) if steps_per_epoch else None
        lr = self.learning_rate()
        if lr is not None:
            meta[_A("learning_rate")] = lr
        if self._forked_from is not None:
            meta[_A("forked_from")] = self._forked_from
        if self._train is not None or self._branches is not None:
            meta[_A("branchable")] = True
        # Answered, it tells the training that Tycho decides on its events.
        meta[_A("decide")] = self._next_decision()
        self._emit({}, meta)
        self._clock.to("held")
        return self

    def data(self, batches):
        """The batches, timed: `for x, y in run.data(loader)` tells the wait for the next batch
        from the step on it, for `Tycho.Kino.Performance`. For the training's batches, not
        those of the validation."""
        return _Batches(self, batches)

    def step(self, loss=None, batch=None, **metrics):
        """One training step. Every `every` steps, a step event with the mean loss of
        those steps (and the mean of each other metric given, `accuracy=...`). Waits while the run is paused; returns False once it is stopped.
        `batch` (`(x, y)`, or `(x, y, index)` with each row's index in the data) is the
        step's batch, for the flight recorder (`start`)."""
        if self._started is None:
            self.start()
        self._at_epoch_end = False
        self.steps += 1
        # On a GPU, reading these waits for the step to be done: it is part of it.
        value = _one(loss, "loss")
        for k, v in metrics.items():
            v = _one(v, k)
            if v is not None:
                self._extra.setdefault(metric_name(k), []).append(v)
                self._epoch_extra.setdefault(metric_name(k), []).append(v)
        first_nan = self._first_nan(value)
        if self._clock.outside:
            self._clock.to("compute")
        else:
            self._clock.step()
        if batch is not None:
            self._rows = _size(batch)
        if self._first_loss is None and self._epoch_step == 0 and value is not None:
            # (That of a few rows says little of where the training starts.)
            self._first_loss = value if (self._rows or 0) >= _FIRST_ROWS else False
        if value is not None:
            self._interval.append(value)
            self._epoch_losses.append(value)
            if self._flight is not None and math.isfinite(value):
                found = _flight.spike(self._flight, self.steps, value)
                if found is not None:
                    self._spike(value, *found, batch)
        self._epoch_step += 1
        if first_nan or self.steps % self.every == 0 and (self._interval or self._extra):
            # As the loss: the mean of the steps since the last step event.
            m = {k: _mean(vs) for k, vs in self._extra.items()}
            if self._interval:
                m["loss"] = _mean(self._interval)
            self._interval, self._extra = [], {}
            meta = self._step_meta()
            if first_nan:
                meta[_A("first_nan")] = _atoms(first_nan)
            self._emit(m, meta)
        self._clock.to("overhead")
        go = self.check()
        # Paused, or trying branches: it is not time of training.
        self._clock.to("held")
        return go

    def _first_nan(self, loss):
        """Where the first number that is not one came from, told once, at the step it is seen:
        the gradient of a step whose loss was still a number, or the loss. The gradients are
        only read when the loss is NaN or a step event is due, which wait for the GPU anyway."""
        layers, bad = self._layers, loss is not None and not math.isfinite(loss)
        if layers is not None:
            self._order_of(layers)
        found = None
        if not self._nan_told and (bad or layers is not None and self.steps % self.every == 0):
            at = layers.first_nan() if layers is not None else None
            if at is not None and self._order == "after":
                at += 1  # the optimizer took it before its step was told
            if at is not None and self._order and not (bad and at >= self.steps):
                # (A trainer that tells no loss at each step: it may have been the first.)
                found = {"step": at, "source": "step" if loss is None else "gradient"}
            elif bad or at is not None:
                found = {"step": self.steps, "source": "loss" if bad and self._order else None}
            if found:
                self._nan_told = self.steps
                found["value"] = self._finite
        if loss is not None and not bad:
            self._finite = loss
            if self._nan_told and self.steps > self._nan_told + 1:
                self._nan_told = None  # it got over it: another one is told again
                if layers is not None:
                    layers.marks = []
        if layers is not None:
            layers.step = self.steps
        return found

    def _order_of(self, layers):
        """Whose gradient the optimizer took last. A first step told with one already taken is
        told after it. One taken between each two steps, twice in a row, is told before it.
        Until then, and in a loop that tells each of the batches that make one, it is not
        known: the gradient may be of a loss still to be told."""
        fresh = bool(layers.marks) and layers.marks[-1][0] == layers.step
        self._fresh = self._fresh + 1 if fresh else 0
        if self._order is None:
            self._order = "after" if fresh else ""
        elif self._order == "" and self._fresh == 2:
            self._order = "before"

    def _step_meta(self):
        meta = self._meta("step")
        if self._first_loss:
            meta[_A("first_loss")] = self._first_loss
        self._clock.to("overhead")
        meta[_A("timing")] = _atoms(self._clock.take_interval())
        return meta

    def log(self, **metrics):
        """A step event now, with these metrics (already averaged, as a trainer logs
        them): for trainers that log every few steps."""
        if self._started is None:
            self.start()
        m = _metrics(metrics)
        if "loss" in m:
            self._epoch_losses.append(m["loss"])
        if m:
            self._emit(m, self._step_meta())
            self._clock.to("overhead")

    def epoch(self, **metrics):
        """The end of an epoch, with its metrics (`loss`, `validation_loss`,
        `accuracy`...; `val_` and `eval_` names become `validation_`). Of `loss` and of
        the other metrics given to `step()`, without them here, the mean of the epoch's steps. Returns False once the run is stopped.

        `validation_loss` can be the loss of each row (`reduction="none"`), the rows always in
        the same order, 50 of them at least: their mean is what is drawn, and `Tycho.Health`
        tells with them a loss that goes up from a few rows that do."""
        if self._started is None:
            self.start()
        if self._refused == 1:
            warnings.warn("Tycho: run %r was asked to stop, and trains another epoch. run.step() "
                          "and run.epoch() return False then, and both loops have to end: "
                          "`if not run.epoch(...): break`." % self.name,
                          RuntimeWarning, stacklevel=2)
        self._clock.to("rest")
        parts = None
        for k, v in metrics.items():
            if metric_name(k) == "validation_loss":
                rows = _each(v)
                if rows is not None:
                    metrics[k], parts = _mean(rows), _parts(rows)
        m = _metrics(metrics)
        if "loss" not in m and self._epoch_losses:
            m["loss"] = _mean(self._epoch_losses)
        for k, values in self._epoch_extra.items():
            if k not in ("learning_rate", "lr"):  # (by step they say more)
                m.setdefault(k, _mean(values))
        for name, value in self._answered.items():
            m.setdefault("validation_" + name, value)
        self._answered = {}
        meta = self._meta("epoch")
        if self._held:
            meta[_A("held")], self._held = self._held, 0.0
        if parts is not None:
            meta[_A("validation_parts")] = parts
        if self._baseline is not None:
            meta[_A("baseline")] = _atoms(self._baseline)
        measured = self._layers.take() if self._layers is not None else None
        if measured is not None:
            layers, frozen = measured
            meta[_A("layers")] = [_atoms(layer) for layer in layers]
            if frozen:
                meta[_A("frozen")] = frozen
            self._clock.to("params")
        meta[_A("timing")] = _atoms(self._clock.take_epoch(self._device))
        self._clock.take_interval()  # what is left of it is of this epoch
        meta[_A("decide")] = self._next_decision()
        self._emit(m, meta)
        self.current_epoch += 1
        self._epoch_losses, self._epoch_extra = [], {}
        self._epoch_step = 0
        self._ended_epoch = True
        self._last_metrics = m
        self._at_epoch_end = True
        # Tycho decides on this epoch (a breakpoint, an experiment) before the next.
        self._await_decision(meta[_A("decide")])
        go = self.check()
        self._clock.to("held")
        if not go:
            self._refused += 1
        return go

    def examples(self, labels, probs=None, logits=None, index=None):
        """How the model sees some examples at this epoch, for `Tycho.Kino.Examples`
        without a model: suspect labels, never learned, forgotten, easy... Give
        their class labels (indices, or one-hot rows) and the model's probabilities
        (`probs`, rows that sum to 1, or the one column of a sigmoid) or its `logits`, as
        lists, NumPy arrays or tensors, and `index`, their rows in the data (default 0 to
        n - 1). Call it before `epoch()`, with the same examples every epoch: a fixed
        sample of the training data, a few thousand at most.

        Four numbers per example are sent: the probability of its label, the margin (the
        log-probability of its label minus the largest other one), the class predicted,
        and its probability.

        >>> import tempfile, os
        >>> d = tempfile.mkdtemp()
        >>> run = Run("doc", path=os.path.join(d, "doc.tycho"), git=False)
        >>> ex = run.examples([0, 1], probs=[[0.9, 0.1], [0.8, 0.2]])
        >>> ex["predicted"], [round(m, 3) for m in ex["margin"]]
        ([0, 0], [2.197, -1.386])
        >>> run.done()
        """
        if self._started is None:
            self.start()
        if (probs is None) == (logits is None):
            raise ValueError("give probs= or logits=")
        rows = [r if isinstance(r, (list, tuple)) else [r]
                for r in _rows(probs if probs is not None else logits)]
        if any(isinstance(v, (list, tuple)) for r in rows for v in r):
            raise ValueError("%s: a row of numbers per example (a 2-D array), got rows of rows"
                             % ("probs" if probs is not None else "logits"))
        rows = [[float(v) for v in r] for r in rows]
        if logits is not None:
            # One column is the logit of a sigmoid.
            rows = [_softmax([-r[0] / 2, r[0] / 2] if len(r) == 1 else r) for r in rows]
        else:
            if any(not 0 <= v <= 1 for r in rows for v in r if v == v):
                raise ValueError("probs= are between 0 and 1: give logits as logits=, and of another "
                                 "score, such as an error, score / (score + 1)")
            # The one column of a sigmoid; rows rounded, or of a sigmoid per class, as shares.
            rows = [[1.0 - r[0], r[0]] if len(r) == 1 else r for r in rows]
            rows = [[v / sum(r) for v in r] if sum(r) > 0 and abs(sum(r) - 1) > 1e-3 else r
                    for r in rows]
        labels = [_label(v) for v in _rows(labels)]
        if len(rows) != len(labels):
            raise ValueError("%d rows of probabilities for %d labels" % (len(rows), len(labels)))
        index = list(range(len(labels))) if index is None else [int(i) for i in _rows(index)]
        if len(index) != len(labels):
            raise ValueError("index: %d rows for %d examples" % (len(index), len(labels)))

        ex = {"index": index, "label": labels, "p": [], "margin": [], "predicted": [],
              "confidence": []}
        for row, label in zip(rows, labels):
            if len(row) < 2 or not 0 <= label < len(row):
                raise ValueError("label %d out of the %d classes of a row" % (label, len(row)))
            own = row[label]
            other = max(v for j, v in enumerate(row) if j != label)
            top = max(range(len(row)), key=row.__getitem__)
            ex["p"].append(own)
            # As Tycho.Examples.observe/2: probabilities below 1e-7 count as 1e-7.
            ex["margin"].append(math.log(max(own, 1e-7)) - math.log(max(other, 1e-7)))
            ex["predicted"].append(top)
            ex["confidence"].append(row[top])

        meta = self._meta("examples")
        meta[_A("examples")] = {_A(k): v for k, v in ex.items()}
        self._emit({}, meta)
        return ex

    def predictions(self, labels, probs=None, logits=None, values=None, index=None, inputs=None,
                    samples=None, classes=None, features=None, task=None):
        """What the model answers to the validation rows at this epoch, for the widgets that look
        at predictions, made there without the model: `Tycho.Kino.Confusion`, `Calibration`,
        `Threshold`, `Slices`, `Regression` and `Labels`. Call it before `epoch()`, with the same
        rows in the same order at every epoch.

        Of a classifier, `labels` (indices, or one-hot rows) and its `logits`, or `probs`, a
        column for each class or the one of a sigmoid. Of a model that predicts a number,
        `labels` are the targets, and `values` what it predicts. Lists, NumPy arrays or tensors.

        Of several labels a row (the genres of a film), `labels` have a column of 0 and 1 for
        each, and the `logits`, or `probs`, a column for each too, read one by one (a sigmoid).
        They are taken for that when some row has none, or more than one: `task="labels"` says it
        when every row may have just one. The epoch gets its `validation_f1`, of all the answers
        from a half on, and its `validation_average_precision`, the mean of the labels.

        `inputs`, the rows themselves, let the widgets show each one and tell in which of them
        the model fails: rows of numbers (with the names of their columns in `features`, or a
        table of pandas, as it was before its columns of texts were encoded), images, or texts;
        or a function that is given which rows are sent, a list of positions, and returns those
        (of data too large to be at hand). `classes` are the names of the classes, or of the labels.

        Of an answer for each position (the pixels of a mask, the tokens of a text), `labels` are
        the class of each and the predictions have the classes besides, as PyTorch's loss takes
        them, `(n, classes, h, w)`, or last, `(n, tokens, classes)`. The positions whose label is
        below 0 or 255 (`ignore_index`) are left out. Some thousands of positions are sent; the
        accuracy, and for masks the `validation_iou` (the mean over the classes of the overlap),
        are of all of them. `inputs` do not go with these.

        About 2000 rows are sent, evenly spaced (fewer of hundreds of classes, more when one of
        two classes is rare), or as many as `samples` says; the inputs only once. `index` are the
        rows of the data that these are, when they are not all of it.

        The accuracy on all the rows is the epoch's `validation_accuracy`, unless `epoch()` is
        given one, and is compared with that of always giving the most common class.

        >>> import tempfile, os
        >>> d = tempfile.mkdtemp()
        >>> run = Run("doc", path=os.path.join(d, "doc.tycho"), git=False)
        >>> run.predictions([0, 1, 1], probs=[[0.9, 0.1], [0.8, 0.2], [0.3, 0.7]])
        >>> _ = run.epoch(loss=0.5)
        >>> round(run._last_metrics["validation_accuracy"], 3)
        0.667
        >>> run.done()
        """
        if self._started is None:
            self.start()
        found, metrics, baseline = self._predictions.of(
            labels, probs, logits, values, index, inputs, samples, classes, features, task)
        self._answered = metrics
        if baseline is not None:
            self._baseline = baseline
        meta = self._meta("predictions")
        meta[_A("predictions")] = _atoms(found)
        self._emit({}, meta)

    def copies(self, x, copies, anomalies=None, features=None, index=None, samples=None):
        """How a model that copies its input (an autoencoder) copies the validation rows at this
        epoch, for `Tycho.Kino.Anomaly`: a row that it copies badly is not like those it was
        trained on (a fraud, a machine about to break). Call it before `epoch()`, with the same
        rows in the same order at every epoch.

        `x` are the rows, of columns, of steps and features, or images, and `copies` the copies,
        of the same size: lists, NumPy arrays or tensors, or a table of pandas. Or `copies` is the
        model, or any function of `x`, which is then asked for them, with no gradients and out of
        its training mode. Of rows of columns it is also asked to copy some with the values of
        each column shuffled among them: one that learned what ties the columns copies those
        worse.

        `anomalies`, 1 for each row that is one and 0 for the others, when it is known: the epoch
        gets its `validation_auc` and its `validation_average_precision`, of all the rows.
        `features` are the names of the columns.

        Neither the rows nor the copies are sent, but the error of each row, about 2000 of them,
        evenly spaced (more when the anomalies are rare), or as many as `samples` says, that of
        each column, and up close the 12 copied worst and the 12 anomalies copied best. `index`
        are the rows of the data that these are, when they are not all of it. It takes NumPy.

            run.copies(x_val, model, anomalies=fraud_val, features=names)
            run.epoch(validation_loss=loss)
        """
        if self._started is None:
            self.start()
        found, self._answered = self._copies.of(x, copies, anomalies, features, index, samples)
        meta = self._meta("predictions")
        meta[_A("predictions")] = _atoms(found)
        self._emit({}, meta)

    def samples(self, outputs, inputs=None, expected=None):
        """What the model produces now, for `Tycho.Kino.Samples` and the report: the images of a
        GAN or of a diffusion model, from the same noise every time, or the texts of a language
        model, from the same prompts. As often as wanted, at the end of an epoch or every so
        many steps; the first 64 are sent.

        `outputs` are images, as a tensor or an array `(n, h, w)`, `(n, h, w, c)` or
        `(n, c, h, w)`, or a list of them or of PIL images; or texts, a string or a list. With
        texts, `inputs` are the prompts, and `expected` the right answers, to mark each one as
        right or wrong. `Tycho.Health` warns when all of them are alike.

        A sample that cannot be shown is told in a warning, and the training goes on.

        >>> import tempfile, os
        >>> d = tempfile.mkdtemp()
        >>> run = Run("doc", path=os.path.join(d, "doc.tycho"), git=False)
        >>> run.samples(["4", "5"], inputs=["2+2", "3+3"], expected=["4", "6"])
        >>> run.done()
        """
        if self._started is None:
            self.start()
        try:
            found = self._samples.of(outputs, inputs, expected)
        except (ValueError, TypeError, ImportError) as error:
            warnings.warn("Tycho: these samples are not shown: %s" % error, RuntimeWarning,
                          stacklevel=2)
            return
        meta = self._meta("samples")
        if self._ended_epoch and self._epoch_step == 0:
            meta[_A("epoch")] = self.current_epoch - 1  # right after epoch(): of that one
        elif self.steps == 0:
            meta[_A("epoch")] = None  # before the training
        meta[_A("step")] = self.steps
        meta[_A("samples")] = _atoms(found)
        self._emit({}, meta)
        self._clock.to("rest")  # making them is no part of a step

    def what_if(self, change, train=None, state=None, seeds=3, epochs=2, _asked=None):
        """What if the training changed here? `change` (a dict: `{"learning_rate": 3e-4}`)
        is tried in `seeds` branches, and as many placebo branches go on without it, all
        from this point (the end of the last epoch), each trained `epochs` epochs. The
        placebo branches show how far chance alone takes the training from here;
        `Tycho.WhatIf` and `Tycho.Kino.WhatIf` say whether the change did better
        than that.

        `train(branch)` trains one epoch of a branch and returns its metrics, as given to
        `epoch()`: the code of one epoch of the training, with `branch` as its run
        (`branch.step(loss=...)` returns False once the branch is stopped).
        `branch.change` is what the branch trains with: the change tried in a treatment,
        nothing in a placebo (`{}`, as for the training itself), over what the training
        adopted (`Continue with it`, in the widget); `branch.seed` is its seed. A
        learning rate, and any other setting of an
        optimizer's `param_groups` (`weight_decay`, `momentum`...), is set in the
        optimizers of `state` before `train` is called (a scheduler of `state` has its
        base rates follow a new learning rate); anything else is `train`'s to apply.

        `state` is what every branch starts from and what the training goes on from
        afterwards: a dict of the objects to keep (`{"model": model, "optimizer":
        optimizer, "scheduler": scheduler}`), or a `State` taken now. `train` and `state`
        default to those given to `start()` (the callbacks of Lightning and the Hugging
        Face Trainer make their branches themselves: see them). Before each branch
        it is restored and the random generators are seeded with the branch's seed: a
        treatment and the placebo of its seed see the same batches in the same order (a
        DataLoader that shuffles draws its order from PyTorch's generator) and the same
        dropout masks, so that only the change differs between them. Afterwards the
        objects and the random generators are put back: the training goes on as if the
        experiment had not happened.

        The branches train here, one after the other: 2 × seeds × epochs epochs.

        Returns `{"id", "label", "epoch", "epochs", "metric", "pairs": [{"seed",
        "treatment", "placebo"}], "diff", "spread"}`: the metric (the validation loss, or
        the loss) of each pair at the last epoch, the mean difference (treatment minus
        placebo), and how far apart the placebo branches ended. The interval and the
        verdict are Tycho's.
        """
        if not self._ended_epoch:
            raise RuntimeError("what_if comes after run.epoch(): the branches start from "
                               "the end of an epoch")
        change = {("learning_rate" if k == "lr" else str(k)): v for k, v in dict(change).items()}
        if not change:
            raise ValueError("what_if needs a change, such as {\"learning_rate\": 3e-4}")
        rate = change.get("learning_rate")
        if "learning_rate" in change and not (_number(rate) is not None and _number(rate) > 0):
            raise ValueError("what_if: a learning rate is a number above 0, got: %r" % (rate,))
        seeds = _seeds(seeds)
        epochs = int(epochs)
        if epochs < 1:
            raise ValueError("epochs: 1 at least")
        if train is None and state is None and self._train is None and self._branches is not None:
            branches = self._branches()  # a trainer's own
        else:
            branches = _Loop(self._train if train is None else train,
                             self._state if state is None else state)

        generators = random_state()
        histories = {}
        if self._layers is not None:
            self._layers.paused = True  # the branches train with the same optimizer
        try:
            # The number Tycho gave an experiment it asked, unless this one took it.
            wanted = _asked and _asked.get("id")
            if isinstance(wanted, int) and wanted > 0 and wanted not in self._used:
                eid = wanted
            else:
                eid = max(self._used | self._reserved, default=0) + 1
            self._used.add(eid)
            label = _change_label(change)
            at = self.current_epoch - 1
            plan = {_A("experiment"): eid, _A("change"): label, _A("epochs"): epochs,
                    _A("seeds"): seeds, _A("variant"): _plain(change)}
            if _asked:
                plan[_A("asked")] = _asked["ref"]
            names = [_branch_name(self.name, eid, label if role == "treatment" else "placebo",
                                  seed)
                     for seed in seeds for role in ("treatment", "placebo")]
            extra = {_A("change"): _A("fork"), _A("variants"): names}
            self._change(extra)

            # Pair by pair: the verdict sharpens as the pairs end.
            for seed in seeds:
                for role in ("treatment", "placebo"):
                    variant = change if role == "treatment" else {}
                    # What the training adopted so far, under the change tried.
                    adopted = dict(self.change, **variant)
                    what = label if role == "treatment" else "placebo"
                    branch = Run(_branch_name(self.name, eid, what, seed),
                                 hyperparams=dict(self.hyperparams, **_plain(adopted)),
                                 modes=self.modes, every=self.every, _parent=self)
                    branch.change, branch.role, branch.seed = adopted, role, seed
                    branch.steps = self.steps
                    branch._forked_from = {
                        _A("run"): self.name,
                        _A("epoch"): at,
                        _A("what_if"): dict(plan, **{_A("role"): _A(role), _A("seed"): seed}),
                    }
                    histories[(role, seed)] = branches.train(branch, variant, seed, epochs,
                                                             at, self._steps_per_epoch)
        finally:
            branches.close()
            set_random_state(generators)
            if self._layers is not None:
                self._layers.paused = False
            self._clock.to("held")
        return _what_if_result(eid, label, at, epochs, seeds, histories)

    def done(self, status=None):
        """The end of the training: `"completed"`, `"halted"` (the default once stopped)
        or `"failed"`."""
        if status is None:
            status = "halted" if self.stopped else "completed"
        if status not in _STATUSES:
            raise ValueError("status must be one of %s, got: %r" % (", ".join(_STATUSES), status))
        if self._done or self._started is None:
            return
        self._done = True
        meta = self._meta("done")
        meta[_A("status")] = _A(status)
        meta[_A("epoch")] = max(self.current_epoch - 1, 0)
        self._emit({}, meta)
        for sink in self._sinks:
            sink.close()
        self._close_layers()
        self._clock.fence = None

    def _close_layers(self):
        layers, self._layers = self._layers, None
        if layers is not None:
            layers.close()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.done()
        else:
            self.done("halted" if issubclass(kind, KeyboardInterrupt) else "failed")
        return False

    # Control

    def check(self):
        """Applies the requests that came: waits while paused, applies a change. At the
        end of an epoch, runs the experiments asked (paused there, too: they train while
        the training waits). Returns False once the run is stopped.

        In a distributed training, every process applies a request at the same step: the
        next one (at the end of an epoch, there), as the first process read it."""
        began = time.monotonic()
        if self._sync is not None:
            self._sync_check()
        else:
            self._poll()
            self._answer()
            told = self._paused()
            while self.status == "pause":
                time.sleep(0.1)
                self._poll(force=True)
                self._answer()
            self._goes_on(told)
        waited = time.monotonic() - began
        if waited > 0.05:
            self._held += waited  # told with the next epoch: it is not time of training
        return not self.stopped

    def _sync_check(self):
        sync = self._sync
        if self._at_epoch_end:
            # The processes all wait here: what the first read until Tycho decided on
            # this epoch applies here in each.
            sync.share(self, self.steps, epoch=self.current_epoch)
        else:
            sync.share(self, self.steps + self._lag)
        self._answer()
        told = self._paused()
        while self.status == "pause" and self._sync is sync:
            time.sleep(0.1)
            # Paused, they are all at this step.
            sync.share(self, self.steps, force=True)
            self._answer()
        self._goes_on(told)

    # Whoever follows the training sees that it is held, wherever the pause was asked.
    # (Stopped, its end says it.)
    def _paused(self):
        if self.status != "pause":
            return False
        self._change({_A("change"): _A("pause")})
        return True

    def _goes_on(self, told):
        if told and not self.stopped:
            self._change({_A("change"): _A("resume")})

    def learning_rate(self):
        """The learning rate of the optimizer given to `start` (its first group)."""
        groups = getattr(self.optimizer, "param_groups", None)
        return _number(groups[0].get("lr")) if groups else None

    def _poll(self, force=False):
        for sink in self._sinks:
            self._take(*sink.poll(force))

    def _requests(self, force=False):
        """The requests that came, not applied: (the last status, the changes)."""
        last, all_changes = None, []
        for sink in self._sinks:
            status, changes = sink.poll(force)
            last = status if status is not None else last
            all_changes.extend(changes)
        return last, all_changes

    def _take(self, status, changes):
        if status is not None:
            self.status = status
            if status == "stop":
                self.stopped = True
        for change in changes:
            self._apply(change)

    def _apply(self, change):
        kind = change if isinstance(change, str) else change[0]
        arg = None if isinstance(change, str) else (change[1] if len(change) > 1 else None)
        if kind in ("what_if", "adopt"):
            request = _request(arg)
            if request is not None:
                if kind == "what_if" and isinstance(request.get("id"), int):
                    self._reserved.add(request["id"])
                self._asked.append((str(kind), request))
        elif kind in ("learning_rate", "learning_rate_by"):
            self._change_learning_rate(kind, arg)
        elif kind == "checkpoint":
            reason = arg if arg is not None else "requested"
            extra = {_A("change"): _A("checkpoint"), _A("reason"): _reason(reason)}
            if self.on_checkpoint is None:
                extra[_A("error")] = (
                    "the Python bridge keeps no checkpoints: give on_checkpoint= to the Run"
                )
            else:
                self.on_checkpoint(_reason(reason))
            self._change(extra)

    def _answer(self):
        """The experiments asked from Tycho and the changes adopted, due at the end of
        the epoch that just ended (or of a later one, which they wait for)."""
        if not self._at_epoch_end or not self._asked or self._done:
            return
        ended = self.current_epoch - 1
        queue, self._asked = self._asked, []
        for i, (kind, request) in enumerate(queue):
            at = request.get("at")
            if self.stopped:
                self._refuse(kind, request, "the training was stopped")
            elif isinstance(at, int) and at > ended:
                self._asked.append((kind, request))
            elif isinstance(at, int) and at < ended:
                self._refuse(kind, request, "epoch %d had ended when it was asked" % at)
            elif kind == "adopt":
                self._adopt(request)
            elif self._train is None and self._branches is None:
                self._refuse(kind, request, "this training cannot be asked: give train= and "
                             "state= to start()")
            else:
                try:
                    self.what_if(request["change"], seeds=request.get("seeds", 3),
                                 epochs=request.get("epochs", 2), _asked=request)
                except KeyboardInterrupt:
                    self._asked = queue[i + 1:] + self._asked
                    raise
                except Exception as error:  # the training goes on without it
                    import traceback

                    traceback.print_exc()
                    self._refuse(kind, request, "%s: %s" % (type(error).__name__, error))

    def _adopt(self, request):
        """The training goes on with a change (`Continue with it`): optimizer settings
        now, the rest through `run.change`, which the epoch function reads."""
        change = request["change"]
        previous = self.learning_rate()
        optimizers = [self.optimizer] if hasattr(self.optimizer, "param_groups") else []
        for obj in (self._state or {}).values():
            if hasattr(obj, "param_groups") and obj not in optimizers:
                optimizers.append(obj)
        _set_variant(change, optimizers, [s for s in self.schedulers if hasattr(s, "base_lrs")])
        self.change = dict(self.change, **change)
        extra = {_A("change"): _A("adopt"), _A("value"): _change_label(change),
                 _A("asked"): request["ref"]}
        if request.get("experiment") is not None:
            extra[_A("experiment")] = request["experiment"]
        self._change(extra)
        if "learning_rate" in change and previous:
            self._change({_A("change"): _A("learning_rate"), _A("value"): self.learning_rate(),
                          _A("previous"): previous})

    def _refuse(self, kind, request, why):
        self._change({_A("change"): _A(kind), _A("asked"): request["ref"], _A("error"): why})

    def _change_learning_rate(self, kind, x):
        previous = self.learning_rate()
        if not previous:
            self._change({
                _A("change"): _A("learning_rate"),
                _A("error"): "the learning rate cannot change: no optimizer with param_groups "
                "was given to start()",
            })
            return
        new = float(x) if kind == "learning_rate" else previous * float(x)
        ratio = new / previous
        # The first group takes the new rate; the others keep their proportion to it (a
        # lower rate for a pretrained backbone stays lower).
        for group in self.optimizer.param_groups:
            group["lr"] = group["lr"] * ratio
        # A scheduler computes the next rate from its base rates: they follow.
        for s in self.schedulers:
            if hasattr(s, "base_lrs"):
                s.base_lrs = [b * ratio for b in s.base_lrs]
        self._change({_A("change"): _A("learning_rate"), _A("value"): new,
                      _A("previous"): previous})

    def _spike(self, loss, median, before, batch):
        """A loss spike: its event, kept with the step's examples taken apart for the
        first `keep`, and its finding, decided before the training goes on."""
        f = self._flight
        f["steps"].append(self.steps)
        f["last"] = self.steps
        recorded = None
        if f["kept"] < f["keep"]:
            f["kept"] += 1
            recorded = {_A("index"): self._epoch_step}
            if f.get("model") is None:
                pass
            elif batch is None:
                recorded[_A("error")] = "no batch: give batch=(x, y) to run.step()"
            else:
                try:
                    recorded[_A("explained")] = _flight.explain(
                        f["model"], f["loss"], batch, f.get("classes"))
                except Exception as error:  # the training goes on without it
                    recorded[_A("error")] = "%s: %s" % (type(error).__name__, error)
        meta = self._meta("spike")
        meta.update({_A("median"): median, _A("ratio"): loss / median,
                     _A("window"): before, _A("flight"): recorded})
        self._emit({"loss": loss}, meta)

        meta = self._meta("findings")
        meta.update({
            _A("source"): "flight",
            _A("key"): None,
            _A("findings"): [_flight.finding(f["steps"], self.steps, loss / median,
                                             len(before))],
            # Tycho.Diagnosis decides on it now: Diagnosis.act's :break pauses here.
            _A("wait"): True,
            _A("decide"): self._next_decision(),
        })
        self._emit({}, meta)
        self._await_decision(meta[_A("decide")])

    def _next_decision(self):
        self._decisions += 1
        return self._decisions

    def _await_decision(self, n):
        if self._sync is not None and not self._sync.first:
            return  # the first process waits; the others wait for what it read (check)
        for sink in self._sinks:
            sink.await_decision(n)

    def _change(self, extra):
        meta = self._meta("change")
        meta.update(extra)
        self._emit({}, meta)

    # Events

    def _meta(self, kind):
        meta = {
            _A("type"): _A(kind),
            _A("run"): self.name,
            _A("epoch"): self.current_epoch,
            _A("step"): self.steps,
            _A("hyperparams"): self.hyperparams,
            # What Tycho advises names what this language has.
            _A("language"): "python",
        }
        if self.modes:
            meta[_A("modes")] = {name: _A(mode) for name, mode in self.modes.items()}
        return meta

    def _emit(self, measurements, meta):
        if self._done and meta[_A("type")] != "done":
            if not getattr(self, "_told_done", False):
                self._told_done = True
                warnings.warn("Tycho: run %r is done, and what it is given now goes nowhere: "
                              "start() it again to go on" % self.name, RuntimeWarning, stacklevel=3)
            return
        t = int((time.monotonic() - (self._started or time.monotonic())) * 1000)
        event = (t, measurements, meta)
        for sink in self._sinks:
            sink.emit(event)


class _Batches:
    """The batches of `Run.data`: as many as those given, and timed."""

    def __init__(self, run, batches):
        self.run, self.batches = run, batches

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        run = self.run
        if run._started is None:
            run.start()
        clock = run._clock
        clock.split = True
        clock.before_data("rest")  # what the training did before asking for them
        batches = iter(self.batches)
        while True:
            try:
                batch = next(batches)
            except StopIteration:
                clock.after_data()
                return
            clock.after_data()
            run._rows = _size(batch)
            yield batch
            clock.before_data()


class _Sync:
    """The processes of a distributed training apply each request at the same step. The
    first one reads the requests (Pause, Stop, a learning rate, an experiment) and
    publishes them in torch.distributed's store with the step they apply at; the others
    read them there. Applied as each process happened to read the control file, a Stop
    would end one process while the others wait for it forever in their next all-reduce,
    and a new learning rate would leave their weights apart."""

    # How many runs of each name this process started: the same in every process.
    _started = {}
    # How long the others wait, at the end of an epoch, for a first process that has
    # no run of this name.
    _alone = 60

    @classmethod
    def open(cls, name):
        dist = getattr(sys.modules.get("torch"), "distributed", None)
        try:
            if dist is None or not dist.is_available() or not dist.is_initialized():
                return None
            if dist.get_world_size() < 2:
                return None
            store = dist.distributed_c10d._get_default_store()
            rank = dist.get_rank()
        except Exception as error:
            warnings.warn("Tycho cannot reach the store of torch.distributed (%s): the processes "
                          "of this training read Pause, Stop and changes on their own, and may "
                          "apply them some steps apart." % error, RuntimeWarning, stacklevel=3)
            return None
        n = cls._started.get(name, 0) + 1
        cls._started[name] = n
        return cls(store, rank, name, "tycho/%s/%d/" % (name, n))

    def __init__(self, store, rank, name, prefix):
        self.store, self.rank, self.name, self.prefix = store, rank, name, prefix
        self.first = rank == 0
        # Published (the first) or read (the others), and the last epoch ended by the first.
        self.sent = self.seen = self.epoch = 0
        self.pending = []
        if self.first:
            store.set(prefix + "first", b"1")

    def share(self, run, at, epoch=None, force=False):
        """Publishes (the first process) or reads (the others) the requests, then applies
        those due by now. `epoch`: the end of that epoch, where they all wait."""
        if self.first:
            status, changes = run._requests(force)
            if status is not None or changes or epoch is not None:
                self.sent += 1
                self.store.set(self.prefix + "m/%d" % self.sent,
                               pickle.dumps((at, status, changes, epoch)))
                self.store.add(self.prefix + "seq", 1)
                self.pending.append((at, status, changes))
        elif epoch is not None:
            if not self._wait_epoch(epoch):
                run._sync = None  # the first process has no run of this name
                return
        else:
            self._read()
        due = [p for p in self.pending if p[0] <= run.steps]
        self.pending = [p for p in self.pending if p[0] > run.steps]
        for at, status, changes in due:
            if not self.first and at < run.steps and status != "run" and epoch is None:
                warnings.warn(
                    "Tycho: process %d applied a request at step %d, after step %d where the "
                    "others did: with gradient accumulation, call run.step() once per "
                    "optimizer step" % (self.rank, run.steps, at), RuntimeWarning, stacklevel=4)
            run._take(status, changes)

    def _read(self):
        n = self.store.add(self.prefix + "seq", 0)
        while self.seen < n:
            self.seen += 1
            at, status, changes, epoch = pickle.loads(self.store.get(self.prefix + "m/%d" % self.seen))
            self.pending.append((at, status, changes))
            if epoch is not None:
                self.epoch = max(self.epoch, epoch)

    def _wait_epoch(self, epoch):
        """Waits until the first process has ended epoch `epoch` too; False when it has no
        run of this name (it has not said so in `_alone` seconds)."""
        began = time.monotonic()
        while True:
            self._read()
            if self.epoch >= epoch:
                return True
            if (time.monotonic() - began > self._alone
                    and not self.store.check([self.prefix + "first"])):
                warnings.warn("Tycho: the first process of this training has no run named %r: "
                              "give every process its Run" % self.name,
                              RuntimeWarning, stacklevel=5)
                return False
            time.sleep(0.005)


# Where the events go

class _File:
    """A recording: its header, then a frame per event; requests from `<path>.control`."""

    def __init__(self, path, note, tags, git):
        self.path = os.path.abspath(os.path.expanduser(str(path)))
        self.note = note
        self.tags = [str(t) for t in _as_list(tags)]
        self.git = git
        self.file = None
        self.control = self.path + ".control"
        self.offset = 0
        self.polled = float("-inf")  # never: the first poll reads at once
        self.run = None
        self.seen = set()
        self._requests()

    def _requests(self):
        # The requests read and not yet taken by the run; the last event a follower
        # (Tycho.Remote.tail) has decided on, None until one answers.
        self.status, self.changes, self.decided = None, [], None

    def start(self, run):
        self.run = run.name
        # Requests written before this run started are not for it.
        try:
            self.offset = os.path.getsize(self.control)
        except OSError:
            self.offset = 0
        # The processes of one training (torchrun) all get here, with one file between
        # them: the first one writes it, and each reads the requests.
        if not _is_first_process():
            return
        if self.file is None:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self._mend()
            self.file = open(self.path, "ab", buffering=0)
        header = {
            _A("id"): os.urandom(8).hex(),
            _A("started_at"): _datetime(datetime.datetime.now(datetime.timezone.utc)),
            _A("run"): run.name,
            _A("topology"): None,
            _A("hyperparams"): run.hyperparams,
            _A("note"): self.note,
            _A("tags"): self.tags,
            _A("data"): None,
            _A("backend"): _backend(run.optimizer),
            _A("compiler"): None,
            _A("versions"): _versions(),
            _A("git"): _git() if self.git else None,
        }
        self._write((_A("tycho_recording"), _FORMAT, header))

    def emit(self, event):
        if self.file is not None:
            self._write(event)

    def _write(self, term):
        """A frame, whole or not at all. What the disk refuses (it is full, a share went
        away) ends the recording and not the training, hours in."""
        data = frame(term)
        try:
            if self.file.write(data) != len(data):
                raise OSError("the disk is full")
        except OSError as error:
            warnings.warn("Tycho stopped recording to %s: %s. The file keeps what it had, and "
                          "the training goes on." % (self.path, error), RuntimeWarning,
                          stacklevel=2)
            try:
                self.close()
                self._mend()
            except (OSError, ValueError):
                pass

    def _mend(self):
        """Takes off a last frame that is not all there: it would take in what is written
        after it."""
        whole, size = ending(self.path)
        if whole < size:
            time.sleep(0.05)  # someone else may be writing it now
            if ending(self.path) == (whole, size):
                with open(self.path, "r+b") as f:
                    f.truncate(whole)

    def await_decision(self, n):
        """Waits until the follower of the recording (Tycho.Remote.tail) has decided
        on event `n` (the end of an epoch, a loss spike): it answers in the control
        file, after the requests it made meanwhile. Only once a follower has answered,
        and no more once it does not."""
        if self.decided is None or self.decided < n:
            self._read()  # an answer may have come since the last poll
        deadline = time.monotonic() + _DECISION_WAIT
        while self.decided is not None and self.decided < n:
            if time.monotonic() > deadline:
                self.decided = None
                return
            time.sleep(0.02)
            self._read()

    def poll(self, force):
        now = time.monotonic()
        if force or now - self.polled >= _CONTROL_POLL:
            self.polled = now
            self._read()
        status, changes = self.status, self.changes
        self.status, self.changes = None, []
        return status, changes

    def _read(self):
        frames, self.offset = read_frames(self.control, self.offset)
        for data in frames:
            try:
                term = decode(data)
            except Exception:
                continue
            if not (isinstance(term, tuple) and len(term) == 3
                    and term[0] in _CONTROL and term[1] == self.run):
                continue
            action = term[2]
            if action in ("pause", "resume", "stop"):
                self.status = "run" if action == "resume" else str(action)
            elif isinstance(action, tuple) and len(action) == 3 and action[0] == "change":
                if action[1] not in self.seen:
                    self.seen.add(action[1])
                    self.changes.append(action[2])
            elif (isinstance(action, tuple) and len(action) == 2 and action[0] == "decided"
                  and isinstance(action[1], int)):
                self.decided = max(self.decided or 0, action[1])

    def close(self):
        file, self.file = self.file, None
        if file is not None:
            file.close()

    def branch(self, run):
        return _BranchFile(self, run)


def _is_first_process():
    """Whether this process is the only one of its training, or the first of those that
    torchrun, Accelerate or Lightning started for it."""
    distributed = getattr(sys.modules.get("torch"), "distributed", None)
    try:
        if distributed is not None and distributed.is_initialized():
            return distributed.get_rank() == 0
    except Exception:
        pass
    try:
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))) == 0
    except ValueError:
        pass
    # Lightning starts the others itself, and tells them apart with this alone.
    return os.environ.get("LOCAL_RANK", "0") in ("", "0")


class _BranchFile(_File):
    """A branch's events, in the recording of the training it branched from: one session
    holds the training and its branches, as Tycho's own recorder writes them. Its
    requests come from the same control file, by its own name."""

    def __init__(self, parent, run):
        self.parent = parent
        self.path = parent.path
        self.control = parent.control
        self.file = None
        self.offset = 0
        self.polled = float("-inf")  # never: the first poll reads at once
        self.run = run
        self.seen = set()
        self._requests()

    def start(self, run):
        self.run = run.name
        try:
            self.offset = os.path.getsize(self.control)
        except OSError:
            self.offset = 0

    def emit(self, event):
        self.parent.emit(event)

    def close(self):
        pass


class _Box:
    """What Elixir writes into while the training runs (Tycho.Python pushes the
    requests of the run here)."""

    def __init__(self, run):
        self.run = run
        self.status = "run"
        self.changes = []
        # The last event Tycho has decided on (by number), None until it answers.
        self.decided = None

    def push(self, status, changes, decided=None):
        self.status = str(status)
        self.changes.extend(changes)
        # Last: the requests are in place when the training sees the epoch decided.
        if decided is not None:
            self.decided = decided


class _Pythonx:
    """Events sent to an Elixir process (`Tycho.Python.listen/1`) through Pythonx."""

    def __init__(self, pid, run):
        try:
            import pythonx  # only inside Pythonx (Livebook's Python cells)
        except ImportError:
            raise RuntimeError("pid= sends the events through Pythonx, in Livebook's Python "
                               "cells: elsewhere, give path= (a recording)") from None

        self.pythonx = pythonx
        self.pid = pid
        self.box = _Box(run)
        self.last = "run"

    def start(self, run):
        self.box = _Box(run.name)
        self.last = "run"
        self.pythonx.send_tagged_object(self.pid, "tycho_control", self.box)

    def emit(self, event):
        self.pythonx.send_tagged_object(self.pid, "tycho", encode(event))

    def await_decision(self, n):
        """Waits until Tycho has decided on event `n` (the end of an epoch, a loss
        spike): a breakpoint pauses the training there, an experiment asked starts
        there. Only once Tycho has answered (its start), and no more once it does
        not."""
        box = self.box
        deadline = time.monotonic() + _DECISION_WAIT
        while box.decided is not None and box.decided < n:
            if time.monotonic() > deadline:
                box.decided = None
                return
            time.sleep(0.002)

    def poll(self, force):
        box = self.box
        status = None
        if box.status != self.last:
            status = self.last = box.status
        # Swapped for an empty list: a push that comes during the swap extends the list
        # taken here, so nothing is lost.
        changes, box.changes = box.changes, []
        return status, changes

    def close(self):
        pass

    def branch(self, run):
        return _Pythonx(self.pid, run)


# Helpers

def _modes(modes):
    """The modes= of a run, by Tycho's names of the metrics.

    >>> _modes({"val/regret": "min", "elo": "max"})
    {'validation_regret': 'min', 'elo': 'max'}
    """
    if modes is None:
        return {}
    if not isinstance(modes, dict) or any(m not in ("min", "max") for m in modes.values()):
        raise ValueError('modes: a dict of metric to "min" (lower is better) or "max", '
                         "got: %r" % (modes,))
    return {metric_name(k): m for k, m in modes.items()}


def metric_name(name):
    """Tycho's name for a metric: `val_loss`, `eval_loss`, `val/loss` are
    `validation_loss`; `train_` is dropped; `acc` is `accuracy`.

    >>> metric_name("val/acc")
    'validation_accuracy'
    >>> metric_name("train_loss")
    'loss'
    """
    k = str(name)
    for p in ("validation/", "val/", "valid/", "eval/", "val_", "valid_", "eval_"):
        if k.startswith(p):
            k = "validation_" + k[len(p):]
            break
    for p in ("train/", "train_"):
        if k.startswith(p):
            k = k[len(p):]
            break
    if k == "acc" or k.endswith("_acc"):
        k = k[: -len("acc")] + "accuracy"
    return k


def _metrics(metrics):
    out = {}
    for k, v in metrics.items():
        v = _one(v, k)
        if v is not None:
            out[metric_name(k)] = v
    return out


def _numbers(metrics):
    """The metrics that are numbers, of those a trainer logged (as many as it has)."""
    return {k: v for k, v in metrics.items() if _number(v) is not None}


def _one(v, name):
    """`_number`, or an error naming the metric that is not one number (a loss of each
    example, a list): None only for None."""
    n = _number(v)
    if n is None and v is not None:
        shape = getattr(v, "shape", None)
        what = ("a tensor of shape %s" % (tuple(shape),) if shape is not None
                else "a %s" % type(v).__name__)
        raise TypeError("%s: one number (a float, or a tensor of one element), got %s%s"
                        % (name, what, ": give its mean" if shape is not None else ""))
    return n


def _each(v):
    """The numbers of a loss of each row, a column of them too; None for one number."""
    shape = getattr(v, "shape", None)
    if shape is not None:
        if len(shape) == 2 and shape[1] == 1:
            v = v.reshape(-1)
        elif len(shape) != 1:
            return None
    elif not isinstance(v, (list, tuple)):
        return None
    rows = _rows(v)
    if len(rows) < 2 or any(isinstance(x, (list, tuple)) for x in rows):
        return None
    return [float(x) for x in rows]


def _parts(rows):
    """The mean loss of ten parts of the rows: the first, the eleventh, the twenty-first...
    make one. None with few rows."""
    if len(rows) < _ROWS_OF_PARTS:
        return None
    size = len(rows) // _PARTS
    return [_mean(rows[i::_PARTS][:size]) for i in range(_PARTS)]


def _size(batch):
    """How many rows a batch has, None when it does not say."""
    while isinstance(batch, (list, tuple, dict)) and len(batch) > 0:
        batch = next(iter(batch.values())) if isinstance(batch, dict) else batch[0]
    shape = getattr(batch, "shape", None)
    return int(shape[0]) if shape is not None and len(shape) > 0 else None


def _atoms(d):
    return {_A(k): _atoms(v) if isinstance(v, dict) else v for k, v in d.items()}


def _device(optimizer, model=None):
    """Where the weights are, None when it cannot be told."""
    for group in getattr(optimizer, "param_groups", None) or []:
        for p in group.get("params", []):
            return getattr(p, "device", None)
    if model is not None:
        for p in model.parameters():
            return p.device
    return None


def _integer(n):
    return isinstance(n, int) and not isinstance(n, bool) or (
        isinstance(n, float) and n.is_integer())


def _number(v):
    """A float from a number, a NumPy scalar or a one-element tensor; None otherwise."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        try:
            return float(v)
        except OverflowError:
            return math.inf if v > 0 else -math.inf
    try:
        if hasattr(v, "detach"):
            v = v.detach()
        if hasattr(v, "item"):
            return float(v.item())
        return float(v)
    except (TypeError, ValueError, RuntimeError):
        return None


def _mean(xs):
    finite = [x for x in xs if not math.isnan(x)]
    return sum(finite) / len(finite) if len(finite) == len(xs) else float("nan")


def _plain(d):
    """Hyperparameters as Elixir reads them: str keys, plain values."""
    out = {}
    for k, v in dict(d).items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[str(k)] = v
        else:
            n = _number(v)
            out[str(k)] = n if n is not None else str(v)
    return out


def _reason(r):
    """A plain str, from bytes (Pythonx), an Atom or a str (a control file)."""
    if isinstance(r, (bytes, bytearray)):
        return bytes(r).decode("utf-8", "replace")
    return str(r)


def _request(arg):
    """A request of Tycho.WhatIf (an experiment, or a change to adopt), as it came
    through Pythonx (bytes for strings) or a control file (Atom keys)."""
    if not isinstance(arg, dict):
        return None
    r = {str(k): v for k, v in arg.items()}
    if "ref" not in r or not isinstance(r.get("change"), dict):
        return None
    r["ref"] = _reason(r["ref"])
    change = {}
    for k, v in r["change"].items():
        k = _reason(k)
        change["learning_rate" if k == "lr" else k] = (
            _reason(v) if isinstance(v, (bytes, bytearray)) else v)
    r["change"] = change
    if r.get("seeds") is not None and not isinstance(r["seeds"], int):
        r["seeds"] = list(r["seeds"])
    return r


def _seeds(seeds):
    if isinstance(seeds, int) and not isinstance(seeds, bool):
        if seeds < 2:
            raise ValueError("seeds: 2 pairs at least (3 for a verdict), got: %d" % seeds)
        return list(range(1, seeds + 1))
    if not isinstance(seeds, (list, tuple, range)):
        raise TypeError("seeds: a number of pairs, or a list of seeds, got: %r" % (seeds,))
    seeds = [int(s) for s in seeds]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("seeds: a number of pairs, or 2 distinct seeds at least")
    return seeds


def _change_label(change):
    """As Tycho.Fork names a change: `learning_rate=0.0003, weight_decay=0.01`."""
    return ", ".join("%s=%s" % (k, _plain({k: v})[k]) for k, v in sorted(change.items()))


class _Loop:
    """The branches of a hand-written loop: `train(branch)` an epoch at a time, each from
    `state`, which is put back afterwards."""

    def __init__(self, train, state):
        if not callable(train):
            raise TypeError("train: a function that trains one epoch of a branch (or give "
                            "train= and state= to start())")
        if state is None:
            raise TypeError("state: the dict of the objects to keep (or give train= and "
                            "state= to start())")
        if isinstance(state, dict):
            state = State(**state)
        elif not isinstance(state, State):
            raise TypeError("state: a dict of the objects to keep, or a tycho.State")
        self.one_epoch, self.state = train, state
        self.optimizers = [o for o in state.objects.values() if hasattr(o, "param_groups")]
        self.schedulers = [o for o in state.objects.values() if hasattr(o, "base_lrs")]

    def train(self, branch, variant, seed, epochs, at, steps_per_epoch):
        """Trains a branch; returns the metrics of its epochs."""
        self.state.restore(random=False)
        seed_all(seed)
        _set_variant(variant, self.optimizers, self.schedulers)
        branch.start(epochs=epochs, steps_per_epoch=steps_per_epoch,
                     optimizer=self.optimizers[0] if self.optimizers else None,
                     scheduler=self.schedulers, epoch=at + 1)
        history = []
        try:
            for _ in range(epochs):
                metrics = self.one_epoch(branch)
                go = branch.epoch(**(metrics or {}))
                history.append(branch._last_metrics)
                if not go:
                    break
        except BaseException as error:
            branch.done("halted" if isinstance(error, KeyboardInterrupt) else "failed")
            raise
        branch.done()
        return history

    def close(self):
        self.state.restore(random=False)


def _branch_name(run, experiment, what, seed):
    return "%s \u203a what if %d: %s \u00b7 seed %d" % (run, experiment, what, seed)


def _set_variant(variant, optimizers, schedulers):
    """The settings of the optimizers' param_groups that the change names."""
    for k, v in variant.items():
        for opt in optimizers:
            groups = opt.param_groups
            if k == "learning_rate":
                if not groups[0]["lr"]:
                    for g in groups:
                        g["lr"] = float(v)
                    continue
                ratio = float(v) / groups[0]["lr"]
                # The other groups keep their proportion to the first, as for a change of
                # the learning rate while it trains; a scheduler's base rates follow.
                for g in groups:
                    g["lr"] = g["lr"] * ratio
                for s in schedulers:
                    if getattr(s, "optimizer", opt) is opt:
                        s.base_lrs = [b * ratio for b in s.base_lrs]
            elif k in groups[0]:
                for g in groups:
                    g[k] = v


def _what_if_result(eid, label, at, epochs, seeds, histories):
    def last(role, seed, metric):
        h = histories.get((role, seed)) or []
        if len(h) < epochs:
            return None
        return _number(h[-1].get(metric))

    metric = "loss"
    if any("validation_loss" in m for h in histories.values() for m in h):
        metric = "validation_loss"
    pairs = []
    for seed in seeds:
        t, p = last("treatment", seed, metric), last("placebo", seed, metric)
        if t is not None and p is not None and math.isfinite(t) and math.isfinite(p):
            pairs.append({"seed": seed, "treatment": t, "placebo": p})
    placebo = [x["placebo"] for x in pairs]
    return {
        "id": eid,
        "label": label,
        "epoch": at,
        "epochs": epochs,
        "metric": metric,
        "pairs": pairs,
        "diff": _mean([x["treatment"] - x["placebo"] for x in pairs]) if pairs else None,
        "spread": max(placebo) - min(placebo) if placebo else None,
    }


def _rows(x):
    """A list from a list, a NumPy array or a tensor (to the CPU first)."""
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "tolist"):
        x = x.tolist()
    return list(x)


def _label(v):
    """A class index from an index or a one-hot row."""
    if isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    if not isinstance(v, (list, tuple)):
        if not _integer(v):
            raise ValueError("labels: class indices (0, 1, 2...) or one-hot rows, got: %r" % (v,))
        return int(v)
    if min(v) < 0 or abs(sum(v) - 1) > 0.01:
        raise ValueError("labels: %d columns that are not one-hot (several labels a row, or "
                         "several numbers): give one label at a time" % len(v))
    return max(range(len(v)), key=lambda j: v[j])


def _softmax(row):
    top = max(row)
    e = [math.exp(v - top) for v in row]
    s = sum(e)
    return [v / s for v in e]


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _datetime(dt):
    """An Elixir DateTime (UTC)."""
    return {
        _A("__struct__"): _A("Elixir.DateTime"),
        _A("calendar"): _A("Elixir.Calendar.ISO"),
        _A("year"): dt.year,
        _A("month"): dt.month,
        _A("day"): dt.day,
        _A("hour"): dt.hour,
        _A("minute"): dt.minute,
        _A("second"): dt.second,
        _A("microsecond"): (dt.microsecond, 6),
        _A("time_zone"): "Etc/UTC",
        _A("zone_abbr"): "UTC",
        _A("utc_offset"): 0,
        _A("std_offset"): 0,
    }


def _versions():
    v = {"python": platform.python_version()}
    for name in ("torch", "lightning", "pytorch_lightning", "transformers"):
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "__version__"):
            v[name] = str(module.__version__)
    return v


def _backend(optimizer=None):
    """Where the training runs: the device of the optimizer's weights (not the devices
    there are: a training on the CPU of a machine with a GPU is on the CPU)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return "python"
    device = _device(optimizer)
    return "torch" if device is None else "torch (%s)" % getattr(device, "type", device)


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=5)
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if sha.returncode != 0 or status.returncode != 0:
        return None
    return {_A("commit"): sha.stdout.strip(), _A("dirty"): status.stdout.strip() != ""}
