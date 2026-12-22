"""Tycho for Lightning: a callback.

    from tycho.lightning import TychoCallback

    trainer = L.Trainer(max_epochs=10, callbacks=[TychoCallback("mlp", path="runs/mlp.tycho")])

The loss of each step (what `training_step` returns), the metrics logged at the end of
each epoch (`self.log("val_loss", ...)` becomes `validation_loss`), the hyperparameters
saved with `save_hyperparameters()`. Stop ends the fit; Pause waits; the learning rate
of the first optimizer can be changed. The options are those of `tycho.Run`, and
`flight=`, the flight recorder of `Run.start`: with `flight={"loss": F.cross_entropy}`
the spikes are taken apart with the module's `forward` (or `"model"`, another module).

It also tells where the time goes, what gradient each layer gets and how much it changes,
and, from the labels of the validation batches, whether a classifier does better than always
giving the most common class: a batch is `(inputs, labels)` or a dict with its `labels`.

When `validation_step` returns a dict with the model's `"logits"` or `"probs"` (of classes), or
its `"preds"` (numbers predicted), they are sent as `Run.predictions` does, for the widgets
that look at predictions. Its `"labels"` (or `"targets"`) are the labels, or else those of the
batch. The validation loader has to give the rows in the same order at every epoch.

With `TychoCallback(..., inputs=True)` the rows themselves go with them, once: the first of the
batch's tensors, its `"pixel_values"`, `"image"`, `"x"`..., its texts, or its `"input_ids"` read
back by the `tokenizer` of the module or of its data module; or what `validation_step` returns as
`"inputs"`, which is sent without asking. A click in those widgets then shows what the model got
wrong. The recording, and a report made of it, then hold those rows: about 2000 of them.
`classes=` are the names of the classes, unless the module, its data module or the validation
dataset has them as `classes` (as those of torchvision do); `features=` those of the columns.

Tycho can ask the fit what if (the What if widget, a breakpoint of
Tycho.Diagnosis): at the end of an epoch, each branch is a Trainer of its own, on a
copy of the module, resumed from a checkpoint of the fit taken there (the module, the
optimizers, the schedulers, the loops), with the fit's precision, device, gradient
clipping and accumulation, and none of its other callbacks or loggers. The fit goes on
afterwards as it was. The checkpoint and the copy are taken as this callback's epoch
ends, before the module's own `on_train_epoch_end` (Lightning calls the callbacks
first): what that hook clears (a list of the epoch's outputs) is still in the copy.
"""

import copy
import logging
import math
import os
import shutil
import tempfile
import warnings

try:
    from lightning.pytorch import Trainer
    from lightning.pytorch.callbacks import Callback
except ImportError:  # the older package name
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import Callback

from . import flight as _flight
from .labels import Labels
from .positions import Positions
from .rows import Kept, asked, of_batch, tokenizer
from .run import Run, _numbers, _set_variant
from .state import seed_all

__all__ = ["TychoCallback"]

_LOGGERS = ("lightning.pytorch", "lightning.fabric", "pytorch_lightning", "lightning_fabric")


class TychoCallback(Callback):
    def __init__(self, name, flight=None, inputs=False, classes=None, features=None, **options):
        super().__init__()
        self.inputs, self.classes, self.features = asked(inputs), classes, features
        self.run = Run(name, **options)
        _flight.options(_with_module(flight, object()))  # now rather than when it trains
        self.flight = flight
        self._batch, self._stepped, self._labels, self._said = None, True, None, None

    def on_train_start(self, trainer, pl_module):
        hparams = dict(getattr(pl_module, "hparams", None) or {})
        optimizers = getattr(trainer, "optimizers", None) or []
        schedulers = _schedulers(trainer)
        steps = trainer.num_training_batches  # inf for an iterable without a length
        epochs = trainer.max_epochs  # -1 without a limit
        self._branch_from(trainer, pl_module, optimizers, schedulers)
        # Its processes may be this many batches apart (they meet at each optimizer step).
        self.run._lag = max(1, int(trainer.accumulate_grad_batches))
        self.run._clock.outside = True
        self._labels, self._said = Labels(), self._saying(trainer, pl_module)
        self.run.start(
            epochs=(epochs - trainer.current_epoch
                    if epochs and epochs > trainer.current_epoch else None),
            steps_per_epoch=steps if math.isfinite(steps) and steps >= 1 else None,
            optimizer=optimizers,
            scheduler=schedulers,
            hyperparams=hparams,
            epoch=trainer.current_epoch,
            model=pl_module,
            flight=_with_module(self.flight, pl_module),
        )
        if pl_module.automatic_optimization:
            self.run._order = "before"  # (on_before_backward)

    def _saying(self, trainer, pl_module):
        module, data = pl_module, getattr(trainer, "datamodule", None)
        classes = self.classes
        if classes is None:
            loaders = trainer.val_dataloaders
            first = loaders[0] if isinstance(loaders, (list, tuple)) and loaders else loaders
            of = (module, data, getattr(first, "dataset", None))
            classes = next((c for c in (getattr(o, "classes", None) for o in of)
                            if _are_names(c)), None)
        return _Said(self.inputs, classes, self.features, tokenizer(module, data))

    def _branch_from(self, trainer, pl_module, optimizers, schedulers):
        self.run._branches = lambda: _Branches(trainer, pl_module)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        clock = self.run._clock
        clock.split = True
        clock.after_data()
        self._batch, self._stepped = batch, False

    def on_before_backward(self, trainer, pl_module, loss):
        # With automatic optimization, the step goes out here, before the optimizer steps:
        # a spike is taken apart with the weights its step started from. The loss has
        # been divided by the batches accumulated, and scaled for mixed precision.
        if self._stepped or not pl_module.automatic_optimization:
            return
        value = loss.detach() * trainer.accumulate_grad_batches
        scaler = getattr(trainer.precision_plugin, "scaler", None)
        if scaler is not None and scaler.is_enabled():
            value = value / scaler.get_scale()
        self._step(trainer, value)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self._stepped:
            loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
            if loss is not None and pl_module.automatic_optimization:
                loss = loss * trainer.accumulate_grad_batches
            self._step(trainer, loss)
        self.run._clock.step()
        self.run._clock.before_data()

    def _step(self, trainer, loss):
        self._stepped = True
        batch, self._batch = self._batch, None
        if not self.run.step(loss=loss, batch=batch):
            trainer.should_stop = True

    def on_train_epoch_start(self, trainer, pl_module):
        self.run._clock.to("rest")

    def on_validation_start(self, trainer, pl_module):
        self.run._clock.to("data")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                dataloader_idx=0):
        if self._labels is not None:
            self._labels.add(_targets(batch))
        if self._said is not None and dataloader_idx == 0:
            self._said.add(outputs, batch)

    def on_validation_end(self, trainer, pl_module):
        self.run._clock.to("validation")
        if self._labels is not None:  # the same rows every time: counted once
            self.run._baseline, self._labels = self._labels.baseline(), None
        if self._said is not None:
            self._said.end()

    def on_train_epoch_end(self, trainer, pl_module):
        # Validation has run by now: its metrics are among the callback metrics.
        if self._said is not None:
            self._said.send(self.run)
        if not self.run.epoch(**_epoch_metrics(trainer)):
            trainer.should_stop = True

    def on_train_end(self, trainer, pl_module):
        self.run.done()

    def on_exception(self, trainer, pl_module, exception):
        self.run.done("halted" if isinstance(exception, KeyboardInterrupt) else "failed")


class _Branch(TychoCallback):
    """A branch of what if, in its own Trainer: its run, and the change it trains with."""

    def __init__(self, run, variant):
        Callback.__init__(self)
        self.run, self.variant, self.flight = run, variant, None
        self.inputs, self.classes, self.features = False, None, None
        self._batch, self._stepped, self._labels, self._said = None, True, None, None
        self.history = []

    def _branch_from(self, trainer, pl_module, optimizers, schedulers):
        # Resumed from the checkpoint by now: the change goes over what it restored.
        _set_variant(self.variant, optimizers, schedulers)

    def on_train_epoch_end(self, trainer, pl_module):
        go = self.run.epoch(**_epoch_metrics(trainer))
        self.history.append(self.run._last_metrics)
        if not go:
            trainer.should_stop = True


class _Branches:
    """The branches of a fit, from a checkpoint of it taken at the end of an epoch."""

    def __init__(self, trainer, module):
        if trainer.world_size > 1:
            raise RuntimeError("a fit on several devices or processes cannot branch")
        self.trainer, self.module = trainer, module
        self.dir = tempfile.mkdtemp(prefix="tycho-")
        try:
            self.checkpoint = os.path.join(self.dir, "branches.ckpt")
            # All of it: the optimizers, the schedulers and the loops with the module.
            trainer.save_checkpoint(self.checkpoint, weights_only=False)
        except BaseException:
            shutil.rmtree(self.dir, ignore_errors=True)
            raise

    def train(self, branch, variant, seed, epochs, at, steps_per_epoch):
        t = self.trainer
        callback = _Branch(branch, variant)
        device = t.strategy.root_device
        options = dict(
            accelerator={"cuda": "gpu"}.get(device.type, device.type),
            devices=[device.index] if device.type == "cuda" and device.index is not None else 1,
            precision=t.precision,
            max_epochs=at + 1 + epochs,
            gradient_clip_val=t.gradient_clip_val,
            gradient_clip_algorithm=t.gradient_clip_algorithm,
            accumulate_grad_batches=t.accumulate_grad_batches,
            limit_train_batches=t.limit_train_batches,
            limit_val_batches=t.limit_val_batches,
            val_check_interval=t.val_check_interval,
            check_val_every_n_epoch=t.check_val_every_n_epoch,
            num_sanity_val_steps=0,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[callback],
        )
        # The copy, not the module: a fit moves its module to the CPU when it ends.
        module = copy.deepcopy(self.module)
        loggers = [logging.getLogger(n) for n in _LOGGERS]
        levels = [lg.level for lg in loggers]
        try:
            for lg in loggers:
                lg.setLevel(logging.WARNING)
            with warnings.catch_warnings():
                # The fit has shown them already (its callbacks missing from the branch's
                # Trainer, the loading of the checkpoint...).
                warnings.simplefilter("ignore")
                trainer = Trainer(**{k: v for k, v in options.items() if v is not None})
                seed_all(seed)  # a treatment and its placebo: the same batches, in order
                trainer.fit(module, t.train_dataloader, t.val_dataloaders,
                            ckpt_path=self.checkpoint)
        finally:
            for lg, level in zip(loggers, levels):
                lg.setLevel(level)
        if not branch._done:
            branch.done()
        return callback.history

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _with_module(flight, module):
    """`flight=`, with the module as the model that takes the spikes apart, unless it
    names another."""
    if isinstance(flight, dict) and flight.get("loss") is not None and flight.get("model") is None:
        return dict(flight, model=module)
    return flight


class _Said:
    """What `validation_step` returned of the last validation: the predictions of its rows."""

    KINDS = {"logits": "logits", "probs": "probs", "probabilities": "probs", "preds": "values",
             "predictions": "values"}
    MOST = 20_000_000

    def __init__(self, inputs=False, classes=None, features=None, tokenizer=None):
        self.off, self.kind, self.last = False, None, None
        self.parts, self.size = [], 0
        self.inputs, self.classes, self.features = inputs, classes, features
        self.tokenizer, self.kept, self.positions = tokenizer, Kept(), None

    def add(self, outputs, batch):
        if self.off or not isinstance(outputs, dict):
            return
        key = next((k for k in self.KINDS if hasattr(outputs.get(k), "detach")), None)
        y = next((outputs[k] for k in ("labels", "label", "targets", "target", "y")
                  if hasattr(outputs.get(k), "detach")), None)
        returned = y is not None
        y = y if returned else _targets(batch)
        if key is None or not hasattr(y, "detach"):
            return
        said, y = outputs[key].detach(), y.detach()
        if said.ndim > 2 and said.is_floating_point() and self.KINDS[key] != "values":
            self._add_positions(said, y, self.KINDS[key], returned)
            return
        self.size += said.numel()
        # An answer for each row, and as many as fit in the memory without weighing on it. The
        # classes predicted say too little: their probabilities are what is looked at.
        if (said.ndim > 2 or y.ndim > 2 or not said.is_floating_point() or len(said) != len(y)
                or self.size > self.MOST):
            self.off, self.parts = True, []
            return
        self.kind = self.KINDS[key]
        self.parts.append((said.float().cpu(), y.cpu()))
        if outputs.get("inputs") is not None:
            self.kept.add(outputs["inputs"], len(y))
        elif self.inputs:
            self.kept.add(lambda: of_batch(batch, self.tokenizer), len(y))

    def _add_positions(self, said, y, kind, returned):
        """An answer for each pixel or token: counted now, and some kept."""
        # The labels of a language model may be its own inputs, a token behind its answers: those
        # of texts are only taken when they are returned with them.
        try:
            self.positions = self.positions or Positions(kind)
            if (said.ndim == 3 and not returned) or not self.positions.add(said, y):
                self.off, self.positions = True, None
        except (ValueError, TypeError, RuntimeError):  # of something else
            self.off, self.positions = True, None

    def end(self):
        self.last, self.parts, self.size = self.positions or self.parts, [], 0
        self.positions = None
        self.kept.end()

    def send(self, run):
        parts, self.last = self.last, None
        if self.off or not parts:
            return
        if isinstance(parts, Positions):
            classes = self.classes
            if classes is not None and len(classes) != parts.k:
                classes = None
            self._send(run, parts, classes=classes)
            return
        import torch

        labels = torch.cat([y for _, y in parts])
        given = {self.kind: torch.cat([said for said, _ in parts])}
        if self.kind != "values" and _fits(self.classes, given[self.kind]):
            given["classes"] = self.classes
        self._send(run, labels, inputs=self.kept.rows, features=self.features, **given)

    def _send(self, run, labels, **given):
        try:
            run.predictions(labels, **given)
        except (ValueError, TypeError, RuntimeError) as error:
            self.off = True
            warnings.warn("Tycho: the predictions of validation_step are not sent: %s" % error,
                          RuntimeWarning, stacklevel=2)


def _are_names(classes):
    return (isinstance(classes, (list, tuple, dict)) and len(classes) > 0
            and all(isinstance(c, str)
                    for c in (classes.values() if isinstance(classes, dict) else classes)))


def _fits(classes, said):
    """Names for each class: those found by themselves may be of something else."""
    columns = said.shape[1] if said.ndim > 1 else 1
    return classes is not None and len(classes) == max(columns, 2)


def _targets(batch):
    """The labels of a batch, an empty list when it does not say which they are."""
    if isinstance(batch, dict):
        return next((batch[k] for k in ("labels", "label", "targets", "target", "y")
                     if hasattr(batch.get(k), "shape")), [])
    if isinstance(batch, (list, tuple)) and len(batch) == 2 and hasattr(batch[1], "shape"):
        return batch[1]
    return []


def _schedulers(trainer):
    return [c.scheduler for c in getattr(trainer, "lr_scheduler_configs", None) or []]


def _epoch_metrics(trainer):
    metrics = {}
    for k, v in trainer.callback_metrics.items():
        if k.endswith("_step"):
            continue
        if k.endswith("_epoch"):
            k = k[: -len("_epoch")]
        metrics[k] = v
    return _numbers(metrics)
