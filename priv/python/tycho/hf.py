"""Tycho for the Hugging Face Trainer: a callback.

    from tycho.hf import TychoCallback

    trainer = Trainer(model=model, args=args, ..., callbacks=[TychoCallback("bert", path="runs/bert.tycho")])

The training loss as the Trainer logs it (every `logging_steps`), the evaluation
metrics at the end of each epoch (`eval_loss` becomes `validation_loss`), the main
arguments as hyperparameters. Stop ends the training; Pause waits; the learning rate can
be changed (the scheduler goes on from the new one). The options are those of
`tycho.Run`.

It also tells where the time goes, what gradient each layer gets and how much it changes,
and, of a Trainer with `compute_metrics`, the predictions of the evaluation, one answer for
each row, as `Run.predictions` sends them: for the confusion matrix, the calibration and the
other widgets that look at predictions, and to say whether the accuracy is better than that of
always giving the most common class.

With `TychoCallback(..., inputs=True)` the rows themselves go with them, once: the texts of the
evaluation dataset (its column of text, or its tokens read back by the tokenizer of the Trainer or
of its collator) or its images (`pixel_values`), so that a click in those widgets shows what the
model got wrong. The recording, and a report made of it, then hold those rows: about 2000 of them.

Tycho can ask the training what if (the What if widget, a breakpoint of
Tycho.Diagnosis): at the end of an epoch, each branch is a Trainer of its own (of the
training's class, with its arguments, datasets, collator and metrics), on a copy of the
model, resumed from a checkpoint of the training taken there (the weights, the optimizer,
the scheduler, the trainer's state), with the branch's seed as `args.seed`, and none of
the training's other callbacks; the schedule is the training's own, unless a branch
trains past the training's end: then as if it had been planned to the branch's end.
The training goes on afterwards as it was. A Trainer given an optimizer of its own
(`optimizers=`) cannot branch. The Trainer gives its callbacks neither the loss of each
step nor its batch: the flight recorder of `Run.start` is not offered here.
"""

import copy
import dataclasses
import functools
import inspect
import math
import os
import shutil
import tempfile
import warnings
import zlib

from transformers import PrinterCallback, ProgressCallback, Trainer, TrainerCallback

from .labels import Labels
from .rows import asked, light, of_items, tokenizer
from .run import Run, _numbers, _set_variant

__all__ = ["TychoCallback"]

_SKIP = ("runtime", "samples_per_second", "steps_per_second", "epoch")


class TychoCallback(TrainerCallback):
    def __init__(self, name, inputs=False, **options):
        self.inputs = asked(inputs)
        self.run = Run(name, **options)
        self._epoch_ended = False
        self._restore = None
        self._said = None

    def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None,
                       **kwargs):
        epochs, steps = _plan(args, state)
        at = _resumed(args, state, steps)
        trainer = _trainer()
        if trainer is not None:
            self.run._branches = lambda: _Branches(trainer)
            self._listen(trainer)
        self.run.start(
            epochs=epochs - at if epochs and epochs > at else None,
            steps_per_epoch=steps,
            epoch=at,
            step=state.global_step or None,
            optimizer=optimizer,
            scheduler=lr_scheduler,
            hyperparams={
                "learning_rate": args.learning_rate,
                "batch_size": args.per_device_train_batch_size,
                "epochs": args.num_train_epochs,
                "weight_decay": args.weight_decay,
                "optimizer": str(getattr(args.optim, "value", args.optim)),
                "scheduler": str(getattr(args.lr_scheduler_type, "value", args.lr_scheduler_type)),
                "seed": args.seed,
            },
            model=model,
        )

    def _listen(self, trainer):
        # The predictions of the evaluation only go through compute_metrics.
        measure = trainer.compute_metrics
        if measure is None:
            return
        said = self._said = _Said(trainer.model, _Dataset(trainer) if self.inputs else None)

        @functools.wraps(measure)
        def measured(prediction, *args, **kwargs):
            said.add(prediction, self.run)
            return measure(prediction, *args, **kwargs)

        trainer.compute_metrics = measured
        self._restore = functools.partial(setattr, trainer, "compute_metrics", measure)

    def on_step_begin(self, args, state, control, **kwargs):
        self.run._clock.split = True
        self.run._clock.after_data()

    def on_step_end(self, args, state, control, **kwargs):
        if not self.run.step():
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        # The training loss of the last logging_steps (not the final summary, train_loss).
        if "loss" in logs:
            self.run.log(loss=logs["loss"])

    def on_epoch_end(self, args, state, control, **kwargs):
        # Its evaluation, if any, comes after this: the epoch goes out with it.
        self.run._clock.to("rest")
        self._epoch_ended = True

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if self.run._done:  # an evaluation of its own, after the training
            return
        self.run._clock.to("validation")
        metrics = _numbers({k: v for k, v in (metrics or {}).items() if not k.endswith(_SKIP)})
        if self._epoch_ended:
            self._end_epoch(metrics)
        else:
            self.run.log(**metrics)

    def on_epoch_begin(self, args, state, control, **kwargs):
        if self._epoch_ended:
            self._end_epoch({})
        self.run._clock.to("rest")

    def on_train_end(self, args, state, control, **kwargs):
        if self._epoch_ended:
            self._end_epoch({})
        self.run.done()
        if self._restore is not None:
            self._restore()
            self._restore = None

    def _end_epoch(self, metrics):
        # Stopped here, the next on_step_end stops the Trainer.
        self._epoch_ended = False
        if self._said is not None:
            self._said.send(self.run)
        self.run.epoch(**metrics)
        if self._said is not None:
            self._said.last = None  # its branches are evaluated with the same compute_metrics


class _Said:
    """The predictions and the labels of the last evaluation of the epoch, as `compute_metrics`
    got them."""

    def __init__(self, model, dataset=None):
        self.off, self.rows, self.last, self.dataset = False, None, None, dataset
        config = getattr(model, "config", None)
        self.problem = getattr(config, "problem_type", None)
        names = getattr(config, "id2label", None) or {}
        named = any(str(v) != "LABEL_%s" % k for k, v in names.items())
        self.classes = [names[k] for k in sorted(names)] if named else None
        # An answer for each token. The labels of a language model, which have the same shape, are
        # a token behind its answers.
        self.tokens = type(getattr(model, "module", model)).__name__.endswith(
            "ForTokenClassification")

    def add(self, prediction, run):
        said, labels = getattr(prediction, "predictions", None), getattr(prediction, "label_ids", None)
        if not hasattr(labels, "shape"):
            return
        # The rows of the first evaluation: another (of a second dataset, of a test) is not of
        # the training's epochs.
        rows = (tuple(labels.shape), zlib.crc32(labels.tobytes()) if hasattr(labels, "tobytes") else 0)
        if self.rows is None:
            self.rows = rows
            run._baseline = Labels(labels).baseline()
        if self.off or rows != self.rows:
            return
        if isinstance(said, (tuple, list)):  # with the hidden states, or the attention
            said = said[0] if len(said) > 0 else None
        shape = getattr(said, "shape", ())
        if getattr(getattr(said, "dtype", None), "kind", "") != "f" or (
                len(shape) not in (1, 2) and not (self.tokens and len(shape) == 3)):
            self.off = True  # classes already, or a vocabulary
            return
        self.last = (labels, said)

    def send(self, run):
        last, self.last = self.last, None
        if last is None or self.off:
            return
        labels, said = last
        one = len(said.shape) == 1 or said.shape[1] == 1
        if len(said.shape) == 3:
            given = {"logits": said, "classes": self.classes}
        elif not one and labels.shape == said.shape and self._several(labels):
            given = {"logits": said, "classes": self.classes, "task": "labels"}
        elif one and (self.problem == "regression" or labels.dtype.kind == "f"):
            given = {"values": said}
        elif self.problem in (None, "single_label_classification") and not one:
            given = {"logits": said, "classes": self.classes}
        else:
            self.off = True
            return
        if self.dataset is not None and len(said.shape) < 3:
            given["inputs"] = functools.partial(self.dataset.rows, labels)
        try:
            run.predictions(labels, **given)
        except (ValueError, TypeError) as error:
            self.off = True
            warnings.warn("Tycho: the predictions of the evaluation are not sent: %s" % error,
                          RuntimeWarning, stacklevel=2)

    def _several(self, labels):
        """Whether they are several labels a row: as the models of transformers take them when
        the configuration does not say."""
        if self.problem is None:
            return labels.dtype.kind == "f" and bool(((labels == 0) | (labels == 1)).all())
        return self.problem == "multi_label_classification"


class _Dataset:
    """The rows of the evaluation dataset, as the evaluation goes through them."""

    def __init__(self, trainer):
        self.trainer, self.over = trainer, False

    def rows(self, labels, rows):
        """These rows, or None; asked once."""
        if self.over:
            return None
        self.over = True
        found, why = None, None
        try:
            found, why = self._rows(labels, rows)
        except Exception as error:  # the dataset is not ours: any error of its own
            why = "%s: %s" % (type(error).__name__, error)
        if found is None:
            warnings.warn("Tycho: the rows of the evaluation are not sent: %s" % why,
                          RuntimeWarning, stacklevel=2)
        return found

    def _rows(self, labels, rows):
        t = self.trainer
        data = t.eval_dataset
        if isinstance(data, dict):  # several of them: the predictions are those of the first
            data = next(iter(data.values()), None)
        if not hasattr(data, "__getitem__") or not hasattr(data, "__len__"):
            return None, "the dataset cannot be asked for one row"
        if len(data) != len(labels):
            return None, "%d rows in the dataset, for %d labels" % (len(data), len(labels))
        if not hasattr(data[rows[0]], "keys"):
            return None, "the rows of the dataset are not dicts"
        items = [light(data[i]) for i in rows]
        # An evaluation in another order (by length) would show each answer with another row.
        key = next((k for k in list(t.label_names or []) + ["labels", "label", "label_ids"]
                    if k in items[0]), None)
        if key is None:
            return None, "the rows of the dataset do not say their label"
        if any(not _same(item[key], labels[i]) for item, i in zip(items, rows)):
            return None, "the evaluation goes through the dataset in another order"
        # `Trainer.tokenizer` before transformers 4.46, a warning after it.
        makers = [getattr(t, "processing_class", None)
                  if hasattr(type(t), "processing_class") or "processing_class" in vars(t)
                  else getattr(t, "tokenizer", None), t.data_collator]
        return of_items(items, tokenizer(*makers))


def _same(a, b):
    a, b = (v.tolist() if hasattr(v, "tolist") else v for v in (a, b))
    return a == b or (isinstance(a, float) and isinstance(b, float)
                      and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7))


class _Branch(TychoCallback):
    """A branch of what if, in its own Trainer: its run, the change it trains with, and
    how many epochs it trains from the end of epoch `at`."""

    def __init__(self, run, variant, at, epochs):
        self.run, self.variant, self.at, self.epochs = run, variant, at, epochs
        self._epoch_ended = False
        self._restore = None
        self._said = None
        self.ended = 0
        self.history = []

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        # Resumed from the checkpoint by now: the change goes over what it restored.
        schedulers = [lr_scheduler] if hasattr(lr_scheduler, "base_lrs") else []
        _set_variant(self.variant, [optimizer] if optimizer is not None else [], schedulers)
        _, steps = _plan(args, state)
        self.run.start(epochs=self.epochs, steps_per_epoch=steps, optimizer=optimizer,
                       scheduler=lr_scheduler, epoch=self.at + 1)

    def on_epoch_end(self, args, state, control, **kwargs):
        super().on_epoch_end(args, state, control, **kwargs)
        self.ended += 1
        if self.ended >= self.epochs:
            control.should_training_stop = True  # after its evaluation

    def _end_epoch(self, metrics):
        self._epoch_ended = False
        self.run.epoch(**metrics)
        self.history.append(self.run._last_metrics)


class _Branches:
    """The branches of a training, from a checkpoint of it taken at the end of an epoch:
    what `Trainer.train(resume_from_checkpoint=)` goes on from."""

    def __init__(self, trainer):
        from transformers.trainer import OPTIMIZER_NAME, SCHEDULER_NAME, TRAINER_STATE_NAME

        if trainer.args.world_size > 1:
            raise RuntimeError("a training on several devices or processes cannot branch")
        optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        try:
            made, _ = Trainer.get_optimizer_cls_and_kwargs(trainer.args, trainer.model)
        except TypeError:  # before transformers 4.46
            made, _ = Trainer.get_optimizer_cls_and_kwargs(trainer.args)
        if type(optimizer) is not made:
            raise RuntimeError("a Trainer given an optimizer of its own (optimizers=) cannot "
                               "branch: its branches would make theirs from the arguments")
        self.trainer = trainer
        self.dir = tempfile.mkdtemp(prefix="tycho-")
        try:
            self.checkpoint = os.path.join(self.dir, "checkpoint")
            # No RNG state: each branch is seeded with its own seed.
            trainer.save_model(self.checkpoint, _internal_call=True)
            import torch

            torch.save(trainer.optimizer.state_dict(),
                       os.path.join(self.checkpoint, OPTIMIZER_NAME))
            torch.save(trainer.lr_scheduler.state_dict(),
                       os.path.join(self.checkpoint, SCHEDULER_NAME))
            trainer.state.save_to_json(os.path.join(self.checkpoint, TRAINER_STATE_NAME))
        except BaseException:
            shutil.rmtree(self.dir, ignore_errors=True)
            raise

    def train(self, branch, variant, seed, epochs, at, steps_per_epoch):
        t = self.trainer
        # The schedule is made for max_steps: the training's own, unless the branch
        # goes past it.
        _, per_epoch = _plan(t.args, t.state)
        end = t.state.global_step + epochs * (per_epoch or 1)
        args = dataclasses.replace(
            t.args,
            output_dir=os.path.join(self.dir, "branch"),
            max_steps=max(t.state.max_steps, end),
            seed=seed,
            save_strategy="no",
            load_best_model_at_end=False,
            push_to_hub=False,
            report_to=[],
            disable_tqdm=True,
        )
        callback = _Branch(branch, variant, at, epochs)
        given = dict(
            model=copy.deepcopy(t.model),
            args=args,
            data_collator=t.data_collator,
            train_dataset=t.train_dataset,
            eval_dataset=t.eval_dataset,
            compute_metrics=t.compute_metrics,
            preprocess_logits_for_metrics=t.preprocess_logits_for_metrics,
            callbacks=[callback],
        )
        if "processing_class" in inspect.signature(type(t).__init__).parameters:
            given["processing_class"] = t.processing_class
        else:  # before transformers 4.46
            given["tokenizer"] = t.tokenizer
        try:
            with warnings.catch_warnings():
                # The training has shown them already (the loading of the checkpoint...).
                warnings.simplefilter("ignore")
                trainer = type(t)(**given)
                for printer in (PrinterCallback, ProgressCallback):
                    trainer.remove_callback(printer)
                trainer.train(resume_from_checkpoint=self.checkpoint)
        except BaseException as error:
            branch.done("halted" if isinstance(error, KeyboardInterrupt) else "failed")
            raise
        branch.done()
        return callback.history

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def _plan(args, state):
    """The epochs of a training and its optimizer steps per epoch, as the Trainer
    planned them (from `num_train_epochs`, or from `max_steps`)."""
    epochs = state.num_train_epochs or (
        math.ceil(args.num_train_epochs) if args.num_train_epochs else None)
    steps = None
    if epochs and state.max_steps and state.max_steps > 0:
        steps = math.ceil(state.max_steps / epochs)
    return epochs, steps


def _resumed(args, state, steps):
    """The epoch it starts from: 0, or that of the checkpoint it was resumed from, which may
    be of a step in the middle of one."""
    if steps and args.max_steps <= 0 and float(args.num_train_epochs).is_integer():
        return state.global_step // steps  # as the Trainer does
    return int(state.epoch or 0)  # its last epoch is not whole: the steps say less


def _trainer():
    """The Trainer calling its callbacks: they are not given it."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            found = frame.f_locals.get("self")
            if isinstance(found, Trainer):
                return found
            frame = frame.f_back
        return None
    finally:
        del frame
