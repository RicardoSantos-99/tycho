# Can I watch a PyTorch training here?

Most neural networks are trained in Python. Tycho's widgets do not care where the
events come from: a training in PyTorch, Lightning or the Hugging Face Trainer sends them
through a small Python package, and every widget that draws metrics draws it, with
Pause, Stop and the learning rate going back.

The package is `tycho`, in this library's `priv/python`. It is pure Python (3.9 or
later) and depends on nothing; the callbacks import Lightning or `transformers` only
when used.

## Inside Livebook

Livebook runs Python cells with [Pythonx](https://hexdocs.pm/pythonx), in the same
operating system process as Elixir. Add `{:pythonx, "~> 0.4.12"}` to the setup and the
Python packages to its `pyproject.toml` cell, then:

```elixir
tv = Tycho.Python.listen()
Tycho.Kino.Progress.new(run: "adam")
```

`listen/1` starts the process that receives the events and puts `priv/python` on
Python's `sys.path`, so `import tycho` needs no install. Python cells see Elixir's
variables, `tv` included:

```python
import torch, tycho

run = tycho.Run("adam", pid=tv, hyperparams={"lr": 1e-3})
run.start(epochs=30, steps_per_epoch=len(loader), optimizer=optimizer, model=model)
for epoch in range(30):
    for x, y in run.data(loader):
        loss = torch.nn.functional.mse_loss(model(x), y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if not run.step(loss=loss):      # False once Stop is pressed
            break
    if not run.epoch(validation_loss=evaluate(model)):   # and so is this
        break
run.done()
```

* `run.step(loss=...)` after each batch: every `every` steps (default 10) a step event
  with the mean loss of those steps; other keyword arguments are metrics too, averaged
  the same way. Each is one number: a loss of each example (`reduction="none"`) is
  refused, rather than drawn as nothing.
* `run.data(loader)` and `model=model` are optional: they say where the time goes and what
  each layer gets (below).
* `run.epoch(...)` after each epoch, with its metrics. `val_loss`, `eval_loss`,
  `val/acc` are named as Tycho names them (`validation_loss`,
  `validation_accuracy`); without `loss`, the mean of the epoch's steps.
* `tycho.Run(..., modes={"regret": "min"})` says which way a metric of yours is better,
  when its name does not.
* `run.done()` at the end; `with tycho.Run(...) as run:` does it, as `failed` when
  the block raises.

Each event goes to Elixir with Pythonx's `send_tagged_object`, as the bytes of
Tycho's recording format, and comes out as a Tycho event: a recording
(`Tycho.record/2`), the terminal, the runs table, the report and the diagnosis take
it like any other.

## The time, the layers, the most common class

```elixir
Tycho.Kino.Performance.new(run: "adam")
Tycho.Kino.GradientFlow.new(run: "adam")
Tycho.Kino.Histograms.new(run: "adam")
Tycho.Kino.Health.new(run: "adam")
```

* **The time.** `run.step` times the steps. `for batch in run.data(loader)` also times the
  wait for each batch, so that `Tycho.Kino.Performance` tells a slow loader from a slow
  model (more `num_workers`, or a faster model?); without it, the two are one number. A GPU
  works behind Python: a wait for a batch counts as waiting for data only when the device had
  nothing left to do. What an epoch spends after its last step (the validation) is apart, and
  so is the first step, which compiles or warms up. The memory is the peak of the epoch on
  CUDA, what PyTorch holds on an Apple GPU, and the peak of the process on a CPU.
* **The first NaN.** With `model=` too: by the time a loss is NaN, the weights are, and nothing
  tells what broke. `Tycho.Health` says the step of the first one and where it was: in the
  gradient, with a loss that was still a number (float16 without a `GradScaler`, a square root or
  a norm of 0), or in the loss itself (a wrong number in that batch, a logarithm of 0).
  `torch.autograd.set_detect_anomaly(True)` then names the operation. The Trainer of Hugging
  Face leaves the NaN out of the loss it logs, and it is told all the same.
* **The layers.** `run.start(model=model)` has each epoch say, for every layer with weights,
  the norm of its gradient (as the optimizer takes it: after the clipping, and without the
  scale of mixed precision) and how much its weights changed over their size.
  `Tycho.Kino.GradientFlow` draws them, `Tycho.Kino.Histograms` how the weights and the
  gradients of each layer are distributed, from epoch to epoch, and `Tycho.Health` warns of gradients that vanish or
  explode, layers that stopped changing, steps too large and weights that are NaN. A layer
  with `requires_grad=False` is shown as frozen. The gradients are read at the first step of
  an epoch and every `every` steps: on an Apple GPU, a step of a ResNet-18 went from 39.0 to
  39.5 ms, and one of a network of a few small layers from 2.13 to 2.20 ms. It needs PyTorch 2.0, and the training is the same to
  the last bit with it and without it. Of a GAN, give a list of the optimizers:
  `optimizer=[opt_g, opt_d]`, with `model=torch.nn.ModuleDict({"g": g, "d": d})`.
* **The most common class.** With `run.start(validation_labels=y_val)` and a
  `validation_accuracy` in `run.epoch`, `Tycho.Health` says when a classifier is hardly
  better than always giving the most common class: 95% right means little when 95% of the
  rows are of one class. Class indices, one-hot rows and masks do; -100 is left out, as
  PyTorch's losses do.
* **A few rows that explain a rise.** `run.epoch(validation_loss=losses)` takes the loss of
  each row too (`reduction="none"`, 50 rows or more): their mean is drawn, and Health tells
  overfitting from a mean that a few rows pull up.

The callbacks of Lightning and the Hugging Face Trainer do all but the last by themselves,
from the model, the loader and the validation they are given. Lightning's reads the labels of
validation batches that are `(inputs, labels)` or a dict with `labels`; the Trainer's, those
that `compute_metrics` gets.

## Which learning rate?

```python
result = tycho.find_lr(model, optimizer, lambda batch: loss_fn(model(batch[0]), batch[1]), loader)
print(result)            # Suggested learning rate: 8.9e-03, a tenth of the rate of the lowest loss. ...
result.save("lr.html")   # the chart; Jupyter and Colab show it by themselves
```

The [range test](learning_rate_and_optimizers.md): a hundred steps with the learning rate
growing from `low=1e-6` to `high=10`. The function takes a batch and returns its loss, moving it
to the GPU included. `result.suggestion` is the rate; when `result.clear` is false it is chance
(more `steps=` tell more), and when `result.lowest_at_end` is true it may diverge.

The model, the optimizer and the random generators are put back as they were: the training after
it is the one there would have been. It starts from the weights the model has, so it also
answers for a fine-tuning. Groups of parameters keep the proportion between their rates, and with
several processes (DDP) all of them call it. In Livebook, `pid=` draws it as it runs in
`Tycho.Kino.LRFinder`.

## Pause, Stop, the learning rate

The buttons of `Tycho.Kino.Progress`, or `Tycho.Control` from code, reach the
Python run:

* **Pause**: `run.step` waits until Resume.
* **Stop**: `run.step` and `run.epoch` return `False`; both loops break, that of the batches and
  that of the epochs, and `run.done()` ends the run as `halted`.
* **The learning rate** (the slider, ÷2 and ×2, `Tycho.Control.change/2`): the
  optimizer given to `start` (anything with `param_groups`, as every `torch.optim`
  optimizer) takes the new rate in its first group; the other groups keep their
  proportion to it (a lower rate for a pretrained backbone stays lower). A scheduler
  given to `start` (`scheduler=`) has its base rates scaled too, so the schedule goes
  on from the new rate instead of overwriting it at its next step.
* **Checkpoint**: the bridge keeps none itself; give `on_checkpoint=` to the `Run` (a
  function of the reason) to save one your way.
* **Breakpoints**: at the end of each epoch, `run.epoch` waits until Tycho has
  decided on it, as an Axon training does: a finding that `Tycho.Diagnosis.act/2`
  (or `Tycho.Kino.Diagnosis` with `on:`) answers with `:break` pauses the training
  *at the end of that epoch*, before the next one starts; a loss spike (below), right
  after its step. Without a decision to make, the wait is the time Elixir takes to read
  the event: a few milliseconds.

`Tycho.Python` writes these into the Python run while it trains (Python takes them
at its next step, or at the end of the epoch). In a training that holds Python's lock
for long (one huge step), they wait for it. Through a recording (`path=` alone, below),
the training waits for its follower in the same way: `Tycho.Remote.tail/2` answers
each decision in the control file, after the requests it made, so a breakpoint is as
exact as through Pythonx; the wait is a poll of the tail (250 ms by default). A
training that no follower answers does not wait, and one whose follower goes away
waits 10 seconds once, then no more.

## Lightning and the Hugging Face Trainer

```python
from tycho.lightning import TychoCallback

trainer = L.Trainer(max_epochs=10, callbacks=[TychoCallback("mlp", pid=tv)])
```

The loss that `training_step` returns (of the batch, not divided by the batches
accumulated), the metrics logged by the end of each epoch (`self.log("val_loss", ...)`;
`_step` variants are left out, `_epoch` ones lose the suffix), the hyperparameters of
`save_hyperparameters()`. Stop sets `trainer.should_stop`; the first optimizer and its
schedulers take a new learning rate. `flight=` is the flight recorder (below), with the
module's `forward` as the model: `TychoCallback("mlp", pid=tv, flight={"loss":
F.cross_entropy})` takes the spikes apart with the weights their step started from (with
manual optimization, those it left).

```python
from tycho.hf import TychoCallback

trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                  callbacks=[TychoCallback("bert", pid=tv)])
```

The training loss as the Trainer logs it (every `logging_steps`), the evaluation at the
end of each epoch (`eval_loss` becomes `validation_loss`), the main arguments as
hyperparameters. Stop sets `control.should_training_stop`; a new learning rate scales
the scheduler's base rates, so the warmup and decay go on from it.

The options of both are those of `tycho.Run` (`pid=` or `path=`, `every=`,
`hyperparams=`...). The Hugging Face Trainer gives its callbacks neither the loss of
each step nor its batch: the flight recorder is not offered for it.

Both trainings can be asked what if (below) from the widget or a breakpoint, with
nothing more to give: at the end of an epoch, each branch is a trainer of its own,
resumed from a checkpoint of the training taken there, which is how Lightning and the
Hugging Face Trainer go on from where a training was. The checkpoint holds the weights,
the optimizer, the schedulers and the trainer's own state (its epoch, its step); each
branch trains a copy of the model with the training's precision, device, gradient
clipping and accumulation, and none of its other callbacks or loggers (a
`ModelCheckpoint` does not save the branches). A Hugging Face branch is a Trainer of
the training's class, with its arguments, datasets, collator and metrics, and the
branch's seed as `args.seed`; its schedule is the training's, unless it trains past the
training's last epoch: then as if the training had been planned to the branch's end.
The cost: the checkpoint on disk, a copy of the model, and a trainer started for each
branch. One device only; a Hugging Face Trainer given an optimizer of its own
(`optimizers=`) cannot branch.

## With no notebook

The package brings a command, `tycho`, that reads the recordings a training writes (`path=`,
next section):

```bash
tycho watch runs                 # follow the training in the browser, as it trains
tycho report runs/big.tycho      # its report, in one HTML file
tycho diagnose runs/big.tycho    # what was found in it, as text
tycho runs runs                  # the trainings recorded in a folder
```

`watch` opens a page at `http://localhost:4040` with the widgets of a report: the curves, the
alerts, where the time goes, the layers, and what the predictions tell. It goes on with the
training, keeps the reader where they were, and has Pause, Stop and, when `run.start` was given the
`optimizer=`, its learning rate, to be halved or doubled from the next step on. Of a folder it shows the
newest training. On a GPU server, it is seen from a laptop through a tunnel:
`ssh -L 4040:localhost:4040 gpu-box`.

What reads a recording is written in Elixir, so [Elixir](https://elixir-lang.org/install.html)
has to be installed where the command runs (not where it trains: the package itself needs
nothing). The first time, it fetches this library from Hex and compiles it, which takes about a
minute.

## Outside Livebook

On a GPU server or a cluster, the run writes a recording instead:

```python
run = tycho.Run("big", path="/shared/runs/big.tycho")
```

Install the package there, from PyPI (it is imported as `tycho`):

```bash
pip install tycho-ml
```

A training that goes on from a checkpoint, in another process and maybe another day, says
from which epoch (counted from 0), in the same file and under the same name: both are then
one run, in the table, the report and the diagnosis. The callbacks of Lightning and the
Hugging Face Trainer say it by themselves.

```python
run = tycho.Run("big", path="/shared/runs/big.tycho")
run.start(epoch=saved["epoch"] + 1, epochs=10, steps_per_epoch=len(loader), optimizer=optimizer)
```

From a checkpoint in the middle of an epoch, `step=` says how many steps had been done:
the steps of that epoch until there are kept too.

In a distributed training (`torchrun`, Lightning or the Hugging Face Trainer on several
devices), give every process its `Run`, with the same `path`: the first one writes, and the
loss recorded is its own. The first one also reads Pause, Stop and the learning rate, and
shares them through the store of `torch.distributed`; every process applies each at the
same step, the next one (at the end of an epoch, there). A Stop that ended one process
while the others waited for it in their next all-reduce would leave the training hanging,
and a learning rate changed some steps apart would leave their weights apart. Reading the
store costs the other processes about 50 microseconds a step (four processes on one
machine). With gradient accumulation, call `run.step` once per optimizer step (the
Lightning callback knows its accumulation). If the file cannot be written any more (a full
disk), the recording ends with a warning and the training goes on.

The notebook follows the recording as it grows, as any recording
(`guides/training_elsewhere.md`):

```elixir
Tycho.Kino.Progress.new(run: "big")
Tycho.Remote.tail("/shared/runs/big.tycho")
```

Pause, Stop and the learning rate go back through `/shared/runs/big.tycho.control`,
which the Python run reads every quarter of a second; so do the decisions the training
waits for at the end of an epoch (breakpoints, above). Afterwards the recording is a run
like any other: `Tycho.Kino.Runs`, `Tycho.Report.write/3`, `Tycho.diagnose/2`.
Both `path=` and `pid=` can be given.

## The predictions: what it gets wrong, and where

The widgets that look at predictions need no model here: `run.predictions` sends the answers
to the validation rows, before the end of each epoch.

```python
for epoch in range(epochs):
    ...                                 # the epoch's steps
    with torch.no_grad():
        logits = model(x_val)
    run.predictions(y_val, logits=logits, inputs=x_val, classes=["cat", "dog", "bird"])
    run.epoch(validation_loss=val_loss)
```

```elixir
Tycho.Kino.Confusion.new(run: "resnet")
Tycho.Kino.Calibration.new(run: "resnet")
Tycho.Kino.Examples.new(run: "resnet")
```

* **Classes**: `logits=` or `probs=`, a column for each class or the one of a sigmoid. They
  feed `Tycho.Kino.Confusion`, `Tycho.Kino.Calibration`, `Tycho.Kino.Slices`,
  `Tycho.Kino.Examples` and, of two classes, `Tycho.Kino.Threshold` (a third one is asked for
  with `class:`). The accuracy on all the rows is the epoch's `validation_accuracy`, unless
  `run.epoch` is given one.
* **Several labels a row** (the genres of a film): `labels` has a column of 0 and 1 for each, and
  `logits=` (or `probs=`) the one of its sigmoid. They feed `Tycho.Kino.Labels`, and the epoch
  gets the `validation_f1` of all the answers together (scikit-learn's `average="micro"`) and the
  `validation_average_precision`, the mean of the labels that some rows have (`"macro"`). When
  every row happens to have just one label, `task="labels"` says what they are.
* **Numbers**: `values=` what the model predicts, and the targets in place of the labels, both
  in the unit to be read (undo the scaling first). They feed `Tycho.Kino.Regression` and
  `Tycho.Kino.Slices`.
* **An answer for each position**, of a segmentation or a tagger: `logits=` (or `probs=`) of
  shape `(n, classes, h, w)` or `(n, tokens, classes)`, and `labels` the class of each, as
  `cross_entropy` takes them. Those below 0, or 255 (`ignore_index`), are left out. The
  `validation_accuracy` and, of masks, the `validation_iou` (the overlap, averaged over the
  classes) are of all of them. Some thousands are sent, each as a row, without the pictures:
  more when a class is rare. For 40 masks of 256 x 256 and 21 classes that took 0.6 s on the CPU.
* **The copies of an autoencoder**, trained to find rows that are not like the others, go with
  `run.copies`, [below](#rows-that-are-not-like-the-others).
* **The rows themselves**, `inputs=`: with them, a click on a cell of the confusion matrix
  shows its rows, and Slices searches for where the model fails ("the errors concentrate where
  age ≥ 63"). Rows of numbers, with the names of the columns in `features=` (a table of
  pandas has them), images, or a list of texts. They are sent once, and take 8 MB at most:
  large images are sent smaller. A pandas table may go in as it was before you encoded it: its
  columns of texts and categories keep their names ("the errors concentrate where marital =
  Married"), but for those of more than 100 different texts, such as a name or an id, and those
  of dates, and a warning says which. Of data too large to be at hand, `inputs=` can be a function:
  it is given the positions of the rows that are sent, and returns those.

Give the same rows in the same order every time (a loader that does not shuffle). About 2000
of them are sent, evenly spaced: fewer of hundreds of classes, more when one of two classes is
rare, or as many as `samples=` says. For 5000 rows of 10 classes that took 12 ms an epoch.
Lists, NumPy arrays and tensors on any device do.

**The callbacks send them by themselves.** The Hugging Face Trainer's, when the Trainer has a
`compute_metrics` (what it gets is what is sent, with the names of the model's `id2label`).
Lightning's, when `validation_step` returns a dict with the `"logits"`, the `"probs"`, or the
`"preds"` of a regression (`"labels"` or `"targets"` in it, or else those of the batch).
Several labels a row are sent as such: those of a model with the `problem_type`
`"multi_label_classification"`, or of 0 and 1 in floats.
An answer for each pixel is sent too, and one for each token when it is a model
`...ForTokenClassification`, or when `validation_step` returns their `"labels"` with them (those
of a language model are often its own inputs, one token behind its answers).

They leave the rows themselves out unless `inputs=True` says otherwise, since a recording, and a
report made of it, then hold some 2000 rows of your data:

```python
TychoCallback("bert", path="runs/bert.tycho", inputs=True)
```

With the Trainer, they are the texts of the evaluation dataset (its column of text, or its tokens
read back by the tokenizer given as `processing_class` or to the collator) or its `pixel_values`.
With Lightning, the batch's inputs (`(inputs, labels)`, or a dict's `"x"`, `"image"`...; tokens
need a `tokenizer` in the module or its data module), or what `validation_step` returns as
`"inputs"`; and the names of the classes come from `classes=`, or from a `classes` of the module,
its data module or the validation dataset, as torchvision's have.

**Images show a common mistake at once.** A file of images with the channels last, given to PyTorch
with a `reshape(-1, 3, h, w)` where it takes a `permute`, trains without an error, on stripes. A
small ResNet got 58% of CIFAR-10 right that way, and 80% with the images read right. With the images sent, the diagnosis says "The
images are scrambled", and the confusion matrix shows them.

A recording keeps the predictions, its report draws these panels, and `Tycho.Predictions.read/2`
gives them back as tensors, for `Tycho.Calibration`, `Tycho.Threshold`, `Tycho.Labels` (a threshold
for each label) and your own code. A loop
in Elixir that does not go through `Tycho.Axon` sends the same with
`Tycho.Predictions.emit/3`.

## Rows that are not like the others

An autoencoder trained on nothing but normal rows copies the odd ones badly (a fraud, a machine
about to break). `run.copies` measures how it copies the validation rows, before the end of each
epoch:

```python
for epoch in range(epochs):
    ...                                 # the epoch's steps
    run.copies(x_val, model, anomalies=fraud_val, features=names)
    run.epoch(validation_loss=val_loss)
```

```elixir
Tycho.Kino.Anomaly.new(run: "payments", recall: 0.8)
```

The model is asked for the copies with no gradients and out of its training mode. A model that
returns more than its copies takes a function, `lambda x: model(x)[0]`, and copies already made go
in its place. Given the model, and rows of columns, Tycho also asks it to copy some rows with the values
of each column shuffled among them, which says whether it learned what ties the columns.

`anomalies=` (1 for each row that is one) may be left out. With it, the epoch gets its
`validation_auc` and its `validation_average_precision`, of all the rows. What is sent is the error
of each of some 2000 rows (more when the anomalies are rare, or as many as `samples=` says), and the
values of the few copied worst and of the anomalies copied best, 12 of each at most. A recording, and
a report made of it, hold those. It takes NumPy.

With the callbacks, call it on their run: `callback.run.copies(...)`, before the end of the epoch.

[What is it getting wrong?](what_is_it_getting_wrong.md#rows-that-are-not-like-the-others) says how to
read the panel.

## What the model generates

The drawings of a GAN or of a diffusion model, the texts of a language model:
`run.samples` sends them, as often as wanted, and `Tycho.Kino.Samples.new()` and the report show
how they change as it trains. Give the same noise, or the same prompts, every time:

```python
fixed = torch.randn(36, 64, device=device)
prompts = ["the movie is", "a funny"]

for epoch in range(epochs):
    ...                                    # the epoch's steps
    with torch.no_grad():
        run.samples(generator(fixed))      # images: (n, c, h, w), (n, h, w, c) or (n, h, w)
    run.samples([complete(model, p) for p in prompts], inputs=prompts)   # or texts
    run.epoch()
```

A list of PIL images will do too, as `diffusers` returns them, and `expected=` the right answers of
the texts, to mark each one. Up to 64 go at a time, large images made smaller. With the callbacks
the run is theirs: `callback.run.samples(...)`.

**A GAN whose drawings are all the same has collapsed**, and its losses do not say so: they may look
as those of one that learns. The diagnosis compares the images of each time, and says "The samples
are all alike" when the same thing comes out whatever the noise, or whatever the prompt.

## The examples it gets wrong

`Tycho.Kino.Examples` follows each example over the epochs, and sorts them as it does for Axon
models: suspect labels, never learned, forgotten, unstable, easy. It takes them from
`run.predictions` (above), up to 1000 rows. To look for wrong labels among the rows it trains
on, send a fixed sample of those too, and it follows them instead:

```python
sample = torch.arange(0, len(x), 20)   # the same examples every epoch

for epoch in range(epochs):
    ...                                 # the epoch's steps
    with torch.no_grad():
        probs = model(x[sample]).softmax(dim=1)
    run.examples(y[sample], probs=probs, index=sample)   # or logits=
    run.epoch(validation_loss=val_loss)
```

```elixir
Tycho.Kino.Examples.new(run: "resnet", classes: ["cat", "dog", "bird"])
```

Only four numbers per example cross: the probability of its label, its margin, the
class predicted and its probability, computed in Python. `index` is the examples' rows
in the data, so the widget names them as the dataset does. A recording keeps them;
`Tycho.Examples.track/1` follows them without Kino. In Elixir, a loop that computes
its own predictions sends the same with `Tycho.Examples.emit/3`.

## Loss spikes: which examples?

`flight=` in `run.start()` is the flight recorder of `Tycho.Flight`: a step whose
loss is 4 times the median of the 50 steps before it, and above it by 4 times their
usual change from one step to the next, is a spike, an event and a finding
of the diagnosis (`"loss_spike"`, source `flight`), decided before the next step. Given
the model and the loss function, the training takes the step apart itself, in Python,
with the weights the step started from: the gradient of the step is the sum of its
examples' gradients, and each example's share is how much of that sum goes its way
(one example with most of it is a wrong target or an outlier).

```python
loss_fn = torch.nn.functional.mse_loss
run.start(epochs=10, optimizer=optimizer, flight={"model": model, "loss": loss_fn})
for epoch in range(10):
    for x, y, index in loader:            # index: the rows of the batch in the data
        loss = loss_fn(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        if not run.step(loss=loss, batch=(x, y, index)):   # before optimizer.step()
            break
        optimizer.step()
    if not run.epoch(validation_loss=val_loss):
        break
```

```elixir
Tycho.Kino.Flight.new(run: "resnet")
```

`flight=True` finds the spikes without taking them apart. The options are those of the
Axon adapter (`factor`, `window`, `keep`: the first 5 spikes are taken apart), with
`classes` (names, for targets that are classes). `run.step` before `optimizer.step()`
gives the spike the weights its step started from; after it, the weights it left. The
model's `.grad` and its mode (train or eval) are left as they were; dropout is off while
the step is taken apart. Only the shares, losses, targets, predictions and the first 8
inputs of each example cross, and a recording keeps them: `Tycho.Kino.Flight.new(
recording: path)` and `Tycho.Flight.explain/2` read them back. Taking a step apart
costs a few forward passes (the shares of all the examples come from one forward-mode
derivative, `torch.func.jvp`) and a backward pass for each of the 12 largest (the length
of its own gradient): on a CPU, 1.2 s for a small convolutional network and a batch of
128, where a backward pass per example takes 10 s. A model that forward mode cannot go
through is taken apart that slower way.

## What if, against chance

Would a lower learning rate from epoch 12 have helped? `run.what_if` answers as
`Tycho.WhatIf` does for an Axon training: the change in a few branches, and as many
placebo branches without it, all from the same point, a treatment and the placebo of
its seed seeded alike (the same batches in the same order, the same dropout), so that
only the change differs between them; the placebos show how far chance alone goes.

```python
def epoch(run):                                   # one epoch, reported to `run`
    for xb, yb in loader:
        loss = loss_fn(model(xb), yb)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if not run.step(loss=loss):
            break
    return {"validation_loss": evaluate(model)}

for e in range(epochs):
    run.epoch(**epoch(run))
    if e == 11:
        run.what_if({"learning_rate": 3e-4}, epoch,
                    {"model": model, "optimizer": optimizer, "scheduler": scheduler},
                    seeds=3, epochs=3)
```

```elixir
Tycho.Kino.WhatIf.new(run: "resnet")
```

* **The state.** Before each branch, the objects given (anything with `state_dict()`
  and `load_state_dict()`) are put back as they were, and Python's, NumPy's and
  PyTorch's random generators are seeded with the branch's seed: a DataLoader that
  shuffles draws its order from PyTorch's generator, and dropout its masks. Afterwards
  the objects and the generators are put back again: the training goes on as if the
  experiment had not happened. `tycho.State` does the keeping, and can be used
  alone.
* **The change.** A learning rate, or any other setting of the optimizer's
  `param_groups` (`weight_decay`, `momentum`...), is set before the branch trains (a
  scheduler's base rates follow a new learning rate); anything else is the epoch
  function's to apply, from `run.change` (`{}` in a placebo).
* **The cost.** The branches train in the same process, one after the other: 2 × seeds
  × epochs epochs, while the training waits, and one more copy of the state in memory.
* **On a GPU** some operations are not deterministic: a treatment and its placebo can
  differ by more than the change. `torch.use_deterministic_algorithms(True)` makes
  them pair exactly.

The branches are runs of the recording (or of `pid=`), with where they came from:
`Tycho.WhatIf.recorded/2` reads the experiments of a recording afterwards, and the
verdict of each goes to the diagnosis as a finding while a widget or
`Tycho.WhatIf.follow/1` follows them. `run.what_if` returns the pairs, the mean
difference and the placebo's spread; the interval and the verdict are Tycho's.

### Asked from here

Given the epoch function and the state at its start, the training is asked from
Tycho too, while it trains (the callbacks of Lightning and the Hugging Face Trainer
need nothing more: see above):

```python
run.start(epochs=30, steps_per_epoch=len(loader), optimizer=optimizer,
          train=epoch, state={"model": model, "optimizer": optimizer})
for e in range(30):
    if not run.epoch(**epoch(run)):
        break
run.done()
```

```elixir
Tycho.Kino.WhatIf.new(run: "resnet",
  changes: [[learning_rate: 3.0e-4], [weight_decay: 0.05], [dropout: 0.3]])
```

**What if?** in the widget (or `Tycho.WhatIf.ask/3` on a process of
`Tycho.WhatIf.follow/1`) sends the experiment to the training: at the end of its
current epoch, `run.epoch` trains the branches before it returns, then the training
goes on as before. **Continue with it** has the training itself go on with the change,
from the end of its current epoch: the optimizer takes its settings, and `run.change`
the rest, which the epoch function reads (the same function the branches train with:
`model.dropout.p = run.change.get("dropout", 0.1)`).

A breakpoint asks too: the training stops at the first epoch it overfits, and tests
more weight decay against chance from there while it waits.

```elixir
follower = Tycho.WhatIf.follow(run: "resnet")

Tycho.Diagnosis.act(
  %{"overfitting" => [:break, {:what_if, follower, [weight_decay: 0.05]}]},
  run: "resnet"
)
```

Paused, a training still answers: the experiments asked while it waits at the end of
an epoch train there. Through a recording (`path=` alone) followed by
`Tycho.Remote.tail/2`, the same: a breakpoint's experiment starts at the end of the
epoch that showed the finding.

## What does not cross

The weights stay in Python: the widgets that look inside a model or predict other rows than
those sent (Embeddings, Decision, Landscape) need an Axon model or a
`Tycho.Topology`. Sending tensors to Nx would cost a copy per epoch and Python's lock
while it is made; it may come later. The gradients and the changes of the weights cross as
two numbers a layer, and how they are distributed as the 101 percentiles of each (some 600
bytes a layer and epoch). The validation rows cross once, when `run.predictions` is given them (or a callback `inputs=True`), and
the model's answers to them at each epoch; the examples of `run.examples` as their
predictions only, the
experiments of `run.what_if` as their branches' metrics, and the loss spikes as their
examples' shares (see above).

[`python.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/python.livemd) trains a PyTorch network on California housing, twice, drawn
by the progress widget and the comparison, recorded, and stopped from the widget; then
asks whether a lower learning rate from epoch 6 helps, with three pairs of branches
(unclear) and eight (it helped, by less than chance alone spreads them), and offers
the same question in the widget, asked of the training while it trains. Last, three
prices typed with an extra zero: the flight recorder finds each typo's spikes, and
three spikes of the data itself (an island district whose standardized indicator is
56 standard deviations, and two prices at the census's cap).
