# Is something broken?

Some trainings fail quietly: the loss goes flat, a layer stops changing, half the ReLUs
die. Two widgets look for the signs.

## The health panel

```elixir
Tycho.Kino.Health.new(model: model, inputs: x, halt_on: [:nan, :diverging])
```

![The health panel: dead ReLUs, vanishing gradients and a training loss that went up, each with what to try](images/health.png)

A list of problems as they appear, each with when it started, what was seen and what to
try: NaN, divergence, spikes, a noisy loss, a plateau, overfitting, exploding or
vanishing gradients, dead ReLUs, updates too big for the weights, layers that stopped
changing. (Those of the picture are of a learning rate of 1.0, in the [diagnostics
notebook](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/diagnostics.livemd).)
`halt_on:` stops the training (through `Tycho.Control`) as soon as one of
those alerts appears, so a broken run does not waste the afternoon.

An alert says what the numbers look like, and a healthy training can look bad for a few epochs.
One that went away stays in the list, marked as resolved. What to act on is what stays.

Some checks need more from the adapter:

```elixir
|> Tycho.Axon.attach(
  model: model,
  loss: :binary_cross_entropy,
  validation: {x_val, y_val},   # overfitting
  gradients: {x_sample, y_sample} # exploding and vanishing gradients
)
```

A loss that goes below zero, such as a log-likelihood or minus a similarity, is measured by
how far it has come and not by how many times higher it is. Layers frozen on purpose
(`Axon.freeze`) are not told as stuck. On Axon 0.8 and 0.9 that has to be `Axon.freeze/2` on
the model: what `Axon.ModelState.freeze/2` marks is lost when `Axon.Loop.run/4` starts, and
those layers train.

`gradients:` computes the loss gradients on that fixed sample at the end of every
epoch: keep it to a few hundred rows. The rules themselves are in `Tycho.Health`.

The loss is the measurement called `"loss"`. If yours has another name, say it: `loss: "nll"`.

### Overfitting, or the rows of the validation set

A validation set is a sample. With a few hundred rows its loss goes up and down from one epoch
to the next, the lowest point is in part luck, and after it the loss is higher for that alone. In
345 ordinary trainings on four real tables, with 100 to 1000 validation rows, the loss went up
2% from its best in more than half, and nearly one time in four the network was as good or better
on thousands of other rows.

So the adapter measures the validation loss on ten parts of the rows as well, always the same
ones, and the panel looks at whether the rise shows across them:

* it does: **Overfitting**, a warning. In those trainings it was wrong one time in six with 100
  validation rows, one in twenty-five with 300 and one in fifty with 1000. Keep the epoch of the
  best validation loss;
* it may be a few rows: **The validation loss went up, perhaps by chance**, a note. Seven times in
  ten it was overfitting there too, so wait some epochs: if it is, it goes on.

With fewer than 20 rows it is always the note: they are too few to tell. In a training that does
not go through `Tycho.Axon.attach/2` there are no parts, and any rise of 2% is told as overfitting.
A `Tycho.Loop` sends them if its function gives the validation loss of each row, and any other loop
can (`validation_parts`, in `Tycho.Health`).

### Accuracy with a rare class

In a set of card payments where 1 in 600 is a fraud, a network with a validation accuracy of
99.88% had found 7 of the 57 frauds. Always answering "not a fraud" gets 99.87%. With
`validation:` (`validation_labels:` in `Tycho.Loop.new/3`) and an accuracy among the metrics,
the panel compares the two from the third epoch on:

> **The answers are hardly better than always saying the most common class.** On validation it
> is wrong 50 times in 42721 (accuracy 99.88%), and always saying the most common class would
> be 57 times (99.87%).

It is about the accuracy, and says nothing of how well the rows are ordered: look at the
recall of the rare class, and at a threshold other than 0.5 (`Tycho.Kino.Threshold`, in [From
which probability on](can_its_confidence_be_trusted.md#from-which-probability-on)).

### Batch norms that never update their averages

A batch norm uses the numbers of the batch in training, and the averages it kept outside it. In
a model with a connection that skips layers, Axon (0.8.1 and 0.9.0) loses the averages of the
branch when the branch is given first: they stay at the 0 and 1 of the start, without an error.
The training loss is right; the predictions and the validation are not, and a validation loss
that goes up looks like overfitting. Give the connection that skips first:

```elixir
Axon.add(skip, branch)
Axon.concatenate([skip, branch])
```

### LSTM and GRU that learn from the last step alone

With Nx before 1.0, the gradient of a recurrent layer of Axon stops one step before the end,
without an error: the layer reads the whole sequence, and learns only from its last step.
The loss falls all the same, less than it could. Asked for the sign of the first of 10
numbers, where a guess is right half of the time, three trainings of each got:

| Right, of 200 | as it is | with `unroll: :static` |
|---|---|---|
| LSTM, Nx 0.13.1 | 115, 116, 123 | 191, 181, 191 |
| GRU, Nx 0.13.1 | 108, 116, 140 | 197, 199, 198 |
| LSTM, Nx 1.1 | 184, 191, 183 | 191, 189, 185 |
| GRU, Nx 1.1 | 187, 200, 199 | 200, 196, 200 |

With `model:` in the adapter, Tycho tries a sequence of two steps on the Nx that is installed,
and the panel says when a layer of the model is affected. Either fixes it: Nx 1.0 or later
with Axon 0.9, or the sequence unrolled when the model is compiled, which takes longer to
compile the longer it is:

```elixir
{sequence, _state} = Axon.lstm(input, 64, unroll: :static)
```

### A loss that is another one inside the training

With Axon up to 0.9, `categorical_cross_entropy` forgets `sparse: true` when the model ends in a
softmax, and only in the compiled step of the training: the index of the class counts as a weight
on all the classes, and the model learns to answer them all alike. Nothing raises, and the
validation loss, computed outside, is right. A model of the next character of a text stood at a
validation loss of 4.56, that of a guess among its 96 characters, for all its epochs; without
the softmax it got to 1.8.

With `model:`, `loss:` and `validation:` in the adapter, Tycho compares the two losses as the
training starts, and the log and the panel say when they differ. Leave the softmax out:

```elixir
loss =
  &Axon.Losses.categorical_cross_entropy(&1, &2,
    sparse: true,
    from_logits: true,
    reduction: :mean
  )
```

## Gradient flow

```elixir
Tycho.Kino.GradientFlow.new(model)
```

![The gradient of ten sigmoid layers, fading by orders of magnitude toward the input](images/gradient_flow.png)

One row per layer, the input side at the top, one column per epoch, colored by the
size of the gradient on a log scale. It needs `gradients:` in the adapter. Vanishing
gradients are rows that fade toward the input; exploding ones, rows that get
darker epoch after epoch, then crossed cells when the values stop being finite; dead
networks, columns that go gray, a gradient of exactly zero. The colors cover a factor of
10,000 at the least, so the rows of a healthy network, usually a few times apart, are all about as
dark. Health raises the alert; this shows where and since when. Both count a layer as
vanishing when its gradient is practically zero or over 10,000 times below the layer that
gets the most, and a line under the map names those of the last epoch.

The order of the rows comes from the model, with branches or not. Without it
(`GradientFlow.new()`) they are in the order of their names, the top one need not be the
input side, and a line under the map says so. Reports and the table of runs take it from the
recording, when it was given the model.

The second view, the *update ratio*, is how much each layer's weights changed in the
epoch relative to their size: what the optimizer did with the gradients. Adaptive
optimizers such as Adam rescale every step, so a layer can keep moving on a gradient
10⁵ times smaller than the others; with plain SGD the two views agree.

## Histograms

```elixir
Tycho.Kino.Histograms.new(model, inputs: x)
```

![Weights, gradients and activations of each layer](images/histograms.png)

Per layer, TensorBoard style: the histogram of the weights at the epoch shown against
the first epoch, percentile bands over time, the update/weight ratio (how much the layer
still changes), the gradients when the adapter emits them, and the activations on the
inputs with the count of dead and saturated neurons (of a convolution, channels). Only a
fixed-size summary per layer reaches the browser, whatever the size of the model: the
numbers come from all the values, and the histograms from 1,024 of them spread over all
the units. Epochs count from 1. Like Curves, it follows one training at a time.

A dead neuron is one that is zero on every row looked at, so the count depends on how many
those are: of 512 neurons, 156 can be dead on 500 rows and 119 on 20,000, where the rare
cases that wake the others are. The count says on how many rows it is; `samples:` sets them
(500 by default, evenly spaced; `:all` for all). Health looks at all the `inputs:` it is
given (at some of them for a large network, and says so): a note from a quarter of a layer dead, a warning from half, or from the share in
`dead:` (with the note from half of it). Under 20 rows it is only a note.

## Many layers

Beyond 16 layers, a panel or an alert per kernel says nothing. Histograms then draws
one panel per block of layers, their kernels summarized together, and Health names a
block once (`encoder.blocks.3 (4 layers)`) when all its layers have the problem. Layers
named like Bumblebee's (`encoder.blocks.3.ffn.output`) are grouped by the path up to the
first number; other names, such as Axon's `dense_0`, `dense_1`..., in consecutive runs.
`group: false` keeps one per layer; `group: fun` takes a function from a layer name to
its group:

```elixir
Tycho.Kino.Histograms.new(group: &(&1 |> String.split(".") |> Enum.take(2) |> Enum.join(".")))
```

The grouping is in `Tycho.Blocks`.

## Loss spikes: which examples?

```elixir
|> Tycho.Axon.attach(run: "r", flight: true)
|> Axon.Loop.run(Tycho.Flight.batches(train), Axon.ModelState.empty(), epochs: 10)
```

```elixir
Tycho.Kino.Flight.new(run: "r", model: model, loss: :mean_squared_error)
```

![A loss spike taken apart: one example of the batch carries 75% of the gradient of the step](images/flight.png)

Health tells that the loss spiked; the flight recorder tells why. It measures the loss
of every step, and when one is 4 times the median of the 50 before it, and above it by
4 times their usual change from one step to the next (`factor:`, `window:`; a loss
below zero is not watched), it keeps the batch of that step and the weights it started from (the first
5 spikes: `keep:`). `Tycho.Flight.batches/1` is what lets it see the batch: it passes
the data through unchanged, telling the training process which batch comes next.

The widget then takes the step apart. The gradient of a step is the sum of its
examples' gradients; each example's share is how much of that sum goes its way. One
example with most of it is a mislabeled point or a wrong target; shares spread over the
whole batch point at the step itself (a learning rate too high, an unlucky mix). Spikes
that come back at the same batch of every epoch are in the data. With data that is not
shuffled, example `r` of batch `b` is row `b * batch_size + r`; the widget also shows the
first input values of each example.

Leave `donate_state?: true` (Axon 0.9) out of `Axon.Loop.run/4` here: with EXLA, each step
then writes over the weights it started from. The spikes are still found, but they cannot
be taken apart.

A spike is a finding of the diagnosis (`"loss_spike"`, source `flight`), so

```elixir
Tycho.Diagnosis.act(%{"loss_spike" => :break}, run: "r")
```

pauses the training right after the step, with the weights it left.

A training in Python finds its spikes and takes them apart itself (`flight=` in
`run.start()`, `batch=` in `run.step()`): see `guides/from_python.md`. One written by hand in
Elixir has it in `Tycho.Loop`: see [Without Axon](without_axon.md#when-the-loss-jumps).

## Everything in one place

Health is one analysis among several that find problems: the timing
(`Tycho.Performance`), calibration, slices, the data check. `Tycho.Kino.Diagnosis`
lists all of their findings together, most serious first, with where each comes from:

```elixir
Tycho.Kino.Diagnosis.new(run: "adam")
```

and `Tycho.diagnose("runs/adam.tycho")` reads the same from a recording. See
`guides/for_whom_does_it_fail.md`.

Notebooks: [`diagnostics.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/diagnostics.livemd) (a healthy training, a learning rate that is too high,
and a broken run stopped automatically), [`gradient_flow.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/gradient_flow.livemd) (the same ten-layer
network with sigmoids and with ReLUs) and [`loss_spikes.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/loss_spikes.livemd) (three prices typed with
an extra zero, found by the spikes they cause).
