# Getting started

Tycho shows a neural network's training while it happens, says what is going wrong and
why, and lets you act on it before it ends. Training *emits* events; widgets *listen*
to them. The two sides only meet through `:telemetry`, so the same widgets work for an
`Axon.Loop`, a hand-written loop or a genetic algorithm.

## Install

In a Livebook notebook:

```elixir
Mix.install([
  {:tycho, "~> 0.4"},
  {:axon, "~> 0.8"},
  {:kino_vega_lite, "~> 0.1"}
])
```

`:axon` and `:kino_vega_lite` are optional dependencies of Tycho: code that only
emits events needs neither. It needs Nx 0.13 or later and Axon 0.8 or later, and is
tested with Nx 0.13 and Axon 0.8, and with Nx 1.1 and Axon 0.9.

## A first run

Points in a square; the class says whether each one is inside the unit circle:

```elixir
key = Nx.Random.key(0)
{x, _key} = Nx.Random.uniform(key, -1.5, 1.5, shape: {2000, 2})
y = x |> Nx.pow(2) |> Nx.sum(axes: [1], keep_axes: true) |> Nx.less(1.0) |> Nx.as_type(:f32)

model =
  Axon.input("x", shape: {nil, 2})
  |> Axon.dense(16, activation: :relu)
  |> Axon.dense(1, activation: :sigmoid)

data = Stream.zip(Nx.to_batched(x, 50), Nx.to_batched(y, 50))
```

Widgets only see the events that come after they are rendered, so they go in cells
**before** the cell that trains:

```elixir
Tycho.Kino.Curves.new()
```

```elixir
Tycho.Kino.Decision.new(model, x, y, classes: ["outside", "inside"])
```

```elixir
model
|> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.01), log: 0)
|> Axon.Loop.metric(:accuracy)
|> Tycho.Axon.attach()
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
```

![The decision map after thirty epochs: the class inside the circle, with the samples on top](images/first_run.png)

The loss falls while the decision map closes into a circle: about 99% right after 30
epochs, in a couple of seconds without EXLA.

`Tycho.Axon.attach/2` adds handlers to the loop. Every 10 iterations (`every:`) it
emits a step event with the loss and metrics; at the end of each epoch an epoch event
with the metrics and the weights; and a start and a done event around the training.
Most widgets need nothing else.

## Validation

Pass a held-out set to get validation metrics every epoch. The curves then show train
against validation, with a marker on the best epoch:

```elixir
|> Tycho.Axon.attach(model: model, loss: :binary_cross_entropy, validation: {x_val, y_val})
```

## Several trainings in one notebook

Give each training a name with `run:`. Widgets created with the same `run:` only listen
to that training; `Tycho.Kino.Compare` listens to all of them and overlays their
curves:

```elixir
|> Tycho.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])
```

Two widgets of the same kind on different runs (say `Tycho.Kino.Curves.new(run: "adam")`
and `Tycho.Kino.Curves.new(run: "sgd")`) live side by side. Creating one again for the same run
replaces the earlier one, so re-evaluating a cell does not draw twice. If the earlier one is
in another cell, it says that it no longer follows the training; to keep both, give one an
`id:` of its own (`Tycho.Kino.Curves.new(id: :second)`).

## Pausing and stopping

`Tycho.Kino.Progress` shows where the training is, with **Pause** and **Stop**
buttons. They go through `Tycho.Control`, which the adapter checks on every
iteration.

## Large data and GPUs

The widgets compute their summaries on the server with Nx, outside the training
process, and send the browser a fixed-size summary: a model with millions of weights
does not mean megabytes per epoch. Widgets that predict on a sample of `x` (decision map,
confusion matrix, examples, projections) take a `:samples` option: that many rows,
evenly spaced, so data sorted by class still shows every class.

## When the model is not the whole prediction

A game does not allow every move, and the network does not know it: the moves are masked
after it. Given the model alone, a confusion matrix would blame it for answers it could
never have given. The widgets and analyses that predict (confusion matrix, examples, slices,
calibration, regression, attribution, landscape, sharpness) take a function in its place:

```elixir
# legal: a {positions, moves} tensor of 0 and 1
predict = fn params, x, rows ->
  scores = Axon.predict(model, params, x)
  Nx.select(Nx.take(legal, rows), scores, Nx.Constants.neg_infinity())
end

Tycho.Kino.Confusion.new(predict, boards, best_moves, classes: moves)
Tycho.Kino.Slices.new(predict, boards, best_moves, group: {"game", game_ids})
```

`params` are the weights of the epoch (a map, as in its event), `x` some rows of the data and
`rows` the index of each of them in it, as the widgets work on a sample and in batches: that
is how each position gets its own moves. A function that does not need them takes two
arguments, `fn params, x -> ... end`. It returns a tensor with a row per row of `x`: scores,
which get a softmax, or probabilities; with some put to 0, they are divided by what is left.

A model with several inputs goes in a function too. Most widgets take rows of one tensor, so
join the inputs in its columns and take them apart inside:

```elixir
# x: a {ratings, 2} tensor with the user and the movie of each
predict = fn params, x ->
  Axon.predict(model, params, %{"user" => x[[.., 0]], "movie" => x[[.., 1]]})
end

Tycho.Kino.Regression.new(predict, x_val, ratings_val, features: ["user", "movie"])
```

`validation:` and `gradients:` of `Tycho.Axon.attach/2` take the map of inputs, as the
training does.

What draws the layers themselves (the graph, the decision map, the activations, embeddings,
convolutions) still needs the model. `Embeddings`, `Conv` and `Histograms` take the map of
inputs with it: `Tycho.Kino.Embeddings.new(model, %{"user" => users, "movie" => movies}, ratings)`.

## Options and mistakes

Every function checks its options: a misspelled one (`evry: 5`) raises with the
closest known name, instead of being ignored. `x` and `y` can be tensors or lists of
numbers, and must have as many rows. Labels are class indices (`{n}` or `{n, 1}`) or
one-hot rows (`{n, classes}`). Names follow the same words everywhere: `:classes` for
class names, `:features` for input names, `:samples` for how many rows of `x` to use,
`:inputs` for a tensor of inputs (to compute activations on, say), `:run` and `:id`. Every
widget is `Tycho.Kino.<Name>.new` (`Tycho.Kino` lists them), with the model first, then
the data.

The weights in the events are copied to `Nx.BinaryBackend`, so a listener never holds
GPU memory. Convolutional networks are slow on the default backend: use EXLA
(`Nx.global_default_backend(EXLA.Backend)`), as in
[the convolutions guide](convolutions.md).

## Counting epochs

The panels, the terminal and the report count epochs from 1: "epoch 1" is the first. The
events and the functions count them from 0, as Axon does: the first epoch's `meta.epoch` is
0, and so are `epoch:` of `Tycho.Checkpoint.load/2` and `at:` of `Tycho.Fork.fork/3`. A
checkpoint a panel shows at epoch 4 is loaded with `epoch: 3`.

## Axon 0.9

Axon 0.9 changed `Axon.Loop.run/4`: it returns the loop state instead of the model
state, which `Axon.predict/4` does not take, and fires no event when the loop returns.
`Tycho.Axon.model_state/1` gives the weights from what it returned, on Axon 0.8 and 0.9:

```elixir
trained = Axon.Loop.run(loop, data, Axon.ModelState.empty(), epochs: 30)
Axon.predict(model, Tycho.Axon.model_state(trained), x_test)
```

Tycho still sends its `:done` event after the last epoch and when `Tycho.Control` stops
the run. If something else halts the loop, such as `Axon.Loop.early_stop/3`, run it with
`Tycho.Axon.run/4` instead of `Axon.Loop.run/4` to get the event.

## Next

Each guide answers one question you ask while training:

  * [Before training](before_training.md): is the data sound?
  * [Is it learning?](is_it_learning.md): curves, progress, comparing runs, the network
    as a graph, the decision map.
  * [Is it generalizing?](generalizing.md): validation, overfitting, early stopping,
    the confusion matrix.
  * [Is something broken?](something_broken.md): the health panel, histograms and
    gradient flow.
  * [Is it fast enough?](is_it_fast_enough.md): where the time goes, and the
    bottleneck.
  * [Which learning rate, which optimizer?](learning_rate_and_optimizers.md): the LR
    finder and the optimizer race.
  * [How is it learning?](how_is_it_learning.md): the loss landscape and what each layer
    does with the data.
  * [Which hyperparameters?](hyperparameters.md): the search, in 3D.
  * [What is it getting wrong?](what_is_it_getting_wrong.md): hard and mislabeled
    examples, what it produces, one example in every widget.
  * [Why this prediction?](why_this_prediction.md): attributions, gradient flow and
    attention maps.
  * [Inside a convolutional network](convolutions.md): filters, feature maps and
    images.
  * [Record and replay](record_and_replay.md): look at a training again tomorrow.
  * [Without Axon](without_axon.md): your own loop, a genetic algorithm, your own
    widget.
