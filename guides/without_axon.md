# Without Axon

The widgets listen to events, not to Axon. Anything that emits them can be drawn.

## Events

```elixir
Tycho.emit(%{"loss" => 0.31, "accuracy" => 0.9}, %{type: :step, step: 120, run: "mine"})
```

Measurements are a map of numbers; the metadata says what happened:

  * `%{type: :start, epochs: n}` when a training starts;
  * `%{type: :step, step: n}` every few steps, with the loss and metrics;
  * `%{type: :epoch, epoch: n, params: params}` at the end of an epoch, with the weights
    as `%{"dense_0" => %{"kernel" => t, "bias" => t}, ...}` (Axon's names), and
    `"validation_<metric>"` measurements when there is a held-out set;
  * `%{type: :done, status: :completed | :halted}` at the end.

Add `run:` to every event to keep trainings apart. A hand-written loop can honor the
**Pause** and **Stop** buttons of `Tycho.Kino.Progress` by calling
`Tycho.Control.check/1` once per step: it waits while paused and returns `:stop`
when asked to stop. The `:start` event clears what was asked of the previous training of
that name, so a stopped one can be run again.

## A training that can be forked

To answer "what if I had changed the learning rate at epoch 12?", the training has to be
started again at epoch 12, several times. Events are not enough for that: it takes a function
that trains one epoch, and the state it starts from. `Tycho.Loop` is a training told that way.
What is in the state, and how it trains, is yours:

```elixir
defmodule Net do
  import Nx.Defn

  defn predict(p, x),
    do: x |> Nx.dot(p.w1) |> Nx.add(p.b1) |> Nx.tanh() |> Nx.dot(p.w2) |> Nx.add(p.b2)

  defn loss(p, x, y), do: Nx.mean(Nx.pow(predict(p, x) - y, 2))

  defn step(p, x, y, lr) do
    {loss, g} = value_and_grad(p, &loss(&1, x, y))

    {%{
       w1: p.w1 - lr * g.w1,
       b1: p.b1 - lr * g.b1,
       w2: p.w2 - lr * g.w2,
       b2: p.b2 - lr * g.b2
     }, loss}
  end
end

train = fn p, run ->
  lr = run.hyperparams.learning_rate

  {p, losses} =
    batches
    |> Enum.shuffle()
    |> Enum.reduce({p, []}, fn {x, y}, {p, losses} ->
      {p, loss} = Net.step(p, x, y, lr)
      {p, [Nx.to_number(loss) | losses]}
    end)

  loss = Enum.sum(losses) / length(losses)
  {p, %{"loss" => loss, "validation_loss" => Net.loss(p, x_val, y_val)}}
end

loop =
  Tycho.Loop.new(train, weights,
    run: "mine",
    epochs: 30,
    hyperparams: [learning_rate: 0.02],
    # the weights by layer, with Axon's names: for the widgets that show them
    params: fn p ->
      %{
        "dense_0" => %{"kernel" => p.w1, "bias" => p.b1},
        "dense_1" => %{"kernel" => p.w2, "bias" => p.b2}
      }
    end
  )

fork = Tycho.Fork.start(loop)
Tycho.Kino.WhatIf.new(fork, changes: [[learning_rate: 0.1], [learning_rate: 0.005]])

Tycho.Loop.run(loop)
```

`run/2` emits the events above by itself, so every widget follows it, and **Pause**, **Stop**
and the learning rate of `Tycho.Kino.Progress` work between two epochs (within one too, with
`Tycho.Loop.step/2` in the loop over the batches). Three rules:

  * **What can change is read from `run.hyperparams`** at every epoch. A change of a setting
    that is not declared there is refused: its branches would train as the placebo does.
    What lives in the state (the learning rate an optimizer of `Polaris` keeps) is changed by
    `on_change: fn state, change -> state end`.
  * **Luck comes from `:rand` or from `Tycho.Loop.key/1`.** Both are the same for the two
    branches of a pair and differ between pairs, which is what separates the change from
    chance. An `Nx.Random` key kept in the state gives every branch the same luck.
  * **Nothing is kept outside the state**: the branches run at once, each in a process of its
    own, from a copy of it.

See [What if I had changed it at epoch 30?](what_if.md) for what the answer says.

### Its time, its gradients and its validation

Four things more, each optional, give the widgets what they have of a training of Axon:

```elixir
defmodule Measure do
  import Nx.Defn

  # the loss of each row, and the gradients on a few rows
  defn losses(p, x, y), do: Nx.mean(Nx.pow(Net.predict(p, x) - y, 2), axes: [-1])
  defn gradients(p, x, y), do: grad(p, &Net.loss(&1, x, y))
end

by_layer = fn p ->
  %{
    "dense_0" => %{"kernel" => p.w1, "bias" => p.b1},
    "dense_1" => %{"kernel" => p.w2, "bias" => p.b2}
  }
end

train = fn p, run ->
  lr = run.hyperparams.learning_rate

  {p, losses} =
    run
    |> Tycho.Loop.data(Enum.shuffle(batches))
    |> Enum.reduce({p, []}, fn {x, y}, {p, losses} ->
      {p, loss} = Net.step(p, x, y, lr)
      loss = Nx.to_number(loss)
      Tycho.Loop.step(run, %{"loss" => loss})
      {p, [loss | losses]}
    end)

  loss = Enum.sum(losses) / length(losses)
  {p, %{"loss" => loss, "validation_loss" => Measure.losses(p, x_val, y_val)}}
end

loop =
  Tycho.Loop.new(train, weights,
    run: "mine",
    epochs: 30,
    hyperparams: [learning_rate: 0.02],
    params: by_layer,
    gradients: fn p -> by_layer.(Measure.gradients(p, x_sample, y_sample)) end
  )
```

  * **Time**: `Tycho.Loop.step/2` after each step tells `Tycho.Kino.Performance` how long they
    take, and `Tycho.Loop.data/2` around the batches how much of it was waiting for them.
    Without the second, the two are shown together; without the first, only whole epochs are.
  * **Gradients**: `gradients:` is called at the end of each epoch. `Tycho.Kino.GradientFlow`
    draws them, and `Tycho.Health` says when they vanish or explode. A few hundred rows, always
    the same, are enough.
  * **The validation loss of each row**, in place of its mean (which is what is drawn): with 50
    rows or more, `Tycho.Health` tells overfitting from a rise that a few rows explain.
  * **The right classes**, for a classifier whose function returns a `"validation_accuracy"`:
    with `validation_labels: y_val` in `Tycho.Loop.new/3`, `Tycho.Health` says when it is hardly
    better than always giving the most common class.

### When the loss jumps

With `flight: true` in `Tycho.Loop.new/3`, a step whose loss is far above those before it is
kept, with what `Tycho.Loop.step/3` is given of it: its batch, and the weights it started from.

```elixir
{new, loss} = Net.step(p, x, y, lr)
Tycho.Loop.step(run, %{"loss" => loss}, batch: {x, y}, params: p)
```

```elixir
mse = fn y, predicted -> Nx.mean(Nx.pow(Nx.subtract(predicted, y), 2)) end
Tycho.Kino.Flight.new(run: "mine", model: &Net.predict/2, loss: mse)
```

It shows how much of that step each example of the batch is responsible for: see
[Loss spikes](something_broken.md#loss-spikes-which-examples).

## Two networks, as in a GAN

A generator and a discriminator are two sets of weights and two losses, in one loop. Give the
layers of each a prefix, the metrics names of their own, and draw what the generator makes:

```elixir
train = fn state, run ->
  # ... for each batch, a step of the discriminator, then one of the generator
  Tycho.Loop.step(run, %{"d_loss" => d_loss, "g_loss" => g_loss})
  # ...
  {state, %{"d_loss" => d_mean, "g_loss" => g_mean, "quality" => quality(state.g)}}
end

prefixed = fn params, p -> Map.new(params, fn {layer, w} -> {p <> layer, w} end) end

loop =
  Tycho.Loop.new(train, state,
    run: "gan",
    epochs: 30,
    hyperparams: [g_lr: 2.0e-4, d_lr: 2.0e-4],
    modes: [quality: :max],
    params: fn s -> Map.merge(prefixed.(s.g, "g_"), prefixed.(s.d, "d_")) end,
    # of each network by its own loss, on the same noise and pictures at every epoch
    gradients: fn s ->
      {g, d} = gradients(s.g, s.d, noise, pictures)
      Map.merge(prefixed.(g, "g_"), prefixed.(d, "d_"))
    end
  )

Tycho.Kino.Samples.new(fn s ->
  g = for {"g_" <> layer, w} <- s.data, into: %{}, do: {layer, w}
  # the same noise at every epoch: each picture can be followed as it forms
  generate(g, noise) |> Nx.reshape({24, 28, 28})
end)
```

Neither loss says how it goes: each one rises when the other network gets better. So
`Tycho.Health` checks them for NaN only, and says so; named as the loss (`loss: "g_loss"`),
that of a healthy GAN would be reported as stuck. With `gradients:`, it does say when one of
the networks no longer learns: in our tests on handwritten digits, a generator that had come to
draw a single picture was reported (vanishing gradients), and three healthy GANs were not. What
says how good it is are the pictures, and a score of
them (`quality` here): how sure a classifier of real pictures is of them, and how many of the
classes they cover. That is also the metric to give the widgets that compare:
`Tycho.Kino.WhatIf.new(fork, metric: "quality")`, `Tycho.Seeds.run(..., metric: "quality")` and
`Tycho.Kino.Compare.new(metrics: ["quality"])`.

## A network without Axon

Widgets that draw the network (`Graph`, `Decision`, `Confusion`, `Histograms`) take an
Axon model or a description of a dense chain:

```elixir
topology = Tycho.Topology.new(2, [{6, :tanh}, {1, :sigmoid}])
Tycho.Kino.Graph.new(topology)
```

When the inputs are the pixels of an image, say so and the graph draws the input as
the image, which you can draw on:

```elixir
topology = Tycho.Topology.new(784, [{64, :relu}, {10, :softmax}])
Tycho.Kino.Graph.new(topology, image: {28, 28}, inputs: images, labels: digits)
```

Both views of the graph work from a topology: the neurons, and the map with one block
per layer. An activation with options is written in its layer, as `Tycho.Topology.from_axon/1`
writes it: `%{name: "dense_0", units: 6, activation: "leaky_relu", options: %{alpha: 0.3}}`.

## Genetic algorithms and neuroevolution

```elixir
Tycho.Kino.Generations.new()
```

![Fitness by generation: best, mean, worst, every individual and the diversity of the genes](images/generations.png)

```elixir
Tycho.Genetic.generation(g, fitness, population: population, topology: topology, run: "xor")
```

The algorithm is yours; once per generation, `Tycho.Genetic.generation/3` emits the
fitness of every individual (for `Tycho.Kino.Generations`: every individual, the
quartiles, best, mean and worst, the record and the diversity of the genes), the best,
mean and worst as a step event (for the curves and `Compare`) and the best individual's
weights as an epoch event (for `Graph` and `Decision`). When an evolution starts, or
starts again from a lower generation, it also emits a `:start` event, so the widgets do
not mix two of them. `Tycho.Genetic.size/1`,
`to_params/2` and `predict/3` treat a genome as a network's weights.

## Your own widget

A widget is a listener:

```elixir
Tycho.listen(:my_widget, fn measurements, meta ->
  if meta.type == :epoch, do: IO.inspect(measurements, label: "epoch #{meta.epoch}")
end, run: "mine")
```

`Tycho.stop(:my_widget)` detaches it. The listener runs in the training process, so
keep it short: the widgets of Tycho only forward the event to their own process
(`Kino.JS.Live.cast/2`) and do the work there.

Notebook: [`neuroevolution.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/neuroevolution.livemd) (XOR without gradients, and a runner that learns to
jump over obstacles).
