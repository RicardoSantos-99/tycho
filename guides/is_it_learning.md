# Is it learning?

The first question of every training. Four widgets answer it from different distances.

## Curves

```elixir
Tycho.Kino.Curves.new()
```

![Loss and accuracy of a network on digits, training and validation, by step](images/curves.png)

A chart per metric, training and validation together (`validation:` in
`Tycho.Axon.attach/2`, see [Is it generalizing?](generalizing.md)). The training curve has a
point per step event: the loss is the mean of the last `every:` steps, not Axon's running
average since the start of training, which lags far behind late in a run. The dashed rule is
on the epoch of the best validation value. Epochs count from 1.

Over the charts: the axis (by step, by epoch, or by the time since the start), the
smoothing, and a log scale. Drag over a chart to zoom, a double click to go back. A
learning rate changed on the way, a fork, and the alerts of
[Health](something_broken.md) that the metrics alone tell are marked where they came.

It follows one training at a time: one that starts while another trains is left out,
and a line under the charts says so (`run:` picks which; Compare shows several).

## Progress

```elixir
Tycho.Kino.Progress.new()
```

![The progress panel: epoch, speed, metrics, learning rate, and what happened during the training](images/progress.png)

Epoch out of total, steps per second, elapsed time, the time left, the latest metrics,
and **Pause** / **Stop** buttons. Stop ends the loop as halted and returns the current
state, so nothing trained so far is lost.

The time left counts on the epochs ahead taking as long as the last five did, without
the first one, which carries the compilation, and without the time paused: within 3% when
the epochs are even, too short when they grow longer as the training goes on. The
terminal (`Tycho.Terminal`) prints the same estimate.

It shows one training at a time: with two at once, the one named in `run:`, or else the
latest that started, and its buttons stop or pause that one only. Two trainings with the
same name, or both without one, are one run for the buttons: Stop stops both.

## Comparing runs

```elixir
Tycho.Kino.Compare.new(metrics: ["loss", "accuracy"])
```

Then train several times, each with its own `run:` and `hyperparams:`:

```elixir
for lr <- [0.001, 0.01, 0.1] do
  model
  |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: lr), log: 0)
  |> Tycho.Axon.attach(run: "adam #{lr}", hyperparams: [lr: lr])
  |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
end
```

![The loss and the accuracy of five runs, one color each, over the table of them](images/compare.png)

One color per run, smoothed like TensorBoard (the raw curve faint behind), validation
dashed when there is one, with a ring on its best epoch. The controls are those of Curves:
by epoch is the fair axis between runs with batches of different sizes, and by time between
models that differ in cost.

The table has the hyperparameters that differ, and each run's last and best values, of its
epochs and not of its steps: the lowest loss of a step is lower the smaller the batches are,
whichever run learned more. Until its first epoch ends, a run shows its last step in gray. A
click on a column sorts by it, one on a run picks it out of the others in the charts, and
its box hides it. Each chart keeps up to `window:` points (5000): past it, the long runs keep
every other point, their start included, and the short ones all of theirs. For runs already
recorded, `Tycho.Kino.Runs` lists them to pick and compare.

## The network as a graph

```elixir
Tycho.Kino.Graph.new(model, inputs: x, labels: y)
```

![The neurons view of a 2-6-4-1 network on XOR, each unit painted with its activation over the input plane](images/graph.png)

Two views of the same network, redrawn every epoch. The widget follows one training at a
time, and says when another is left out: give them a `run:` to pick.

**Neurons**, for dense networks: each unit a node, the strongest connections as edges
(blue positive, red negative, wider when larger). Pick a sample, or jump to the next
one the network gets wrong, and see the signal go through it with the weights of the
epoch shown. Labels that are numbers rather than classes are a target, written beside the
output. Layers wider than two dozen units become grids of cells; an image input
(`{nil, 28, 28, 1}` flattened by the model, or `image: {28, 28}`) is drawn as the
image, and you can draw on it to see what the network makes of your own digit. Hover
a unit of the first hidden layer for the pattern its weights look for.
`heatmaps: true` paints each neuron with how much it activates over the input plane
(two inputs): the shapes the network builds its answer from.

**Map**, for any Axon model, and the only view for convolutions, residual connections
or attention: one block per layer with its output shape and parameters. Dotted names
(`encoder.blocks.0.attention.query`) become nested boxes you open and close. Each layer
is colored by how much its weights moved in the last epoch, relative to their size: a
layer far below the others barely learns, one far above may be unstable. Gray is a layer
that did not move at all, as a frozen one, and red one whose weights became NaN or
infinite. Click one for its numbers over the epochs and the histogram of its weights.

The sizes come from the shape of the inputs: give it to `Axon.input` (`shape: {nil, 784}`),
or the map has only the layers until the first epoch. The neurons need every weight at
every epoch: a network of 100,000 keeps about 40 epochs on the slider, one of a million
three, and past a million and a half only the map is drawn.

```elixir
Tycho.Kino.Graph.new(conv_model, view: :map)
```

![The map view: one block per layer, colored by how much it moved in the last epoch](images/graph_map.png)

## The decision map

```elixir
Tycho.Kino.Decision.new(model, x, y, classes: ["no", "yes"])
```

![The decision map of a network at its seventh epoch on XOR: the samples on top, and the ten it still gets wrong outlined](images/decision.png)

For two inputs (or two chosen with `axes:`, the others on sliders): the class the network
picks at every point of the plane, stronger where it is sure, with the samples on top
and the ones it gets wrong outlined. An epoch slider goes back in time. With more than two
inputs, each sample is right or wrong with its own values of all of them, and the map is
drawn at those of the sliders: a sample can be right over the color of another class. Where
the network gives NaN the map is gray. For a single perceptron, `Tycho.Kino.Boundary` draws
just its line, and says why when there is none.

Notebooks: [`milestone1_perceptron.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/milestone1_perceptron.livemd), [`network_as_graph.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/network_as_graph.livemd),
[`game_agent.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/game_agent.livemd), [`compare_runs.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/compare_runs.livemd).
