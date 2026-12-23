# Tycho

Tycho is an observatory for neural network training in Elixir. It shows a training while
it happens, says what is going wrong and why, and lets you act on it before it ends.

* **Watch**: curves, the network as a graph, gradients, feature maps and attention, live
  in Livebook, in the terminal or in an HTML report.
* **Diagnose**: overfitting, dead neurons, loss spikes traced to the examples that caused
  them, wrong labels, the groups it fails on.
* **Steer**: pause, change the learning rate, stop at a finding, or fork the training and
  measure whether a change really helped.
* **Keep**: record every run, replay it, compare runs and seeds.

It works with Axon, with PyTorch (Lightning and Hugging Face too), or with any loop that
emits events. It never takes over your training loop.

![A network learning XOR, each neuron painted with what it responds to](guides/images/graph.png)

**It is young, and what it finds is a lead to check, not a verdict.** Several findings of 0.2
were wrong on data they had not met; 0.3 and 0.4 correct those known (see the
[changelog](CHANGELOG.md)). There will be others. When one looks off, please
[open an issue](https://github.com/RicardoSantos-99/tycho/issues) with the numbers it gave.

Training only **emits events** (`Tycho.emit/2`, through `:telemetry`) and widgets only
**listen**, so the same widgets work for a hand-written perceptron, an `Axon.Loop` or a
genetic algorithm. Named after Tycho Brahe, whose records of the sky let Kepler find its
laws (until December 2026 it was called TrainViz; its `.tvr` recordings still read).

In three lines, for an `Axon.Loop` in Livebook:

```elixir
Tycho.Kino.Curves.new()                    # a widget, in a cell before the training
loop |> Tycho.Axon.attach(record: "runs/first.tycho") |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 10)
Tycho.diagnose("runs/first.tycho")         # what went wrong, worst first
```

## Quick start

In Livebook:

```elixir
Mix.install([
  {:tycho, "~> 0.4"},
  {:axon, "~> 0.8"},
  {:kino_vega_lite, "~> 0.1"}
])
```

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

Widgets go **before** the training: they only see the runs that start after them.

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

The loss falls while the decision map closes into a circle (about 99% right after 30
epochs, a couple of seconds without EXLA). From there,
[`guides/getting_started.md`](guides/getting_started.md) and the table below.

## What it answers

One guide per question (also in `mix docs`). Widgets are `Tycho.Kino.<Name>`; most have a
module of the same name that works outside Livebook.

| Question | What answers it | Guide |
|---|---|---|
| Is the data sound? | `Tycho.Kino.Data`: class balance, NaN, outliers, duplicates, test rows copied from training, drift | [before_training](guides/before_training.md) |
| Is it learning? | `Curves`, `Progress` (with Pause and Stop), `Compare`, `Graph`, `Decision` | [is_it_learning](guides/is_it_learning.md) |
| Is it generalizing? | train against validation in `Curves`, `Confusion` | [generalizing](guides/generalizing.md) |
| Is something broken? | `Diagnosis` and `Tycho.diagnose/2`, `Health`, `Histograms`, `GradientFlow`, `Flight` (a loss spike traced to its examples) | [something_broken](guides/something_broken.md) |
| Is it fast enough? | `Performance`: where the time goes, and the bottleneck | [is_it_fast_enough](guides/is_it_fast_enough.md) |
| Which learning rate and optimizer? | `LRFinder` (range test), `Race` (optimizers on a 2D function) | [learning_rate_and_optimizers](guides/learning_rate_and_optimizers.md) |
| Which hyperparameters? | `Search`, with early stopping of the bad trials | [hyperparameters](guides/hyperparameters.md) |
| Is the difference real, or the seed? | `Seeds`, `Versus` | [is_the_difference_real](guides/is_the_difference_real.md) |
| What if I had changed it at epoch 30? | `Fork`, `WhatIf` (against placebo branches), live changes, checkpoints, breakpoints | [what_if](guides/what_if.md) |
| How is it learning? | `Landscape`, `Embeddings` (PCA, t-SNE, UMAP), `Sharpness` | [how_is_it_learning](guides/how_is_it_learning.md) |
| What is it getting wrong? | `Examples` (suspect labels, forgotten examples), `Confusion`, `Samples`, linked widgets | [what_is_it_getting_wrong](guides/what_is_it_getting_wrong.md) |
| Why this prediction? | `Attribution`, `Attention` | [why_this_prediction](guides/why_this_prediction.md) |
| What does a CNN see? | `Conv`: filters and feature maps | [convolutions](guides/convolutions.md) |
| For whom does it fail? | `Slices`: the groups where the errors concentrate | [for_whom_does_it_fail](guides/for_whom_does_it_fail.md) |
| Can its confidence be trusted? | `Calibration`, `Threshold` | [can_its_confidence_be_trusted](guides/can_its_confidence_be_trusted.md) |
| The target is a number, or a forecast | `Regression`, `Forecast` | [when_the_target_is_a_number](guides/when_the_target_is_a_number.md) |
| Several labels a row | `Labels`: how well each is told, and a threshold for each | [what_is_it_getting_wrong](guides/what_is_it_getting_wrong.md#several-labels-a-row) |
| Rows that are not like the others | `Anomaly`: what an autoencoder copies badly, a threshold, and which columns do not fit | [what_is_it_getting_wrong](guides/what_is_it_getting_wrong.md#rows-that-are-not-like-the-others) |
| An answer per pixel, or per word | what works on masks, and how to use the rest | [one_answer_per_pixel](guides/one_answer_per_pixel.md) |
| A training in PyTorch? | the `tycho` Python package, with Lightning and Hugging Face callbacks, and `tycho watch` with no notebook | [from_python](guides/from_python.md) |
| A loop without Axon? | `Tycho.emit/2`, `Tycho.Topology`, `Tycho.Loop`, `Tycho.Genetic` | [without_axon](guides/without_axon.md) |
| Record, compare, replay | `record:`, `Tycho.Runs`, the `Runs` table, `Tycho.replay/2` | [record_and_replay](guides/record_and_replay.md) |
| Outside Livebook | `Tycho.Terminal`, `Tycho.Report` (one HTML file, or a page that follows the training), `mix tycho` | [outside_livebook](guides/outside_livebook.md) |
| On another machine | `Tycho.Remote` | [training_elsewhere](guides/training_elsewhere.md) |

## Notebooks

Each one runs on its own in Livebook. Those marked *EXLA* compile with EXLA (and most
download MNIST through `scidata`).

**Start here**

* [`milestone1_perceptron`](notebooks/milestone1_perceptron.livemd): a perceptron, curves and boundary.
* [`network_as_graph`](notebooks/network_as_graph.livemd): XOR as a graph, with pause and stop.
* [`learning_rate`](notebooks/learning_rate.livemd): the range test, and its suggestion checked.
* [`overfitting`](notebooks/overfitting.livemd): memorizing noisy data; dropout and early stopping.
* [`diagnostics`](notebooks/diagnostics.livemd): a learning rate too high, caught and stopped.
* [`compare_runs`](notebooks/compare_runs.livemd): five configurations recorded and replayed.

**Data, speed and outputs**

* [`data_check`](notebooks/data_check.livemd) (*EXLA*): a table with the usual accidents, fixed before training.
* [`performance`](notebooks/performance.livemd) (*EXLA*): a CNN waiting over 90% of the time for its data.
* [`samples`](notebooks/samples.livemd) (*EXLA*): answers and reconstructions, epoch by epoch.

**How it learns**

* [`hidden_layers`](notebooks/hidden_layers.livemd): how each layer untangles three spirals.
* [`loss_landscape`](notebooks/loss_landscape.livemd): SGD, momentum and Adam on the same surface.
* [`optimizers`](notebooks/optimizers.livemd): five optimizers racing on hard functions.
* [`hyperparameter_search`](notebooks/hyperparameter_search.livemd): 30 trials, the bad ones stopped early.
* [`seeds`](notebooks/seeds.livemd): Adam against SGD over twenty seeds.
* [`sharp_minima`](notebooks/sharp_minima.livemd) (*EXLA*): small and large batches, and the minima they reach.

**What it gets wrong, and why**

* [`hard_examples`](notebooks/hard_examples.livemd): 10% wrong labels, found without being told.
* [`convolutions`](notebooks/convolutions.livemd) (*EXLA*): a CNN on MNIST, inside out.
* [`gradient_flow`](notebooks/gradient_flow.livemd) (*EXLA*): a gradient that fades through ten sigmoid layers.
* [`attention`](notebooks/attention.livemd) (*EXLA*): a small transformer reversing digits.
* [`slices`](notebooks/slices.livemd) (*EXLA*): census income: who the errors fall on.
* [`texts`](notebooks/texts.livemd) (*EXLA*): film reviews and the "n't" it cannot read.
* [`calibration`](notebooks/calibration.livemd) (*EXLA*): confidence that outgrows accuracy, and its fix.
* [`threshold`](notebooks/threshold.livemd) (*EXLA*): 1 fraud in 50: choosing the threshold by cost.
* [`regression`](notebooks/regression.livemd) (*EXLA*): house prices: a capped target and a leak.
* [`forks`](notebooks/forks.livemd) (*EXLA*): a training forked into three at epoch 5.
* [`what_if`](notebooks/what_if.livemd): would another change have helped, or was it chance?.
* [`loss_spikes`](notebooks/loss_spikes.livemd): three rows with an extra zero, found by their spikes.

**Beyond Axon, across machines, from Python**

* [`remote`](notebooks/remote.livemd): following, pausing and stopping a training on another node.
* [`python`](notebooks/python.livemd): a PyTorch training drawn, paused and steered.
* [`game_agent`](notebooks/game_agent.livemd): a game agent and its play styles.
* [`neuroevolution`](notebooks/neuroevolution.livemd): a genetic algorithm, without gradients.

## Stability

Tycho is at 0.4. With a model in Axon that reads a table, images or text, a panel does not show
a false number in silence: it measures what it can read, and refuses or warns of the rest.
[What works with what](guides/what_works.md) says which panel takes which kind of answer, in a
table that the tests check, and [Known limits](guides/known_limits.md) what is not told.

Meant to stay, with a deprecation first if it has to change: the core
(`Tycho.emit/2`, `Tycho.listen/3`, `Tycho.Axon.attach/2`, recording and replay,
`Tycho.Runs`, `Tycho.Control`, `Tycho.Checkpoint`, `Tycho.diagnose/2`, `Tycho.Report`,
`Tycho.Terminal`), the recording format (a newer Tycho reads older recordings), the
widgets and their shared options (`:run`, `:id`, `:classes`, `:features`, `:samples`,
`:inputs`), and the analyses with their `track/4`, `result/1` and `stop/1`.

**Experimental**, marked as such in their documentation, may still change in a 0.x version:
what if, forks, `Tycho.Loop`, the flight recorder, the Python package, the predictions and
samples that a training sends, remote trainings, hyperparameter search, seeds, two models
compared, landscapes and sharpness, optimizer races, genetic algorithms, attention and
attribution, t-SNE and UMAP, linked selections, and masks (one answer per pixel or word).

## Compatibility

Needs Nx 0.13 or later and, for the Axon loops, Axon 0.8 or later. The CI runs Nx 0.13 with
Axon 0.8 (the versions in `mix.lock`) and the newest releases, Nx 1.1 with Axon 0.9; what
changes on Axon 0.9 is in [getting started](guides/getting_started.md). The notebooks pin
Axon 0.8. Without EXLA everything runs on `Nx.BinaryBackend`.

## Tests

```bash
mix test
```

With Chrome or Chromium installed (or `CHROME=path`) it also opens every widget in a
headless browser; with Python 3.9 or later (or `PYTHON=path`) it runs a training in Python.
Then the widgets' JavaScript, the Python package, and a build with no optional dependency:

```bash
sh scripts/check_js.sh
```

```bash
python3 -m unittest discover -s priv/python/tests
```

```bash
sh scripts/check_bare.sh
```

## License

Copyright 2026 Ricardo Carvalho Santos.

Licensed under the Apache License, Version 2.0: see [LICENSE](LICENSE).
