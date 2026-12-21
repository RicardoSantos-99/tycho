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
were wrong on data they had not met, and 0.3 corrects those known (see the
[changelog](CHANGELOG.md)). There will be others. When one looks off, please
[open an issue](https://github.com/RicardoSantos-99/tycho/issues) with the numbers it gave.

Named after Tycho Brahe, who watched the sky so closely, and recorded it so well, that
Kepler found its laws in his records. (Until December 2026 it was called TrainViz: its
`.tvr` recordings still read.)

Training only **emits events** (`Tycho.emit/2`, through `:telemetry`) and widgets only
**listen**. That way the same visualizer works for a hand-written perceptron, for an
`Axon.Loop` and for genetic algorithms.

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
  {:tycho, "~> 0.3"},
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
[`guides/getting_started.md`](guides/getting_started.md) and the questions below.

## What it answers

Each question has a guide (`guides/`, also in `mix docs`) and at least one notebook.

### Before training: is the data sound?

Guide: [`guides/before_training.md`](guides/before_training.md).

* `Tycho.Kino.Data` and `Tycho.Data`: a look at the data before training: class
  balance in train and test, per-feature statistics and histograms, NaN, constant
  features, scales, outliers, duplicates (and those whose labels disagree), test rows
  copied from training, train/test drift; for images, the pixel range and the mean image
  of each class; for a numeric target, its distribution in train and test, far values,
  a cap, a long tail and the features that give it away. What deserves attention comes
  first, with what to do about it.

### Is it learning?

Guide: [`guides/is_it_learning.md`](guides/is_it_learning.md).

* `Tycho.Axon.attach/2`: hooks an `Axon.Loop` up to the visualizers, emitting every N
  steps. With `validation: {x, y}` it also evaluates a held-out set every epoch; the
  `validation_*` metrics go into the loop state too, so `Axon.Loop.early_stop/3` can use them.
* `Tycho.Kino.Curves`: live metric curves by step and, with validation, train ×
  validation by epoch with the best epoch marked (overfitting at a glance).
* `Tycho.Kino.Progress`: epoch out of total, steps per second, elapsed and remaining
  time, latest metrics, and **Pause** / **Stop** buttons (`Tycho.Control`).
* `Tycho.Kino.Compare`: several runs overlaid, one color per run, with
  TensorBoard-style smoothing, validation dashed in the run's color, and a table with the
  last and best value of each metric.
* `Tycho.Kino.Graph`: the network, two ways. **Neurons**, for dense networks: every
  unit and its strongest connections, a sample run through the network with the
  weights of any epoch, wide layers as grids, an image input drawn as the image (and
  you can draw on it), per-neuron heatmaps for two inputs. **Map**, for any Axon model
  (convolutions, residual connections, attention): one block per layer, dotted names
  grouped into boxes you open and close, each layer colored by how much it moves, its
  numbers and weight histogram on a click. See the options in `Tycho.Kino.Graph`.
* `Tycho.Kino.Decision`: a large decision map for any dense network: the class chosen
  at each point, a smooth boundary, samples with errors highlighted, a readout under the
  mouse.
* `Tycho.Kino.Boundary`: decision boundary of a linear classifier in 2D.

### Is it generalizing?

Guide: [`guides/generalizing.md`](guides/generalizing.md).

* `Tycho.Kino.Confusion`: confusion matrix every epoch, with precision, recall and F1
  per class; click a cell to see its examples, most confident errors first. Predictions
  run on the server with Nx, so any Axon classifier works (convolutional too).

### Is something broken?

Guide: [`guides/something_broken.md`](guides/something_broken.md).

* `Tycho.Kino.Diagnosis` and `Tycho.diagnose/2`: everything every analysis found,
  in one list, most serious first: the health checks and the timing, computed from the
  training's events, and what calibration, slices and the data check report, each with
  its source, its epoch and the widget that shows it. The reported findings are events:
  a recording keeps them, the HTML report opens with them, the terminal prints them.

* `Tycho.Kino.Health`: a panel of training problems as they appear (NaN, divergence,
  spikes, noisy loss, plateau, overfitting, exploding/vanishing gradients, dead ReLUs,
  updates too big, frozen layers), each with when it started and what to try; `halt_on:`
  stops the run on the chosen ones. The rules live in `Tycho.Health`, usable outside
  Livebook.
* `Tycho.Kino.Histograms`: per-layer distributions every epoch: weights (now × start
  and percentiles over time), gradients and activations, with dead and saturated neurons and
  on how many rows they were counted.
  Statistics are computed on the server, so it works for any size of layer, convolutions
  included.
* `Tycho.Kino.GradientFlow`: the gradient of every layer, epoch by epoch, as a
  heatmap on a log scale, and the relative weight update per layer: vanishing,
  exploding and dead gradients show where and since when.
* `Tycho.Kino.Flight`: a flight recorder for loss spikes (`flight: true` in the
  adapter). A step whose loss jumps keeps its batch and the weights before it, and the
  widget takes it apart: each example's share of the step's gradient (one long bar:
  one example carried the spike), its loss, target and prediction, and the layers the
  step went to. A spike is also a finding, so `:break` can pause right after it. A
  training in PyTorch takes its spikes apart itself (`flight=` in `run.start()`, or in
  the Lightning callback).

### Is it fast enough?

Guide: [`guides/is_it_fast_enough.md`](guides/is_it_fast_enough.md).

* `Tycho.Kino.Performance` and `Tycho.Performance`: where the time of a training
  goes, from timings the Axon adapter takes at every step: the steps themselves, waiting
  for the next batch, Tycho's own events, validation, gradients and weight copies
  after each epoch; steps and samples per second, compile time, memory, and the
  bottleneck named with what to try.

### Which learning rate, optimizer, hyperparameters?

Guides: [`guides/learning_rate_and_optimizers.md`](guides/learning_rate_and_optimizers.md),
[`guides/hyperparameters.md`](guides/hyperparameters.md),
[`guides/is_the_difference_real.md`](guides/is_the_difference_real.md).

* `Tycho.LRFinder.run/3` and `Tycho.Kino.LRFinder`: the learning-rate range
  test. A short run with the rate growing from tiny to huge, drawn live on a log axis,
  with a suggested rate (a tenth of that of the lowest loss), or a note that the loss did
  not clearly fall, or that it was lowest at the end (a rate that may diverge). Works with
  any Polaris optimizer.
* `Tycho.Race.run/3` and `Tycho.Kino.Race`: an optimizer race on a 2D function
  (Rosenbrock, Himmelblau, Rastrigin, Beale, a saddle, or your own), with Polaris's
  optimizers and `Nx.Defn` gradients. Each run is judged: reached a minimum (and when),
  stuck in a local minimum or at a saddle, diverged, or still moving. The widget animates
  the balls on a map or in 3D; click to move the start, slide each learning rate, switch
  the function.
* `Tycho.Search.run/3` and `Tycho.Kino.Search`: hyperparameter search. Ranges on
  a linear or log scale and choices, sampled at random (Monte Carlo), by Latin hypercube
  or Halton; trials in parallel; the median stopping rule stops the bad ones early. The
  widget draws each trial as it runs, colored by rank: in 3D (one hyperparameter per
  axis), as parallel coordinates or as one slice per hyperparameter, with the trials
  table, a rough importance of each hyperparameter (in gray where chance alone could give
  it), and each trial's curve on click.
* `Tycho.Seeds.run/3` and `Tycho.Kino.Seeds`: is the difference real, or luck of
  the seed? Each configuration trained over several seeds (in parallel; with the same
  seed, the same initial weights and batches, so the comparison is seed by seed). A
  plain verdict ("adam 0.04 is better than sgd in 20 of 20 seeds, by 0.126 to 0.185 of
  validation_loss", or "within the seeds' noise"), with Student's t intervals, the sign
  test, divergences and time per run. The widget draws the curves as a mean with a
  band, the final values as distributions and each seed's gain; a seed clicked is
  picked out everywhere. `Tycho.Seeds.from_runs/2` compares recorded runs.
* `Tycho.Versus` and `Tycho.Kino.Versus`: two models on the same examples. Which one
  errs less, by how much and how sure that is, with the rows that go together counted as
  one (`group:`), and where each beats the other: "new does better than old, by 0.036 to
  0.186 of regret; old does better where phase ≥ 0.756". With several runs of each, one
  per seed, it compares the two ways of training instead, and counts the luck of the seeds:
  "new does better in these runs, but another seed could change it".

### What if I had changed it at epoch 30?

Guide: [`guides/what_if.md`](guides/what_if.md).

* `Tycho.Fork` and `Tycho.Kino.Fork`: forks of a running training. At the end of
  an epoch its state (weights, optimizer's state, step count) is copied into new
  processes, each with one change (a learning rate, an optimizer, anything the loop is
  built from), which train on side by side and are drawn live, each line starting where
  it forked. A rule (`keep: [best: 2, after: 5]`) or a button stops the ones behind;
  a branch can fork again. Each branch is a run of its own, recorded with where it came
  from.
* `Tycho.Loop`: the same for a training written by hand, with nothing of Axon. Given the
  function that trains one epoch and the state it starts from (any term: weights, a
  population), it can be forked, asked "what if?", paused, stopped, checkpointed and trained
  on from a checkpoint.
* `Tycho.WhatIf` and `Tycho.Kino.WhatIf`: did the change help, or was it chance?
  A change is tried in a few branches and as many **placebo** branches start from the
  same state without it, paired by seed (same batches, same dropout masks). The placebo
  draws how far chance alone takes the training from that point; the verdict is the
  mean difference within the pairs with its interval, compared with that spread, with a
  warning for short horizons; and the examples it moved the same way in every pair,
  counted against the pairs with their roles swapped (what chance alone moves). A
  training in Python asks its own (`run.what_if`), or is asked from the widget and from
  breakpoints when given its epoch function; `new(run: name)` follows them, and
  `Tycho.WhatIf.recorded/2` reads them from a recording.
* Live changes (`Tycho.Control.change/2`): the learning rate of a running Axon
  training, read from and written to the optimizer's state, with a slider in
  `Tycho.Kino.Progress`; a checkpoint now. Each change is an event of the run.
* `Tycho.Checkpoint`: `checkpoint: true` keeps the best epoch (or every few, or on
  request) in the recording, with the whole training state; `load/2` it to predict,
  `resume/2` to train on from it.
* Findings that act (`Tycho.Diagnosis.act/2`, or `on:` in `Tycho.Kino.Diagnosis`):
  keep a checkpoint, lower the learning rate or stop when a finding appears.
  **Breakpoints**: `:break` stops the training at the end of the epoch where the
  finding appears (right after the step, for a loss spike), with a checkpoint, and says
  why; forks and what-ifs asked while it
  waits (`{:what_if, fork, change}` asks one as the finding appears) start from that
  state.

### How is it learning?

Guide: [`guides/how_is_it_learning.md`](guides/how_is_it_learning.md).

* `Tycho.Kino.Landscape`: the loss surface around the training and the path of each
  run on it, in 2D (colors and contour lines) or 3D (drag to turn), with an epoch slider.
  The plane is the PCA of the training (the path shows almost undistorted) or two
  filter-normalized random directions (the neighborhood of a minimum). Several runs
  share the plane, so optimizers can be compared. `Tycho.Landscape` does the
  computation, usable outside Livebook.
* `Tycho.Kino.Embeddings`: what each layer does with the data. The activations of a
  sample of inputs, projected to 2D or 3D with PCA and colored by class, epoch by epoch,
  with a slider and ▶; under it, how well a straight cut separates the classes in that
  layer (a linear probe). Any Axon model, convolutional too. `Tycho.Embeddings` does
  the computation. With `projections: [:tsne, :umap]`, t-SNE and UMAP layouts too
  (`Tycho.Manifold`, in plain Elixir), which keep neighborhoods that PCA flattens.
* `Tycho.Kino.Sharpness` and `Tycho.Sharpness`: how sharp the minimum each run
  ended in is. The final weights pushed in filter-normalized random directions at
  growing radii: loss × radius per run with a band over the directions, the *reach*
  (how far before the loss rises by 0.1), and the directions as spokes in 3D.

### What is it getting wrong, and why?

Guides: [`guides/what_is_it_getting_wrong.md`](guides/what_is_it_getting_wrong.md),
[`guides/why_this_prediction.md`](guides/why_this_prediction.md),
[`guides/convolutions.md`](guides/convolutions.md),
[`guides/for_whom_does_it_fail.md`](guides/for_whom_does_it_fail.md),
[`guides/can_its_confidence_be_trusted.md`](guides/can_its_confidence_be_trusted.md),
[`guides/when_the_target_is_a_number.md`](guides/when_the_target_is_a_number.md).

* `Tycho.Kino.Slices` and `Tycho.Slices`: for whom it fails. The error by group
  (by class, by range of a feature, by any label per row), at each epoch and over the
  epochs, with its uncertainty; the slices where the errors concentrate, found without
  being told the groups and said in words ("class = >50K and not occupation:
  Exec-managerial: 2.7× the average"); a group that gets worse while the average improves.
  `group:` says which rows go together (the positions of a game, the visits of a patient),
  so that a few bad ones do not look like a finding, and `confirm: 0.5` measures what it
  finds on rows it did not search. The error can be any, or one you already have. Texts are
  searched by their words and their length.
* `Tycho.Kino.Calibration` and `Tycho.Calibration`: whether a classifier's
  confidence can be taken at its word. The reliability diagram (the share right by
  confidence, against the diagonal), the confidence of right and wrong answers, ECE,
  NLL and Brier by epoch, the epoch from which the confidence outgrew the correctness,
  and the temperature that would fix it without changing an answer (`temperature/3`,
  `scale/2`). Top label or one class at a time.
* `Tycho.Kino.Threshold` and `Tycho.Threshold`: from which probability on to answer yes.
  For each threshold, how many of a class are found and how many false alarms come with
  them, with a line to drag; chosen by what each mistake costs, the share to find, the
  share to get right or how many there is time to look at.

* `Tycho.Kino.Regression` and `Tycho.Regression`: when the target is a number.
  Predicted × actual, residuals against the prediction and against any feature (with
  their mean in bins), their histogram, R², RMSE, MAE and bias, by epoch with a slider;
  the largest errors and the examples whose error grew; `inverse:` to measure a log or
  standardized target in its own units.
* `Tycho.Kino.Examples` and `Tycho.Examples`: the training examples the network
  finds hard. Each one is followed epoch by epoch and sorted: suspect labels (area
  under the margin), never learned, forgotten, unstable (forgetting events), easy,
  learned. A data map (confidence × variability), one tab per category with each
  example's curve, and `indices/2` and `rows/2` to act on them. On spirals with 10% of the
  labels flipped, all of the suspects were flipped, two in five of the flipped; on public data
  where the classes overlap, far fewer, and the labels a network learns by heart are hardly
  ever suspects. Without an Axon
  model, it follows the predictions a training sends itself (`Tycho.Examples.emit/3`,
  or `run.examples` from Python).
* `Tycho.Kino.Samples`: what the model produces, epoch by epoch, from a function of
  the weights: text, answers marked right or wrong against the expected ones, or images,
  one epoch at a time or as a timeline.
* `Tycho.Kino.Attribution` and `Tycho.Attribution`: which inputs pushed one
  prediction. Integrated gradients (checked for completeness), gradient × input or the
  plain gradient, for the class you pick, drawn over the image or as signed bars per
  feature, at any epoch. For a text, what each word weighs: the prediction without it.
* `Tycho.Kino.Conv` and `Tycho.Conv`: inside a convolutional network. The filters
  of every convolution as small pictures (red positive, blue negative), epoch by epoch
  with a slider, or as the change since the start; click one for its size over the
  epochs. The feature maps of each spatial layer for an example you pick, with the
  prediction at that epoch; a clicked filter is outlined in the maps it makes.
* `Tycho.Kino.Attention` and `Tycho.Attention`: the attention weights of a
  transformer for one input, every head of every layer, the mean of the heads and the
  rollout; any map large with its tokens, as a matrix or as lines. From weights you have
  (a Bumblebee output, with `Tycho.Attention.tokens/2` for the labels) or live while
  training, with an epoch slider.
* Inputs as images (`Tycho.Image`): when `x` is `{n, h, w}`, `{n, h, w, c}` or
  channels first, Examples, Confusion and Embeddings draw the examples as thumbnails
  (`image: {h, w}` for flat rows), with no dependency.
* Inputs as texts: when `x` holds the ids of words, `text:` says what each row says, and
  the widgets show the sentences: Examples, Confusion, Embeddings, Regression, Slices,
  Versus, Data and Attribution.
* Linked widgets (`Tycho.Selection`): Embeddings, Confusion, Examples and
  Attribution given the same data follow each other. Click a point, an example of a
  confusion cell or a row of the hard examples, and the others pick the same row:
  Examples opens it, Confusion outlines it in its cell, Embeddings circles it and
  Attribution explains it (adding it to its examples if needed). `link:` names a group
  or turns it off.

### Can I watch a PyTorch training here?

Guide: [`guides/from_python.md`](guides/from_python.md).

* `Tycho.Python` and the `tycho` Python package (in `priv/python`, no
  dependencies): a training in PyTorch, Lightning or the Hugging Face Trainer sends the
  events of an Axon training (start, steps, epochs with their metrics, end). Inside
  Livebook, from a Python cell through Pythonx (`tycho.Run(name, pid=tv)`); on
  another machine, by writing a recording that `Tycho.Remote.tail/2` follows
  (`path=`). Every widget that draws metrics draws it; a recording, the runs table and
  the report take it as any run.
* Pause, Stop and the learning rate go back: `run.step` waits while paused and returns
  `False` once stopped; the optimizer's `param_groups` (and a scheduler's base rates)
  take a new rate. The end of an epoch waits for Tycho's decision on it, so a
  breakpoint pauses the training right there. `tycho.lightning.TychoCallback` and
  `tycho.hf.TychoCallback` do it all for Lightning and the Hugging Face Trainer.
* The examples it gets wrong: `run.examples(labels, probs=...)` each epoch sends four
  numbers per example of a fixed sample (the probability of its label, its margin, the
  class predicted and its probability), and `Tycho.Kino.Examples.new/1` sorts them
  as it does for Axon models: suspect labels, never learned, forgotten, easy.
* What if, against chance: `run.what_if(change, epoch, state)` tries a change in a few
  branches against as many placebo branches from the same point, seeded in pairs (same
  batches, same dropout), and puts the training back as it was afterwards;
  `Tycho.Kino.WhatIf.new(run: name)` gives the verdict as for an Axon training. With
  `run.start(train=epoch, state={...})`, the widget (**What if?**, **Continue with
  it**) and the breakpoints ask it while it trains. The callbacks of Lightning and the
  Hugging Face Trainer are asked with nothing more: each branch is a trainer of its own,
  resumed from a checkpoint of the training taken at the end of the epoch.
* The weights stay in Python.

### Beyond Axon, across runs, outside Livebook

Guides: [`guides/without_axon.md`](guides/without_axon.md),
[`guides/record_and_replay.md`](guides/record_and_replay.md),
[`guides/outside_livebook.md`](guides/outside_livebook.md),
[`guides/training_elsewhere.md`](guides/training_elsewhere.md).

* `Tycho.Terminal.start/1`: a training's progress in the terminal, for scripts and
  servers: a line per epoch with the metrics, a sparkline of the loss and the time left,
  a progress bar during the epoch, the problems `Tycho.Health` finds as they appear.
* `Tycho.Report.write/3`: a run as one self-contained HTML file (header, final and
  best metrics, curves by epoch and by step, and the widgets its events allow: Health,
  Performance, histograms, gradient flow, the network), opening offline in any browser.
  `examples/mnist.exs` trains MNIST from a script, with both.

* `run:` in `Tycho.Axon.attach/2` and in the widgets keeps trainings apart in the same
  notebook; `hyperparams:` records each one's configuration, and `modes: [regret: :min]`
  says which way a metric of yours is better.
* `record:` in `Tycho.Axon.attach/2` (or `Tycho.record/2`): every training saved to
  a folder with what describes it: hyperparameters, model, data fingerprint, backend,
  versions, git commit, note, tags, and at the end its status, duration, final and best
  metrics. `Tycho.Runs` lists them (filters by status, tag, name, hyperparameter),
  shows where their configurations differ, annotates them and replays them;
  `Tycho.Kino.Runs` is the table: sort, filter, overlay curves, and open a run in
  every widget its events allow. `Tycho.replay/2` plays any recording back, at the
  original pace or instantly.
* `Tycho.Remote`: a training on another machine, drawn by the widgets here as if it
  ran here. `follow/2` connects to its node and receives its events (the metrics; the
  weights only when asked, or only some layers), or reads its recording there as it
  grows; `tail/2` reads a recording from a shared folder. Opened late, it still gets the
  history from the recording; a dropped connection is retried. Pause and Stop
  (`Tycho.Control`, the buttons of `Tycho.Kino.Progress`) go back through the node
  or through a file next to the recording.
* `Tycho.Topology.new/2`: describes a network without Axon; every widget accepts it in
  place of a model.
* `Tycho.Genetic`: emitter for genetic algorithms and neuroevolution. `generation/3`
  emits the population's fitness and the best individual's weights, so every widget
  works; `size/1`, `to_params/2` and `predict/3` treat a genome as a network's weights.
* `Tycho.Kino.Generations`: the population generation by generation: every
  individual, quartiles, best, mean, worst, record, the generation's histogram and gene
  diversity.
* Large models: beyond 16 layers, Histograms draws one panel per block of layers and
  Health names blocks in its alerts (`Tycho.Blocks`: Bumblebee-style names such as
  `encoder.blocks.3.ffn.output` are grouped by block, others in consecutive runs).

## Notebooks

Each one runs on its own in Livebook. Those marked *EXLA* compile with EXLA (and most
download MNIST through `scidata`); the others run on Nx's default backend.

### Start here

* [`milestone1_perceptron.livemd`](notebooks/milestone1_perceptron.livemd): a perceptron, curves and boundary.
* [`network_as_graph.livemd`](notebooks/network_as_graph.livemd): XOR with the graph, heatmaps and the progress
  panel (pause and stop).
* [`learning_rate.livemd`](notebooks/learning_rate.livemd): finding a learning rate with the range test, then
  checking the suggestion against ten times less and ten times more.
* [`overfitting.livemd`](notebooks/overfitting.livemd): a network memorizing noisy data: train × validation,
  dropout and a small network compared, and early stopping.
* [`diagnostics.livemd`](notebooks/diagnostics.livemd): healthy training × a learning rate that is too high,
  with histograms and the health panel, and a broken run stopped automatically.
* [`compare_runs.livemd`](notebooks/compare_runs.livemd): the same XOR with five optimizer and learning rate
  configurations, saved to disk and replayed.

### Data, speed and outputs

* [`data_check.livemd`](notebooks/data_check.livemd) (*EXLA*): a table of loan applications with the usual accidents
  (a typo, missing values, a batch appended twice, a leaky split): trained as it is, the
  loss is NaN; the check says what to fix, and the same network then learns. MNIST for
  comparison.
* [`performance.livemd`](notebooks/performance.livemd) (*EXLA*): a CNN on MNIST whose data augmentation, run in the
  data stream without a compiler, leaves it waiting 97% of the time; the same compiled,
  over twenty times faster; a validation set too large for short epochs; batch sizes.
* [`samples.livemd`](notebooks/samples.livemd) (*EXLA*): a network learning to add two-digit numbers, its answers
  followed epoch by epoch (the units digit right long before the tens), and an
  autoencoder's reconstructions of MNIST digits sharpening.

### How it learns

* [`hidden_layers.livemd`](notebooks/hidden_layers.livemd): three tangled spirals, and how each layer bends them
  until a straight cut separates them.
* [`loss_landscape.livemd`](notebooks/loss_landscape.livemd): SGD, momentum and Adam from the same starting
  point, on the same loss landscape, in 2D and 3D.
* [`optimizers.livemd`](notebooks/optimizers.livemd): SGD, momentum, Nesterov, RMSprop and Adam racing on
  Rosenbrock's valley, Rastrigin's local minima, a saddle, Himmelblau's four minima and a
  narrow bowl.
* [`hyperparameter_search.livemd`](notebooks/hyperparameter_search.livemd): 30 trials of learning rate, width and
  weight decay on the spirals, two thirds of them stopped early; the good region in 3D, and the
  best configuration against a default.
* [`seeds.livemd`](notebooks/seeds.livemd): Adam against SGD over twenty seeds on the spirals: Adam
  wins 15 of them, within the seeds' noise; the learning rate decides more than the
  optimizer; and what sharing the seeds buys.
* [`sharp_minima.livemd`](notebooks/sharp_minima.livemd) (*EXLA*): the same MNIST network trained with a batch of 32
  and a batch of 2000 from the same start; the large batch ends in a sharper minimum,
  with no consistent difference in test accuracy.

### What it gets wrong, and why

* [`hard_examples.livemd`](notebooks/hard_examples.livemd): spirals with 10% wrong labels; the widget finds
  them without being told, and training again without them.
* [`convolutions.livemd`](notebooks/convolutions.livemd) (*EXLA*): a small CNN on MNIST (through `scidata`, with EXLA):
  its filters and feature maps, the digits it confuses, the hard and the mislabeled
  ones, how its layers arrange the classes (PCA, t-SNE and UMAP), and which pixels
  pushed each prediction.
* [`gradient_flow.livemd`](notebooks/gradient_flow.livemd) (*EXLA*): the same ten-layer network with sigmoids, whose
  gradient fades by about five orders of magnitude toward the input and never learns, and with
  ReLUs.
* [`attention.livemd`](notebooks/attention.livemd) (*EXLA*): a two-layer transformer written with Axon learning to
  reverse a sequence of digits, and the anti-diagonal its attention draws.
* [`slices.livemd`](notebooks/slices.livemd) (*EXLA*): the 1994 US census (income above 50,000 dollars):
  the error by class, sex, marital status, the slices found, the cross of sex and
  income that the error by sex alone hides, and one diagnosis gathering the data check,
  the timing, calibration and slices, read back from the recording.
* [`texts.livemd`](notebooks/texts.livemd) (*EXLA*): film reviews, good or bad, read by an average of word
  embeddings: the slices find that it cannot read "n't", the weight of each word shows it
  on a sentence, and a fix is measured over four seeds, with and without a negation.
* [`calibration.livemd`](notebooks/calibration.livemd) (*EXLA*): a network too large for its data, trained
  too long: its accuracy holds while its confidence climbs, and temperature scaling,
  fitted on validation and judged on a test set, takes it back without changing an
  answer.
* [`threshold.livemd`](notebooks/threshold.livemd) (*EXLA*): 1 payment in 50 is a fraud: what every
  threshold would find, one chosen by what the mistakes cost, which halves it on the test
  set, and why a weight in the loss ends up in the same place.
* [`regression.livemd`](notebooks/regression.livemd) (*EXLA*): California housing prices: a target capped at
  500,000 dollars, a leak made on purpose, the errors and their geography, and a second
  training on the log of the price.
* [`forks.livemd`](notebooks/forks.livemd) (*EXLA*): California housing again, trained with a learning
  rate too low; at epoch 4 it forks into three (ten and three times the rate, SGD with
  momentum), a rule keeps the best two five epochs later, the best checkpoint of all is
  loaded and trained on.
* [`what_if.livemd`](notebooks/what_if.livemd): three spirals with mislabeled points; at epoch 8, would a
  lower learning rate, a higher one, no dropout or more dropout have helped? Each
  against its placebo branches, with the examples each change moved, and what one
  branch against the training would have said instead. Then the same training with a
  breakpoint: it stops at the plateau and tests a lower learning rate from there.
* [`loss_spikes.livemd`](notebooks/loss_spikes.livemd): house prices with three typed with an extra zero; the
  loss spikes at the same batches every epoch, the flight recorder names the example
  that carried each, and fixing the three rows more than halves the held-out error.

### Beyond Axon, across machines, from Python

* [`remote.livemd`](notebooks/remote.livemd): a second node on the same computer plays the GPU box; the
  notebook follows its training (the regression widget predicting from the weights that
  cross), pauses and stops it, then reads another training from its recording as it is
  written.
* [`python.livemd`](notebooks/python.livemd): a PyTorch network on California housing, in Python cells,
  drawn by the progress widget and the comparison: paused, its learning rate halved and
  stopped from the widget, then a second run with SGD, both recorded; and a what-if
  from Python, a lower learning rate against placebo branches, with three pairs and
  with eight from the same point; then three prices typed with an extra zero, which
  the flight recorder finds, along with an island district the standardization blows
  up.
* [`game_agent.livemd`](notebooks/game_agent.livemd): a game agent with named inputs and outputs, decision
  map, confusion matrix and a comparison of play styles.
* [`neuroevolution.livemd`](notebooks/neuroevolution.livemd): a genetic algorithm solving XOR without gradients
  and evolving a runner that learns to jump over obstacles.

## Guides

The ExDoc guides (`mix docs`, in `guides/`) answer one question each, the same as the
sections of *What it answers*; start with `guides/getting_started.md`.

## Stability

Tycho is at 0.3. What is meant to stay as it is, with a deprecation first if it has to
change:

* **the core**: `Tycho.emit/2` and `Tycho.listen/3`, `Tycho.Axon.attach/2`,
  `Tycho.record/2` and `Tycho.replay/2`, `Tycho.Runs`, `Tycho.Control`,
  `Tycho.Checkpoint`, `Tycho.diagnose/2`, `Tycho.Report` and `Tycho.Terminal`, and the
  recording format (a newer Tycho reads older recordings);
* **the widgets** (`Tycho.Kino` lists them), which all follow the same rules: built
  with `Tycho.Kino.<Name>.new`, model then data (`model, x, y`) then options; `:run`
  and `:id` everywhere; `:classes`, `:features`, `:samples` (a number of rows) and
  `:inputs` (a tensor of inputs) mean the same thing in every widget;
* **the analyses** (`Tycho.Calibration`, `Tycho.Threshold`, `Tycho.Examples`,
  `Tycho.Regression`, `Tycho.Slices`, `Tycho.Data`, `Tycho.Health`...), with their
  `track/4`, `result/1` and `stop/1` where they have them.

**Experimental**, marked as such in their documentation, may still change in a 0.x
version: what if (`Tycho.WhatIf`), forks, `Tycho.Loop`, the flight recorder, the Python package and
`Tycho.Python`, remote trainings, hyperparameter search, seeds, two models compared,
landscapes and sharpness, optimizer races, genetic algorithms, attention and
attribution, t-SNE and UMAP, and linked selections. The building blocks behind the widgets
(`Tycho.Topology`, `Tycho.Architecture`, `Tycho.Conv`, `Tycho.Embeddings`...) keep the
shape their widgets need.

## Compatibility

Needs Nx 0.13 or later and, for the Axon loops, Axon 0.8 or later. Tested with Nx 0.13 and
Axon 0.8 (the versions in `mix.lock`) and with Nx 1.1 and Axon 0.9 (the newest releases); the
CI workflow (`.github/workflows/ci.yml`) runs both. On Axon 0.9,
`Axon.Loop.run/4` returns the loop state (`Tycho.Axon.model_state/1` takes the weights out of
it, on either version), and a loop halted by another handler (such as
`Axon.Loop.early_stop/3`) needs `Tycho.Axon.run/4` to send the `:done` event. The
notebooks pin Axon 0.8.

Without EXLA the analyses run on `Nx.BinaryBackend`; the matrix products they need
(projections, linear probe, the landscape of a dense network) use plain Erlang lists
there, several times faster than `Nx.dot` on that backend.

## Tests

```bash
mix test
```

With Chrome or Chromium installed (or `CHROME=path`), `mix test` also opens every widget
in a headless browser (`test/browser_test.exs`); without it those tests are skipped,
except on CI.

```bash
sh scripts/check_js.sh
```

The tests of the Python bridge (`test/python_test.exs`) run a training in Python 3.9 or
later (`python3`, or `PYTHON=path`); the Python package has tests of its own, and those
of the Lightning and Hugging Face callbacks run where those libraries are installed:

```bash
python3 -m unittest discover -s priv/python/tests
```

```bash
sh scripts/check_bare.sh
```

checks that Tycho compiles, without a warning, with none of its optional dependencies.

## License

Copyright 2026 Ricardo Carvalho Santos.

Licensed under the Apache License, Version 2.0: see [LICENSE](LICENSE).
