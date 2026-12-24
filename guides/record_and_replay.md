# Record, list and replay runs

The simplest way: let the adapter record every training to a folder.

```elixir
model
|> Axon.Loop.trainer(:categorical_cross_entropy, :adam)
|> Tycho.Axon.attach(
  run: "adam 0.01",
  hyperparams: [optimizer: :adam, lr: 0.01],
  record: [path: "runs", note: "first try", tags: [:baseline], data: x_train]
)
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 10)
```

`record: "runs"` writes one file per training in that folder (`runs/adam-0.01-<time>.tycho`);
`record: "runs/adam.tycho"` writes to that file. The keyword form also takes `params: false`
and `git: false`. By hand, for any training:

```elixir
rec = Tycho.record("runs/adam.tycho", run: "adam", model: model)
# ... train with Tycho.Axon.attach(run: "adam") ...
```

The recorder is a listener like any widget: it saves every event of the run (steps,
epochs with their weights and gradients, generations) with its time, and stops by
itself at the run's `:done` event (`until: :stop` waits for `Tycho.Recorder.stop/1`
instead). `params: false` keeps only the metrics, for much smaller files. Recording to
an existing file appends to it.

With `validation: {x, y}` and `predictions: true`, what the model answers for those rows is
recorded too, at each epoch: the report then has the confusion matrix, the calibration and where
the model fails (or, of several labels a row, how well each one is told, and of an autoencoder, the rows it
copies worst), long after the model and the data are gone (some 70 KB an epoch, for three
classes). The rows themselves are recorded only when asked: `predictions: [inputs: true,
features: names]`.

## What a run carries

A recording starts with what is needed to understand it weeks later: the
hyperparameters, the model's layers, a fingerprint and the shapes of the data (`data:`,
the same fingerprint `Tycho.Selection` uses, so two runs on the same data are seen
as such), the backend and compiler, the versions of Elixir, OTP, Nx, Axon and Tycho,
the git commit and whether the tree was dirty, the start time, a note and tags. When the
recorder stops it adds a summary of each run: status, duration, epochs, the history of
epoch metrics, the final and best ones, and what the events hold.

```elixir
Tycho.Runs.list("runs")
#=> [%Tycho.Run{name: "adam 0.01", status: :completed, epochs: 10,
#     metrics: %{"loss" => 0.08, ...}, best: %{"loss" => {0.07, 8}, ...}, ...}, ...]

Tycho.Runs.list("runs", status: :completed, tag: "baseline", hyperparams: [optimizer: :adam])
|> Tycho.Runs.differences()
#=> %{"lr" => [0.01, 0.1]}
```

Listing reads only the headers and summaries, not the weights, so a folder of large
recordings lists quickly (1,000 recordings of 50 epochs: 0.7 s; a 426 MB recording of
3,000 epochs: 0.18 s). A file in the folder that is not a recording is left out, and the
log says so. The status is `:completed`, `:halted` (early stopping or the
Stop button), `:stopped` (the recorder stopped before the training ended), `:running`
(its recorder is open in this node) or `:interrupted` (the recording ends without an end: the
node went down, the cell was stopped, the training raised and was started again, which makes a
run of its own, or `Axon.Loop.early_stop/3` halted it without `Tycho.Axon.run/4`). A training
that raises does not say so, and its run stays `:running` until that cell runs again or is
gone: the table says when something was last written.
Recordings made before these headers are read from their events and list the same way. The
duration counts from the start to the last event, the time the run was paused included.

A training that was cut (the machine went down, the night was over) and goes on from a
checkpoint, recorded in the same file and under the same name, is one run: its
history, steps and duration add up, and the table, the report, the diagnosis, the
checkpoints and `Tycho.Runs.replay/2` have all of it. An epoch that was done again counts as
it was the second time. One that starts from the middle of a training that ended is another
way on from there, and a run of its own.

`metrics` and `best` hold numbers only. A metric that became NaN or infinite is in
`:diverged`, with the first epoch it was not a number (`%{"loss" => {3, :nan}}`), and the
runs table shows it beside the status, so a run that blew up does not pass for one that
never measured it.

A note, tags and artifacts (checkpoints, reports, exported configurations, by path) can
be added later; they are appended to the file, never rewriting it (only a last event that was
cut halfway, as when the node went down while writing it, is taken off first):

```elixir
Tycho.Runs.annotate(run, note: "best so far", tags: ["baseline"])
Tycho.Runs.annotate(run, artifact: {:checkpoint, "checkpoints/adam.nx"})
```

## The runs table

```elixir
Tycho.Kino.Runs.new("runs")
```

![The table of recorded runs, with three picked and compared](images/runs.png)

A table of the runs to sort and filter, with the hyperparameters that differ between
them and their best metrics. Pick runs to overlay their curves and see where their
configurations differ; click one for everything it carries, and edit its note and tags.
**Open** shows it in every widget its events allow (curves, Health, Histograms,
GradientFlow, Performance, Generations, the graph), without choosing them by hand;
**Compare** sets the picked runs side by side in `Tycho.Kino.Compare`.

## Replay

Another day, in another notebook:

```elixir
Tycho.Kino.Compare.new()
```

```elixir
Tycho.replay("runs/*.tycho")
```

The widgets redraw as if the training were happening: curves, comparisons, the loss
landscape, the graph. `speed: 1` reproduces the original pace (`speed: 10`, ten times
faster); the default is everything at once. `as: "adam (yesterday)"` replays under
another name, to set it next to today's run. `Tycho.Runs.replay/2` does the same for
runs from `Tycho.Runs.list/2`, and `Tycho.Runs.events/1` (or
`Tycho.Recorder.read/1`, for a whole file) gives the events for your own analysis.

Compare shows every run replayed. The panels that follow one training at a time (Health,
Curves, Progress, and those of the model: Confusion, Histograms...) start over at each
run and end with the last one; Health, Curves and Progress say which one they show and which came
before. `only: "adam"` replays one run, or `run: "adam"` keeps a panel on it.

On Axon 0.9, a run halted by `Axon.Loop.early_stop/3` only ends with a `:done` event
when it is run with `Tycho.Axon.run/4`: use it, or `until: :stop`.

Notebook: [`compare_runs.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/compare_runs.livemd) (five configurations of the same XOR, recorded to a
folder, listed in the runs table and replayed).
