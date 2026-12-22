# Outside Livebook

Much training runs as a script (`mix run`, `elixir train.exs`) or on a server, where
there is no notebook to draw in. Tycho works there too: progress in the terminal
while it trains, the run recorded to disk, and a report to open afterwards in any
browser.

```elixir
Tycho.Terminal.start()

model
|> Axon.Loop.trainer(:categorical_cross_entropy, :adam)
|> Tycho.Axon.attach(
  run: "mnist",
  model: model,
  loss: :categorical_cross_entropy,
  validation: {x_test, y_test},
  record: [path: "runs", data: x]
)
|> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5)

[run | _] = Tycho.Runs.list("runs", name: "mnist")
Tycho.Report.write(run, "mnist-report.html")
```

`examples/mnist.exs` is this, complete: `elixir examples/mnist.exs` trains a small
convolutional network on MNIST with EXLA.

## In the terminal

`Tycho.Terminal.start/1` prints a line when a run starts (epochs, parameters,
hyperparameters), one per epoch with its metrics, a sparkline of the loss so far, the
epoch's duration and the time left, the problems `Tycho.Health` finds as they
appear (with what to try), and a last line with the run's status, duration and best
metric:

    ▶ mnist · 2 epochs · 5.3 k parameters · batch=128 lr=0.001 optimizer=:adam
    ✓ epoch 1/2  loss 0.4713 ▄  accuracy 0.8701  val_loss 0.1988  val_accuracy 0.9410  2.4 s  ETA 2.4 s
    ✓ epoch 2/2  loss 0.1357 █▁  accuracy 0.9592  val_loss 0.1322  val_accuracy 0.9570  1.7 s
    ■ mnist completed in 4.1 s · best val_loss 0.1322 (epoch 2)

(`elixir examples/mnist.exs 2`, with EXLA on a laptop's CPU.)

On an interactive terminal a progress bar is redrawn in place during each epoch; in a
log (CI, a file) it is left out, and so are the colors (`progress:` and `color:`
decide). `run:` follows one run only, `metrics:` picks the metrics to print, `device:`
writes elsewhere than the standard output. The bar is fitted to the terminal's width: on
a narrow one, what does not fit is left out, from the end, so that it never wraps.

Epochs count from 1 in every line, the best's and the problems' too (`step 4 (epoch 1)`
is in the first epoch). A run resumed from a checkpoint goes on from its epoch
(`epoch 5/10`), with the time left of the epochs ahead. A metric that became NaN or
infinite is written as such (`loss NaN`, `val_loss ∞`), and the last line says it:

    ■ mnist completed in 368 ms · loss NaN from epoch 1 (and 2 other metrics)

While two runs train at the same time, each line starts with its run's name
(`✓ second · epoch 2/3 ...`). It also prints a recording followed with
`Tycho.Remote.tail/2`, with the times the training took, not those of the reading.

## The report

`Tycho.Report.write/3` turns a run (or a recording's path) into one HTML file. It
holds the run's header (status, duration, hyperparameters, model, data fingerprint,
backend, versions, git commit, note, tags), its final and best metrics, its curves by
epoch (training and validation together) and by step, and then the analyses its events
allow: Health, Performance, the weight histograms, gradient flow, generations, the
network. Those are the notebook's own widgets, fed the run's events and kept as they
look at the end, with their JavaScript inside the file: it opens offline, can be
attached to an issue or a pull request, and needs nothing installed to read.

A metric that became NaN or infinite is said so at the top, in the table of metrics and
above its curve, with the epoch it happened at. A run resumed from a checkpoint, or a
branch, says which epochs it trained ("epochs 3 to 7").

The report is a picture of the end of the run: the widgets can be explored (hover,
sliders over the epochs they kept, tabs) but not asked for something new, since there
is no server behind them. Of a long run, the weights are shown at 60 epochs at most, and
the network drawn with every weight at as many as fit in about half a million weights, so
that the file stays a few megabytes: a run of 3,000 epochs recorded in 309 MB gives a
report of 7 MB, written in 18 seconds. The widgets need Kino in the project, even in a script
(`{:kino, "~> 0.14"}`); without it the report has the header and the curves.

Options: `run:` (which run of a file), `title:`, `analyses:` (a subset), `smoothing:` and
`max_points:` for the curves by step.

## Following it in a browser

`Tycho.Report.serve/2` gives the report of a training while it trains, in a page that follows it:

```elixir
Tycho.Report.serve("runs")
#=> %{url: "http://localhost:4040", pid: #PID<0.312.0>}
```

From a shell, in a project that has Tycho:

```bash
mix tycho watch runs                # the same page
mix tycho report runs/mnist.tycho   # the report, in a file
mix tycho diagnose runs/mnist.tycho # what was found, as text
mix tycho runs runs                 # the runs of a folder
```

Of a folder it shows the newest training, and the next one when it starts. The report is written
again as the recording grows, while a page is open to show it: every two seconds, or less often
when it takes long to write, so as not to slow a training on the same machine down. The new one takes the place of the old one without
moving the reader; once they press something in it (a tab, an epoch), it waits, and a button says
what is new. Pause, Stop and the learning rate (of a training that lets it be changed:
`Tycho.Control.change/2`) reach the training through the recording's `.control` file, as from
`Tycho.Remote.tail/2`.

The page is served to this machine only. For a training on another, run it there and open a tunnel
(`ssh -L 4040:localhost:4040 gpu-box`), or here, on a recording in a shared folder.

## Tested in a browser

Every widget's JavaScript is checked in a headless Chrome (`test/browser_test.exs`, run
by `mix test` when Chrome or Chromium is found, and always on CI): each widget is fed
the events of real trainings, opened once from its first state followed by every event
it sent, as Livebook delivers them, and once from its last state, and must draw
without errors. The requests a widget makes to its server when it opens (the maps of
an example, a projection's history) are answered by that server and delivered in turn.
The same check runs on a report.
