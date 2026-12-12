# Which hyperparameters?

```elixir
Tycho.Kino.Search.new()
```

![Thirty trials in three dimensions, the best ones darker, and which hyperparameter mattered](images/search.png)

```elixir
space = %{
  lr: {:log, 1.0e-4, 0.3},
  units: {:log_int, 4, 64},
  optimizer: [:adam, :sgd]
}

result =
  Tycho.Search.run(
    space,
    fn config, run ->
      model(config.units)
      |> Axon.Loop.trainer(:categorical_cross_entropy, optimizer(config), log: 0)
      |> Tycho.Axon.attach(
        run: run,
        hyperparams: config,
        model: model(config.units),
        loss: :categorical_cross_entropy,
        validation: {x_val, y_val}
      )
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
    end,
    trials: 30,
    prune: :median
  )

result.best.config
```

`Tycho.Search.run/3` samples configurations from the space, trains each one under a
run name of its own and keeps the best value of the metric (`"validation_loss"` when the
trials report it, from the epochs that do). The samplers are `:random` (Monte Carlo, the
default), `:latin` (Latin hypercube) and `:halton`; the last two cover each range more
evenly with few trials, and their best trial lands a little closer to the optimum in most
cases. `prune: :median` stops a trial that is worse than the median of the others at the
same epoch, so bad configurations cost a fraction of a training: on searches of 30 trials
over real trainings (six sets of public data), it used about half of the epochs and kept
the same best in 73 to 97 searches in 100; the loss of the one it kept, on rows none of
them saw, was worse by 0.0002 to 0.017 on average, where the 30 trials spread over 0.04 to
0.32.

A trial that diverges (its metric not a number at the end) fails, and is never the best.
So does one the search heard nothing from, with the reason: most often, the run name it
received was not given to the training.

The widget draws every trial as a point as it trains: in 3D with one hyperparameter per
axis (log ranges on log axes), as parallel coordinates for more than three, or as one
slice per hyperparameter. The best trials are dark blue, the worst pale, pruned ones fade:
the good region shows up as a cluster. Click a trial for its configuration and curve;
under the chart, how much each hyperparameter seems to matter, in gray where chance alone
could give it with that many trials (`Tycho.Search.beyond_chance/3`).

Notebook: [`hyperparameter_search.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/hyperparameter_search.livemd) (30 trials on the spirals, two thirds pruned, and the
best configuration against a default).
