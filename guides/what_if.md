# What if I had changed it at epoch 30?

Halfway through a training, the curves suggest another choice might have been better: a
higher learning rate, another optimizer. The usual answer is to start again with it,
from zero. Here the answer is to change the running training, or to fork it.

## Change it while it trains

```elixir
Tycho.Kino.Progress.new(run: "adam")
```

With `Tycho.Axon.attach/2`, the progress widget has a slider for the **learning rate**
(÷2 and ×2 beside it) and a **Checkpoint** button. The same from code:

```elixir
Tycho.Control.change("adam", {:learning_rate, 3.0e-4})
Tycho.Control.change("adam", {:learning_rate_by, 0.5})
Tycho.Control.change("adam", :checkpoint)
```

The change is applied between two steps. The optimizers of `Polaris.Optimizers` built
with a constant learning rate keep it in their state (as `Axon.Loop.reduce_lr_on_plateau/3`
assumes), which is where it is read and written: no wrapper is needed. A schedule, or an
optimizer of another shape, cannot be changed this way, and the change says so.

Each change is a `:change` event: the widget lists it with its epoch and step, and a
recording keeps it, so a curve that bends can be explained weeks later.

## Checkpoints

```elixir
loop |> Tycho.Axon.attach(run: "adam", record: "runs", checkpoint: true)
```

`checkpoint: true` keeps the training's state each time the validation loss (or the
loss, without validation) is the best so far; `checkpoint: [best: "validation_accuracy",
every: 10]` by another metric, and every 10 epochs. A checkpoint is the whole step state
of the loop: the weights, the optimizer's state, the step count. It goes out as an
event, so a recording keeps it.

```elixir
Tycho.Checkpoint.list("runs/adam.tycho")
best = Tycho.Checkpoint.load("runs/adam.tycho")            # epoch: :best, :last or n
Axon.predict(model, Tycho.Checkpoint.model_state(best), x)

loop |> Tycho.Checkpoint.resume(best) |> Axon.Loop.run(data, %{}, epochs: 10)
```

`resume/2` sets a loop built like the original to train on from the epoch after the
checkpoint, and `epochs: 10` trains 10 more. The training goes on as the one that was not
stopped: the same losses and weights, to the last bit, when the data comes in the same order
(measured with Adam, SGD with momentum, a schedule, dropout and batch normalization). The
learning rate is the checkpoint's.

Early in a training almost every epoch is the best so far: each keeps a checkpoint,
about three times the size of the weights for Adam. An epoch whose metric is NaN is never the
best, and a `best:` metric the epochs do not have keeps nothing, which the log says. Record with `params: false` to keep
the weights of the other epochs out of the file. A checkpoint is kept only where its
event is recorded: without a recording, `Tycho.Checkpoint` has nothing to load. A
follower (`Tycho.Remote`) receives the checkpoints only with `params: true`.

## Findings that act

```elixir
Tycho.Kino.Diagnosis.new(run: "adam",
  on: %{"overfitting" => :checkpoint, "plateau" => {:learning_rate_by, 0.5}, "nan" => :stop}
)
```

When a finding of the diagnosis appears (see `guides/something_broken.md`), it acts on
the training: keep a checkpoint (named after the finding), change the learning rate,
pause or stop, or call a function. Once per finding and training. An action that fails
(a function that raises) is logged, and the others still act. Without Livebook,
`Tycho.Diagnosis.act/2` does the same; without `run:`, it diagnoses every run on its
own, a base and each of its forks.

## Forks

```elixir
build = fn variant ->
  optimizer =
    case variant[:optimizer] do
      :sgd -> Polaris.Optimizers.sgd(learning_rate: variant[:learning_rate] || 1.0e-3, momentum: 0.9)
      _ -> Polaris.Optimizers.adam(learning_rate: variant[:learning_rate] || 1.0e-4)
    end

  Axon.Loop.trainer(model, :mean_squared_error, optimizer)
end

fork =
  Tycho.Fork.start(
    run: "base",
    build: build,
    data: train,
    attach: [model: model, loss: :mean_squared_error, validation: {x_val, y_val}],
    keep: [best: 2, by: "validation_loss", after: 5]
  )

Tycho.Fork.fork(fork, [[learning_rate: 1.0e-3], [optimizer: :sgd]], at: 4)
Tycho.Kino.Fork.new(fork)

build.(%{})
|> Tycho.Axon.attach(run: "base")
|> Axon.Loop.run(train, Axon.ModelState.empty(), epochs: 30)
```

![Three branches forked from the same epoch of a training](images/fork.png)

At the end of the fifth epoch of "base" (`at:` counts from 0, as the events do; the panels
count from 1 and say "forked at 5"), its state is copied into two new trainings, "base ›
learning_rate=0.001" and "base › optimizer=sgd", which go on from there beside the base.
Each is a process of its own: they train at the same time, sharing the machine.

* **The loop of a branch** is `build.(variant)`: the training as a function of the
  choices that can change. A branch of a branch adds its change to its parent's.
* **What it keeps**: the weights, the step count, and the optimizer's state when the
  optimizer is the same (Adam's moments go on), except the learning rate, which is the
  branch's own. A schedule in a branch goes on from the step the training is at. A branch
  trains as the base would have with its change from that step: measured to the last bit,
  for another learning rate, a schedule in place of a constant rate and the other way, and
  for a branch with no change (`[]`), which goes on exactly as the base. Another optimizer
  starts its own state from the base's weights.
* **The rule**: `keep: [best: n, by: metric, after: k]`, `k` epochs after a fork, keeps
  the `n` best of the group (the branches and the run they forked from) and stops the
  others. The base is one of them: a fork can beat the training it came from. One that
  became NaN is behind all the others; one that has ended by then is not ranked; a metric
  none of them has (a typo) stops none, and the log says so.
* **Names**: `"<parent> › <change>"`; the same change asked again is numbered (`(2)`), and
  a `name:` that is taken is refused. A training that has ended is not forked (train on
  from one of its checkpoints), and a fork `at:` an epoch it does not reach does not
  happen: the log says so when it ends.
* **By hand**: the widget's **Stop** and **Keep only this**, and **Fork** buttons for the
  variants given to `Tycho.Kino.Fork.new/2`, from any running branch. From code:
  `Tycho.Fork.stop/2`, `keep/2`, `fork/3` with `from:`.
* **Afterwards**: `Tycho.Fork.await/2` returns the final weights of every branch;
  each branch is a run of its own (with `record:` in `:attach`, a file of its own),
  whose `forked_from` says where it came from.

A training written by hand is forked too, once it is a function that trains one epoch and the
state it starts from: `Tycho.Fork.start(Tycho.Loop.new(train, state, ...))`, and
`Tycho.Loop.run/2` to train it. Its branches read their change from `run.hyperparams`. What is
below holds for both. See [Without Axon](without_axon.md).

[`forks.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/forks.livemd) forks a regression trained with a learning rate too low into
three, and lets the rule pick.

## Did it help, or was it chance?

A branch that ends below the training it came from does not show that its change
helped. Two copies of the same state drift apart without any change: another order of
the batches, other dropout masks. Early in a training that drift alone can be as large
as the effect of a reasonable change. Comparing one branch with one continuation
measures the change plus that drift.

```elixir
Tycho.WhatIf.ask(fork, [learning_rate: 3.0e-4], at: 12, epochs: 3, seeds: 3)
Tycho.Kino.WhatIf.new(fork, changes: [[learning_rate: 3.0e-4]], model: model, examples: {x_val, y_val})
```

![A change against placebo branches, with the verdict: it made the loss worse in five of five pairs](images/what_if.png)

`Tycho.WhatIf` asks the fork for an experiment: at the end of the thirteenth epoch
(`at: 12`, counted from 0; "epoch 13" in the panel), three branches with the change (the
treatment) and three without it (the placebo) start from the same state and train 3 epochs.

* **Pairs.** Seed 1 of the treatment and seed 1 of the placebo see the same batches in
  the same order, with the same dropout masks: within a pair, only the change differs.
* **Chance.** Between seeds the order and the masks differ. The placebo branches spread
  as far as chance alone takes this training from this point: the gray band.
* **The verdict.** The mean of the differences within the pairs, with its 95% interval
  (as `Tycho.Seeds` computes it: Student's t). The change *helped*
  or *made it worse* when the interval leaves 0, and otherwise cannot be told from
  chance; the size of the effect is compared with the placebo's spread. Three pairs
  that all agree are not enough by themselves: that happens by chance one time in
  four (so the same difference in every pair, an interval with no width, takes 6 pairs
  at least, as in `Tycho.Seeds`).
* **Branches that diverge.** A branch whose metric becomes NaN or infinite is left out
  of the pairs, and said. When branches with the change diverge and none without it
  does, the change *made it worse*, whatever the other pairs say.
* **The examples.** With a model and examples: those the change moved the same way in
  every pair (closer to the right class in each, and right more often), by class.
  Some examples do that by chance, so the same count is taken with the treatment and
  the placebo swapped in some of the pairs: if the change did nothing, that would
  change nothing.
  [`what_if.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/what_if.livemd) shows all of it on a real training.

Two things it says rather than hides:

* **Short horizons mislead.** A lower learning rate almost always looks better a few
  epochs later and can still end worse (short-horizon bias, Wu et al., 2018). The
  verdict carries a warning, and a longer `epochs:` answers more.
* **No randomness, no chance.** With data that is not a function, the batches are
  shuffled again at every epoch from the seed; with `data: fn variant -> ... end`,
  shuffle with `variant.seed` yourself. (A `Tycho.Loop` draws from `:rand` or
  `Tycho.Loop.key/1`, seeded for each pair.) A training with neither shuffling nor dropout
  gives identical placebo branches, and the result says that chance was not measured.

When an experiment ends, its verdict is a finding of the diagnosis (source `what_if`),
and its branches are runs of their own: with `record:` in `:attach`, each has a file,
whose `forked_from` says which experiment, role and seed it was. **Continue with it**,
in the widget, forks the base with the change to train on to the end.

A training in PyTorch asks the same question itself, with `run.what_if` (see
`guides/from_python.md`): its branches train in Python, one after the other, and send
the same events. `Tycho.Kino.WhatIf.new(run: name)` follows them and gives the same
verdict, as does `Tycho.WhatIf.recorded/2` from a recording. Given its epoch
function and its state at `run.start(train=..., state=...)`, the training is asked
from here as well: **What if?** in `Tycho.Kino.WhatIf.new(run: name, changes:
[...])`, `Tycho.WhatIf.ask/3` on a process of `Tycho.WhatIf.follow/1`, or a
breakpoint below with that process in place of a fork. It trains the branches at the
end of its current epoch, while it waits, and **Continue with it** has the training
itself go on with the change.

## Breakpoints

```elixir
Tycho.Diagnosis.act(
  %{"plateau" => [:break, {:what_if, fork, [learning_rate: 3.0e-4], seeds: 5}]},
  run: "base"
)
```

A finding of the diagnosis can stop the training where it appears, as a breakpoint
stops a program. Findings seen at the end of an epoch (a plateau, overfitting, updates
too large) act before the next epoch starts: the training waits for the decision. So
`:break` stops it at the end of that very epoch, keeps a checkpoint there (named after
the finding) and pauses; `Tycho.Kino.Progress` says why, and its **Resume** goes
on. A finding seen during an epoch (a NaN, the loss spiking) breaks at the next step.

While the training is paused there, everything asked of it applies to that moment: a
checkpoint, a new learning rate (the slider in Progress), and the forks and what-ifs,
whose branches start from that state and train while it waits.
`{:what_if, fork, change}` asks one as the finding appears, from the run of the
finding; the two together stop the training at a plateau and test a lower learning
rate against chance from there, before deciding how to go on. `on:` in
`Tycho.Kino.Diagnosis` takes the same actions.

## Costs

Every branch holds its own copy of the weights and of the optimizer's state, and they
share the processor (or the accelerator) with the base. Fork a few at a time; stop the
ones that fall behind early. An experiment of `Tycho.WhatIf` is 2 × `seeds` branches
for its horizon: three pairs for three epochs cost as much as eighteen epochs of the
base.

A branch is reproducible as far as its data is: the same batches in the same order give
the same branch.
