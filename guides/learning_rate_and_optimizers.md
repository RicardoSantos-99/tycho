# Which learning rate, which optimizer?

## The learning-rate finder

```elixir
Tycho.Kino.LRFinder.new()
```

![The range test: the loss by learning rate, with the suggested one marked](images/lr_finder.png)

```elixir
result = Tycho.LRFinder.run(model, data, loss: :binary_cross_entropy, optimizer: :adam)
result.suggestion
```

The range test of Leslie Smith (the "LR finder" of fastai): a short training, a hundred
steps by default, with the learning rate growing exponentially from `1.0e-6` to `10`,
drawn live on a log axis. Too small and nothing happens, too large and the loss
explodes; the good rates are where it falls fast. The suggestion is a tenth of the rate
of the lowest loss. The model starts from fresh weights and nothing is kept: it only
measures. `optimizer:` takes a Polaris name or
`&Polaris.Optimizers.sgd(learning_rate: &1, momentum: 0.9)`.

On a problem that takes many steps to be learned, a hundred may not be enough for the loss
to fall by more than the noise from batch to batch. The chart then says "no clear fall", and
`result.clear` is `false`: the suggestion is chance, and the same test with `steps: 300`
tells more.

When the loss is still at its lowest among the last rates of the test, the test did not see
where the rates become too big, or only in its last steps: `result.lowest_at_end` is `true`,
and the chart says the rate may diverge. It happens when the loss falls to nearly 0 on most
batches, as with a rare class: the batches that a large rate throws off are not in the test.
In our trainings, 10 of the 11 such suggestions diverged. Take a smaller rate.

How good is the suggestion? We trained 24 networks on public data (nine sets, from a linear
model to a convolutional one, with Adam, AdamW, RMSprop and SGD with and without momentum),
each at 23 rates a quarter of a decade apart, and ran the test 10 times on each. Of the tests
of 100 steps with neither warning, the suggested rate learned at least 90% of what the best
of those rates learned (the loss on held-out rows, at the best epoch) in 79%, and at least
half in 94%; none diverged. With 300 steps, 82% and 97%. When it missed, it was mostly too
small: it was a third of the best rate in the median, so twice or ten times more is worth a
try. The test starts from random weights, and runs on the same batches suggested rates
apart by a third of a decade in the median, by up to a decade and a half (more, when the
loss did not clearly fall).

A PyTorch training has the same test, `tycho.find_lr`, in the
[Python package](from_python.md#which-learning-rate).

## The optimizer race

```elixir
Tycho.Kino.Race.new(
  :rosenbrock,
  [sgd: 1.0e-3, momentum: 1.0e-3, nesterov: 1.0e-3, rmsprop: 0.01, adam: 0.05],
  steps: 1000
)
```

![Five optimizers racing on the Rosenbrock function](images/race.png)

Why does Adam behave differently from SGD with momentum? Watch them on a function you can
see. One ball per optimizer rolls down a 2D function, on a map with contour lines or in
3D, and a scoreboard judges each run: reached a minimum (and at which step), stuck in a
local minimum or at a saddle (it stopped where the slope is zero; the curvature there says
which), diverged, or still moving (a run crawling on a slope, however slowly, is still
moving). Click the map to start everyone from another point; slide each learning rate;
switch the function.

The built-in functions each show one difficulty: `:rosenbrock` (a long curved valley),
`:rastrigin` (a field of local minima), `:saddle` (a pass between two minima),
`:himmelblau` (four minima: which one each optimizer finds), `:beale` (flat plateaus and
steep walls). Your own function works too, with `Tycho.Race.function/2`. Without
Kino, `Tycho.Race.run/3` returns the paths and verdicts.

## The landscape of a real training

The race uses functions of two variables. For a real network, see
[the loss landscape](how_is_it_learning.md): the same comparison on the surface around
your own training.

Notebooks: [`learning_rate.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/learning_rate.livemd) (the suggestion against ten times less and ten times
more), [`optimizers.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/optimizers.livemd) (five optimizers on five functions).
