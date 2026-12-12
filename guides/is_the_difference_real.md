# Is the difference real?

One run per configuration says which one won this time, not whether it wins. Training
is random (initial weights, order of the batches, dropout), and the spread between two
runs of the same configuration is often as large as the difference being looked for.
`Tycho.Seeds` trains each configuration over several seeds and compares them as
distributions; `Tycho.Kino.Seeds` draws it.

```elixir
Tycho.Kino.Seeds.new()
```

![Three configurations over twenty seeds, with the verdict of each comparison](images/seeds.png)

```elixir
optimizers = [
  sgd: Polaris.Optimizers.sgd(learning_rate: 0.1, momentum: 0.9),
  adam: Polaris.Optimizers.adam(learning_rate: 0.02)
]

result =
  Tycho.Seeds.run(
    optimizers,
    fn optimizer, seed, run ->
      model
      |> Axon.Loop.trainer(:categorical_cross_entropy, optimizer, seed: seed, log: 0)
      |> Tycho.Axon.attach(run: run, validation: {x_val, y_val})
      |> Axon.Loop.run(batches(seed), Axon.ModelState.empty(), epochs: 20)
    end,
    seeds: 20,
    max_concurrency: 4
  )

Tycho.Seeds.verdict(result)
```

[`seeds.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/seeds.livemd) is this, complete, with the spirals.

## The seed decides everything random

The function receives the seed, and must use it for everything random: `seed:` of
`Axon.Loop.trainer/4` for the initial weights, and the shuffling of the batches
(`Nx.Random.shuffle(Nx.Random.key(seed), ...)`). Then the configurations trained with
one seed start from the same weights and see the same batches, and are compared seed
by seed (**paired**): the luck they share cancels out, and smaller differences show with
fewer seeds. Runs are started seed by seed, so with `max_concurrency` every
configuration shares the machine alike, and their times compare.

## The verdict

Each configuration is compared with the first (or `baseline:`), on the last epoch's
value of the metric (`value: :best` for the best epoch):

* "adam 0.04 is better than sgd in 20 of 20 seeds, by 0.126 to 0.185 of
  validation_loss (95% interval of the mean gain, for the 2 comparisons together)": the
  interval of the mean gain excludes zero;
* "The difference between sgd and adam is within the seeds' noise: adam is better in 15
  of 20 seeds, and the mean gain is between −0.006 and 0.085": it does not. When the
  count of wins is lopsided anyway, the verdict adds what the sign test sees;
* "...adam is better with each of the 5 seeds, by 1.25 points of validation_accuracy every
  time, but so few seeds can agree by chance": every seed gave the same gain (accuracies
  on a few examples), so there is no spread to make an interval of; how many seeds agree
  decides (the sign test: from six, with one comparison);
* "Too few seeds to compare...": fewer than three seeds with a value in both;
* "Nothing to compare...: the training diverged with adam 3.0 in 8 of 10 runs": more seeds
  would not help there, a lower learning rate would.

With many configurations some win by luck: of ten equally good ones, about three times in ten
one would look better or worse than the baseline if each were judged on its own. So the
intervals hold for all the comparisons together, and each one more asks for a larger
difference, or for more seeds. A configuration 1 standard deviation better was found in half
of the cases with 10 seeds when it was the only one, in 30% among four and in 15% among ten.
To choose among many, narrow them down first, and compare the few left on new seeds.

It also says which runs diverged or failed (left out of the numbers), when the mean
rests on a few seeds against the others, and when one configuration takes noticeably
longer. Accuracies are told in points.

## The numbers

* each configuration: mean, standard deviation, median, quartiles, an interval of the
  mean, best and worst seed, time per run, and the curve (mean and spread per
  epoch);
* each comparison: wins, losses and ties seed by seed, the mean gain and its interval,
  the sign test's p, the share of pairs of runs won (when the seeds are not shared:
  runs from elsewhere), the ratio of times.

The intervals are Student's t (Welch's when the seeds are not shared). In simulations of
equal configurations, with spreads normal, skewed, heavy tailed, in steps (accuracies on a few
examples), with one run in ten that stalls, and with runs that land in one of two places,
compared seed by seed or apart, among 2 to 10 configurations, one was called better 0 to 7
times in 100 from five seeds. With three seeds and runs that land in one of two places, up to
18 times: three seeds say little. They were a bootstrap-t from five seeds, which reads the far
ends of the spread from a handful of resamples: in the same simulations it called one better
up to 24 times in 100 (in steps, ten configurations, five seeds), and 11 to 15 with a skewed
spread or a run that stalls.

Without `metric:`, the validation loss is compared when the runs report one, from the epochs
that do (the last of them, or the best), never the training loss of the others. Runs that
share fewer than half of their seeds are compared as two samples, over all their runs.

## The widget

The verdicts on top; the curves as each configuration's mean with a band of one
standard deviation, every seed faint behind; the final values (one dot per seed, the box
from the first to the third quartile, the mean with its interval); the gain of each seed,
sorted, with the interval of the mean gain (green bars for seeds where the other
configuration is better, red where it is worse); the tables. Clicking a seed anywhere
picks it out in every chart: a seed where one configuration stalled shows as a flat
curve, a far dot and a tall bar.

Rendered before `Tycho.Seeds.run/3`, it fills in as runs finish; given a result, it
draws it: `Tycho.Kino.Seeds.new(result)`.

## Runs already recorded

Trained with `record:` and a seed among the hyperparameters, runs can be compared
afterwards without training again:

```elixir
"runs"
|> Tycho.Runs.list(tag: "optimizers")
|> Tycho.Seeds.from_runs(group: :optimizer, seed: :seed)
|> Tycho.Kino.Seeds.new()
```

Runs of two groups with the same seed are paired; without seeds in common, the two
distributions are compared.

## Two models, example by example

Seeds answer which *recipe* is better. Which of two *models* is (the one in production and
the one that would replace it) is asked of the examples, and both can answer the same ones:

```elixir
v =
  Tycho.Versus.models(
    [old: {model, old_params}, new: {model, new_params}],
    x_test, y_test,
    group: {"game", game_ids},
    features: names
  )

IO.puts(v.text)
Tycho.Kino.Versus.new(v)
```

"new does better than old. Its regret is 0.111 lower (95% interval: 0.0362 to 0.186): 2.08
against 2.19, on 2400 examples (game: 60). By game, it is ahead in 39 and behind in 21. old
does better where phase ≥ 0.756. Regret 2.19 for old against 2.69 for new, 0.494 lower (95%
interval: 0.406 to 0.581), on 601 examples (game: 60 of 60)."

![The difference between two models over all the examples, by group and in each slice found](images/versus.png)

The errors are compared one by one, so what is hard for both cancels out, and a difference
far smaller than the spread of the errors shows. The last sentence above is what two averages
hide: the new one is better, and worse in one game phase out of four. Groups come from `by:`,
and slices are searched as in [For whom does it fail?](for_whom_does_it_fail.md), but for
where the *difference* departs from its average, either way. `confirm: 0.5` measures them on
rows the search did not see.

**Say which rows go together** (`group:`): the positions of a game, the visits of a patient.
In simulations of two models equally good, with 60 games of 40 positions, someone won up to 44
times in 100 without it, the more the games differed the more often, and 3 to 6 with it. At
least six groups must differ for anything to be clear. Without `group:`, when the difference
varies more from one block of neighboring rows to the next than independent rows would, it says
so, and by how much the margins may be too narrow.

**A difference that rests on a few rows** is not a winner either: two frauds in a thousand
transactions, where the two models differ most, decide the mean, and another thousand would
hold none, or five. It says on how many rows the spread rests. What the examples do not hold at
all it cannot see: with no fraud among them, the comparison is of the rest.

With errors you already have (one per example, the larger the worse), no model is needed:

```elixir
Tycho.Versus.compare([old: regrets_a, new: regrets_b], group: {"game", game_ids})
```

## Two recipes, example by example

What is true of two models is not true of their recipes: trained again with another seed,
either could win. And it is not a matter of more examples, which only make surer a difference
that the seed made. One recipe, trained with 40 seeds, against itself, in all the pairs, on six
sets of public data:

| someone "does better" | 1000 examples | 10000 examples |
|---|---|---|
| by the error rate | 0 to 9% | 0 to 54% |
| by the loss | 1 to 34% | 6 to 70% |

(The least where almost nothing is wrong: frauds, 0.2% of the transactions.) So
`Tycho.Versus` says that it speaks of those two models. To compare the recipes, give it several
runs of each, and it counts the luck of the seeds too (then, in the same experiment, 0 to 8%):

```elixir
train = fn recipe, seed -> {model, trained_params(recipe, seed)} end

v =
  Tycho.Versus.models(
    [old: for(s <- 1..5, do: train.(:old, s)), new: for(s <- 1..5, do: train.(:new, s))],
    x_test, y_test,
    paired: true,
    features: names
  )
```

"old does better in these runs, but another seed could change it. The loss of new is 0.00299
higher: 0.539 against 0.536, on 4000 examples, the mean of 3 runs of each. The examples alone
do not explain it (95% interval for these runs: 9.67e-04 to 0.00501), but the seeds may."
That was the same recipe on both sides.

![Two recipes over eight seeds: the difference, the interval with the seeds and each seed as a dot](images/versus_seeds.png)

* `paired: true` when run 1 of both used the same seed, run 2 of both the same seed, and so
  on: the luck they share cancels out. Without it, the two sets of runs are compared as they
  are. Runs sorted by their result are never pairs.
* Three runs of each are the least that can say anything. Between two recipes that do
  differ (by 2% to 3% of the loss, on 1000 examples), it was found 1 to 4 times in 10 with
  three runs of each, 2 to 8 with five and 3 to 9 with ten; paired on their seeds, up to 5, 9
  and 10. The finding says about how many it would take.
* **Where** is told at two strengths: "new does better where..." holds for the recipe; "In
  these runs, new does better where..." holds for the runs given, with in how many of the
  seeds. Between equal recipes the second is common (8 to 10 times in 10 with the loss; the first,
  0 to 7 times in 100), so it is a place to look at, not a result.
* The model in production can stay as it is: `[old: {model, params}, new: [run_1, run_2,
  run_3]]` asks whether the new recipe does better than that one model.

## The limits

The verdict of the seeds holds for these runs: this data, model, budget and these hyperparameters.
The seeds cover what the function lets them cover (weights and batches, not the split
between training and validation). An optimizer tuned against one left at its default
measures the tuning. And the interval narrows only with the square root of the number of
seeds: four times the seeds for half the width.
