# For whom does it fail?

An accuracy, a loss, an RMSE are averages over examples. They say how often the model is
wrong, not on whom: the same mistakes spread evenly, or most of them on one class, one
region, one kind of customer. And an average can improve while one group gets worse.

## The error by group

```elixir
Tycho.Kino.Slices.new(model, x_val, y_val,
  by: [:class, {:feature, "age"}, {"region", regions}],
  features: feature_names
)
```

![The error by group, by epoch, and the slices where the errors concentrate](images/slices.png)

Rendered before the training, it predicts `x_val` at the end of every epoch (from the
weights in the epoch events of `Tycho.Axon.attach/2`) and measures the error on each
group: the share wrong for a classifier, the mean absolute error for a regression.

* **The error by group** at the epoch shown: a bar per group, with ± two standard errors
  (a small group's error is uncertain: a bar of 30 examples at 20% could be 5% or 35%),
  red above the average, the average dashed.
* **The error by epoch** of each group: a group that climbs while the average falls pays
  for the improvement.
* A selector for the grouping, a slider and ▶ for the epoch.

The groups (`:by`):

* `:class`, by the true class (the default for a classifier);
* `:target`, by quartile of the target (the default for a regression);
* `{:feature, f}`, by quartile of a feature, or by value when it has 8 values or fewer;
  `{:feature, f, cuts}` between cut points of your own;
* `{name, labels}`, any label per row (a list or a tensor as long as `x`);
* `{name, fun}`, `fun.(row)` gives the group of a row from its values.

Groups can be crossed by giving a label that combines them: `"#{sex}, #{label}"` asks
who is missed *among those of one answer*, which the error by group alone can hide (a
group with fewer positives looks better served because the easy answer is right more
often for it).

## Slices found

Without being told the groups, it searches where the errors concentrate and says it in
words: "the errors concentrate where marital status = Married-civ-spouse: 1850 examples
(46.3%), error rate 26.4% against 15.2% overall (1.7×)". It tries every feature cut at
its quartiles (or by value, or yes/no for a column of 0 and 1), every group given, and
every pair of them on different features, and keeps a slice when:

* it holds enough examples (`:min_size`, 2% of them by default, at least 20) and at most
  half;
* its error is at least 1.25 times the average;
* it stands above the average by more than chance would put the worst of all the slices
  tried (about 4 standard errors when thousands are tried); this takes the rows as
  independent unless told otherwise (see *Rows that go together*);
* for a pair, it is clearly worse than each of its two conditions alone.

They are ranked by the errors they account for beyond the average, and each is judged
again without the examples of those above it, so that the same region is not listed
three times under different names. The search runs as the training goes, and each
slice found is followed back to the first epoch.

It is a pointer to where to look, not a proof. Columns named with `:features` make it
readable. A column whose numbers stand for something (0 for red, 1 for blue: what an embedding
takes) needs `categories: %{"color" => ["red", "blue"]}`: each category is then looked at, "color =
blue", and not ranges of the codes, which mean nothing.

A wide table gives hundreds of thousands of pairs, where chance has room for anything. Beyond
200 columns the conditions are tried one at a time, not in pairs, and only when the columns
have names (`features:`) or with `discover: true`: an unnamed one among so many is usually a
pixel, and "column 412 < 0.3" says nothing. The finding says what was searched.

A column of ids (the words of a text) has no ranges to speak of: say what each row says (see
*Texts*), or only the groups given with `by:` are combined.

For a regression, the absolute error grows with the target, so expensive houses always
look served worse: the target's own ranges are left out of the search for that reason,
and the slices found tend to be where the targets are large. Compare them with the
error by quartile of the target.

## Texts

When `x` holds the ids of words, `text:` says what each row says, and the search is over
the texts: how long they are and the words they have.

```elixir
Tycho.Kino.Slices.new(model, x_test, y_test,
  classes: ["negative", "positive"],
  text: sentences
)
```

"The errors concentrate where class = positive and the text has “n't”: 38 examples (2.1%),
error rate 60.5% against 19.6% overall (3.1×). Row 16, for one: “if your
senses have n't been dulled by slasher films and gorefests , if you 're a…”": an average of
word embeddings on the test set of SST-2, which cannot read a negation. The widget shows
sentences of each slice found.

`text:` takes a string or a list of tokens per row (or a function of the row). Every word in
enough of the texts (`:min_size`) and in at most half of them is tried. Two more groups can
be asked for:

* `:length`, by quartile of the number of words (measured without asking, with `text:`);
* `{:word, "not"}`, the texts with the word and without it, or with any of several:
  `{:word, ["not", "n't", "never", "no"]}`.

Asking for a group puts it in the search, and several words that mean the same find what each
alone has too few examples for. The same network trained with a larger learning rate errs
less on “n't”, and the search says nothing; with the group of the four negations, it errs on
28% of the 322 texts that have one against 17% of the others.

So many words do not make it see things: in 288 searches over the errors of chance on these
texts and those of the training set, it found none. On the validation set, when the error on the texts with “but” (108 of 872) was raised from
20% to 40%, it was found in 74 of 120 runs; to 50%, in 115 of 120.

## Give it the data in its own units

Networks want features around 0, and people want years and dollars. Standardize inside the
model and both have theirs: the slices come as "age < 30" instead of "age < -0.64", and so
do the groups, the examples and the attributions.

```elixir
# from the training rows, in f64: the squares of very small or very large values do not fit
# in f32
x64 = Nx.as_type(x, :f64)
mean = Nx.mean(x64, axes: [0])
sd = Nx.standard_deviation(x64, axes: [0])

# a column that never changes is left as it is
sd = Nx.select(Nx.less_equal(sd, Nx.multiply(Nx.abs(mean), 1.0e-7)), 1.0, sd)

# back to f32, and on the binary backend, as they become part of the model
[mean, sd] =
  for t <- [mean, sd], do: t |> Nx.as_type(:f32) |> Nx.backend_copy(Nx.BinaryBackend)

Axon.input("x", shape: {nil, 12})
|> Axon.nx(&Nx.divide(Nx.subtract(&1, mean), sd))
|> Axon.dense(64, activation: :relu)
```

Without the copy, a tensor of EXLA inside a compiled function raises. And beware of a floor
such as `Nx.max(sd, 1.0e-6)`, common to avoid a division by zero: in a table of 753 measures
of voices, 35 have a smaller standard deviation than that, and the network got nothing from
them.

## Rows that go together

The positions of one game, the visits of one patient, the frames of one video are alike:
40 of them are not 40 independent examples. A few hard games are then enough for whatever
those games share to look like the cause, and the search, which tries hundreds of
conditions, is good at finding it. Say which rows go together:

```elixir
Tycho.Kino.Slices.new(model, x_val, y_val,
  features: names,
  group: {"game", game_ids}
)
```

`:group` takes a label per row (a list or a tensor), a function of the row or
`{:feature, f}` for a column of `x`, with a name or without (`group: game_ids`). The errors
measured are the same. What changes is what counts as more than chance: each slice is
compared with what it would hold if the games were dealt to it at random, so one game that
went wrong is one case, with 5 positions or with 500. The uncertainty of the bars is over
games too, and each finding says how many it comes from: "564 examples (23.5%; game: 28 of
60)".

How much it matters, in simulations with 60 games of 40 positions and no slice that is
really worse: without `:group` the search found one in 97 runs of 100 when the positions of
a game shared part of their error, and in 1 of 100 when they did not. With `:group`, in 2
and in 0. When one was planted, it was found in 98 of 100, by its two features in 88.

It takes games to say something about games: with fewer than some 15 of them hardly any
slice can be told from chance, and the findings say it instead of "no group stands out".
Without `:group`, when blocks of neighboring rows have errors more alike than chance makes
them, a slice found comes with a warning that it may be this.

## Does it hold on other examples?

What is picked for being the worst of thousands of slices looks worse than it is. With
`confirm:` the search runs on part of the rows, and each slice found is measured on the
others:

```elixir
Tycho.Slices.find(probs, y_test, x_test,
  features: names,
  group: {"game", game_ids},
  confirm: 0.5
)
```

"112 examples (9.3%; game: 7 of 30): mean absolute error 2.4 against 1.24 overall
(1.9×). Confirmed on the 1200 rows kept to check: 1.73 against 1.12 (1.5×; 160 examples;
game: 10 of 30)": the second error is the one to believe, as the slice was not chosen for
it. Each side has half of the games. When none holds, the finding says that instead.

The rows of a group stay on the same side, which is what makes it a check. Split row by
row, the positions of a game fall on both sides and confirm whatever chance found: in the
same simulations, 96 runs of 100 confirmed a slice that is not real, against 2 of 100 when
split by game. And half of the rows find less than all of them: with the slice planted,
one was confirmed in 78 runs of 100 (by its two features in 66), where all the rows found
one in 98. On a small set, `group:` alone is the better use of them.

## Another error

By default it is the share of wrong answers, or the absolute error of a regression. Any
other works, the larger the worse:

```elixir
# errors you already have, one per row (they can be negative)
Tycho.Slices.from_errors(regrets, x_test, metric: "regret", features: names)

# from the prediction and the truth, also live
Tycho.Kino.Slices.new(model, x_val, y_val, error: fn p, t -> p - t end, metric: "overestimate")
```

For a classifier there is also `error: :log_loss`, the loss it was probably trained with.
The share of wrong answers only counts which side of the threshold a prediction fell;
`:log_loss` also counts how sure it was, so it finds the group that is right and unsure, or
wrong and certain. `Tycho.Versus.models/4` takes it too.

The first is for what a game, an auction or a policy loses against a reference: when the
reference is sometimes beaten the error is negative, and its absolute value would count a
win as a loss and inflate the average. The second looks only where a regression says too
much; `fn p, t -> t - p end` where it says too little.

## After training

```elixir
state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
probs = Axon.predict(model, state, x_test)
Tycho.Slices.find(probs, y_test, x_test, features: names).findings
```

`Tycho.Slices.track/4` does the same as the widget without Kino, for a script or a
test.

## What to do with a group served worse

* **Fewer examples of it in training**: more of them, or a larger weight in the loss.
* **A harder answer there**, not a worse model: married people in a census sit near the
  threshold, people never married far from it. Compare within one true answer before
  calling it unfair.
* **A feature the model cannot use there**: a pattern specific to the group, which a
  feature combining two others may capture.
* **Noisier labels there**: `Tycho.Kino.Examples` shows the examples it is most
  confidently wrong about.
* **It got worse while the average improved**: the training trades it for the others;
  stop at the epoch it was best, or weight it. When another group improved by as much, as
  two classes do when the threshold between them moves, the finding names it.

## One diagnosis

```elixir
Tycho.Kino.Diagnosis.new(run: "income")
```

![Every finding of a training in one list, most serious first](images/diagnosis.png)

Every analysis that finds something says it in the same shape (an id, a level, a title,
a detail, often a hint). `Tycho.Kino.Diagnosis` gathers them in one list, most serious
first, each with where it comes from, as of which epoch, and which widget shows it:

* the health checks and the timing, which it computes from the training's events;
* calibration and slices, which report theirs at every epoch, as events;
* anything reported with `Tycho.Diagnosis.report/3`, such as the data check before
  training: `Tycho.Diagnosis.report(:data, Tycho.Data.check(x, y).findings, run:
  "income")`.

The reported findings are events, so a recording keeps them, `Tycho.diagnose("run.tycho")`
reads the diagnosis back from the file (the widgets measure each epoch in their own
process, a moment later: the recording waits for the findings of the last epoch, until
none has come for 2 seconds), the HTML report opens with it, and the terminal
(`Tycho.Terminal`) prints the new ones as they appear.

[`slices.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/slices.livemd) shows all of this on the 1994 US census, and
[`texts.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/texts.livemd) on film reviews.
