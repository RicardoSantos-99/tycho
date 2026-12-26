# When the target is a number

Examples, Confusion and Decision assume classes. When the network predicts a number (a
price, a duration, a temperature), the questions are others: how far the predictions
are, for which examples, and whether the errors have a shape.

## Before training

`Tycho.Kino.Data` (and `Tycho.Data.check/3`) sees a numeric target and adds a
**Target** tab:

```elixir
Tycho.Kino.Data.new(x_train, y_train, test: {x_val, y_val}, features: names)
```

* its distribution in train and test, side by side, with their statistics and the
  largest gap between them (Kolmogorov-Smirnov): a split by time or place often shows
  here;
* values far from the others (more than 3.5 robust standard deviations from the median,
  or more than normal values reach with that many rows, 4.9 with 10,000; measured with the
  median absolute deviation, which the extreme values themselves do not move): typos, unit
  errors, or a genuine long tail;
* **a cap**: many rows at exactly the largest (or smallest) value, as when a census
  records every value above a limit as the limit. The model cannot learn past it;
* a long tail (skewness above 1.5): predicting the log often trains better;
* each feature's correlation with the target, Pearson and Spearman (any relation that
  only goes up or down). One near ±1 is flagged, a warning from 0.95 on and critical from 0.975 on: a feature computed from the
  target, or measured after it, gives it away and will not be there when predicting.

A target with a few integer values (a rating from 1 to 5) looks like classes here, where there
is no model to ask: pass `task: :regression`. What takes the model (`Tycho.Kino.Slices`,
Versus, What if, Attribution) sees that it has one output and reads a number. Confusion,
Examples and Calibration have nothing to say of a number, and raise.

## During training

```elixir
Tycho.Kino.Regression.new(model, x_val, y_val, features: names, target: "price")
```

![Predicted against actual prices, and the residuals](images/regression.png)

Rendered before the training, it predicts `x_val` at the end of every epoch (from the
weights in the epoch events of `Tycho.Axon.attach/2`), with a slider and ▶:

* **predicted × actual**, with the diagonal where they would be equal;
* **residuals × prediction** and **residuals × a feature** (chosen from a list), with
  the mean residual in bins: a curve means the model missed a shape, a funnel an error
  that grows with the value (try the log of the target), a pattern against a feature
  something it has not captured;
* **the histogram of the residuals**, with a normal curve of the same spread;
* the metrics at the epoch: R², RMSE, MAE, bias (the mean residual) and the largest
  error, and RMSE by epoch;
* **what stands out**, in words (the next section);
* **largest errors** and **errors that grew**: examples whose mean error over the last
  fifth of the epochs is clearly above what it was over as many epochs where the RMSE was
  lowest (a fifth of the target's spread, and half again). Many of them while the training
  loss still falls is overfitting, example by example: in 953 trainings on public data, a
  median of 0.1% of the examples when the RMSE ended within 2% of its best, and of 8% when it
  had risen by 10% or more.

Clicking an example shows its prediction over the epochs and its inputs, and picks it
out in every chart; with `Tycho.Selection`, in the other widgets on the same data
too.

### What stands out, in words

The charts have to be read; these say it, with the numbers they come from and what to try.
They are at the top of the widget, in `Tycho.Kino.Diagnosis`, in the terminal and in the
report of a recorded run.

| What it says | What it saw |
|---|---|
| **It says too little** (or too much) **on average** | a bias of 30% of the RMSE or more, or of 10% of the mean of a target that is never negative |
| **It holds back**, **it goes too far**, **the more it says, the more it is short** | the error leans with the prediction |
| **The errors bend with the prediction** | it depends on the prediction some other way: a shape the model cannot draw |
| **The errors follow** *a feature* | the feature explains 5% of the variance of the errors or more: it has more to say than the model has learned |
| **The error grows with the prediction** | it is 2.5 times larger in the highest third of the predictions than in the lowest |
| **The error is much larger in a part of the examples** | it is 2.5 times larger there than in the others, by a feature or by the prediction, even when it leans to no side |
| **Much of the error is where the target is** *its largest value* | a cap: those examples have much more than their share of the squared error |
| **A few examples hold much of the error** | 1% of them have 40% of the squared error |
| **It says less than 0, and no target is** | at least 1% of the predictions |
| **The error was lower at epoch** *n* | the RMSE has been 5% above its best for three epochs. A note, and not a warning, when a few examples make the rise and chance could do as much ("on these examples") |
| **No better than always saying the average**, or hardly | an R² under 0.05. A note, and not a warning, when it is better by more than chance ("little better"), or when there are **too few examples to tell**. When a few examples hold most of the error, it says what R² is without them |

A network that counts the bikes rented in an hour, trained on the first months and measured
on the next ones, had an R² of 0.67. Two of the three things it said:

> **It says too little on average.** 231, when the target is 278: 47.1 less (17%).
>
> **The errors follow weekday.** It says 75 too little where 1 ≤ weekday < 6, and 25.2 too
> much where weekday = 6. Knowing weekday explains 14% of the variance of its errors, and hr
> part of the rest.

Both were the service growing: against the same weeks of the year before, rentals were 48%
up from Monday to Friday and 37% up at weekends, and a model of the past knew of neither.

The patterns and the bias are told only when chance would not do as much. With perfect
predictions and only noise left (five kinds of noise, 400 times each), at most 2 in 100 sets
of 60 examples had one of them, and none of the sets of 1000. Chance is judged with each
part's own spread: where the error grows with the value, the mean of the part where it is
largest strays the most. With a long tail that grows that way (a target whose log has a
standard deviation of 1.1), about 3 in 100 sets of 60 or of 300 still had one, and none of
2000. Where both the prediction and a feature explain the errors, the second is told only if
it is still there without the first.

"show it" puts the feature in the chart of the residuals. To see *where* the errors are
large, and not whether they are too high or too low, use `Tycho.Slices`
([For whom does it fail?](for_whom_does_it_fail.md)).

### A transformed target

A model trained on a standardized or log target predicts in those units. Give the
widget the inverse, and everything is measured in the target's own units:

```elixir
Tycho.Kino.Regression.new(model, x_val, Nx.log(y_val), inverse: &Nx.exp/1)
```

A model centered on the log is not centered on the value: the average of a log turned back
is nearer the middle of the possible values than their average, and a long tail leaves it
below. The widget measures both, and when only the inverse is off it says so, with the
factor that puts the average right.

### Several numbers a row

A model may say several numbers for each row, and `y` then has a column for each. The widget
looks at one of them in detail, `output:` (the first, 0, when it is not given), and names it in
its title and in each finding. "R² by output" draws how well each is predicted, and a finding
warns when some of them are no better than always saying the average.

`Tycho.Kino.Slices` also takes `output:`. To find where the whole row fails, give it one error
per row:

```elixir
errors = predictions |> Nx.subtract(y_val) |> Nx.abs() |> Nx.mean(axes: [1])
Tycho.Slices.from_errors(errors, x_val, by: [{"starts at", hours}], metric: "mean absolute error")
```

When those numbers are the next values of a series, there is a panel for them.

## A forecast

```elixir
Tycho.Kino.Forecast.new(model, x_val, y_val, times: times, target: "rides")
```

Each row of `y_val` has the next values of the series (`{rows, steps}`), and the rows are in the
order of time. `times:` is optional: when the first step of each row is.

![A forecast of bike rentals: its error by hour ahead and by epoch, and its forecasts over the actual values](images/forecast.png)

An R² compares with always saying the average, which is easy to beat with a series. The panel
compares with what is not: **the last value** known, and **the value of a season before** (a day,
a week), whose length it finds by itself. They are the dashed lines. In the picture, a
convolutional network says the bikes rented in each of the next 24 hours. Its lines look right,
and its error is 10% below that of repeating the week before, but with these five months chance
alone could make that difference, and the panel says so.

* **Error by step ahead**: a click chooses the step for the chart below it.
* **Error by epoch**: the epoch from which the model beats the answers without one.
* **Predicted and actual** over time, at that step ahead. Drag to zoom in; a click chooses a
  forecast.
* **One forecast**: what was known, what was predicted, what came. "Largest error" goes to the
  worst one.

And it says in words what stands out: inputs that already have the answer (windows off by one), a
model that only repeats the last value, errors that lean to one side, drift with time, or come
back at the same hour of the week. Windows that overlap are nearly the same forecast, so its
margins are those of blocks of rows, not of each row counted alone: `Tycho.Forecast` has how they
were measured.

The values before each forecast come from `y` and `x`, when the rows follow one another or a
column of `x` is the past of the target. If they are not found, the panel says so: give `past:`,
or `every:` (the steps from a row to the next). `against:` adds a forecast of yours to beat:

```elixir
Tycho.Kino.Forecast.new(model, x_val, y_val, past: x_val[[.., .., 0]], against: [agency: agency])
```

Without a notebook, with predictions you already have:

```elixir
r = Tycho.Forecast.find(predictions, y_test, x: x_test, times: times)
r.by_step    # the mean absolute error at each step ahead
r.against    # the same, of the answers that need no model
r.findings
```

To compare two models, `Tycho.Versus` with the errors of each on the same rows, and `group:` to
say which rows go together (the week of each, when the windows overlap).

## Without a notebook

```elixir
tracker = Tycho.Regression.track(model, x_val, y_val)
# ... train ...
result = Tycho.Regression.result(tracker)
List.last(result.metrics)   # %{r2, rmse, mae, bias, max_error, n, mse, epoch}
result.worst                # rows of x_val, largest error first
result.growing              # rows whose error grew
result.findings             # what stands out, in words
Tycho.Regression.stop(tracker)
```

For a model already trained, on predictions you have:

```elixir
state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
Tycho.Regression.find(Axon.predict(model, state, x_test), y_test, x_test, features: names).findings
```

`Tycho.Regression.metrics/2` computes the metrics of any two lists.

[`regression.livemd`](https://github.com/RicardoSantos-99/tycho/blob/main/notebooks/regression.livemd) (*EXLA*) goes through all of it on California housing
prices: a capped target, a leak made on purpose, the errors' geography, and a second
training on the log of the price without the capped districts.
