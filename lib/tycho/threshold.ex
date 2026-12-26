defmodule Tycho.Threshold do
  @moduledoc """
  From which probability on to answer yes: how many of a class each threshold finds, and how
  many false alarms come with them.

      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      probs = Axon.predict(model, state, x_val)

      best = Tycho.Threshold.choose(probs, y_val, cost: {100, 5})
      best.threshold       # 0.031
      best.found           # the frauds it finds, of best.found + best.missed
      best.alarms          # and what it takes for one and is not

      # what it does on examples it was not chosen on
      Tycho.Threshold.at(Axon.predict(model, state, x_test), y_test, best.threshold)

  `Tycho.Kino.Threshold` draws it, live.

  A classifier of two classes answers the one with the higher probability, which is a
  threshold of 0.5. That is the right one when its probabilities can be taken at their word
  and the two mistakes cost the same. A missed fraud and a customer called for nothing do
  not, and there another threshold is better, with no training at all.

  ## Which threshold

  `choose/3` takes one of:

    * `cost: {miss, alarm}`: what each mistake costs, in any unit. It looks for the lowest
      total;
    * `recall: 0.9`: at least this share of the class found, with the fewest false alarms;
    * `precision: 0.5`: at least this share of the answers right, with the most found;
    * `flagged: 0.01`: at most this share of the examples, when there is only so much time to
      look at them.

  The last three count on the examples given. The first could count too, and take the
  threshold with the lowest total there, but where that falls is mostly luck when there are
  few examples of the class: what happens below the last one found is not seen. So it fits a
  smooth curve of how often each probability is right (beta calibration, of three parameters)
  and takes the threshold from it: the one where an alarm is as likely to be worth its cost as
  not. It needs no calibrated model: a weight in the loss, or too much confidence, is in the
  curve. `by` is `:curve` then. When the counts between the two thresholds contradict the
  curve, the model is off in a way it cannot follow, and the counted one is taken (`by:
  :count`).

  In simulations with 16 examples of the class among 2000, and a miss that costs 50 alarms,
  the mistakes of the counted threshold cost 4% to 6% more than those of the best one, and
  those of the curve about 2%. On 960 trainings on 13 public datasets, with 100 to 2000
  examples and a miss that costs 1 to 1000 alarms, those of the curve cost a median 1% to 8%
  more than at the best threshold of the examples not seen, and those of the counted one 1% to
  34%, and up to 11 times as much with a miss that costs 1000.

  ## Chosen on one set, measured on another

  The best threshold of a set is in part the luck of that set. Choose it on the validation
  set and say what it does with `at/4` on the test set.

  ## More than two classes

  `class:` says which class is the question, by its index (or its name, with `:classes`): it
  is then that class against all the others. The model answers with the most probable class,
  which is no threshold, so `current` has no `threshold`.

  ## In the other widgets

  `move/2` moves the probabilities so that the threshold is at 0.5, and everything that takes
  a prediction function answers as you will:

      predict = fn params, x ->
        Axon.predict(model, params, x) |> Tycho.Threshold.move(0.031)
      end

      Tycho.Kino.Confusion.new(predict, x_val, y_val, classes: ["normal", "fraud"])
  """

  # 95% of a normal.
  @z 1.96
  @goals ~w(cost recall precision flagged)a

  @doc """
  What every threshold does, from the probabilities (`{n}` or `{n, 1}` with that of class 1,
  or `{n, classes}`) and the labels (class indices, a list or a tensor, or one-hot rows):

      %{n, class, positives, negatives, auc, average_precision, current, points}

  `points` goes from the highest threshold to the lowest, with one for each number of
  examples of the class that can be found: the threshold with the fewest false alarms for it.
  Each is a `%{threshold, found, alarms}`: to answer yes when the probability is at least
  `threshold` finds that many, with that many false alarms. `current` is what the model does
  as it is, at 0.5.

  `auc` is how often an example of the class has a higher probability than one that is not;
  `average_precision` the mean share of right answers while going down the list until all are
  found. By chance it is the share of the class in the examples, and not 0.5: for a rare class
  it says more.

  Logits are told apart: a column with a number below 0 or above 1 is taken for logits, and
  so are rows of several that are not all between 0 and 1. Scores that are neither, such as
  those of a linear model a little outside 0 and 1, are taken for logits too, and the
  thresholds are those of their sigmoid.

  A score that only grows, such as the error of an autoencoder in each row or a distance, is no
  logit: give `score / (score + 1)`, which is between 0 and 1 in the same order. A threshold `t`
  is then a score of `t / (1 - t)`. Given as it is, a warning says so.

  Options: `:class` (default 1 for two classes), `:classes`, the names of the classes.

      iex> curve = Tycho.Threshold.curve(Nx.tensor([0.9, 0.7, 0.4, 0.2]), [1, 0, 1, 0])
      iex> curve.points
      [
        %{threshold: 0.95, found: 0, alarms: 0},
        %{threshold: 0.8, found: 1, alarms: 0},
        %{threshold: 0.3, found: 2, alarms: 1}
      ]
      iex> {curve.auc, curve.current}
      {0.75, %{threshold: 0.5, found: 1, alarms: 1}}
  """
  def curve(probs, labels, opts \\ []) do
    Tycho.Args.options!(opts, ~w(class classes)a, "Tycho.Threshold.curve/3")
    probs |> rows!(labels, opts) |> both!() |> curve_of()
  end

  @doc """
  The threshold that fits best one of `cost:`, `recall:`, `precision:` or `flagged:` (see
  "Which threshold" in the moduledoc), or `nil` when none does:

      %{threshold, found, missed, alarms, flagged, recall, precision, recall_range,
        precision_range, current}

  `recall` is the share of the class that is found and `precision` the share of the answers
  that are right (`nil` when there are none), each with the 95% range of what it would be over
  many more examples like these (another set as small as this one varies more). These are the examples the threshold was chosen on: on public data, the
  share on other examples was in it 82 to 98 times in 100. Not of a model that tells nothing
  (an AUC near 0.5): the best of many thresholds then looks good by luck alone, and the range
  does not know it. `current` says the same of the
  model as it is.

  With `cost:`, both have their `cost`, the total of these examples, and the result has `by`
  (`:curve` or `:count`) and `threshold_range`, `{low, high}`: from where to where the best
  threshold may be, as far as these examples tell (`nil` with `:count`); 0.0 or 1.0 is no limit
  on that side, when they are too few to tell. It is the range of the curve, joined to the
  thresholds whose cost the counts cannot tell from the lowest. On 960 trainings on public
  data, the best threshold of the examples not seen was in it 87 to 100 times in 100. With few
  examples of the class it is wide: do not read much into the second digit.

  Other options: `:class` and `:classes`, as in `curve/3`.

      iex> probs = Nx.tensor([0.9, 0.7, 0.4, 0.2])
      iex> found = Tycho.Threshold.choose(probs, [1, 0, 1, 0], recall: 1.0)
      iex> {found.threshold, found.found, found.alarms, found.precision}
      {0.3, 2, 1, 2 / 3}
      iex> Tycho.Threshold.choose(probs, [1, 0, 1, 0], precision: 0.9).threshold
      0.8
  """
  def choose(probs, labels, opts) do
    Tycho.Args.options!(opts, [:class, :classes | @goals], "Tycho.Threshold.choose/3")
    goal = goal!(Keyword.take(opts, @goals), "Tycho.Threshold.choose/3")
    rows = probs |> rows!(labels, opts) |> both!()
    choose_from(rows, curve_of(rows), goal)
  end

  @doc """
  What one threshold does on these examples, as `choose/3` says it: for the examples the
  threshold was not chosen on. With `cost: {miss, alarm}`, also what its mistakes cost. Other
  options as in `curve/3`.

      iex> point = Tycho.Threshold.at(Nx.tensor([0.9, 0.7, 0.4, 0.2]), [1, 0, 1, 0], 0.3)
      iex> {point.found, point.missed, point.alarms, point.recall}
      {2, 0, 1, 1.0}
  """
  def at(probs, labels, threshold, opts \\ [])

  def at(probs, labels, threshold, opts) when is_number(threshold) do
    Tycho.Args.options!(opts, ~w(class classes cost)a, "Tycho.Threshold.at/4")
    goal = if opts[:cost], do: goal!([cost: opts[:cost]], "Tycho.Threshold.at/4"), else: nil
    rows = rows!(probs, labels, opts)
    rows |> count(threshold) |> describe(rows, goal)
  end

  def at(_probs, _labels, threshold, _opts) do
    raise ArgumentError,
          "Tycho.Threshold.at/4 takes a threshold, a number, got: #{inspect(threshold)}"
  end

  @doc """
  The probabilities of two classes (`{n}`, `{n, 1}` or `{n, 2}`) moved so that `threshold`
  becomes 0.5. Their order stays, and only where the answer changes is moved. They are no
  longer probabilities to take at their word. Logits are read as `curve/3` reads them, and
  what comes back is probabilities.

      iex> Tycho.Threshold.move(Nx.tensor([0.1, 0.25, 0.5]), 0.2) |> Nx.greater(0.5)
      Nx.tensor([0, 1, 1], type: :u8)
  """
  def move(probs, threshold) when is_number(threshold) and threshold > 0 and threshold < 1 do
    given = Tycho.Args.tensor!(probs, "probs")
    shape = Nx.shape(given)

    unless match?({_}, shape) or match?({_, k} when k in [1, 2], shape),
      do:
        raise(
          ArgumentError,
          "Tycho.Threshold.move/2 takes the probabilities of two classes, got: " <>
            inspect(shape)
        )

    # Read as the threshold was chosen: logits too, and in f32.
    yes = given |> Tycho.Predict.probabilities() |> then(& &1[[.., 1]]) |> moved(threshold)
    type = if Nx.type(given) == {:f, 64}, do: {:f, 64}, else: {:f, 32}

    case shape do
      {_, 2} -> Nx.stack([Nx.subtract(1, yes), yes], axis: 1)
      {_, 1} -> Nx.new_axis(yes, 1)
      {_} -> yes
    end
    |> Nx.as_type(type)
  end

  def move(_probs, threshold) do
    raise ArgumentError, "a threshold to move is between 0 and 1, got: #{inspect(threshold)}"
  end

  # The odds over those of the threshold.
  defp moved(p, t) do
    yes = Nx.multiply(p, 1 - t)
    Nx.divide(yes, Nx.add(yes, Nx.multiply(Nx.subtract(1, p), t)))
  end

  ## What was given

  @doc false
  # The probability of the class in each row, and whether it is of the class (1 or 0).
  def rows!(probs, labels, opts) do
    empty = "there are no examples: the probabilities or the labels are empty"
    if labels == [], do: raise(ArgumentError, empty)
    probs = Tycho.Args.tensor!(probs, "probs")
    if Nx.size(probs) == 0, do: raise(ArgumentError, empty)

    labels =
      if is_list(labels) and Enum.all?(labels, &is_integer/1),
        do: labels,
        else: labels |> Tycho.Args.tensor!("labels") |> Tycho.Examples.labels!("Tycho.Threshold")

    unless Nx.rank(probs) in [1, 2] and Nx.axis_size(probs, 0) == length(labels),
      do:
        raise(
          ArgumentError,
          "expected a row of probabilities for each of the #{length(labels)} labels, got: " <>
            inspect(Nx.shape(probs))
        )

    Tycho.Predict.warn_score(probs, "Tycho.Threshold")
    order = if opts[:order], do: opts[:order], else: Tycho.Predict.order(probs)
    probs = probs |> Tycho.Predict.probabilities() |> Nx.backend_copy(Nx.BinaryBackend)
    k = Nx.axis_size(probs, 1)
    Tycho.Predict.check_classes!(labels, k, "Tycho.Threshold")

    if probs |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1,
      do:
        raise(
          ArgumentError,
          "the probabilities are not all numbers (NaN): did the training diverge?"
        )

    c = class!(opts[:class], opts[:classes], k)
    hits = Enum.map(labels, &if(&1 == c, do: 1, else: 0))

    # With two classes, the one with more than half.
    answers =
      if k > 2, do: probs |> Nx.argmax(axis: 1) |> Nx.equal(c) |> Nx.to_flat_list()

    sized(%{
      values: Nx.to_flat_list(probs[[.., c]]),
      order: order && if(c == 1, do: order, else: Enum.map(order, &(-&1))),
      hits: hits,
      answers: answers,
      class: name(opts[:classes], c)
    })
  end

  @doc false
  def sized(%{hits: hits} = rows) do
    n = length(hits)
    positives = Enum.sum(hits)
    Map.merge(rows, %{n: n, positives: positives, negatives: n - positives})
  end

  defp both!(%{positives: p, n: n} = rows) when p > 0 and p < n, do: rows

  defp both!(rows) do
    raise ArgumentError,
          "a threshold needs examples of the class and of the others: " <>
            "#{rows.positives} of the #{rows.n} are of #{rows.class}"
  end

  @doc false
  def class!(nil, _names, 2), do: 1

  def class!(nil, _names, k),
    do:
      raise(
        ArgumentError,
        "with #{k} classes, class: says which one is the question, by its index or its name"
      )

  def class!(c, _names, k) when is_integer(c) and c >= 0 and c < k, do: c

  def class!(c, names, k) do
    index = if not is_integer(c), do: Enum.find_index(names || [], &(to_string(&1) == "#{c}"))

    index ||
      raise ArgumentError,
            "class: must be a class index below #{k}, or one of the names in classes:, " <>
              "got: #{inspect(c)}"
  end

  @doc false
  def name(names, c), do: to_string((names && Enum.at(names, c)) || "class #{c}")

  defp current(%{answers: nil} = rows), do: count(rows, 0.5)

  defp current(%{answers: answers} = rows),
    do: %{count(%{rows | values: answers}, 1) | threshold: nil}

  defp count(%{values: values, hits: hits}, threshold) do
    {found, alarms} =
      Enum.zip_reduce(values, hits, {0, 0}, fn
        v, 1, {f, a} when v >= threshold -> {f + 1, a}
        v, 0, {f, a} when v >= threshold -> {f, a + 1}
        _, _, acc -> acc
      end)

    %{threshold: threshold, found: found, alarms: alarms}
  end

  ## The curve

  @doc false
  # Down the list of the examples by probability, those with the same one at once.
  def curve_of(rows) do
    groups = groups(rows.values, rows.hits)
    {highest, _, _} = hd(groups)
    none = %{threshold: above(highest), found: 0, alarms: 0}
    lower = Enum.map(tl(groups), &elem(&1, 0)) ++ [nil]

    {points, _, _} =
      groups
      |> Enum.zip(lower)
      |> Enum.reduce({[none], 0, 0}, fn {{v, yes, no}, next}, {points, f, a} ->
        {found, alarms} = {f + yes, a + no}
        point = %{threshold: between(next, v), found: found, alarms: alarms}
        {if(yes > 0, do: [point | points], else: points), found, alarms}
      end)

    # (How well they are in order is told from the logits, when there are any.)
    order = rows[:order]
    {area, precision} = in_order(if(order, do: groups(order, rows.hits), else: groups))

    rows
    |> Map.take([:n, :class, :positives, :negatives])
    |> Map.merge(%{
      auc: area / (rows.positives * rows.negatives),
      average_precision: precision / rows.positives,
      current: current(rows),
      points: Enum.reverse(points)
    })
  end

  # `{value, how many of the class, how many others}` of each value, from the highest.
  defp groups(values, hits) do
    values
    |> Enum.zip(hits)
    |> Enum.sort_by(&elem(&1, 0), :desc)
    |> Enum.chunk_by(&elem(&1, 0))
    |> Enum.map(fn [{v, _} | _] = same ->
      yes = same |> Enum.map(&elem(&1, 1)) |> Enum.sum()
      {v, yes, length(same) - yes}
    end)
  end

  defp in_order(groups) do
    {_, _, area, precision} =
      Enum.reduce(groups, {0, 0, 0.0, 0.0}, fn {_, yes, no}, {f, a, auc, ap} ->
        {found, alarms} = {f + yes, a + no}
        # Each that is not of the class against those above it, and half of the ties.
        {found, alarms, auc + no * (f + yes / 2), ap + yes * found / (found + alarms)}
      end)

    {area, precision}
  end

  @doc false
  # At most about `max` of the points, for a chart.
  def thin(points, max) do
    every = MapSet.new(Tycho.Args.evenly(length(points), max))
    for {p, i} <- Enum.with_index(points), MapSet.member?(every, i), do: p
  end

  # Nothing is at this one or above.
  defp above(v) when v < 1 do
    t = between(v, 1.0)
    if t > v and single(t) > v, do: t, else: 1.01
  end

  defp above(_), do: 1.01

  # The number with the fewest digits above `low` and not above `high`, near the middle: what
  # separates the two here, and is as far from both as it can be on new examples. It has to
  # hold in f32 too, where the probabilities are compared.
  @doc false
  def between(nil, high), do: between(0.0, high)
  def between(low, high) when high <= low, do: high

  def between(low, high) do
    middle = (low + high) / 2

    Enum.find_value(1..9, high, fn digits ->
      t = digits(middle, digits)
      if t > low and t <= high and single(t) > low and single(t) <= high, do: t
    end)
  end

  defp digits(v, digits) do
    decimals = digits - 1 - floor(:math.log10(v))

    if decimals <= 15,
      do: Float.round(v, max(decimals, 0)),
      else: v |> :erlang.float_to_binary(scientific: digits - 1) |> Float.parse() |> elem(0)
  end

  defp single(v) do
    <<s::float-32>> = <<v::float-32>>
    s
  end

  ## Choosing

  @doc false
  def goal!([{:cost, {miss, alarm}} = goal], _who)
      when is_number(miss) and is_number(alarm) and miss > 0 and alarm > 0,
      do: goal

  def goal!([{:cost, other}], who),
    do:
      raise(
        ArgumentError,
        "#{who}: cost: takes {miss, alarm}, what each mistake costs, both above 0, got: " <>
          inspect(other)
      )

  def goal!([{_, share} = goal], _who) when is_number(share) and share > 0 and share <= 1,
    do: goal

  def goal!([{name, other}], who),
    do:
      raise(
        ArgumentError,
        "#{who}: #{name}: takes a share between 0 and 1, got: #{inspect(other)}"
      )

  def goal!(other, who) do
    raise ArgumentError,
          "#{who} takes one of cost: {miss, alarm}, recall:, precision: or flagged:, got: " <>
            inspect(other)
  end

  @doc false
  def choose_from(rows, curve, goal, fit \\ nil)

  def choose_from(rows, curve, {:cost, costs} = goal, fit) do
    counted = Enum.min_by(curve.points, &cost(&1, costs, rows))
    {threshold, range, by} = from_fit(rows, fit || fit_of(rows), counted.threshold, costs)
    point = if by == :count, do: counted, else: count(rows, threshold)
    range = range && joined(range, not_ruled_out(rows, costs))

    point
    |> chosen(rows, curve, goal)
    |> Map.merge(%{by: by, threshold_range: range})
  end

  def choose_from(rows, curve, goal, _fit) do
    point = best(goal, curve.points, rows)
    point && chosen(point, rows, curve, goal)
  end

  defp chosen(point, rows, curve, goal) do
    point
    |> describe(rows, goal)
    |> Map.put(:current, describe(curve.current, rows, goal))
  end

  defp best({:recall, share}, points, rows),
    do: Enum.find(points, &(&1.found >= share * rows.positives - 1.0e-9))

  defp best({:precision, share}, points, _rows),
    do:
      points
      |> Enum.filter(&(&1.found > 0 and &1.found / (&1.found + &1.alarms) >= share - 1.0e-9))
      |> List.last()

  defp best({:flagged, share}, points, rows),
    do:
      points
      |> Enum.filter(&(&1.found + &1.alarms <= share * rows.n + 1.0e-9))
      |> List.last()

  defp cost(point, {miss, alarm}, rows),
    do: miss * (rows.positives - point.found) + alarm * point.alarms

  defp describe(%{found: found, alarms: alarms} = point, rows, goal) do
    flagged = found + alarms

    point =
      Map.merge(point, %{
        missed: rows.positives - found,
        flagged: flagged,
        recall: share(found, rows.positives),
        precision: share(found, flagged),
        recall_range: range(found, rows.positives),
        precision_range: range(found, flagged)
      })

    case goal do
      {:cost, costs} -> Map.put(point, :cost, cost(point, costs, rows))
      _ -> point
    end
  end

  defp share(_, 0), do: nil
  defp share(a, b), do: a / b

  # Wilson's interval, which holds for few examples and for shares near 0 and 1.
  defp range(_, 0), do: nil

  defp range(a, n) do
    p = a / n
    z2 = @z * @z
    middle = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = @z / (1 + z2 / n) * :math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    {max(middle - half, 0.0), min(middle + half, 1.0)}
  end

  # The band of the curve takes it at its word, and no curve of three numbers follows a model
  # everywhere: on 960 trainings on public data, the best threshold of the rows not seen was in
  # it 40 to 92 times in 100, the fewer the more rows. Joined to the thresholds the counts cannot
  # rule out, 87 to 100.
  defp joined({low, high}, {low2, high2}), do: {min(low, low2), max(high, high2)}

  # The thresholds whose cost on these examples is not above the lowest by more than @z of its
  # standard error: the rows between the two each cost a false alarm or save a miss. From the
  # most flagged to the fewest, as a threshold; 0.0 or 1.0 when it may flag all or none.
  defp not_ruled_out(%{values: values, hits: hits, n: n, positives: positives}, {miss, alarm}) do
    groups = groups(values, hits)

    # Each number of groups flagged, from none: {value of the last one, found, alarms}.
    flagged =
      Enum.scan(groups, {nil, 0, 0}, fn {v, yes, no}, {_, f, a} -> {v, f + yes, a + no} end)

    flagged = [{nil, 0, 0} | flagged]
    total = fn {_, f, a} -> miss * (positives - f) + alarm * a end
    {_, bf, ba} = best = Enum.min_by(flagged, total)

    kept =
      for {{_, f, a} = g, i} <- Enum.with_index(flagged),
          d = total.(g) - total.(best),
          spread = miss * miss * abs(f - bf) + alarm * alarm * abs(a - ba) - d * d / n,
          d <= @z * :math.sqrt(max(spread, 0.0)),
          do: i

    {fewest, most} = Enum.min_max(kept)
    values = Enum.map(groups, &elem(&1, 0))

    high = if fewest == 0, do: 1.0, else: Enum.at(values, fewest - 1)

    low =
      cond do
        most == length(values) -> 0.0
        most == 0 -> above(hd(values))
        true -> between(Enum.at(values, most), Enum.at(values, most - 1))
      end

    {low, high}
  end

  ## The smooth curve

  # The log-odds it is looked for in: from below the smallest f32 above 0 (1.4e-45) to the last
  # one below 1. From 1e-30 on, a curve that met the goal lower flagged the rows at 0 too: with
  # weights 40 times too large, 2490 of 3000 rows were at 0, and the mistakes cost twice as much.
  @lowest -104.0
  @highest 16.6

  # How often the class is right at each probability p: the logistic of
  # a + b * ln(p) - c * ln(1 - p) (beta calibration, Kull et al., 2017). With b = c = 1 and
  # a = 0 the model is right as often as it says, and a weight in the loss moves only a.
  # An alarm is worth its cost from where that is alarm / (alarm + miss) on.
  defp from_fit(rows, {fit, spread}, counted, {miss, alarm}) do
    goal = :math.log(alarm / miss)
    threshold = solve(&logit(fit, &1), goal)

    if contradicted?(rows, fit, threshold, counted) do
      {counted, nil, :count}
    else
      # As far as the goal is within the error of the curve, on both sides.
      low = limit(threshold, @lowest, &(logit(fit, &1) + @z * error(spread, &1) < goal))
      high = limit(threshold, @highest, &(logit(fit, &1) - @z * error(spread, &1) > goal))
      {rounded(threshold), {rounded(low), rounded(high)}, :curve}
    end
  end

  @doc false
  # The curve, {a, b, c}, and the covariance of the three, {aa, ab, ac, bb, bc, cc}.
  def fit_of(rows), do: fit(inside(rows.values), rows.hits)

  # A probability of exactly 0 or 1 is one too close to them for an f32 (or rounded): it
  # goes half way between them and its neighbor, as its logarithm is not a number.
  defp inside(values) do
    low = values |> Enum.filter(&(&1 > 0)) |> Enum.min(fn -> 0.5 end)
    high = values |> Enum.filter(&(&1 < 1)) |> Enum.max(fn -> 0.5 end)
    Enum.map(values, &min(max(&1, low / 2), (1 + high) / 2))
  end

  @doc false
  # How often each probability is right, by the curve.
  def fitted(rows) do
    {weights, _spread} = fit_of(rows)
    Enum.map(inside(rows.values), &(weights |> logit(&1) |> logistic()))
  end

  defp logit({a, b, c}, p), do: a + b * :math.log(p) - c * :math.log(1 - p)

  # Between the two thresholds, are there as many of the class as the curve says? Three
  # standard deviations, as one of the thresholds was picked for having few of them.
  defp contradicted?(rows, fit, one, other) do
    {low, high} = Enum.min_max([one, other])

    {seen, expected, variance} =
      Enum.zip_reduce(inside(rows.values), rows.hits, {0, 0.0, 0.0}, fn v,
                                                                        hit,
                                                                        {s, e, var} = acc ->
        if v >= low and v < high do
          q = fit |> logit(v) |> logistic()
          {s + hit, e + q, var + q * (1 - q)}
        else
          acc
        end
      end)

    abs(seen - expected) > 3 * :math.sqrt(variance) + 0.5
  end

  # Newton's method on the cross-entropy, with b and c not below 0 (the order stays) and
  # pulled a little towards 1, what the model says, so that a few rows do not bend them. A b or
  # c that its bound holds at 0 is left out of the step: the step of the other two then still
  # goes down, where with all three it could go nowhere, and stop short (in 69 of 2994 fits on
  # public data, by more than 0.1 of the cross-entropy; in none of 8000 now, as scipy finds).
  defp fit(values, hits) do
    rows = Enum.zip_with(values, hits, fn p, y -> {:math.log(p), -:math.log(1 - p), y} end)
    start = {0.0, 1.0, 1.0}
    newton(rows, start, loss(rows, start), 0)
  end

  defp newton(rows, {a, b, c} = weights, loss, step) do
    {g0, g1, g2, h00, h01, h02, h11, h12, h22} =
      Enum.reduce(
        rows,
        {0.0, b - 1, c - 1, 1.0e-9, 0.0, 0.0, 1.0, 0.0, 1.0},
        fn {u, v, y}, {g0, g1, g2, h00, h01, h02, h11, h12, h22} ->
          q = logistic(a + b * u + c * v)
          w = q * (1 - q)
          r = q - y

          {g0 + r, g1 + r * u, g2 + r * v, h00 + w, h01 + w * u, h02 + w * v, h11 + w * u * u,
           h12 + w * u * v, h22 + w * v * v}
        end
      )

    spread = inverse(h00, h01, h02, h11, h12, h22)
    hessian = {h00, h01, h02, h11, h12, h22}
    gradient = {g0, g1, g2}
    free = {true, b > 0 or g1 < 0, c > 0 or g2 < 0}
    {_, e1, e2} = direction(hessian, gradient, free)

    # One that the whole step would take below 0 goes onto its bound, and the others move
    # without it: else each step only takes it nearer, and they hardly move.
    held1 = elem(free, 1) and g1 > 0 and b - e1 < 0
    held2 = elem(free, 2) and g2 > 0 and c - e2 < 0
    free = {true, elem(free, 1) and not held1, elem(free, 2) and not held2}
    {d0, d1, d2} = direction(hessian, gradient, free)
    {d1, d2} = {if(held1, do: b, else: d1), if(held2, do: c, else: d2)}

    {next, less} =
      Enum.reduce_while(0..60, {weights, loss}, fn k, _ ->
        s = :math.pow(0.5, k)
        next = {a - s * d0, max(b - s * d1, 0.0), max(c - s * d2, 0.0)}
        less = loss(rows, next)
        if less < loss, do: {:halt, {next, less}}, else: {:cont, {weights, loss}}
      end)

    if step >= 100 or loss - less < 1.0e-10 * (1 + loss),
      do: {next, spread},
      else: newton(rows, next, less, step + 1)
  end

  # The Newton step of the parameters that are free to move; 0 for the others.
  defp direction({h00, h01, h02, h11, h12, h22}, {g0, g1, g2}, free) do
    case free do
      {true, true, true} ->
        {i00, i01, i02, i11, i12, i22} = inverse(h00, h01, h02, h11, h12, h22)

        {i00 * g0 + i01 * g1 + i02 * g2, i01 * g0 + i11 * g1 + i12 * g2,
         i02 * g0 + i12 * g1 + i22 * g2}

      {true, true, false} ->
        {d0, d1} = two(h00, h01, h11, g0, g1)
        {d0, d1, 0.0}

      {true, false, true} ->
        {d0, d2} = two(h00, h02, h22, g0, g2)
        {d0, 0.0, d2}

      {true, false, false} ->
        {g0 / h00, 0.0, 0.0}
    end
  end

  defp two(a, b, d, g, k) do
    det = a * d - b * b
    {(d * g - b * k) / det, (a * k - b * g) / det}
  end

  defp loss(rows, {a, b, c}) do
    pull = ((b - 1) * (b - 1) + (c - 1) * (c - 1)) / 2

    Enum.reduce(rows, pull, fn {u, v, y}, sum ->
      z = a + b * u + c * v
      sum + max(z, 0.0) - z * y + :math.log(1 + :math.exp(-abs(z)))
    end)
  end

  # Of a symmetric matrix of three rows.
  defp inverse(a, b, c, d, e, f) do
    i = d * f - e * e
    j = c * e - b * f
    k = b * e - c * d
    det = a * i + b * j + c * k

    {i / det, j / det, k / det, (a * f - c * c) / det, (b * c - a * e) / det,
     (a * d - b * b) / det}
  end

  # The standard error of the curve at p.
  defp error({i00, i01, i02, i11, i12, i22}, p) do
    {u, v} = {:math.log(p), -:math.log(1 - p)}

    variance =
      i00 + 2 * u * i01 + 2 * v * i02 + u * u * i11 + 2 * u * v * i12 + v * v * i22

    :math.sqrt(max(variance, 0.0))
  end

  defp logistic(z) when z >= 0, do: 1 / (1 + :math.exp(-min(z, 700.0)))

  defp logistic(z) do
    e = :math.exp(max(z, -700.0))
    e / (1 + e)
  end

  # Where the curve, which rises with the probability, gets to `goal`. Beyond its ends: all
  # of them (0.0), only those of a probability of 1, or none at all.
  defp solve(curve, goal) do
    cond do
      curve.(logistic(@lowest)) >= goal -> 0.0
      curve.(logistic(@highest)) >= goal -> halves(@lowest, @highest, &(curve.(&1) >= goal))
      curve.(logistic(@highest + 1)) >= goal -> 1.0
      true -> 1.01
    end
  end

  # From a threshold to an end: the first probability that is `out`, by steps and then by
  # halves. Without one, 0.0 or 1.0: no limit.
  @steps 100
  defp limit(threshold, to, out) do
    from =
      threshold
      |> max(logistic(@lowest))
      |> min(1 - 1.0e-7)
      |> then(&:math.log(&1 / (1 - &1)))

    at = &(from + (to - from) * &1 / @steps)

    case Enum.find(1..@steps, &out.(logistic(at.(&1)))) do
      nil when to > 0 -> 1.0
      nil -> 0.0
      step -> halves(at.(step - 1), at.(step), out)
    end
  end

  # Between two log-odds, the probability from where on it holds, as it does at the second.
  defp halves(from, to, holds) do
    {_, first} =
      Enum.reduce(1..60, {from, to}, fn _, {from, to} ->
        middle = (from + to) / 2
        if holds.(logistic(middle)), do: {from, middle}, else: {middle, to}
      end)

    logistic(first)
  end

  # Three digits, of what is left to 1 when it is close to it.
  defp rounded(t) when t == 0 or t >= 1, do: t
  defp rounded(t) when t > 0.9, do: Float.round(1 - digits(1 - t, 3), 10)
  defp rounded(t), do: digits(t, 3)
end
