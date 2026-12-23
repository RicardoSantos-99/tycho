defmodule Tycho.Labels do
  @moduledoc """
  How well a model answers when a row has several labels: a film that is a drama and a romance,
  a photo with a dog and a car, a text with all of its subjects.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      probs = Axon.predict(model, state, x_val)          # {rows, labels}
      seen = Tycho.Labels.measure(probs, y_val, labels: genres)

      seen.average_precision                             # the mean of the labels
      for l <- seen.labels, do: {l.name, l.found, l.missed, l.alarms, l.f1}

      Tycho.Labels.findings(probs, y_val, labels: genres)

  `y` has a column of 0 and 1 for each label. The model has an output for each too, a
  probability (a `:sigmoid` at the end) or a logit: with a number below 0 or above 1, they are
  all taken for logits.

  `Tycho.Kino.Labels` draws it, live. The widgets and functions of classes
  (`Tycho.Kino.Confusion`, `Tycho.Calibration`, `Tycho.Threshold`...) take one label at a time:
  its column of `y`, and of the model.

  ## A threshold for each label

  A label is answered from a probability of 0.5 on, and one that is in few rows hardly ever gets
  there: the model may put the right rows first and still never say it. `thresholds/3` finds one
  for each label, by default that of the highest F1, and `measure/3` takes them:

      best = Tycho.Labels.thresholds(probs, y_val)
      Tycho.Labels.measure(test_probs, y_test, threshold: best)

  The highest F1 of a few rows is in part their luck. So it is not counted: a smooth curve of how
  often each probability is right (that of `Tycho.Threshold`) says what F1 to expect of each
  threshold. In simulations with 100 to 1000 rows and a label in 5% to 30% of them, the F1 on
  other rows was 0.002 to 0.03 below that of the best threshold, against 0.005 to 0.07 when
  counted and 0.06 to 0.25 with 0.5. On the 18 genres of 337 films, chosen on half of them and
  measured on the other half, the F1 went from 0.47 with 0.5 to 0.54 (0.45 when counted).

  Choose them on the validation set, and say what they do on the test set.
  """

  alias Tycho.Threshold

  @z 1.96
  # With fewer rows of a label, nothing is said of how well it is told.
  @few 5
  @levels %{critical: 0, warning: 1, info: 2}
  @options ~w(labels threshold)a
  @goals ~w(recall precision flagged cost)a

  @doc """
  The answers for each label, and for all of them:

      %{n, labels, precision, recall, f1, macro_f1, average_precision, auc,
        right, always, rows_right, said, there}

  Each of `labels` is a `%{label, name, threshold, there, said, found, missed, alarms,
  precision, recall, f1, average_precision, auc}`: `there` counts the rows that have it, and
  `said` those where the model answers it.

    * `precision`, `recall` and `f1` count every label of every row together (the micro
      average), so the common labels weigh more. `macro_f1`, `average_precision` and `auc` are
      the means of the labels, each with the same weight.
    * `average_precision` and `auc` do not depend on the threshold: how well the rows with the
      label come first (see `Tycho.Threshold.curve/3`). By chance, the first is the share of the
      rows that have it, and the second 0.5.
    * `right` is the share of all the answers, yes and no, that are right. It says little when
      most of them are no: `always` is what it would be with the more common answer of each
      label, always. `rows_right` is the share of the rows with all of their labels right.

  What there is nothing to divide by is `nil`. A label that none of the rows has, or all of them,
  has no `average_precision` nor `auc`, and is left out of those means; one that none has is
  left out of `macro_f1` too. When the predictions are not all numbers, every measure is `nil`.

  Options: `:labels`, their names; `:threshold`, from which probability on a label is answered
  (default 0.5), or a list with one for each.

      iex> probs = Nx.tensor([[0.9, 0.2], [0.6, 0.4], [0.1, 0.3]])
      iex> seen = Tycho.Labels.measure(probs, [[1, 0], [0, 1], [0, 0]], labels: ["dog", "car"])
      iex> for l <- seen.labels, do: {l.name, l.there, l.said, l.found}
      [{"dog", 1, 2, 1}, {"car", 1, 0, 0}]
      iex> {seen.precision, seen.recall, seen.average_precision}
      {0.5, 0.5, 1.0}
  """
  def measure(probs, y, opts \\ []) do
    who = "Tycho.Labels.measure/3"
    Tycho.Args.options!(opts, @options, who)
    setup = setup!(y, opts, who)
    seen = probs |> observe(setup, who) |> Map.drop([:softmax, :scores])
    Map.update!(seen, :labels, fn labels -> Enum.map(labels, &Map.delete(&1, :points)) end)
  end

  @doc """
  A threshold for each label, in their order: that of the highest F1 to expect (see "A threshold
  for each label" in the moduledoc), or with one of `recall:`, `precision:`, `flagged:` or
  `cost:`, what `Tycho.Threshold.choose/3` says for each.

  It is 0.5 for a label that these rows say nothing about: fewer than two have it, or lack it,
  its probabilities do no better than chance, or no threshold gets there.

      iex> probs = Nx.tensor(for i <- 1..40, do: [i / 100, 0.5])
      iex> y = for i <- 1..40, do: [if(i > 30, do: 1, else: 0), rem(i, 2)]
      iex> [first, second] = Tycho.Labels.thresholds(probs, y)
      iex> {first > 0.25 and first < 0.35, second}
      {true, 0.5}
  """
  def thresholds(probs, y, opts \\ []) do
    who = "Tycho.Labels.thresholds/3"
    Tycho.Args.options!(opts, @goals, who)
    goal = if opts != [], do: Threshold.goal!(opts, who)
    setup = setup!(y, [], who)

    case probs |> read(setup, who) |> elem(0) |> columns(setup) do
      nil ->
        raise ArgumentError, "#{who}: the probabilities are not all numbers (NaN)"

      columns ->
        each(columns, fn rows ->
          chosen =
            cond do
              rows.positives < 2 or rows.negatives < 2 -> nil
              goal == nil -> best(rows, Threshold.curve_of(rows))
              true -> Threshold.choose_from(rows, Threshold.curve_of(rows), goal)
            end

          if chosen, do: chosen.threshold, else: 0.5
        end)
    end
  end

  @doc """
  What stands out in the answers, as a list of `%{level, id, title, detail, hint}`, the worst
  first. `:id` is one of:

    * `:scores`: the outputs are neither probabilities nor logits: none is below 0 and some are
      above 1, as errors and distances are;
    * `:softmax`: the outputs of each row add up to 1, so a row cannot have two labels with a
      high probability;
    * `:never_said`: labels that some rows have and the model never answers;
    * `:by_chance`: labels whose rows do not come before the others;
    * `:always_the_same`: no more answers right than with the more common one of each label,
      always;
    * `:too_few` and `:too_many`: far fewer, or more, labels answered than there are;
    * `:not_here`: labels that none of these rows has, or all of them: nothing can be said of
      those;
    * `:one_class`: every row has one label and no more, which is one class per row.

  Options as in `measure/3`.
  """
  def findings(probs, y, opts \\ []) do
    who = "Tycho.Labels.findings/3"
    Tycho.Args.options!(opts, @options, who)
    setup = setup!(y, opts, who)
    {probs, _} = read = read(probs, setup, who)
    found(tell(read, setup), suggest(probs, setup), setup)
  end

  ## What was given

  @doc false
  # The labels, checked: which rows have each, and from which probability on it is answered.
  def setup!(y, opts, who) do
    y = y |> Tycho.Args.tensor!("y") |> one_label()

    unless match?({_, _}, Nx.shape(y)),
      do:
        raise(
          ArgumentError,
          "#{who}: y has a column of 0 and 1 for each label, {rows, labels}, got: " <>
            inspect(Nx.shape(y))
        )

    {n, k} = Nx.shape(y)

    unless y |> Nx.equal(0) |> Nx.logical_or(Nx.equal(y, 1)) |> Nx.all() |> Nx.to_number() == 1,
      do:
        raise(
          ArgumentError,
          "#{who}: y has 1 where a row has the label and 0 where it does not, and there are " <>
            "other values in it"
        )

    hits = y |> Nx.as_type(:s64) |> across()

    %{
      n: n,
      k: k,
      hits: hits,
      there: Enum.map(hits, &Enum.sum/1),
      names: names!(opts[:labels], k, who),
      thresholds: thresholds!(opts[:threshold], k, who)
    }
  end

  # One label may come without the axis of the labels.
  defp one_label(t), do: if(Nx.rank(t) == 1, do: Nx.new_axis(t, 1), else: t)

  # The columns, as lists.
  defp across(t),
    do: t |> Nx.backend_copy(Nx.BinaryBackend) |> Nx.transpose() |> Nx.to_list()

  defp names!(nil, k, _who), do: for(i <- 0..(k - 1), do: "label #{i}")

  defp names!(names, k, who) do
    names = names |> Tycho.Args.names!("labels") |> Enum.map(&to_string/1)

    if length(names) != k,
      do:
        raise(
          ArgumentError,
          "#{who}: labels: has #{length(names)} names, and y has #{k} columns"
        )

    names
  end

  defp thresholds!(nil, k, _who), do: List.duplicate(0.5, k)

  defp thresholds!(t, k, _who) when is_number(t) and t >= 0 and t <= 1.01,
    do: List.duplicate(t, k)

  defp thresholds!(list, k, who) when is_list(list) do
    unless length(list) == k and Enum.all?(list, &(is_number(&1) and &1 >= 0 and &1 <= 1.01)),
      do: wrong_threshold!(list, k, who)

    list
  end

  defp thresholds!(other, k, who), do: wrong_threshold!(other, k, who)

  defp wrong_threshold!(other, k, who) do
    raise ArgumentError,
          "#{who}: threshold: takes a probability, or a list with one for each of the #{k} " <>
            "labels, got: #{inspect(other, limit: 8)}"
  end

  @doc false
  # `{probabilities, scores?}`: {rows, labels}, or nil when they are not all numbers, and whether
  # what was given looks like the size of something and not like a probability or a logit.
  def read(outputs, %{n: n, k: k}, who) do
    outputs = outputs |> Tycho.Args.tensor!("probs") |> one_label()

    unless Nx.shape(outputs) == {n, k},
      do:
        raise(
          ArgumentError,
          "#{who}: y has #{n} rows of #{k} labels, and the predictions have shape " <>
            inspect(Nx.shape(outputs))
        )

    outputs = outputs |> Nx.as_type(:f32) |> Nx.backend_copy(Nx.BinaryBackend)

    if Nx.to_number(Nx.any(Nx.is_nan(outputs))) == 0,
      do: {probabilities(outputs), scores?(outputs)},
      else: {nil, false}
  end

  # Of a few rows it says nothing: the logits of three with the label are all above 0.
  defp scores?(outputs) do
    [low, high] = [Nx.reduce_min(outputs), Nx.reduce_max(outputs)] |> Enum.map(&Nx.to_number/1)
    Nx.axis_size(outputs, 0) >= 10 and is_number(low) and low >= 0 and high > 1
  end

  @doc false
  # Logits as probabilities; a NaN stays one. `kind` is what Tycho.Predict.output_kind/1 says.
  def probabilities(outputs, kind \\ :auto) do
    if kind == :probs or (kind == :auto and inside?(known(outputs))),
      do: outputs,
      else: Nx.sigmoid(outputs)
  end

  defp known(outputs), do: Nx.select(Nx.is_nan(outputs), 0.5, outputs)

  defp inside?(t) do
    [low, high] = [Nx.reduce_min(t), Nx.reduce_max(t)] |> Enum.map(&Nx.to_number/1)
    is_number(low) and is_number(high) and low >= 0 and high <= 1
  end

  defp columns(nil, _setup), do: nil

  defp columns(probs, setup) do
    Enum.zip_with([across(probs), setup.hits, setup.names], fn [values, hits, name] ->
      Threshold.sized(%{values: values, hits: hits, answers: nil, class: name})
    end)
  end

  # The labels do not depend on each other, and there may be hundreds.
  defp each(columns, fun) do
    columns
    |> Task.async_stream(fun, timeout: :infinity)
    |> Enum.map(fn {:ok, result} -> result end)
  end

  ## Measuring

  @doc false
  def observe(outputs, setup, who), do: outputs |> read(setup, who) |> tell(setup)

  @doc false
  # What `read/3` gives, as measure/3 says it, with the points of the curve of each label.
  def tell({probs, scores?}, setup), do: probs |> told(setup) |> Map.put(:scores, scores?)

  defp told(nil, setup) do
    labels =
      for {name, label, t, there} <- about(setup) do
        %{label: label, name: name, threshold: t, there: there, points: []}
        |> Map.merge(Map.new(~w(said found missed alarms)a, &{&1, nil}))
        |> Map.merge(Map.new(~w(precision recall f1 average_precision auc)a, &{&1, nil}))
      end

    ~w(precision recall f1 macro_f1 average_precision auc right rows_right said)a
    |> Map.new(&{&1, nil})
    |> Map.merge(%{
      n: setup.n,
      labels: labels,
      there: Enum.sum(setup.there),
      always: always(setup)
    })
    |> Map.put(:softmax, false)
  end

  defp told(probs, setup) do
    labels =
      columns(probs, setup)
      |> Enum.zip(about(setup))
      |> each(fn {rows, {name, label, t, there}} ->
        {found, alarms} = count(rows, t)
        both = rows.positives > 0 and rows.negatives > 0
        curve = if both, do: Threshold.curve_of(rows), else: %{}

        %{
          label: label,
          name: name,
          threshold: t,
          there: there,
          said: found + alarms,
          found: found,
          missed: there - found,
          alarms: alarms,
          average_precision: curve[:average_precision],
          auc: curve[:auc],
          points: curve[:points] || []
        }
        |> Map.merge(scores(found, alarms, there))
      end)

    sum = fn key -> labels |> Enum.map(& &1[key]) |> Enum.sum() end
    {found, alarms, there} = {sum.(:found), sum.(:alarms), sum.(:there)}
    wrong = alarms + there - found

    scores(found, alarms, there)
    |> Map.merge(%{
      n: setup.n,
      labels: labels,
      macro_f1: mean(for(l <- labels, l.there > 0, do: l.f1)),
      average_precision: mean(for(%{average_precision: v} when v != nil <- labels, do: v)),
      auc: mean(for(%{auc: v} when v != nil <- labels, do: v)),
      right: 1 - wrong / (setup.n * setup.k),
      always: always(setup),
      rows_right: rows_right(probs, setup),
      said: found + alarms,
      there: there,
      softmax: softmax?(probs, setup)
    })
  end

  defp about(setup),
    do: Enum.zip([setup.names, 0..(setup.k - 1), setup.thresholds, setup.there])

  defp count(%{values: values, hits: hits}, t) do
    Enum.zip_reduce(values, hits, {0, 0}, fn
      v, hit, {f, a} when v >= t -> {f + hit, a + 1 - hit}
      _, _, acc -> acc
    end)
  end

  defp scores(found, alarms, there) do
    %{
      precision: ratio(found, found + alarms),
      recall: ratio(found, there),
      f1: ratio(2 * found, found + alarms + there)
    }
  end

  defp ratio(_, 0), do: nil
  defp ratio(a, b), do: a / b

  defp mean([]), do: nil
  defp mean(list), do: Enum.sum(list) / length(list)

  defp always(%{n: n, k: k, there: there}),
    do: (there |> Enum.map(&max(&1, n - &1)) |> Enum.sum()) / (n * k)

  defp rows_right(probs, setup) do
    # (Not in f32: 0.3 there is above the 0.3 of a list.)
    [across(probs), setup.hits, setup.thresholds]
    |> Enum.zip_with(fn [values, hits, t] ->
      Enum.zip_with(values, hits, fn v, hit -> v >= t == (hit == 1) end)
    end)
    |> Enum.zip_with(&Enum.all?/1)
    |> Enum.count(& &1)
    |> Kernel./(setup.n)
  end

  # Of a sigmoid for each label, the sums of a few rows would not all be 1.
  defp softmax?(_probs, %{n: n, k: k}) when n < 5 or k < 2, do: false

  defp softmax?(probs, _setup) do
    off = probs |> Nx.sum(axes: [1]) |> Nx.subtract(1) |> Nx.abs() |> Nx.reduce_max()
    Nx.to_number(off) < 1.0e-3
  end

  @doc false
  # For each label, the rows where the model is most surely wrong: those that have it, from the
  # lowest probability, and those that do not and it answers, from the highest.
  def wrong(nil, setup, _count), do: List.duplicate(%{missed: [], alarms: []}, setup.k)

  def wrong(probs, setup, count) do
    chosen =
      for {%{values: values, hits: hits}, t} <- Enum.zip(columns(probs, setup), setup.thresholds) do
        {there, others} =
          [values, hits, 0..(setup.n - 1)]
          |> Enum.zip()
          |> Enum.split_with(fn {_, hit, _} -> hit == 1 end)

        missed = for {p, _, i} <- there, p < t, do: {p, i}
        alarms = for {p, _, i} <- others, p >= t, do: {p, i}

        {missed |> Enum.sort() |> Enum.take(count),
         alarms |> Enum.sort(:desc) |> Enum.take(count)}
      end

    # The same row is wrong on many labels: its own are looked at once.
    needed = for {missed, alarms} <- chosen, {_, i} <- missed ++ alarms, into: MapSet.new(), do: i

    rows =
      [Nx.to_list(probs), Enum.zip_with(setup.hits, & &1), 0..(setup.n - 1)]
      |> Enum.zip()
      |> Enum.filter(fn {_, _, i} -> MapSet.member?(needed, i) end)
      |> Map.new(fn {values, hits, i} ->
        labels = for {1, k} <- Enum.with_index(hits), do: k
        answers = Enum.zip([values, setup.thresholds, 0..(setup.k - 1)])
        {i, %{i: i, labels: labels, said: for({v, t, k} <- answers, v >= t, do: k)}}
      end)

    row = fn {p, i} -> Map.put(rows[i], :p, p) end

    for {missed, alarms} <- chosen,
        do: %{missed: Enum.map(missed, row), alarms: Enum.map(alarms, row)}
  end

  ## A threshold for each

  @doc false
  # What each label would do from its best threshold on, or nil.
  def suggest(nil, setup), do: List.duplicate(nil, setup.k)

  def suggest(probs, setup) do
    probs
    |> columns(setup)
    |> each(fn rows ->
      if rows.positives >= 2 and rows.negatives >= 2,
        do: best(rows, Threshold.curve_of(rows))
    end)
  end

  # The highest F1 to expect, 2 * found / (said + there), with how often each probability is
  # right by the curve in the place of what was counted.
  defp best(rows, curve) do
    if told?(curve) do
      sorted =
        rows.values
        |> Enum.zip(Threshold.fitted(rows))
        |> Enum.sort_by(&elem(&1, 0), :desc)

      there = sorted |> Enum.map(&elem(&1, 1)) |> Enum.sum()
      lower = sorted |> tl() |> Enum.map(&elem(&1, 0))

      {_, _, _, threshold} =
        sorted
        |> Enum.zip(lower ++ [nil])
        |> Enum.reduce({0.0, 0, -1.0, 0.5}, fn {{v, q}, next}, {sum, said, top, t} ->
          {sum, said} = {sum + q, said + 1}
          f1 = 2 * sum / (said + there)

          # Those with the same probability are answered at once.
          if v != next and f1 > top,
            do: {sum, said, f1, Threshold.between(next, v)},
            else: {sum, said, top, t}
        end)

      {found, alarms} = count(rows, threshold)

      %{threshold: threshold, found: found, alarms: alarms}
      |> Map.merge(scores(found, alarms, rows.positives))
    end
  end

  # Whether its rows come first more than by chance: the AUC, with its error when the order
  # says nothing.
  defp told?(%{auc: auc} = curve),
    do: auc - @z * by_chance(curve.positives, curve.negatives) > 0.5

  defp by_chance(there, others), do: :math.sqrt((there + others + 1) / (12 * there * others))

  ## In words

  @doc false
  # To the diagnosis of the run. In the first epochs nothing is learned: not a finding yet.
  def report(epochs, epoch, findings, run, key) do
    if epochs >= 3,
      do: Tycho.Diagnosis.report(:labels, findings.(), run: run, epoch: epoch, key: key)

    :ok
  end

  @doc false
  def found(%{right: nil}, _suggested, _setup), do: []

  def found(seen, suggested, setup) do
    one = one_class(setup)

    [
      no_probabilities(seen),
      # With one label in every row a softmax is right, and `one` says so.
      one == nil && softmax(seen),
      never_said(seen, suggested),
      by_chance(seen),
      always_the_same(seen),
      how_many(seen, setup),
      not_here(seen),
      one
    ]
    |> Enum.filter(& &1)
    |> Enum.sort_by(&@levels[&1.level])
  end

  defp no_probabilities(%{scores: true}) do
    %{
      level: :critical,
      id: :scores,
      title: Tycho.Predict.score_title(),
      detail:
        "None is below 0 and some are above 1: errors or distances? They are read as logits, " <>
          "which answer a label from 0 on, so every label is answered in every row.",
      hint:
        "Give score / (score + 1), which is between 0 and 1 in the same order. A threshold t " <>
          "is then a score of t / (1 - t)."
    }
  end

  defp no_probabilities(_seen), do: nil

  defp softmax(%{softmax: true}) do
    %{
      level: :critical,
      id: :softmax,
      title: "The outputs of each row add up to 1",
      detail:
        "The labels compete, as the classes of a softmax do: with two of them in a row, " <>
          "neither gets far above 0.5.",
      hint: "End the model in :sigmoid, one answer for each label, with :binary_cross_entropy."
    }
  end

  defp softmax(_seen), do: nil

  defp never_said(seen, suggested) do
    never = for l <- seen.labels, l.there > 0, l.said == 0, do: l

    if never != [] do
      first = for %{label: k} = l <- never, best = Enum.at(suggested, k), do: {l, best}

      hint =
        case Enum.sort_by(first, fn {l, _} -> -l.there end) do
          [] ->
            "The rows that have them do not come first either: more rows of them, or a higher " <>
              "weight in the loss."

          [{l, best} | _] ->
            "The model does put the rows with #{l.name} first: from #{short(best.threshold)} on, " <>
              "it finds #{best.found} of the #{l.there}, with #{some(best.alarms, "false alarm")}. " <>
              "Tycho.Labels.thresholds/3 has one for each label."
        end

      %{
        level: :warning,
        id: :never_said,
        title: "#{some(length(never), "label")} never answered",
        detail:
          "#{listed(never)}: no row gets to the threshold, and " <>
            "#{never |> Enum.map(& &1.there) |> Enum.sum()} of these answers are missed.",
        hint: hint
      }
    end
  end

  defp by_chance(seen) do
    no_better =
      for %{auc: auc} = l when auc != nil <- seen.labels,
          l.there >= @few,
          error = by_chance(l.there, seen.n - l.there),
          # Too few rows to tell is not the same as no better.
          auc - @z * error <= 0.5 and auc + @z * error < 0.7,
          do: l

    if no_better != [] do
      %{
        level: :warning,
        id: :by_chance,
        title: "#{some(length(no_better), "label")} no better than chance",
        detail:
          "#{listed(no_better)}: the rows that have the label do not come before those that do " <>
            "not (AUC #{no_better |> Enum.map(&short(&1.auc)) |> Enum.take(3) |> Enum.join(", ")}).",
        hint:
          "No threshold helps there. Do the inputs say anything about it, and does the training " <>
            "set have enough rows of it?"
      }
    end
  end

  defp always_the_same(%{right: right, always: always} = seen) when right <= always do
    %{
      level: :warning,
      id: :always_the_same,
      title: "No more answers right than with always the same one",
      detail:
        "#{percent(right)} of the answers are right, and #{percent(always)} would be with the " <>
          "more common one of each label, always.",
      hint:
        "Look at the average precision (#{short(seen.average_precision)}) and at the F1 " <>
          "instead: the share of right answers hardly moves when most are no."
    }
  end

  defp always_the_same(_seen), do: nil

  # Of the answers and not of the probabilities: what a threshold changes.
  defp how_many(%{said: said, there: there, n: n}, _setup) when there > 0 do
    # (With few labels, that much is luck.)
    sure = abs(said - there) > 3 * :math.sqrt(said + there)
    a_row = &:erlang.float_to_binary(&1 / n, decimals: 1)
    detail = "#{a_row.(said)} a row, and the rows have #{a_row.(there)}."

    cond do
      sure and said < 0.7 * there ->
        %{
          level: :info,
          id: :too_few,
          title: "It answers fewer labels than there are",
          detail: detail,
          hint:
            "A lower threshold finds more of them, with more false alarms: " <>
              "Tycho.Labels.thresholds/3 has the one with the best F1 of each label."
        }

      sure and said > there / 0.7 ->
        %{
          level: :info,
          id: :too_many,
          title: "It answers more labels than there are",
          detail: detail,
          hint:
            "Is there a weight in the loss? Tycho.Labels.thresholds/3 has a threshold for each."
        }

      true ->
        nil
    end
  end

  defp how_many(_seen, _setup), do: nil

  defp not_here(seen) do
    out = for l <- seen.labels, l.there in [0, seen.n], do: l

    if out != [] do
      %{
        level: :info,
        id: :not_here,
        title: "#{some(length(out), "label")} that these rows say nothing about",
        detail:
          "#{listed(out)}: none of the #{seen.n} rows has the label, or all of them do. They " <>
            "are not in the average precision.",
        hint: "Look for them in the training set: one that it does not have cannot be learned."
      }
    end
  end

  defp one_class(%{hits: hits, k: k, n: n}) when k > 1 and n > 1 do
    if hits |> Enum.zip_with(&Enum.sum/1) |> Enum.all?(&(&1 == 1)) do
      %{
        level: :info,
        id: :one_class,
        title: "Every row has one label",
        detail: "This is one class for each row, and not several labels.",
        hint:
          "A :softmax with :categorical_cross_entropy uses that, and the widgets of classes " <>
            "take y as it is."
      }
    end
  end

  defp one_class(_setup), do: nil

  # The most common first, and how many more.
  defp listed(labels) do
    names = labels |> Enum.sort_by(&(-&1.there)) |> Enum.map(& &1.name)
    {some, rest} = Enum.split(names, 6)

    if rest == [],
      do: Enum.join(some, ", "),
      else: "#{Enum.join(some, ", ")} and #{length(rest)} more"
  end

  defp some(1, what), do: "1 #{what}"
  defp some(n, what), do: "#{n} #{what}s"

  defp percent(v), do: "#{:erlang.float_to_binary(v * 100, decimals: 1)}%"

  defp short(nil), do: "-"
  defp short(v) when v == 0, do: "0"

  defp short(v) do
    decimals = max(2, 1 - floor(:math.log10(abs(v))))
    v |> Kernel.*(1.0) |> Float.round(min(decimals, 15)) |> to_string()
  end
end
