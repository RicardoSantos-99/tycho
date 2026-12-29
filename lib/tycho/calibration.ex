defmodule Tycho.Calibration do
  @moduledoc """
  Whether a classifier's confidence can be taken at its word: among the predictions it
  makes with 90% confidence, are 90% right?

      tracker = Tycho.Calibration.track(model, x_val, y_val)
      # ... train, with Tycho.Axon.attach/2 ...
      result = Tycho.Calibration.result(tracker)
      result.metrics       # accuracy, mean confidence, ECE, NLL, Brier, per epoch
      result.temperature   # the temperature that would fix it, at the last epoch
      result.findings      # what stands out, in words

      # after training, on predictions you have
      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      Tycho.Calibration.observe(Axon.predict(model, state, x_test), y_test).findings

  `Tycho.Kino.Calibration` draws the same, live.

  ## Measures

    * **Reliability**: the predictions grouped by confidence (bins of equal width, 15 by
      default); in each bin, the mean confidence against the share that is right. A
      calibrated model has them equal: its bars reach the diagonal.
    * **ECE** (expected calibration error): the gap between confidence and accuracy in
      each bin, weighted by how many predictions the bin holds. 0.08 means that the
      confidence is off by 8 points, on average over the predictions. **MCE**: the
      largest gap of a bin.
    * **Gap**: the mean confidence minus the accuracy. Above zero, the model is
      *overconfident*: it says more than it knows (the usual case for deep networks
      trained long). Below zero, underconfident.
    * **NLL** (the cross-entropy of the true class, the validation loss of a
      classifier) and **Brier** (the squared distance between the probabilities and the
      one-hot label): both punish confident mistakes; NLL much more.

  ## With few examples

  A bin of 10 predictions at 90% has 8 or 10 right as often as 9, so the ECE of a perfectly
  calibrated model is not 0: about 0.05 on 200 examples. `chance` says how large it is for
  these very probabilities when they are all true, and `findings` only call a model
  overconfident, underconfident or off when it is beyond what chance does. When it is not,
  and the ECE is not small either, they say that there are too few examples to tell
  (`within_chance`).

  By default the confidence is the probability of the predicted class ("top label").
  With `class:` in `measure/3`, the reliability of one class's probability is measured
  instead: the share of examples of that class among those given each probability (for
  a binary classifier, class 1 is the usual reliability diagram).

  ## Overconfidence over the epochs

  A network trained long keeps lowering its training loss by making its probabilities
  more extreme, even when no more predictions become right. On the validation set, the
  accuracy holds while the NLL climbs back: the confidence has outgrown the
  correctness. `findings` points out the epoch where it starts, once the rise shows across
  ten parts of the rows; from a few rows only, it says that it may be so.

  ## A model with one answer

  With unbalanced classes, a network that has learned nothing is right as often as the
  commonest class is common, and it can even be calibrated: one that says "healthy" to
  everyone, with a confidence of 90%, where 90% are. `findings` tells it apart: when
  every example gets the same answer (`one_answer`), when some classes are never the
  answer though there are examples of them (`never_answered`), and when the answers are
  right no more often than always giving the commonest would be (`no_better`).

  ## Temperature scaling

  The classic fix (Guo et al., 2017): divide the logits by one number `T`, fitted on a
  validation set to minimize the NLL. It changes no prediction (the order of the classes
  stays) and only the confidence: `T > 1` softens an overconfident model, `T < 1`
  sharpens an underconfident one. `temperature/3` fits it and says how much ECE and NLL
  it would gain; apply it with `scale/2`. Fit it on one set and judge it on another: on
  the set it was fitted to, it looks a little better than it is.

  ## Options

  Of `track/4` and `Tycho.Kino.Calibration.new/4`:

    * `:samples`: how many rows of `x` are followed (default 2000), evenly spaced;
    * `:bins`: how many confidence bins (default 15);
    * `:classes`: the names of the classes, for the findings;
    * `:run`: only follow this run; `:id`: the listener id.

  `y` holds class indices (`{n}` or `{n, 1}`) or one-hot rows; the model outputs one
  probability (binary) or one score per class, as for `Tycho.Kino.Confusion`.
  """

  defmodule Tracker do
    @moduledoc false
    defstruct [:agent, :id, :labels, :indices, :bins]
  end

  @bins 15
  @parts 10
  @options ~w(bins class classes)a
  @floor 1.0e-12
  @max_classes 20

  ## One set of predictions

  @doc """
  The calibration of probabilities (`{n, classes}`, rows summing to 1, or one column with
  the probability of class 1, as a sigmoid gives) against labels (class indices, a list or
  a tensor, or one-hot rows). Logits are told apart, by not being between 0 and 1, and turned
  into probabilities. What is between 0 and 1 and does not add up to 1 (rounded, or a sigmoid
  per class) is divided by the sum of its row:

      %{n, accuracy, confidence, gap, ece, mce, nll, nll_parts, brier, bins, classes,
        answers, chance}

  `bins` is one map per bin, `%{from, to, count, right, confidence, accuracy}`
  (`confidence` and `accuracy` are `nil` in an empty bin); `classes` the ECE of each
  class's probability (`nil` past #{@max_classes} classes); `answers` one map per class,
  `%{class, examples, given, right, said}`: how many examples are of it, how many times it
  is the answer (the class with the highest probability), how many of those are right, and
  the mean confidence of those (`nil` when it is never the answer); `nll_parts` the NLL of
  ten parts of the examples (the rows 1, 11, 21... are the first), from 20 examples on, to
  tell what changes between two epochs from chance. `chance` is
  `%{ece, ece_sd, gap}`: the ECE of a perfectly calibrated model that gave these same
  probabilities, its standard deviation, and how often it would have a gap as large as this.

  Options: `:bins` (default #{@bins}); `:class` to measure one class's probability
  instead of the top label (see the moduledoc); `:classes`, the names of the classes.
  """
  def measure(probs, labels, opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Calibration.measure/3")
    {probs, labels} = given!(probs, labels)
    measured(probs, labels, opts)
  end

  defp measured(probs, labels, opts) do
    {n, k} = Nx.shape(probs)

    unless length(labels) == n,
      do: raise(ArgumentError, "expected #{n} labels, got #{length(labels)}")

    if k < 2, do: raise(ArgumentError, "expected probabilities with one column per class")

    Tycho.Predict.check_classes!(labels, k, "Tycho.Calibration")

    if probs |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 1,
      do:
        raise(
          ArgumentError,
          "the probabilities are not all numbers (NaN): did the training diverge?"
        )

    count = bins!(opts)
    names = names(opts[:classes], k)
    label = labels |> Nx.tensor(type: :s32) |> Nx.new_axis(1)
    onehot = Nx.equal(Nx.iota({n, k}, axis: 1), label)
    own = probs |> Nx.take_along_axis(label, axis: 1) |> Nx.reshape({n})
    losses = own |> Nx.max(@floor) |> Nx.log() |> Nx.negate()
    answer = Nx.argmax(probs, axis: 1)
    right = Nx.equal(answer, Nx.reshape(label, {n}))
    confidence = Nx.reduce_max(probs, axes: [1])

    {values, hits} =
      case Keyword.get(opts, :class) do
        nil ->
          {confidence, right}

        c when is_integer(c) and c >= 0 and c < k ->
          {probs[[.., c]], Nx.equal(Nx.reshape(label, {n}), c)}

        c ->
          raise ArgumentError, "class: must be a class index below #{k}, got: #{inspect(c)}"
      end

    bins = bins(Nx.to_flat_list(values), Nx.to_flat_list(hits), count)
    {ece, mce} = errors(bins, n)
    mean_value = values |> Nx.mean() |> Nx.to_number()

    %{
      n: n,
      accuracy: right |> Nx.mean() |> Nx.to_number(),
      confidence: mean_value,
      gap: mean_value - (hits |> Nx.mean() |> Nx.to_number()),
      ece: ece,
      mce: mce,
      nll: losses |> Nx.mean() |> Nx.to_number(),
      nll_parts: parts(losses, n),
      brier:
        probs
        |> Nx.subtract(onehot)
        |> Nx.pow(2)
        |> Nx.sum(axes: [1])
        |> Nx.mean()
        |> Nx.to_number(),
      bins: bins,
      chance: chance(Nx.to_flat_list(values), Nx.to_flat_list(hits), count),
      classes:
        if(k <= @max_classes and opts[:class] == nil and not Keyword.get(opts, :scaled, false),
          do: class_errors(probs, labels, count)
        ),
      swapped: swapped(labels, Nx.to_flat_list(answer), names),
      answers:
        answers(
          labels,
          Enum.zip(Nx.to_flat_list(answer), Nx.to_flat_list(confidence)),
          names
        )
    }
  end

  # The mean loss of the rows 1, 11, 21..., of 2, 12, 22..., and so on: what two epochs
  # differ by in each part says what they differ by in other rows.
  defp parts(losses, n) when n >= 2 * @parts do
    rows = div(n, @parts)

    losses
    |> Nx.slice([0], [rows * @parts])
    |> Nx.reshape({rows, @parts})
    |> Nx.mean(axes: [0])
    |> Nx.to_flat_list()
  end

  defp parts(_, _), do: nil

  defp names(nil, k), do: for(c <- 0..(k - 1), do: name(nil, c))

  defp names(names, k) when is_list(names),
    do: for(c <- 0..(k - 1), do: name(Enum.at(names, c), c))

  defp names(names, _k), do: Tycho.Args.names!(names, "classes")

  defp name(nil, c), do: "class #{c}"
  defp name(name, _c), do: to_string(name)

  # The pairs of classes of which most of each is called by the name of the other.
  defp swapped(labels, answers, names) do
    calls = labels |> Enum.zip(answers) |> Enum.frequencies()
    of = Enum.frequencies(labels)
    most = for {{label, c}, times} <- calls, 2 * times > of[label], into: %{}, do: {label, c}

    for {a, b} <- Enum.sort(most), a < b, most[b] == a, of[a] >= 10, of[b] >= 10 do
      %{
        classes: [Enum.at(names, a), Enum.at(names, b)],
        calls: [calls[{a, b}], calls[{b, a}]],
        of: [of[a], of[b]]
      }
    end
  end

  defp answers(labels, answers, names) do
    examples = Enum.frequencies(labels)

    given =
      labels
      |> Enum.zip(answers)
      |> Enum.group_by(fn {_, {c, _}} -> c end, fn {label, {c, said}} -> {label == c, said} end)

    for {name, c} <- Enum.with_index(names) do
      mine = Map.get(given, c, [])
      count = length(mine)
      said = mine |> Enum.map(&elem(&1, 1)) |> Enum.sum()

      %{
        class: name,
        examples: Map.get(examples, c, 0),
        given: count,
        right: Enum.count(mine, &elem(&1, 0)),
        said: if(count > 0, do: said / count)
      }
    end
  end

  # What was given, as one column per class and a list of class indices.
  defp given!(probs, labels) do
    if probs == [], do: raise(ArgumentError, "there are no predictions to measure")
    probs = Tycho.Args.tensor!(probs, "probs")

    unless Nx.rank(probs) in [1, 2],
      do:
        raise(
          ArgumentError,
          "expected probabilities as {n, classes}, got: #{inspect(Nx.shape(probs))}"
        )

    labels =
      if is_list(labels) and Enum.all?(labels, &is_integer/1),
        do: labels,
        else:
          labels |> Tycho.Args.tensor!("labels") |> Tycho.Examples.labels!("Tycho.Calibration")

    probs =
      probs |> Tycho.Predict.warn_score("Tycho.Calibration") |> Tycho.Predict.probabilities()

    {probs, labels}
  end

  defp bins!(opts) do
    case Keyword.get(opts, :bins, @bins) do
      b when is_integer(b) and b >= 2 -> b
      b -> raise ArgumentError, "bins: must be an integer of at least 2, got: #{inspect(b)}"
    end
  end

  # Equal-width bins over [0, 1]: count, right answers, mean value in each.
  defp bins(values, hits, count) do
    empty = List.duplicate({0, 0, 0.0}, count) |> List.to_tuple()

    filled =
      values
      |> Enum.zip(hits)
      |> Enum.reduce(empty, fn {v, hit}, acc ->
        b = v |> Kernel.*(count) |> floor() |> max(0) |> min(count - 1)
        {c, r, s} = elem(acc, b)
        put_elem(acc, b, {c + 1, r + hit, s + v})
      end)

    for b <- 0..(count - 1) do
      {c, r, s} = elem(filled, b)

      %{
        from: b / count,
        to: (b + 1) / count,
        count: c,
        right: r,
        confidence: if(c > 0, do: s / c),
        accuracy: if(c > 0, do: r / c)
      }
    end
  end

  # Were each of these values the true probability of a hit: the sum of the hits of a bin is
  # about normal, of variance Σ v(1 - v), and the mean of its distance to what was expected
  # is √(2/π) of a standard deviation.
  defp chance(values, hits, count) do
    n = length(values)

    bins =
      values
      |> Enum.group_by(&(&1 |> Kernel.*(count) |> floor() |> max(0) |> min(count - 1)))
      |> Enum.map(fn {_, in_bin} ->
        spread = in_bin |> Enum.map(&(&1 * (1 - &1))) |> Enum.sum()
        mean = if match?([_], in_bin), do: 2 * spread, else: :math.sqrt(2 * spread / :math.pi())
        {spread, mean}
      end)

    spread = bins |> Enum.map(&elem(&1, 0)) |> Enum.sum()
    left = bins |> Enum.map(fn {s, m} -> max(s - m * m, 0.0) end) |> Enum.sum()
    misses = n - Enum.sum(hits)
    expected = n - Enum.sum(values)

    %{
      ece: (bins |> Enum.map(&elem(&1, 1)) |> Enum.sum()) / n,
      # With hardly a miss expected, nothing is normal: one of them says nothing.
      ece_sd: if(spread >= 3, do: :math.sqrt(left) / n),
      gap: min(1.0, 2 * by_chance(misses, n, expected / n))
    }
  end

  defp errors(bins, n) do
    gaps = for %{count: c} = b <- bins, c > 0, do: {c, abs(b.confidence - b.accuracy)}
    ece = gaps |> Enum.map(fn {c, g} -> c * g end) |> Enum.sum() |> Kernel./(max(n, 1))
    {ece, gaps |> Enum.map(&elem(&1, 1)) |> Enum.max(fn -> 0.0 end)}
  end

  defp class_errors(probs, labels, count) do
    n = Nx.axis_size(probs, 0)
    for bins <- class_bins(probs, labels, count), do: bins |> errors(n) |> elem(0)
  end

  @doc false
  def class_bins(probs, labels, count \\ @bins) do
    columns = probs |> Nx.transpose() |> Nx.to_list()

    for {column, c} <- Enum.with_index(columns) do
      bins(column, Enum.map(labels, &if(&1 == c, do: 1, else: 0)), count)
    end
  end

  ## Temperature

  @doc """
  The temperature `T` that minimizes the NLL of the probabilities divided by it (in
  logits), and what it changes:

      %{t, nll, nll_scaled, ece, ece_scaled, said}

  `said` is the mean confidence of each answer with it. It is looked for from 0.02 to 50, and
  stops at an edge when there is none: near 0.02 when every answer is right, at 50 when the
  probabilities say nothing of the answers. Options: those of `measure/3`. See "Temperature
  scaling" in the moduledoc.
  """
  def temperature(probs, labels, opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Calibration.temperature/3")
    {probs, labels} = given!(probs, labels)
    fit(probs, labels, opts, measured(probs, labels, opts))
  end

  defp fit(probs, labels, opts, before) do
    logits = probs |> Nx.max(@floor) |> Nx.log() |> Nx.to_list()

    rows =
      Enum.zip_with(logits, labels, fn row, label ->
        own = Enum.at(row, label)
        row = Enum.map(row, &(&1 - own))
        {Enum.max(row), row}
      end)

    beta = best_beta(rows)
    scaled = probs |> scaled(1 / beta) |> measured(labels, [scaled: true] ++ opts)

    %{
      t: 1 / beta,
      nll: before.nll,
      nll_scaled: scaled.nll,
      ece: before.ece,
      ece_scaled: scaled.ece,
      said: Enum.map(scaled.answers, & &1.said)
    }
  end

  @doc """
  Probabilities (`{n, classes}`, or one column with that of class 1) with their logits
  divided by `t`: what a model would output after temperature scaling. Given logits, it
  divides those; the result is always probabilities.
  """
  def scale(probs, t) do
    unless is_number(t) and t > 0,
      do: raise(ArgumentError, "the temperature must be a number above 0, got: #{inspect(t)}")

    probs = Tycho.Args.tensor!(probs, "probs")

    case Nx.shape(probs) do
      {_, k} when k > 1 ->
        probs |> Tycho.Predict.probabilities() |> scaled(t)

      shape ->
        probs |> Tycho.Predict.columns() |> scaled(t) |> then(& &1[[.., 1]]) |> Nx.reshape(shape)
    end
  end

  defp scaled(probs, t) do
    probs
    |> Nx.max(@floor)
    |> Nx.log()
    |> Nx.divide(t)
    |> Tycho.Topology.activate("softmax")
  end

  # The slope of the NLL in beta, and the slope of that: of each row, how far its logits are
  # from the one of its label, averaged as the probabilities at beta weigh them, and their
  # variance. A row is `{top, those differences}`, `top` the largest.
  defp slope(rows, beta) do
    Enum.reduce(rows, {0.0, 0.0}, fn {top, row}, {g, h} ->
      {sum, first, second} =
        Enum.reduce(row, {0.0, 0.0, 0.0}, fn l, {sum, first, second} ->
          p = :math.exp((l - top) * beta)
          {sum + p, first + p * l, second + p * l * l}
        end)

      mean = first / sum
      {g + mean, h + max(second / sum - mean * mean, 0.0)}
    end)
  end

  @betas {0.02, 50.0}

  # NLL is convex in beta: its minimum, inside the limits, is where the slope is 0, or else a
  # limit. Newton's steps from beta 1, halving the interval when one would leave it.
  defp best_beta(rows) do
    {low, high} = @betas

    cond do
      # Every class as likely as the others, in every row: no temperature changes that.
      Enum.all?(rows, fn {_, row} -> Enum.all?(row, &(&1 == 0)) end) -> 1.0
      elem(slope(rows, low), 0) >= 0 -> low
      elem(slope(rows, high), 0) <= 0 -> high
      true -> newton(rows, 1.0, low, high, 60)
    end
  end

  defp newton(_rows, beta, _low, _high, 0), do: beta

  defp newton(rows, beta, low, high, left) do
    {g, h} = slope(rows, beta)

    if g == 0 or (h > 0 and abs(g / h) <= 1.0e-9 * beta) do
      beta
    else
      {low, high} = if g > 0, do: {low, beta}, else: {beta, high}
      next = if h > 0, do: beta - g / h, else: low
      next = if next > low and next < high, do: next, else: (low + high) / 2
      newton(rows, next, low, high, left - 1)
    end
  end

  ## Over the epochs

  @doc """
  One epoch's observation, or that of a model already trained: `measure/3` of the
  probabilities, with the temperature that would fix it (`:temperature`, see
  `temperature/3`) and what they say in words (`:findings`, as in `analyze/1`).

      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      Tycho.Calibration.observe(Axon.predict(model, state, x_test), y_test).findings
  """
  def observe(probs, labels, opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Calibration.observe/3")
    {probs, labels} = given!(probs, labels)
    probs = Nx.backend_copy(probs, Nx.BinaryBackend)
    measured = measured(probs, labels, opts)
    observed = Map.put(measured, :temperature, fit(probs, labels, opts, measured))
    Map.put(observed, :findings, findings([], observed))
  end

  @doc """
  The analysis of observations (oldest first, each `observe/3`'s result with an
  `:epoch`): `%{epochs, metrics, last, temperature, findings}`. `metrics` is one map per
  epoch (`epoch, accuracy, confidence, gap, ece, mce, nll, brier`, and `nll_scaled`,
  `ece_scaled` after temperature scaling); `last` the last
  observation; `findings` what stands out, most serious first, each
  `%{id, level, title, detail}` (`level`: `"warning"`, `"info"` or `"good"`).
  """
  def analyze(observations) do
    # Without an :epoch, one after the other.
    observations =
      observations |> Enum.with_index() |> Enum.map(fn {o, i} -> Map.put_new(o, :epoch, i) end)

    metrics =
      Enum.map(observations, fn obs ->
        t = Map.get(obs, :temperature) || %{}

        obs
        |> Map.take([:accuracy, :confidence, :gap, :ece, :mce, :nll, :brier])
        |> Map.merge(%{
          epoch: Map.get(obs, :epoch),
          nll_scaled: t[:nll_scaled],
          ece_scaled: t[:ece_scaled]
        })
      end)

    last = List.last(observations)

    %{
      epochs: Enum.map(metrics, & &1.epoch),
      metrics: metrics,
      last: last,
      temperature: last && last[:temperature],
      findings: findings(observations, last)
    }
  end

  @levels %{"warning" => 0, "info" => 1, "good" => 2}

  @doc false
  def findings(_observations, nil), do: []

  # Read as logits, whatever else would be said of them is of something they are not.
  def findings(_observations, %{score?: true}) do
    [
      "scores"
      |> finding("warning", Tycho.Predict.score_title(), Tycho.Predict.score_says())
      |> Map.put(
        :hint,
        "An error or a distance has no calibration: Tycho.Threshold says from which one on to " <>
          "answer yes."
      )
    ]
  end

  def findings(observations, last) do
    case answer_finding(last) do
      # Of a model that says the same of everyone, how sure it says it tells nothing. That
      # hardly any of them was of another class does.
      %{id: "one_answer"} = one ->
        Enum.reject([one, few_finding(last)], &is_nil/1)

      answers ->
        off = answers_off(last)
        gap = gap_finding(last)
        # What is well calibrated has nothing to fix.
        sound? = match?(%{level: "good"}, gap)
        close? = sound? or match?(%{id: id} when id in ["wrong_more", "off_place"], gap)

        [
          answers,
          one_label(last),
          answers_off_finding(off, last, close?),
          # Not at its word, then: the answers it is off on would be taken at it as well.
          if(off == [] or not close?, do: gap),
          rising_finding(observations, sound?),
          few_finding(last),
          if(not worse?(off, last), do: temperature_finding(last, sound?))
        ]
        |> Enum.reject(&is_nil/1)
        |> Enum.sort_by(&@levels[&1.level])
    end
  end

  # With so few examples, a class without an answer is no surprise.
  @few 10

  defp answer_finding(%{answers: answers, n: n, accuracy: accuracy} = last) when n >= 2 * @few do
    common = Enum.max_by(answers, & &1.examples)
    base = common.examples / n
    never = Enum.filter(answers, &(&1.given == 0 and &1.examples >= @few))
    always = "always saying #{common.class} would be right #{pct(base)} of the time"

    cond do
      # All of one class: nothing to tell apart.
      common.examples == n ->
        nil

      one = Enum.find(answers, &(&1.given == n)) ->
        "one_answer"
        |> finding(
          "warning",
          "The same answer to every example: #{one.class}",
          "All #{n} got it, and #{one.examples} are of it: the accuracy (#{pct(accuracy)}) is " <>
            "its share of the examples" <>
            if(one.examples == common.examples, do: ", the largest", else: "") <>
            ". The answers tell no example from another."
        )
        |> Map.put(
          :hint,
          "At the start of a training it is common. If it stays: inputs that are not " <>
            "standardized, a learning rate too high (dead units) or too low, or rows and " <>
            "labels out of step. Then the balance of the classes: a weight in the loss, or " <>
            "resampling." <>
            if(length(answers) == 2,
              do:
                " With two classes the probabilities may still tell them apart: another " <>
                  "threshold than 0.5 is then enough (Tycho.Kino.Threshold).",
              else: ""
            )
        )

      1 - accuracy > base and reversed?(answers) ->
        [%{class: a} = first, %{class: b} = second] = answers

        "reversed"
        |> finding(
          "warning",
          "It takes the two classes one for the other",
          "#{b} is #{pct(1 - first.right / first.given)} of the examples it calls #{a}, and only " <>
            "#{pct(second.right / second.given)} of those it calls #{b}. The opposite of each " <>
            "answer would be right #{pct(1 - accuracy)} of the time, and it is right #{pct(accuracy)}."
        )
        |> Map.put(
          :hint,
          "It did learn to tell them apart: look at the order of the classes, in the labels here, " <>
            "in those of the training and in the columns of the model."
        )

      match?([_ | _], last[:swapped]) and length(answers) > 2 ->
        [%{classes: [a, b], calls: [ab, ba], of: [na, nb]} | more] = last.swapped

        "reversed"
        |> finding(
          "warning",
          "It takes #{a} and #{b} one for the other",
          "It calls #{b} #{ab} of the #{na} examples of #{a}, and #{a} #{ba} of the #{nb} of #{b}." <>
            Enum.map_join(more, "", fn %{classes: [a, b]} -> " So with #{a} and #{b}." end)
        )
        |> Map.put(
          :hint,
          "It did learn to tell them apart. Look at the order of the classes, in the labels here, " <>
            "in those of the training and in the columns of the model, before anything else said " <>
            "here: no training and no temperature puts names in order."
        )

      never != [] ->
        rows = never |> Enum.map(& &1.examples) |> Enum.sum()

        "never_answered"
        |> finding(
          "warning",
          "Never its answer: #{few_names(never)}",
          "#{rows} examples (#{pct(rows / n)}) are of #{those(never)}, all of them wrong. " <>
            if(accuracy > base, do: "The accuracy hides it: ", else: "The accuracy is ") <>
            "#{pct(accuracy)}, and #{always}."
        )
        |> Map.put(
          :hint,
          if(Enum.all?(never, &(&1.examples * length(answers) < 0.8 * n)),
            do:
              "Usually too few of them in training: a weight in the loss, resampling, or more " <>
                "training. It trades errors: more of the common classes will be wrong.",
            else:
              "Not all of them are rare here. If they are in training too: train longer or with " <>
                "another learning rate, and see that each batch mixes the classes (rows in the " <>
                "order of the class make it forget the ones before). If they are not, a weight " <>
                "in the loss or resampling."
          )
        )

      accuracy <= base ->
        finding(
          "no_better",
          "info",
          "Right no more often than always saying #{common.class}",
          "The accuracy is #{pct(accuracy)}, and #{always}.#{close(answers, common, n)} Its " <>
            "probabilities may still tell the examples apart: look at them, not at the answers."
        )

      true ->
        nil
    end
  end

  defp answer_finding(_), do: nil

  # Of two classes, each less common among the examples called by its name than among the
  # others, by three standard errors of the log of the odds ratio.
  defp reversed?([%{given: g0, right: r0}, %{given: g1, right: r1}]) when g0 > 0 and g1 > 0 do
    [a, b, c, d] = for v <- [r0, g0 - r0, r1, g1 - r1], do: v + 0.5

    :math.log(a * c / (b * d)) + 3 * :math.sqrt(1 / a + 1 / b + 1 / c + 1 / d) < 0
  end

  defp reversed?(_), do: false

  # Nothing here is of another class: what it says of the others cannot be judged.
  defp one_label(%{answers: answers, n: n}) when n >= 2 * @few do
    with %{class: class} <- Enum.find(answers, &(&1.examples == n)) do
      "one_label"
      |> finding(
        "warning",
        "Every example is of #{Tycho.Args.shown(class)}",
        "All #{n}. The accuracy is only how often it says so, and whether it tells the classes " <>
          "apart cannot be seen here."
      )
      |> Map.put(
        :hint,
        "Rows cut from a file in the order of the classes give this: shuffle them before the " <>
          "split. If the others are only rare, take more examples."
      )
    end
  end

  defp one_label(_), do: nil

  # The two differ on the examples where one is right and the other is not: what is said of
  # them is worth what that difference is to their number.
  defp close(answers, common, n) do
    lost = common.examples - common.right
    won = (answers |> Enum.map(& &1.right) |> Enum.sum()) - common.right
    chance = 2 * :math.sqrt(won + lost)

    if lost - won < chance,
      do: " On #{n} examples, up to #{pct(chance / n)} either way is chance.",
      else: ""
  end

  defp few_names(list) do
    names =
      list
      |> Enum.sort_by(&(-&1.examples))
      |> Enum.take(3)
      |> Enum.map_join(", ", &Tycho.Args.shown(&1.class))

    if length(list) > 3, do: "#{names} and #{length(list) - 3} more", else: names
  end

  defp those([_]), do: "this class"
  defp those(list), do: "these #{length(list)} classes"

  # The answers whose confidence is off by much more than that of the rest. An average over
  # all the examples does not see them when the class is rare: with 1 fraud in 600 payments,
  # a model that says 71% when it answers fraud, and is right 10% of the time, has an ECE of
  # 0.02.
  @off 0.05

  defp answers_off(%{answers: answers, gap: gap}) do
    for %{said: said} = a when is_number(said) <- answers,
        a.given >= @few,
        by = said - a.right / a.given,
        abs(by) >= @off and abs(by - gap) >= @off,
        2 * length(answers) * by_chance(a.given - a.right, a.given, 1 - said) < 0.01,
        do: Map.put(a, :off, by)
  end

  defp answers_off(_), do: []

  # How often a model as right as it says would be wrong this many times of `n` or more (or
  # less, when that is the side it is on), each with the mean probability `p`: the tail of a
  # binomial. Probabilities that differ from one another spread less than that.
  defp by_chance(wrong, n, p) do
    p = p |> max(1.0e-12) |> min(1 - 1.0e-12)
    if wrong >= n * p, do: tail(wrong, n, p), else: tail(n - wrong, n, 1 - p)
  end

  defp tail(0, _n, _p), do: 1.0

  defp tail(k, n, p) do
    ways = for i <- 1..min(k, n - k)//1, reduce: 0.0, do: (s -> s + :math.log((n - i + 1) / i))
    first = :math.exp(max(ways + k * :math.log(p) + (n - k) * :math.log(1 - p), -700.0))
    min(tail(k, n, p / (1 - p), first, first), 1.0)
  end

  defp tail(n, n, _odds, _term, sum), do: sum

  defp tail(k, n, odds, term, sum) do
    term = term * (n - k) / (k + 1) * odds
    if term < sum * 1.0e-12, do: sum, else: tail(k + 1, n, odds, term, sum + term)
  end

  # A rare class is hardly in an even sample of the rows.
  @doc false
  # How many rows have some examples of a class of which there are `of` in all of them.
  def enough(rows, of), do: min(rows, ceil(rows * 3 * @few / of / 100) * 100)

  defp few_finding(%{few: %{rows: rows, classes: [rarest | _] = classes}, n: n}) do
    enough = enough(rows, rarest.of)

    "few_followed"
    |> finding(
      "info",
      "Too few followed to judge: #{Enum.map_join(Enum.take(classes, 3), ", ", & &1.class)}",
      "#{rarest.examples} of the #{n} examples followed #{if rarest.examples == 1, do: "is", else: "are"} " <>
        "of #{rarest.class}, and there are #{rarest.of} in the #{rows} given. What is said " <>
        "here hardly looks at #{if length(classes) == 1, do: "it", else: "them"}."
    )
    |> Map.put(:hint, "samples: #{enough} follows about #{round(rarest.of * enough / rows)}.")
  end

  defp few_finding(_), do: nil

  defp answers_off_finding([], _, _), do: nil

  defp answers_off_finding(off, last, close?) do
    worst = Enum.max_by(off, &abs(&1.off))
    {over, under} = Enum.split_with(off, &(&1.off > 0))

    each =
      off
      |> Enum.sort_by(&(-abs(&1.off)))
      |> Enum.take(3)
      |> Enum.map_join(", ", fn a ->
        "#{if length(off) > 1, do: "#{a.class}: "}#{pct(a.said)} on average, and it is right " <>
          "#{pct(a.right / a.given)} of the #{a.given} times"
      end)

    average =
      if close?,
        do: " The average over all #{last.n} examples hides it (ECE #{num(last.ece)}).",
        else: ""

    # Of a class with less than a third of its even share of the examples.
    rare? = Enum.all?(over, &(&1.examples * 3 * length(last.answers) < last.n))
    lost? = last.accuracy <= (last.answers |> Enum.map(& &1.examples) |> Enum.max()) / last.n

    "answer_confidence"
    |> finding(
      if(abs(worst.off) >= 0.1, do: "warning", else: "info"),
      cond do
        under == [] ->
          "Too sure when it answers #{few_names(over)}"

        over == [] ->
          "Less sure than it could be when it answers #{few_names(under)}"

        true ->
          "Too sure when it answers #{few_names(over)}, and not enough for #{few_names(under)}"
      end,
      "It says #{each}.#{average}"
    )
    |> Map.put(
      :hint,
      cond do
        by_temperature?(off, last) ->
          "Not of #{if length(off) == 1, do: "this class", else: "these classes"} alone: it is " <>
            "off in what it answers as a whole, and the temperature below takes most of it back, " <>
            "here as well."

        over == [] ->
          holds_back_hint()

        # A weight in the loss makes it too sure of some and not enough of others.
        lost? and under == [] and length(over) > 1 ->
          "It is right no more often than one answer for all would be, and sure of it: see that " <>
            "first (rows and labels out of step, classes in another order, other data than " <>
            "in training)."

        true ->
          answers_off_hint(rare?, over, last)
      end
    )
  end

  # What is left of it at the best temperature, when that one is told.
  defp by_temperature?(off, %{answers: answers, temperature: %{said: said} = s} = last) do
    then = Map.new(Enum.zip(Enum.map(answers, & &1.class), said))

    s.ece_scaled <= 0.5 * s.ece and temperature_finding(last, false) != nil and
      not says_nothing?(last) and
      Enum.all?(off, &(abs(then[&1.class] - &1.right / &1.given) < 0.4 * abs(&1.off)))
  end

  defp by_temperature?(_, _), do: false

  defp holds_back_hint,
    do:
      "It is right more often there than it says: harmless to the answer, and a rule that asks " <>
        "for a sure one leaves good ones out. Read them by how often they are right. A " <>
        "temperature does not fix it: it moves all the answers alike."

  defp answers_off_hint(true, _over, _last),
    do:
      "With a weight in the loss for the rare classes, or resampling, this is expected: the " <>
        "probabilities are those of the weighted data. For two classes, with the weight w on " <>
        "class 1, p / (p + w * (1 - p)) takes that back. A temperature does not: it moves all " <>
        "the answers alike. If neither was used, Tycho.Kino.Confusion shows what it takes for what."

  defp answers_off_hint(false, over, last) do
    names = last[:swapped] |> List.wrap() |> Enum.flat_map(& &1.classes)

    cond do
      Enum.any?(over, &(&1.class in names)) ->
        "First the order of the classes: some of these are taken one for the other, and more " <>
          "training does not undo that. A temperature does not either: it moves all the answers alike."

      # Said of the others far more often than they are said of it.
      Enum.all?(over, &(&1.given - &1.right > 1.5 * (&1.examples - &1.right))) ->
        "It takes others for #{if length(over) == 1, do: "this one", else: "these"} more often than " <>
          "the other way: see which in Tycho.Kino.Confusion. " <> until()

      true ->
        "Tycho.Kino.Confusion shows which classes it takes for " <>
          "#{if length(over) == 1, do: "this one", else: "these"}. " <> until()
    end
  end

  defp until,
    do:
      "More training or more examples of them may settle it. Until then, trust those " <>
        "answers by how often they are right, and not by what it says. A temperature does " <>
        "not fix it: it moves all the answers alike."

  # A temperature that brings the average closer can leave those answers further off.
  defp worse?([], _), do: false

  defp worse?(off, %{answers: answers, temperature: %{said: said}}) do
    then = Map.new(Enum.zip(Enum.map(answers, & &1.class), said))
    Enum.any?(off, &(abs(then[&1.class] - &1.right / &1.given) > abs(&1.off)))
  end

  defp worse?(_, _), do: false

  # At least twice the errors it says, and far beyond what chance would give.
  defp wrong_more?(%{n: n, confidence: conf, accuracy: acc}) do
    {said, made} = {n * (1 - conf), n * (1 - acc)}
    made >= 10 and made >= 2 * said and made - said > 4 * :math.sqrt(said + 1)
  end

  # The bar of the diagram that is the furthest off, when that is a lot and not chance: 2% of the
  # answers may be off by 70 points with an ECE under 0.03.
  defp off_place(%{bins: bins}) do
    bins
    |> Enum.filter(fn b ->
      b.count >= @few and abs(b.confidence - b.accuracy) >= 0.15 and
        2 * length(bins) * by_chance(b.count - b.right, b.count, 1 - b.confidence) < 0.01
    end)
    |> Enum.max_by(&(&1.count * abs(&1.confidence - &1.accuracy)), fn -> nil end)
  end

  defp off_place(_), do: nil

  # Two standard errors of the accuracy, as Agresti and Coull count it: none wrong is not 0.
  defp margin(%{n: n, accuracy: acc}) do
    p = (acc * n + 2) / (n + 4)
    2 * :math.sqrt(p * (1 - p) / (n + 4))
  end

  defp few_pct(v),
    do: "#{:erlang.float_to_binary(v * 100.0, decimals: if(v < 0.01, do: 2, else: 1))}%"

  defp gap_finding(%{ece: ece, gap: gap, confidence: conf, accuracy: acc} = last) do
    said = "It says #{pct(conf)} on average, and is right #{pct(acc)} of the time"
    chance = Map.get(last, :chance, %{ece: 0.0, ece_sd: 0.0, gap: 0.0})
    # A temperature that makes the labels far more likely sees it before the averages do.
    t = if beyond_chance?(last), do: last.temperature.t, else: 1.0
    over? = gap > 0.02 and (chance.gap < 0.01 or t > 1)
    under? = gap < -0.02 and (chance.gap < 0.01 or t < 1)
    in_bins? = t != 1.0 or (chance.ece_sd != nil and ece > chance.ece + 3 * chance.ece_sd)

    cond do
      # 99.9% said and 97.5% right is 2 points off, and wrong 25 times as often as it says.
      ece < 0.03 and wrong_more?(last) ->
        times = (1 - acc) / max(1 - conf, 1 / last.n)

        "wrong_more"
        |> finding(
          if(times >= 5, do: "warning", else: "info"),
          "Wrong more often than it says",
          "#{said}: by what it says it would be wrong in #{few_pct(1 - conf)} of the answers, " <>
            "and it is in #{few_pct(1 - acc)}. On average it is close (ECE #{num(ece)}), and " <>
            "near 100% that is not enough."
        )
        |> Map.put(
          :hint,
          "Over all the answers there are #{round(times)} times as many errors as it says: do not " <>
            "read its 99.9% as one error in a thousand. Before a rule that lets the very sure " <>
            "ones through, see in the diagram how often those are right."
        )

      ece < 0.03 and off_place(last) != nil ->
        b = off_place(last)
        over? = b.confidence > b.accuracy

        "off_place"
        |> finding(
          if(over?, do: "warning", else: "info"),
          "Not at its word when it says about #{pct(b.confidence)}",
          "Of the #{b.count} answers between #{pct(b.from)} and #{pct(b.to)}, where it says " <>
            "#{pct(b.confidence)} on average, #{pct(b.accuracy)} are right. They are few of the " <>
            "#{last.n}, and the average hides it (ECE #{num(ece)}). #{said}."
        )
        |> Map.put(
          :hint,
          if(over?,
            do:
              "Look at those rows (Tycho.Kino.Slices, Tycho.Kino.Confusion): there may be a kind " <>
                "of example it takes for another. A rule that lets answers through from a confidence on should " <>
                "ask for more than that.",
            else:
              "It is right more often there than it says: a rule that asks for a sure one leaves " <>
                "good ones out."
          )
        )

      ece < 0.03 ->
        # Thirty right in thirty at 99% say little of the next hundred.
        case margin(last) do
          margin when margin > 0.05 ->
            finding(
              "calibrated",
              "good",
              "Calibrated on these #{last.n} examples",
              "ECE #{num(ece)}. #{said}. On so few, how often it is right is known to about " <>
                "#{round(100 * margin)} points: it may be off by as much on others."
            )

          _ ->
            finding(
              "calibrated",
              "good",
              "Well calibrated",
              "ECE #{num(ece)}: its confidence can be taken at its word. #{said}."
            )
        end

      not (over? or under? or in_bins?) ->
        "within_chance"
        |> finding(
          "info",
          "Too few examples to tell if it is calibrated",
          "#{said} (ECE #{num(ece)}). With #{last.n} example#{if last.n > 1, do: "s"}, a model that is right exactly " <>
            "as often as it says shows an ECE of about #{num(chance.ece)}" <>
            if(chance.ece_sd,
              do: ", and by bad luck up to #{num(min(1.0, chance.ece + 3 * chance.ece_sd))}",
              else: ""
            ) <> ": nothing here is beyond chance."
        )
        |> Map.put(
          :hint,
          "Measure it on more examples (samples: says how many): on four times as many, chance does half."
        )

      over? ->
        finding(
          "overconfident",
          if(ece >= 0.05, do: "warning", else: "info"),
          "Overconfident",
          "#{said} (ECE #{num(ece)}). Its probabilities are more extreme than its answers " <>
            "deserve: a threshold or a decision built on them trusts it too much."
        )

      under? ->
        finding(
          "underconfident",
          "info",
          "Underconfident",
          "#{said} (ECE #{num(ece)}): it is right more often than it says. Common with " <>
            "strong regularization, label smoothing or mixup."
        )

      true ->
        finding(
          "miscalibrated",
          "info",
          "Off in places",
          "#{said}, which chance alone may do, but bin by bin it is off by more than that (ECE " <>
            "#{num(ece)}): the diagram shows at which levels, and to which side."
        )
    end
  end

  # The NLL at its lowest before the end, then up by over 10%, and from the confidence: the
  # accuracy held, or temperature scaling takes back half of the rise, and the temperature it
  # takes is no lower than it was.
  defp rising_finding(observations, sound?) when length(observations) >= 3 do
    {best, at} = observations |> Enum.with_index() |> Enum.min_by(fn {o, _} -> o.nll end)
    last = List.last(observations)
    scaled = last[:temperature][:nll_scaled]

    held = last.accuracy >= best.accuracy - 0.01
    recovered = is_number(scaled) and last.nll - scaled >= (last.nll - best.nll) / 2

    if at < length(observations) - 1 and last.nll > best.nll * 1.1 and (held or recovered) and
         surer?(best, last) do
      best = Map.put(best, :skipped, skipped?(observations, at))

      case {risen?(best, last), sound?} do
        {true, _} -> outgrew_finding(best, last, scaled, sound?)
        # A handful of rows did it, in a model that is right as often as it says.
        {false, true} -> nil
        {false, false} -> maybe_outgrew_finding(best, last)
      end
    end
  end

  defp rising_finding(_observations, _sound?), do: nil

  # Were there epochs on either side of this one that were not measured? A widget behind a
  # fast training leaves some out, and the lowest may be one of them.
  defp skipped?(observations, at) do
    around = observations |> Enum.slice(max(at - 1, 0)..(at + 1)) |> Enum.map(& &1[:epoch])

    Enum.all?(around, &is_integer/1) and
      List.last(around) - hd(around) >= length(around)
  end

  defp surer?(%{temperature: %{t: before}}, %{temperature: %{t: t}}),
    do: t > 1 and t >= 0.98 * before

  defp surer?(_, _), do: true

  # The loss of most parts of the rows went up, by more than they differ in it: one row that
  # costs much more than it did is in one part only.
  defp risen?(%{nll_parts: [_ | _] = before}, %{nll_parts: [_ | _] = now}) do
    rises = Enum.zip_with(now, before, &(&1 - &2))
    mean = Enum.sum(rises) / @parts
    spread = Enum.sum(Enum.map(rises, &((&1 - mean) ** 2))) / (@parts - 1)
    mean > 2 * :math.sqrt(spread / @parts)
  end

  defp risen?(_, _), do: false

  defp outgrew_finding(best, last, scaled, sound?) do
    scaled =
      if is_number(scaled),
        do: " With temperature scaling it would be #{num(scaled)}.",
        else: ""

    wrong = last.n - (last.answers |> Enum.map(& &1.right) |> Enum.sum())

    finding(
      "confidence_outgrew",
      if(sound?, do: "info", else: "warning"),
      "Confidence outgrew correctness from #{around(best)}",
      rose(best, last) <>
        if(sound?,
          do:
            "its confidence still holds on average, and what it costs is in the #{wrong} it " <>
              "gets wrong, of which it is surer.",
          else:
            "the training made the probabilities more extreme more than it made the answers " <>
              "wrong."
        ) <>
        scaled <>
        if(last.accuracy > best.accuracy + 0.005,
          do:
            " Temperature scaling keeps the answers with more honest probabilities; " <>
              "stopping there would give up the accuracy won since.",
          else:
            " Stopping there, or temperature scaling, keeps the answers with more honest " <>
              "probabilities."
        )
    )
  end

  defp maybe_outgrew_finding(best, last) do
    "confidence_outgrew"
    |> finding(
      "info",
      "Confidence may have outgrown correctness from #{around(best)}",
      rose(best, last) <>
        "a few of the #{last.n} examples made most of that rise, and others could say otherwise."
    )
    |> Map.put(:hint, "Wait for the next epochs, or measure it on more examples.")
  end

  defp rose(best, last),
    do:
      "The validation NLL was lowest at #{epoch_name(best.epoch)} (#{num(best.nll)})" <>
        if(best.skipped, do: ", of the epochs measured,", else: "") <>
        " and is #{num(last.nll)} now, while the accuracy went from #{pct(best.accuracy)} " <>
        "to #{pct(last.accuracy)}: "

  # It is fitted to lower the NLL, and the ECE does not always follow: a model can be
  # calibrated on average and still pay for a few mistakes it was sure of.
  defp temperature_finding(%{temperature: %{t: t} = s} = last, sound?) when t > 1.2 or t < 0.83 do
    cond do
      not beyond_chance?(last) -> nil
      # Nothing it gets wrong to fit it on: the lower the better, down to 0.
      last.accuracy >= 1 -> nil
      t > 1 and says_nothing?(last) -> says_nothing_finding(s, length(last.answers))
      true -> temperature_finding(s, sound?)
    end
  end

  defp temperature_finding(%{temperature: _}, _), do: nil

  defp temperature_finding(%{t: t} = s, sound?) do
    by = "Dividing the logits by #{Float.round(t, 2)}"
    nll = "NLL from #{num(s.nll)} to #{num(s.nll_scaled)}"
    same = "without changing any prediction (fitted on these examples: check it on others)"
    name = "Temperature #{Float.round(t, 2)}"

    cond do
      s.ece_scaled <= 0.8 * s.ece ->
        finding(
          "temperature",
          "info",
          cond do
            sound? -> "#{name} would bring it closer still"
            s.ece_scaled <= s.ece / 2 -> "#{name} would fix most of it"
            true -> "#{name} would fix part of it"
          end,
          "#{by} brings ECE from #{num(s.ece)} to #{num(s.ece_scaled)} and #{nll}, #{same}."
        )

      s.nll_scaled <= 0.95 * s.nll ->
        finding(
          "temperature",
          "info",
          "#{name} would make its mistakes cost less",
          "#{by} brings #{nll}, #{same}. " <>
            if(sound? and s.ece_scaled < 0.03,
              do: "On average it is as calibrated with it (ECE #{num(s.ece_scaled)}).",
              else:
                "It does not calibrate it: the ECE goes from #{num(s.ece)} to " <>
                  "#{num(s.ece_scaled)}."
            )
        )

      true ->
        nil
    end
  end

  defp temperature_finding(_, _), do: nil

  # At its best temperature it is worth no more than the same probability for every class.
  defp says_nothing?(%{temperature: s, n: n, answers: answers}),
    do: 2 * n * (:math.log(length(answers)) - s.nll_scaled) <= 9

  defp says_nothing?(_), do: false

  defp says_nothing_finding(s, k) do
    finding(
      "temperature",
      "info",
      "No temperature would help",
      "The best one (#{if s.t > 49, do: "50 or more", else: Float.round(s.t, 1)}) brings NLL " <>
        "from #{num(s.nll)} to #{num(s.nll_scaled)}, and the same probability for each of the " <>
        "#{k} classes gives #{num(:math.log(k))}: taken as probabilities, they say no more " <>
        "of these examples than that. It may lean to one class, take one for another, or have " <>
        "learned nothing that serves here: Tycho.Kino.Confusion shows which."
    )
  end

  # With few examples some temperature always lowers the NLL a little: 2n times what it
  # lowers goes beyond 9 by chance three times in a thousand (a likelihood ratio).
  defp beyond_chance?(%{temperature: %{} = s, n: n}),
    do: 2 * n * (s.nll - s.nll_scaled) > 9

  defp beyond_chance?(_), do: false

  defp finding(id, level, title, detail),
    do: %{id: id, level: level, title: title, detail: detail}

  defp around(%{skipped: true, epoch: e}), do: "about #{epoch_name(e)}"
  defp around(%{epoch: e}), do: epoch_name(e)

  defp epoch_name(nil), do: "the start"
  defp epoch_name(e), do: "epoch #{e + 1}"

  # 99.96% is not 100.0%: with a rare class, all that matters is in what is left.
  defp pct(v) when v > 0.999 and v < 1, do: "#{min(Float.round(v * 100, 2), 99.99)}%"
  defp pct(v), do: "#{Float.round(v * 100.0, 1)}%"

  defp num(v) when v > 0 and v < 0.01, do: :erlang.float_to_binary(v * 1.0, decimals: 4)
  defp num(v), do: :erlang.float_to_binary(v * 1.0, decimals: 3)

  ## Following a training without Kino

  @doc """
  Starts following the calibration on `x` against `y` during training: every epoch
  event with weights (see `Tycho.Axon.attach/2`) adds an observation, and its
  findings are reported to `Tycho.Diagnosis`; a `:start` event starts over. Returns a tracker for `result/1` and `stop/1`. Options: see the
  moduledoc.
  """
  def track(model, x, y, opts \\ []) do
    Tycho.Args.options!(opts, ~w(samples bins classes id run)a, "Tycho.Calibration.track/4")
    {x, labels, indices, few} = prepare!(model, x, y, opts, "Tycho.Calibration")
    predict = Tycho.Predict.read(model, indices)
    measure_opts = Keyword.take(opts, [:bins, :classes])
    id = Keyword.get(opts, :id, {__MODULE__, make_ref()})
    {:ok, agent} = Agent.start(fn -> [] end)

    Tycho.listen(
      id,
      fn _measurements, meta ->
        case meta do
          %{type: :start} ->
            Tycho.Follow.start(id)
            Agent.update(agent, fn _ -> [] end)

          %{type: :epoch, params: params} when params != nil ->
            Tycho.Follow.epoch(id, "Tycho.Calibration", meta, fn ->
              {probs, _order, score?} = predict.(params, x)

              obs =
                probs
                |> observe(labels, measure_opts)
                |> Map.merge(%{epoch: meta[:epoch], few: few, score?: score?})

              all = Agent.get_and_update(agent, &{Enum.reverse([obs | &1]), [obs | &1]})

              Tycho.Diagnosis.report(:calibration, analyze(all).findings,
                run: meta[:run],
                epoch: meta[:epoch],
                key: id
              )
            end)

          _ ->
            :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    %Tracker{agent: agent, id: id, labels: labels, indices: indices, bins: opts[:bins]}
  end

  @doc false
  def prepare!(model, x, y, opts, who) do
    x = Tycho.Args.tensor!(x, "x")
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(x, y)
    Tycho.Predict.check_input!(model, x)
    Tycho.Predict.one_answer!(model, x, who)
    bins!(opts)

    {[x, taken], indices} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, 2000))
    labels = Tycho.Examples.labels!(taken, who)
    outputs = Tycho.Predict.outputs(model, x)
    Tycho.Predict.check_classes!(labels, outputs, who)
    names(opts[:classes], 2)
    class!(opts[:class], outputs)
    {x, labels, indices, few(Tycho.Examples.labels!(y, who), labels, opts[:classes])}
  end

  defp class!(nil, _outputs), do: :ok

  defp class!(c, outputs) do
    k = outputs && max(outputs, 2)

    unless is_integer(c) and c >= 0 and (k == nil or c < k),
      do:
        raise(
          ArgumentError,
          "class: must be a class index#{if k, do: " below #{k}"}, got: #{inspect(c)}"
        )
  end

  @doc false
  # The classes with enough examples to judge, of which too few are followed.
  def few(all, labels, _names) when length(all) == length(labels), do: nil

  def few(all, labels, names) do
    followed = Enum.frequencies(labels)

    classes =
      for {c, count} <- Enum.frequencies(all),
          count >= @few,
          here = Map.get(followed, c, 0),
          here < @few,
          do: %{class: name(names && Enum.at(names, c), c), examples: here, of: count}

    if classes != [], do: %{rows: length(all), classes: Enum.sort_by(classes, & &1.of)}
  end

  @doc "The analysis so far (see `analyze/1`)."
  def result(%Tracker{} = tracker) do
    tracker.agent |> Tycho.Follow.get(& &1, "Tycho.Calibration") |> Enum.reverse() |> analyze()
  end

  @doc "Stops following."
  def stop(%Tracker{} = tracker), do: Tycho.Follow.stop(tracker.id, tracker.agent)
end
