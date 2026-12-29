defmodule Tycho.Residuals do
  @moduledoc false
  # What the residuals of a regression say, in words: the findings of `Tycho.Regression`.
  # Each looks at something the metrics hide, and has to be both more than chance and worth a
  # word: in many rows anything is "significant".

  alias Tycho.{Seeds, Slices}

  @max_columns 200
  @parts 10
  # Examples for a pattern to be more than a few of them.
  @enough 50
  # And in a part of a column that is mostly one value.
  @few_rows 10

  # Shares of the squared error (or of the variance of the errors).
  @bias 0.3
  @bias_of_mean 0.1
  @trend 0.05
  @bend 0.08
  @feature 0.05
  @funnel 2.5
  # R² under which errors without a pattern are still not good news.
  @poor 0.3
  @few 0.4
  @capped 0.1
  # R² under which an output is no better than its average.
  @useless 0.05

  @levels %{"critical" => 0, "warning" => 1, "info" => 2, "good" => 3}

  @doc """
  What does not change from one epoch to the next: the targets (also in the units the model
  is trained on, when an `inverse:` undoes them), the rows of the data they are, and the rows
  of each part of each column of `x`.
  """
  def setup(targets, opts \\ []) do
    mean = mean(targets)

    %{
      targets: targets,
      mean: mean,
      positive?: mean > 0 and Enum.min(targets) >= 0,
      capped: Tycho.Data.capped(targets),
      raw_targets: opts[:raw_targets],
      several: opts[:several],
      indices: opts[:indices] || Enum.to_list(0..(length(targets) - 1)//1),
      columns: columns(opts[:x], opts[:features], opts[:categories], length(targets))
    }
  end

  defp columns(nil, _names, _categories, _n), do: []

  defp columns(x, names, categories, n) do
    # One feature may come as a column of its own or as the only one.
    x = if Nx.rank(x) == 1, do: Nx.new_axis(x, 1), else: x
    width = if Nx.rank(x) == 2, do: Nx.axis_size(x, 1), else: 0

    if width in 1..@max_columns//1 and n >= @enough and not Tycho.Data.tokens?(x, features: names) do
      categories = Tycho.Args.categories!(categories, names)
      # As the widget calls them.
      names = names || for(i <- 1..width, do: "x#{i}")

      x
      |> Nx.transpose()
      |> Nx.to_list()
      |> Enum.zip(names)
      |> Enum.with_index()
      |> Enum.map(fn {{values, name}, c} ->
        parts = if of = categories[c], do: by_category(values, of), else: parts(values)
        Map.put(parts, :name, to_string(name))
      end)
      |> Enum.filter(&(length(&1.rows) > 1))
    else
      []
    end
  end

  # The rows in at most 10 parts of about the same size, by value; equal values stay
  # together, and the few other rows of a column that is mostly one value (a flag of the
  # holidays, millimeters of rain) are a part of their own: with that value, or left out,
  # nothing would be said of them. `from` is the smallest value of each, `single?` whether it is the only one.
  defp parts(values) do
    size = length(values) / @parts

    equal =
      values
      |> Enum.with_index()
      |> Enum.filter(&is_number(elem(&1, 0)))
      |> Enum.sort()
      |> Enum.chunk_by(&elem(&1, 0))

    {full, rest} =
      Enum.reduce(equal, {[], []}, fn same, {full, part} ->
        alone? = length(same) >= size and rows_in(part) >= @few_rows
        {full, part} = if alone?, do: {[part | full], []}, else: {full, part}
        part = [same | part]

        if rows_in(part) >= size,
          do: {[part | full], []},
          else: {full, part}
      end)

    # What is left at the end is too little for a part of its own.
    full =
      case {rest, full} do
        {[], full} ->
          full

        {rest, []} ->
          [rest]

        {rest, [last | full]} ->
          if rows_in(last) >= 2 * size and rows_in(rest) >= @few_rows,
            do: [rest, last | full],
            else: [rest ++ last | full]
      end

    parts = Enum.reverse(full)
    value = fn [{v, _} | _] -> v end

    %{
      rows: for(p <- parts, do: p |> Enum.concat() |> Enum.map(&elem(&1, 1))),
      from: for(p <- parts, do: value.(List.last(p))),
      # The same as it is written, and above the last value of the part before.
      edges:
        for {p, before} <- Enum.zip(parts, [nil | parts]) do
          Slices.edge(value.(List.last(p)), before && value.(hd(before)))
        end,
      single?: for(p <- parts, do: length(p) == 1),
      flag?: Enum.map(equal, value) in [[0, 1], [0.0, 1.0]]
    }
  end

  # A part for each category, whose numbers have no order, and one for all those of few rows.
  defp by_category(values, of) do
    few = max(div(length(values), 50), 10)

    {parts, rare} =
      values
      |> Enum.with_index()
      |> Enum.group_by(fn {v, _} -> Tycho.Args.category(%{0 => of}, 0, v) end, &elem(&1, 1))
      |> Enum.filter(fn {name, _} -> is_binary(name) end)
      |> Enum.sort()
      |> Enum.split_with(fn {_, rows} -> length(rows) >= few end)

    parts =
      if rare == [],
        do: parts,
        else: parts ++ [{:others, Enum.flat_map(rare, &elem(&1, 1))}]

    %{rows: Enum.map(parts, &elem(&1, 1)), names: Enum.map(parts, &elem(&1, 0))}
  end

  @doc """
  The findings at the last of `observations` (oldest first): each `%{id, level, title, detail}`
  and often a `hint`, most serious first.
  """
  def findings([], _setup), do: []

  def findings(observations, setup) do
    last = List.last(observations)

    found =
      cond do
        setup.targets == [] ->
          []

        last.metrics.rmse == nil ->
          [not_finite(last, setup)]

        match?([_, _ | _], setup.targets) and Enum.min(setup.targets) == Enum.max(setup.targets) ->
          [one_target(last, setup)]

        true ->
          told(observations, last, setup) ++ List.wrap(one_output(last, setup))
      end

    found
    |> Enum.map(&of_output(&1, setup))
    |> Enum.sort_by(&@levels[&1.level])
  end

  ## Several numbers a row, and one of them looked at

  defp of_output(%{id: "one_output"} = finding, _setup), do: finding

  defp of_output(finding, %{several: %{index: i}}),
    do: Map.update!(finding, :title, &"Output #{i}: #{&1}")

  defp of_output(finding, _setup), do: finding

  defp one_output(%{metrics: %{r2_by_output: r2}}, %{several: %{asked?: false} = several} = s) do
    known = for {v, i} <- Enum.with_index(r2), is_number(v), do: {v, i}
    here = Enum.at(r2, several.index)

    with [_, _ | _] <- known do
      {{low, worst}, {high, best}} = Enum.min_max(known)
      useless = Enum.count(known, fn {v, _} -> v < @useless end)

      warn? =
        length(s.targets) >= @enough and is_number(here) and here >= @useless and useless > 0

      finding(
        "one_output",
        if(warn?, do: "warning", else: "info"),
        if(warn?,
          do:
            "#{useless} of the #{several.of} outputs #{if useless == 1, do: "is", else: "are"} " <>
              "hardly better than always saying the average",
          else: "This is one of #{several.of} outputs"
        ),
        "The rest of what is said here is of output #{several.index}, the first (R² " <>
          "#{r2_text(here)}). The best is output #{best} (R² #{r2_text(high)}) and the worst " <>
          "output #{worst} (#{r2_text(low)}); the mean over all is " <>
          "#{r2_text(mean(Enum.map(known, &elem(&1, 0))))}.",
        "output: #{worst} looks at the worst one."
      )
    else
      _ -> nil
    end
  end

  defp one_output(_, _), do: nil

  defp r2_text(nil), do: "unknown"
  defp r2_text(v), do: num(Float.round(v * 1.0, 3))

  defp not_finite(last, setup) do
    k = Enum.count(last.predictions, &(not is_number(&1)))

    finding(
      "not_finite",
      "critical",
      "Predictions that are not numbers",
      "#{k} of #{length(setup.targets)} are NaN or infinite, so there is no error to measure.",
      "NaN in the weights or in the rows of x, or an inverse: that overflows (the exponential of a large number)."
    )
  end

  # Nothing to tell apart: no pattern in the errors would be about what was learned.
  defp one_target(last, setup) do
    finding(
      "one_target",
      "warning",
      "The target is the same in every example",
      "It is #{num(hd(setup.targets))} in all #{length(setup.targets)}. The RMSE is " <>
        "#{num(last.metrics.rmse)}, but whether the model tells one example from another cannot be " <>
        "seen here.",
      "If it should vary, look at how the target was made (a wrong column, a scaling that divides " <>
        "by 0, whole numbers after a division). If these examples are few or of one kind, take others."
    )
  end

  defp told(observations, last, setup) do
    residuals = Enum.zip_with(last.predictions, setup.targets, &(&1 - &2))
    of_prediction = last.predictions |> parts() |> Map.put(:name, "prediction")

    s = %{
      predictions: last.predictions,
      residuals: residuals,
      metrics: last.metrics,
      raw: raw(last, setup),
      parts: of_prediction,
      n: length(residuals)
    }

    lost = no_better(s, setup)
    labels? = Enum.all?(setup.targets, &(&1 in [0, 1, 0.0, 1.0]))

    # What is left of a yes or no is large or small by what was said, and says nothing.
    shape =
      if labels? do
        [yes_or_no()]
      else
        funnel = funnel(s)

        [
          funnel || larger_where(s, setup),
          few(s, setup),
          at_the_cap(s, setup),
          below_zero(s, setup)
        ]
      end

    found =
      [lost, bias(s, setup, observations)] ++
        patterns(s, setup, lost != nil and lost.level == "warning") ++
        [rose(observations, setup) | shape]

    case Enum.reject(found, &is_nil/1) do
      [] -> [sound(s, setup)]
      found -> found
    end
  end

  defp yes_or_no do
    finding(
      "yes_or_no",
      "info",
      "The targets are only 0 and 1",
      "They look like labels, and the errors here are read as those of numbers: a perfect 0.3, " <>
        "for what happens three times in ten, is off by 0.3 or 0.7 in every row.",
      "Tycho.Threshold, Tycho.Calibration and Tycho.Kino.Confusion read them as labels. Of several a " <>
        "row, one at a time: y[[.., 0]], with that column of the model, Axon.nx(model, & &1[[.., 0..0]])."
    )
  end

  # The residuals in the units the model is trained on, when they are others.
  defp raw(%{raw: raw}, %{raw_targets: targets}) when is_list(raw) and is_list(targets),
    do: Enum.zip_with(raw, targets, &(&1 - &2))

  defp raw(_, _), do: nil

  ## Is it of any use?

  defp no_better(%{metrics: %{r2: r2}} = s, setup) when is_number(r2) and r2 < 0.05 do
    {low, high} = Enum.min_max(s.predictions)
    {from, to} = Enum.min_max(setup.targets)
    spread = Tycho.Regression.spread(setup.targets)
    # A target with a few far-off values is wide next to any predictions.
    same? =
      Tycho.Regression.spread(s.predictions) < 0.02 * spread and
        Tycho.Regression.spread(s.predictions) <= 0.1 * middle(setup.targets, spread)

    {least, most} = if same?, do: {r2, r2}, else: r2_range(s, setup, spread)
    # A few far-off examples can make all of it: then they are what to look at.
    few = few_rows(s, setup)
    without = few && r2_of(few.rest)
    few? = without != nil and without >= 0.05
    # Or what it is off by on average, the same in every row.
    centered = 1 - (s.metrics.mse - s.metrics.bias ** 2) / spread ** 2
    # Or it did learn, and the targets here go the other way.
    together = if r2 < -0.05 and s.n >= 30, do: rank_correlation(s.predictions, setup.targets)
    mirror? = together != nil and together < min(-0.3, -5 / :math.sqrt(s.n))

    finding(
      "no_better",
      if(least > 0 or most > 0.1, do: "info", else: "warning"),
      cond do
        same? -> "It says about the same for every example"
        least > 0 -> "Little better than always saying the average"
        few? -> "A few examples make it no better than always saying the average"
        most > 0.1 -> "Too few examples to tell if it beats the average"
        mirror? -> "It goes the other way: where it says more, the target is less"
        r2 < -0.05 -> "Worse than always saying the average"
        r2 > 0.01 -> "Hardly better than always saying the average"
        true -> "No better than always saying the average"
      end,
      "Its RMSE is #{num(s.metrics.rmse)}. Always saying the average of these targets, " <>
        "#{num(setup.mean)}, has #{num(spread)} (R² #{num(Float.round(r2 * 1.0, 3))})." <>
        cond do
          same? ->
            " It says from #{num(low)} to #{num(high)}, and the targets go from #{num(from)} to #{num(to)}."

          least > 0 ->
            " With #{s.n} examples that is more than chance: it knows something, but little."

          most > 0.1 and not few? ->
            " With #{s.n} examples, one that explains #{pct(most)} of the variance could look like this by chance."

          mirror? and not few? ->
            " The order of what it says and that of the targets have a correlation of #{num(Float.round(together, 2))}."

          true ->
            ""
        end <>
        if(without,
          do:
            " #{length(few.top)} examples have #{pct(few.share)} of its squared error: without them its R² is #{num(Float.round(without, 3))}.",
          else: ""
        ),
      cond do
        same? ->
          "Dead units or a learning rate far too high or too low; a target far from 0 that was not standardized; or features that say nothing about it."

        few? ->
          "Without those few it beats the average: look at them first (a typo or another unit in the target, or an inverse such as exp/1 that turns a large prediction into a huge one)."

        least > 0 ->
          "It may be all that the features say, as in what is mostly chance: compare with a simple model on the same rows."

        most > 0.1 ->
          "Measure it on more rows."

        mirror? ->
          "It did learn something of them, turned around: look at the direction of the target, here and in the training (a minus sign, a scale from best to worst in one and from worst to best in the other, an inverse: that goes down)."

        centered >= 0.3 ->
          "It is off by about the same in every row: without that, its R² would be " <>
            "#{num(Float.round(centered, 3))}. See what it is off by first."

        true ->
          "The features may say nothing about the target, each row may have the target of another one (x and y shuffled apart), or these examples may be unlike the training ones (prepared in another way: another scale, another vocabulary): compare with the error on the training rows."
      end
    )
  end

  defp no_better(_, _), do: nil

  # That of the ranks: a few far-off values do not make it.
  defp rank_correlation(a, b) do
    {a, b} = {ranks(a), ranks(b)}
    {ma, mb} = {mean(a), mean(b)}
    both = Enum.zip_with(a, b, &((&1 - ma) * (&2 - mb))) |> mean()
    of = Tycho.Regression.spread(a) * Tycho.Regression.spread(b)
    if of > 0, do: both / of
  end

  # Equal values share the middle one of their ranks.
  defp ranks(values) do
    {rank, _} =
      values
      |> Enum.frequencies()
      |> Enum.sort()
      |> Enum.map_reduce(0, fn {v, n}, before -> {{v, before + (n - 1) / 2}, before + n} end)

    rank = Map.new(rank)
    Enum.map(values, &rank[&1])
  end

  # The spread of the middle half of the values, as a standard deviation. Where most are the
  # same there is none: then that of all of them.
  defp middle(values, spread) do
    sorted = values |> Enum.sort() |> List.to_tuple()
    n = tuple_size(sorted)
    half = elem(sorted, div(3 * n, 4)) - elem(sorted, div(n, 4))
    if half > 0, do: half / 1.35, else: spread
  end

  # The R² that chance leaves open (3 standard errors down, 2 up), from how much less squared
  # error each example has than with the average.
  defp r2_range(s, setup, spread) do
    less = Enum.zip_with(setup.targets, s.residuals, &((&1 - setup.mean) ** 2 - &2 ** 2))
    {m, variance} = {mean(less), spread ** 2}
    error = Tycho.Regression.spread(less) / :math.sqrt(s.n)
    {(m - 3 * error) / variance, (m + 2 * error) / variance}
  end

  ## Too much or too little, on average

  defp bias(%{n: n, metrics: m} = s, setup, observations) when n >= 30 do
    sd = :math.sqrt(max(m.mse - m.bias ** 2, 0.0))
    off = off(m, setup)

    # The weights move until the last step, and the average with them: not told of one epoch.
    held? =
      observations
      |> Enum.take(-3)
      |> Enum.all?(&(&1.metrics.rmse != nil and off(&1.metrics, setup) * sign(off) >= 0.5))

    if abs(off) >= 1 and beyond_chance?(s) and held? do
      said = mean(s.predictions)
      is = said - m.bias

      finding(
        "bias",
        "warning",
        "It says too #{if m.bias > 0, do: "much", else: "little"} on average",
        "#{num(said)}, when the target is #{num(is)}: #{num(abs(m.bias))} " <>
          "#{if m.bias > 0, do: "more", else: "less"}" <>
          "#{if setup.positive?, do: " (#{pct(abs(m.bias) / is)})", else: ""}. Without that its " <>
          "RMSE would be #{num(sd)} and not #{num(m.rmse)}.",
        bias_hint(s, share(m), said) <> other_units(m, setup)
      )
    end
  end

  defp bias(_, _, _), do: nil

  # Off by more than the targets differ from each other.
  defp other_units(m, setup) do
    if abs(m.bias) > 1.5 * Tycho.Regression.spread(setup.targets),
      do:
        " It is off by more than the targets differ among themselves: look first at whether " <>
          "both are in the same unit (a standardization or a log undone on one side only).",
      else: ""
  end

  defp beyond_chance?(%{n: n, metrics: m}),
    do: abs(m.bias) >= 4 * :math.sqrt(max(m.mse - m.bias ** 2, 0.0) / n) and m.bias != 0

  # How far off, 1 being worth a word: as a share of the RMSE or, for a target that is never
  # negative, of its mean (with a long tail the RMSE is so large that nothing is a share of
  # it, and still all the predictions together add up to much less).
  defp off(m, setup) do
    relative = if setup.positive?, do: abs(m.bias) / setup.mean / @bias_of_mean, else: 0.0
    sign(m.bias) * max(abs(share(m)) / @bias, relative)
  end

  # Centered before the inverse and off after it: the inverse did it.
  defp bias_hint(%{raw: raw, metrics: m}, share, said) when raw != nil do
    ratio = if said != 0, do: (said - m.bias) / said, else: 0.0

    if abs(raw_share(raw)) < abs(share) / 2 and ratio > 0,
      do:
        "Before inverse: it is about centered. " <>
          if(m.bias < 0,
            do:
              "The average of a log turned back is not the average: it is nearer the middle of " <>
                "the possible values, which a long tail leaves below. ",
            else:
              "Turned back, what it says too much weighs more than what it says too little: " <>
                "with a log, the errors upwards are stretched and those downwards shrink. "
          ) <>
          "Multiplying the predictions by #{num(ratio)} puts the average right (take the " <>
          "factor from the training rows and check it here).",
      else: bias_hint()
  end

  defp bias_hint(_, _, _), do: bias_hint()

  defp bias_hint,
    do:
      "These examples may have other targets than the training ones (a split by time or by " <>
        "place: Tycho.Data.check/3 compares them), the training may have ended too early, or the " <>
        "loss asks for the middle and not for the average (an absolute error, Huber)."

  defp share(%{bias: bias, rmse: rmse}) when rmse > 0, do: bias / rmse
  defp share(_), do: 0.0

  defp raw_share(residuals) do
    rmse = :math.sqrt(mean(Enum.map(residuals, &(&1 * &1))))
    if rmse > 0, do: mean(residuals) / rmse, else: 0.0
  end

  ## Errors that follow the prediction, or a feature

  # The one that explains most is told, and the other only if it is still there without it: a
  # line drawn through a curve errs by the feature, and so also by the prediction. What is
  # told of either is always of the errors as they are.
  defp patterns(%{n: n}, _setup, _lost?) when n < @enough, do: []

  defp patterns(s, setup, lost?) do
    trend = if lost?, do: nil, else: trend(s, s.residuals)
    feature = feature(setup, s.residuals)

    {trend, feature} =
      cond do
        trend == nil or feature == nil ->
          {trend, feature}

        trend.share >= feature.share ->
          {trend, if(feature(setup, without(s.residuals, s.parts)), do: feature)}

        true ->
          {if(trend(s, without(s.residuals, feature.column)), do: trend), feature}
      end

    [trend && trend_finding(s, trend), feature && feature_finding(s, setup, feature, lost?)]
  end

  # The residuals less their mean in each part.
  defp without(residuals, parts) do
    t = List.to_tuple(residuals)

    less =
      for rows <- parts.rows, m = mean(Enum.map(rows, &elem(t, &1))), i <- rows, into: %{} do
        {i, m}
      end

    residuals |> Enum.with_index() |> Enum.map(fn {r, i} -> r - Map.get(less, i, 0.0) end)
  end

  # With a good prediction p, the targets of the examples given p have p for average: how
  # much they go up when it goes up by 1 (1, or it holds back or goes too far), and whether
  # what is left bends.
  defp trend(s, residuals) do
    mp = mean(s.predictions)
    mr = mean(residuals)
    spp = s.predictions |> Enum.map(&((&1 - mp) ** 2)) |> Enum.sum()
    srr = residuals |> Enum.map(&((&1 - mr) ** 2)) |> Enum.sum()

    if spp > 0 and srr > 0 do
      sum = Enum.zip_with(s.predictions, residuals, &((&1 - mp) * (&2 - mr))) |> Enum.sum()
      lean = sum / spp
      share = lean * sum / srr
      left = Enum.zip_with(s.predictions, residuals, &(&2 - mr - lean * (&1 - mp)))

      # Where the error grows with the prediction, the few largest ones decide the lean, and
      # the usual standard error takes their luck for a pattern: HC3 counts each row's own.
      even = :math.sqrt(max(srr - lean * sum, 0.0) / (s.n - 2) / spp)

      uneven =
        Enum.zip_with(s.predictions, left, fn p, e ->
          d = p - mp
          (d * e / max(1 - 1 / s.n - d * d / spp, 1.0e-6)) ** 2
        end)

      error = max(even, :math.sqrt(Enum.sum(uneven)) / spp)
      bend = explained(left, s.parts)

      cond do
        share >= @trend and abs(lean) > 4 * error ->
          %{share: share, lean: lean}

        bend.share * (1 - share) >= @bend and bend.chance < 0.001 ->
          %{share: bend.share * (1 - share), lean: nil}

        true ->
          nil
      end
    end
  end

  # A lean is told by its two ends, unless the largest error is in between.
  defp trend_finding(s, %{lean: lean}) do
    t = List.to_tuple(s.residuals)
    means = for rows <- s.parts.rows, do: mean(Enum.map(rows, &elem(t, &1)))
    {low, high} = {hd(means), List.last(means)}
    largest = means |> Enum.map(&abs/1) |> Enum.max()

    if lean != nil and max(abs(low), abs(high)) >= largest / 2,
      do: lean_finding(s, lean, low, high),
      else: bend_finding(s)
  end

  defp lean_finding(s, lean, low, high) do
    p = List.to_tuple(s.predictions)

    [at_low, at_high] =
      for {rows, residual} <- [{hd(s.parts.rows), low}, {List.last(s.parts.rows), high}] do
        said = mean(Enum.map(rows, &elem(p, &1)))
        "#{num(said)} on average, the target is #{num(said - residual)}"
      end

    # An end that is hardly off next to the other is not called too high or too low.
    off = fn r -> if abs(r) < 0.2 * max(abs(low), abs(high)), do: 0, else: sign(r) end

    title =
      case {lean < 0, off.(low), off.(high)} do
        {true, 1, -1} -> "It holds back: the high ones too low, the low ones too high"
        {true, _, -1} -> "The more it says, the more it is short"
        {true, _, _} -> "The less it says, the more it is too much"
        {false, -1, 1} -> "It goes too far: the high ones too high, the low ones too low"
        {false, _, 1} -> "The more it says, the more it is too much"
        {false, _, _} -> "The less it says, the more it is short"
      end

    detail =
      "Where it says the most, #{at_high}; where it says the least, #{at_low}. For each 1 more " <>
        "it says, the target goes up #{num(Float.round(1 - lean, 2))}."

    if lean < 0,
      do:
        finding(
          "holds_back",
          "warning",
          title,
          detail,
          "Often it has not learned all the features can tell: train longer, a larger network, less weight decay or dropout. With examples of another time or place, the relation may have changed."
        ),
      else:
        finding(
          "goes_too_far",
          "warning",
          title,
          detail,
          "Often part of what it learned is noise of the training rows: stop earlier, regularize, or get more of them. With examples of another time or place, the relation may have changed."
        )
  end

  defp bend_finding(s) do
    finding(
      "bends",
      "warning",
      "The errors bend with the prediction",
      "#{extremes(s.residuals, s.parts, &where_says/3)} Knowing the prediction explains " <>
        "#{pct(explained(s.residuals, s.parts).share)} of the variance of its errors.",
      "Often the model is too simple for the shape of the data (a linear one, or too few units), or trained too little, or " <>
        if(s.raw,
          do: "another transformation of the target would be straighter.",
          else: "a transformation of the target, such as its log, would be straighter."
        )
    )
  end

  defp feature(%{columns: []}, _residuals), do: nil

  defp feature(setup, residuals) do
    tried = length(setup.columns)

    setup.columns
    |> Enum.map(&Map.put(&1, :explained, explained(residuals, &1)))
    |> Enum.filter(&(&1.explained.share >= @feature and &1.explained.chance < 0.001 / tried))
    |> Enum.max_by(& &1.explained.share, fn -> nil end)
    |> then(&(&1 && %{share: &1.explained.share, column: &1}))
  end

  defp feature_finding(s, setup, %{share: share, column: top}, lost?) do
    # Another feature, for what the first one does not explain.
    rest = %{setup | columns: Enum.reject(setup.columns, &(&1.name == top.name))}
    also = feature(rest, without(s.residuals, top))

    "feature_pattern"
    |> finding(
      if(share >= 2 * @feature, do: "warning", else: "info"),
      "The errors follow #{top.name}",
      "#{extremes(s.residuals, top, &where/3)} Knowing #{top.name} explains #{pct(share)} of the " <>
        "variance of its errors#{if also, do: ", and #{also.column.name} part of the rest", else: ""}.",
      # Of a model that knows nothing here, a larger one or a longer training is no answer.
      if(lost?,
        do:
          "See first why it does no better than the average. What it learned of this feature does " <>
            "not hold for these examples: the feature may be in another unit here, or the relation " <>
            "may not be the one of the training rows.",
        else:
          "The model has not learned all that this feature says: a larger network, a longer training, " <>
            "or the feature in another form (for an hour or a month, its sine and cosine, or a column " <>
            "per value). If these examples are from another time or place, the relation may have changed."
      )
    )
    |> Map.put(:feature, top.name)
  end

  # How much of the variance of the residuals the part they are in explains, less what chance
  # would (omega squared), and how often chance alone does this much. Chance is judged with
  # the largest 1% and the smallest 1% cut to the others (one far-out row is not a pattern)
  # and with each part's own variance: where the error grows with the value, the mean of the
  # part where it is largest strays the most by chance, and one variance for all took that
  # for a pattern. With perfect predictions of a target whose log has a standard deviation
  # of 1.1, 21 of 300 sets of 300 examples had a pattern or a lean with one variance, and 8
  # with each part's own; with three far-off examples in one corner of a feature, 368 of 400
  # sets of 60 had a pattern of it, and none.
  defp explained(residuals, parts) do
    {ssb, sse, k, n} = between(residuals, parts)

    if k < 2 or sse <= 0 do
      %{share: 0.0, chance: 1.0}
    else
      mse = sse / (n - k)
      share = max(0.0, (ssb - (k - 1) * mse) / (ssb + sse + mse))
      %{share: share, chance: residuals |> cut() |> chance(parts)}
    end
  end

  # The test of Brown and Forsythe (1974), with the degrees of freedom of Mehrotra (1997): the
  # spread of the means of the parts against what each part's own variance would give it.
  defp chance(residuals, parts) do
    t = List.to_tuple(residuals)

    groups =
      for rows <- parts.rows, length(rows) >= 2 do
        values = Enum.map(rows, &elem(t, &1))
        m = mean(values)
        {length(values), m, Enum.sum(Enum.map(values, &((&1 - m) ** 2))) / (length(values) - 1)}
      end

    total = groups |> Enum.map(&elem(&1, 0)) |> Enum.sum()
    m = groups |> Enum.map(fn {n, m, _} -> n * m end) |> Enum.sum() |> Kernel./(max(total, 1))
    ssb = groups |> Enum.map(fn {n, mg, _} -> n * (mg - m) ** 2 end) |> Enum.sum()
    own = for {n, _, v} <- groups, do: {n, v, (1 - n / total) * v}
    den = own |> Enum.map(&elem(&1, 2)) |> Enum.sum()

    square =
      (own |> Enum.map(fn {_, v, _} -> v * v end) |> Enum.sum()) -
        2 * (own |> Enum.map(fn {n, v, _} -> n / total * v * v end) |> Enum.sum()) +
        (own |> Enum.map(fn {n, v, _} -> n / total * v end) |> Enum.sum()) ** 2

    each = own |> Enum.map(fn {n, _, l} -> l * l / (n - 1) end) |> Enum.sum()

    if length(groups) < 2 or den <= 0 or square <= 0 or each <= 0,
      do: 1.0,
      else: Seeds.f_tail(ssb / den, den * den / square, den * den / each)
  end

  defp between(residuals, parts) do
    t = List.to_tuple(residuals)
    groups = for rows <- parts.rows, do: Enum.map(rows, &elem(t, &1))
    m = mean(Enum.concat(groups))

    {ssb, sse, n} =
      Enum.reduce(groups, {0.0, 0.0, 0}, fn g, {ssb, sse, n} ->
        gm = mean(g)
        within = g |> Enum.map(&((&1 - gm) ** 2)) |> Enum.sum()
        {ssb + length(g) * (gm - m) ** 2, sse + within, n + length(g)}
      end)

    {ssb, sse, length(groups), n}
  end

  defp cut(values) do
    sorted = values |> Enum.sort() |> List.to_tuple()
    n = tuple_size(sorted)
    {low, high} = {elem(sorted, div(n, 100)), elem(sorted, n - 1 - div(n, 100))}
    Enum.map(values, &(&1 |> max(low) |> min(high)))
  end

  # Where the residual is the highest and where it is the lowest, the larger first. The
  # other side is left out when it is hardly anything next to it.
  # An error to the same side in every part is told once, and then where it is more and less.
  defp extremes(residuals, parts, where) do
    t = List.to_tuple(residuals)
    means = for rows <- parts.rows, do: {mean(Enum.map(rows, &elem(t, &1))), length(rows)}
    sizes = Enum.map(means, fn {m, _} -> abs(m) end)
    one_side? = means |> Enum.map(fn {m, _} -> sign(m) end) |> Enum.uniq() |> length() == 1

    if one_side? and Enum.min(sizes) >= Enum.max(sizes) / 2 do
      all = mean(residuals)
      side = sign(all)
      beyond = for {m, n} <- means, do: {(m - all) * side, n}

      "It says #{num(abs(all))} too #{if side > 0, do: "much", else: "little"} on average: " <>
        said(beyond, parts, where, {"more than that", "less"}) <> "."
    else
      "It says " <> said(means, parts, where, {"too much", "too little"}) <> "."
    end
  end

  defp said(means, parts, where, {above, below}) do
    means = Enum.with_index(means)

    sides =
      for {text, sign} <- [{above, 1}, {below, -1}],
          runs = runs(means, sign, parts[:names]),
          runs != [],
          do: {text, value(runs), runs}

    [{_, largest, _} | _] = sides = Enum.sort_by(sides, fn {_, value, _} -> -value end)

    said =
      for {text, value, runs} <- sides, value >= 0.2 * largest do
        places =
          runs |> Enum.sort() |> Enum.map_join(" or ", fn {i, j, _, _} -> where.(parts, i, j) end)

        "#{num(value)} #{text} where #{places}"
      end

    Enum.join(said, ", and ")
  end

  # The parts with at least half of the largest mean on one side, neighbors together, as
  # `{first, last, sum, rows}`: the two that weigh the most, for an error that is alike at both
  # ends. Categories have no neighbors: each is on its own, up to three of them.
  defp runs(means, sign, names) do
    top = means |> Enum.map(fn {{m, _}, _} -> m * sign end) |> Enum.max()

    if top > 0 do
      means
      |> Enum.chunk_by(fn {{m, _}, i} -> {m * sign >= top / 2, names && i} end)
      |> Enum.filter(fn [{{m, _}, _} | _] -> m * sign >= top / 2 end)
      |> Enum.map(fn run ->
        {_, i} = hd(run)
        {_, j} = List.last(run)
        sum = run |> Enum.map(fn {{m, n}, _} -> m * sign * n end) |> Enum.sum()
        {i, j, sum, run |> Enum.map(fn {{_, n}, _} -> n end) |> Enum.sum()}
      end)
      |> Enum.sort_by(fn {_, _, sum, _} -> -sum end)
      |> Enum.take(if names, do: 3, else: 2)
    else
      []
    end
  end

  defp value(runs) do
    {sum, rows} =
      Enum.reduce(runs, {0, 0}, fn {_, _, s, n}, {sum, rows} -> {sum + s, rows + n} end)

    sum / rows
  end

  defp where(%{names: names, name: name}, i, _j) do
    case Enum.at(names, i) do
      :others -> "#{name} is one of the rarest"
      category -> "#{name} = #{category}"
    end
  end

  defp where(%{flag?: true, name: name}, i, _j) do
    cond do
      not String.contains?(name, "=") -> "#{name} = #{i}"
      i == 0 -> "not #{name}"
      true -> name
    end
  end

  defp where(parts, i, j), do: range(parts, i, j, parts.name)

  defp where_says(parts, i, j), do: range(parts, i, j, "the prediction")

  defp range(parts, i, j, name) do
    from = Enum.at(parts.edges, i)
    to = Enum.at(parts.edges, j + 1)

    cond do
      i == j and Enum.at(parts.single?, i) -> "#{name} = #{num(Enum.at(parts.from, i))}"
      i == 0 -> "#{name} < #{to}"
      to == nil -> "#{name} ≥ #{from}"
      true -> "#{from} ≤ #{name} < #{to}"
    end
  end

  defp rows_in(part), do: part |> Enum.map(&length/1) |> Enum.sum()

  ## Larger errors for larger values

  defp funnel(%{n: n, parts: %{rows: rows}} = s) when n >= 100 and length(rows) >= 6 do
    {ratio, z, low, high} = thirds(s.residuals, s.parts)

    # A log that has evened them out is not told to take one.
    evened? = s.raw != nil and s.raw |> thirds(s.parts) |> elem(0) < @funnel

    if ratio >= @funnel and z >= 4 and not evened? do
      p = List.to_tuple(s.predictions)
      said = fn third -> mean(Enum.map(third.rows, &elem(p, &1))) end

      positive? = Enum.min(s.predictions) >= 0 or said.(low) > 0

      finding(
        "funnel",
        "info",
        "The error grows with the prediction",
        "It is off by #{num(low.error)} on average in the third where it says the least " <>
          "(#{num(said.(low))}), and by #{num(high.error)} where it says the most (#{num(said.(high))}).",
        "One number for the error does not fit all of them. If what matters is the error as a share of the value#{if positive?, do: ", training on the log of the target asks for that", else: ", train with a loss that divides by it"}; if it is in its own units, this is expected."
      )
    end
  end

  defp funnel(_), do: nil

  ## A part of them where the error is much larger

  # The errors may lean to no side anywhere and be five times as large in one place: the mean
  # of the errors shows nothing there, that of their sizes does.
  defp larger_where(%{n: n} = s, setup) when n >= 100 do
    sizes = Enum.map(s.residuals, &abs/1)
    raw = s.raw && Enum.map(s.raw, &abs/1)
    columns = [s.parts | setup.columns]
    few = few_rows(s, setup)
    # One row a thousand times off is not a part of the examples: it counts as the next ones.
    top = if few, do: few.rest |> hd() |> elem(0) |> abs()
    even = if top, do: Enum.map(sizes, &min(&1, top)), else: sizes

    columns
    |> Enum.filter(&(length(&1.rows) > 1))
    |> Enum.map(fn column -> {larger(sizes, column), column} end)
    |> Enum.filter(fn {found, column} ->
      # An inverse such as exp/1 makes the large ones larger: it has to be there without it.
      # Nor is it told of what leans there, which is a pattern and has a finding of its own.
      found != nil and found.ratio >= @funnel and
        2 * length(found.rows) <= n and
        ratio(even, found.rows) >= @funnel and
        (raw == nil or ratio(raw, found.rows) >= @funnel) and
        s.residuals |> without(column) |> Enum.map(&abs/1) |> ratio(found.rows) >= @funnel and
        explained(sizes, column).chance < 0.001 / length(columns)
    end)
    |> Enum.max_by(fn {found, _} -> found.held end, fn -> nil end)
    |> larger_finding(s)
  end

  defp larger_where(_, _), do: nil

  defp larger_finding(nil, _s), do: nil

  defp larger_finding({found, column}, s) do
    said? = column.name == "prediction"
    where = if said?, do: &where_says/3, else: &where/3

    places =
      found.runs
      |> Enum.sort()
      |> Enum.map_join(" or ", fn {i, j, _, _} -> where.(column, i, j) end)

    "larger_where"
    |> finding(
      "info",
      "The error is much larger in a part of the examples",
      "It is off by #{num(found.inside)} on average where #{places} (#{length(found.rows)} of " <>
        "#{s.n} examples), and by #{num(found.outside)} in the others.",
      "One number for the error, or for the R², does not fit all of them. The features may say " <>
        "less of the target there, or the training may have few examples like those. Slices " <>
        "searches for such parts, two conditions at a time as well."
    )
    |> then(&if(said?, do: &1, else: Map.put(&1, :feature, column.name)))
  end

  # The parts with at least half of the largest mean size, against all the others.
  defp larger(sizes, column) do
    t = List.to_tuple(sizes)

    means =
      column.rows
      |> Enum.map(fn rows -> {mean(Enum.map(rows, &elem(t, &1))), length(rows)} end)
      |> Enum.with_index()

    runs = runs(means, 1, column[:names])
    rows = for {i, j, _, _} <- runs, k <- i..j, row <- Enum.at(column.rows, k), do: row
    {inside, outside} = sides(sizes, rows)

    if inside != nil and outside != nil and length(rows) >= @few_rows,
      do: %{
        runs: runs,
        rows: rows,
        inside: inside,
        outside: outside,
        ratio: inside / max(outside, 1.0e-300),
        held: (inside - outside) * length(rows)
      }
  end

  defp ratio(sizes, rows) do
    {inside, outside} = sides(sizes, rows)
    inside / max(outside, 1.0e-300)
  end

  defp sides(sizes, rows) do
    chosen = MapSet.new(rows)

    {inside, outside} =
      sizes |> Enum.with_index() |> Enum.split_with(fn {_, i} -> i in chosen end)

    of = fn
      [] -> nil
      side -> mean(Enum.map(side, &elem(&1, 0)))
    end

    {of.(inside), of.(outside)}
  end

  defp thirds(residuals, parts) do
    t = List.to_tuple(residuals)
    k = length(parts.rows)
    third = max(1, round(k / 3))

    [low, high] =
      for rows <- [Enum.take(parts.rows, third), Enum.take(parts.rows, -third)] do
        rows = Enum.concat(rows)
        errors = Enum.map(rows, &abs(elem(t, &1)))
        error = mean(errors)
        var = mean(Enum.map(errors, &((&1 - error) ** 2)))
        %{rows: rows, error: error, se: var / length(rows)}
      end

    gap = high.error - low.error
    se = :math.sqrt(low.se + high.se)
    {high.error / max(low.error, 1.0e-12), if(se > 0, do: gap / se, else: 0.0), low, high}
  end

  ## A few rows that hold the error

  defp few(s, setup) do
    case few_rows(s, setup) do
      nil ->
        nil

      %{top: [{_, said, target, row} | _] = top, rest: rest, share: share} ->
        {k, n} = {length(top), s.n}

        finding(
          "few_hold_it",
          "info",
          "A few examples hold #{if share > 0.5, do: "most", else: "much"} of the error",
          "#{k} of #{n} have #{pct(share)} of the squared error. Without them the " <>
            "RMSE is #{num(:math.sqrt(squared(rest) / (n - k)))} and not #{num(s.metrics.rmse)}. The " <>
            "worst is row #{row}: it says #{num(said)}, and the target is #{num(target)}.",
          "Look at them before changing the model: a typo, another unit, another kind of case. A robust loss (Huber) keeps the ones in training from leading it."
        )
    end
  end

  # The 1% of the examples with the largest errors (at least 3), when they have 40% of the
  # squared error or more: `%{top, rest, share}`, each row `{residual, prediction, target,
  # index}`, or nil.
  defp few_rows(%{n: n} = s, setup) when n >= 200 do
    sorted =
      [s.residuals, s.predictions, setup.targets, setup.indices]
      |> Enum.zip()
      |> Enum.sort_by(fn {r, _, _, _} -> -abs(r) end)

    total = s.metrics.mse * n
    {top, rest} = Enum.split(sorted, max(3, div(n, 100)))

    if total > 0 and squared(top) / total >= @few,
      do: %{top: top, rest: rest, share: squared(top) / total}
  end

  defp few_rows(_, _), do: nil

  defp squared(rows), do: rows |> Enum.map(fn {r, _, _, _} -> r * r end) |> Enum.sum()

  # The R² of these rows alone, nil when their targets are all the same.
  defp r2_of(rows) do
    targets = Enum.map(rows, fn {_, _, t, _} -> t end)
    m = mean(targets)
    total = targets |> Enum.map(&((&1 - m) ** 2)) |> Enum.sum()
    if total > 0, do: 1 - squared(rows) / total
  end

  ## Targets cut at a value

  defp at_the_cap(s, %{capped: %{value: value, side: side, rows: rows}} = setup) do
    at = for {r, y} <- Enum.zip(s.residuals, setup.targets), y == value, do: r
    squared = at |> Enum.map(&(&1 * &1)) |> Enum.sum()
    total = s.metrics.mse * s.n
    off = mean(at)

    if total > 0 and squared / total >= @capped and squared / total >= 2 * rows / s.n and
         off * if(side == :max, do: -1, else: 1) > 0 do
      finding(
        "at_the_cap",
        "info",
        "Much of the error is where the target is #{num(value)}, its #{if side == :max, do: "largest", else: "smallest"} value",
        "#{rows} of #{s.n} examples are at exactly #{num(value)}, and have #{pct(squared / total)} of the " <>
          "squared error: it says #{num(abs(off))} too #{if side == :max, do: "little", else: "much"} on average " <>
          "there. Without them the RMSE is #{num(:math.sqrt(max(total - squared, 0.0) / (s.n - rows)))} " <>
          "and not #{num(s.metrics.rmse)}.",
        if(value == 0,
          do:
            "A mass at zero is often real (nothing happened): consider predicting whether it is zero apart from how much it is when it is not.",
          else:
            "If #{if side == :max, do: "larger", else: "smaller"} values were recorded as this one, what these are really worth is unknown and no model can learn it: leave them out, of the training and of this measure."
        )
      )
    end
  end

  defp at_the_cap(_, _), do: nil

  ## Less than nothing

  defp below_zero(%{n: n} = s, setup) do
    below = Enum.filter(s.predictions, &(&1 < 0))
    k = length(below)

    if k >= 3 and k / n >= 0.01 and Enum.min(setup.targets) >= 0 do
      finding(
        "below_zero",
        "info",
        "It says less than 0, and no target is",
        "For #{k} of #{n} examples (#{pct(k / n)}), down to #{num(Enum.min(below))}.",
        if(2 * k > n,
          do:
            "So many of them is no matter of cutting at 0: the sign or the scale may be wrong (a " <>
              "standardization of the target not undone with inverse:, an activation that gives " <>
              "only negatives).",
          else:
            "If the target cannot be negative, cut the predictions at 0 (Nx.max(prediction, 0)), or train on its log (Nx.log1p/1)."
        )
      )
    end
  end

  ## An error that was lower before

  defp rose(observations, setup) when length(observations) >= 4 do
    errors = Enum.map(observations, & &1.metrics.rmse)

    if Enum.all?(errors, &is_number/1) do
      {best, at} = errors |> Enum.with_index() |> Enum.min_by(&elem(&1, 0))
      last = List.last(errors)

      # The best of the last three epochs, not the last: it goes up and down a little.
      if errors |> Enum.take(-3) |> Enum.min() > 1.05 * best do
        rows =
          Enum.zip_with(
            [
              Enum.at(observations, at).predictions,
              last_predictions(observations),
              setup.targets
            ],
            fn [then, now, y] -> {abs(then - y), abs(now - y)} end
          )

        worse = Enum.count(rows, fn {then, now} -> now > then end)
        n = length(rows)

        detail =
          "Its RMSE was #{num(best)} there and is #{num(last)} now#{if best > 0, do: " (#{rise(last / best)})"}: " <>
            "#{pct(worse / n)} of the examples are predicted worse than then."

        # A few examples far off can make all of it, and then other rows often say otherwise:
        # in 480 trainings on public data, read on 300 to 2000 rows, 8 of the 50 times it was
        # told the error was not lower there on the rows not seen, all 8 under 2 standard
        # errors of the rise in squared error per example, and none of the 28 above.
        if rise_z(rows) >= 2,
          do:
            finding(
              "error_rose",
              "warning",
              "The error was lower at #{epoch(Enum.at(observations, at)[:epoch])}",
              detail,
              "If the training loss still falls, it is overfitting: stop there, regularize, or get more data."
            ),
          else:
            finding(
              "error_rose",
              "info",
              "The error was lower at #{epoch(Enum.at(observations, at)[:epoch])}, on these examples",
              detail <>
                " A few of them make most of the rise, and chance could do as much with #{n}: other rows may not say the same.",
              "Measure it on more rows before stopping there."
            )
      end
    end
  end

  defp rose(_, _), do: nil

  defp last_predictions(observations), do: List.last(observations).predictions

  # How far the squared error rose per example, in standard errors of its mean.
  defp rise_z(rows) do
    d = Enum.map(rows, fn {then, now} -> now * now - then * then end)
    sd = Tycho.Regression.spread(d)
    if sd > 0, do: mean(d) / (sd / :math.sqrt(length(d))), else: 0.0
  end

  defp epoch(nil), do: "the start"
  defp epoch(e), do: "epoch #{e + 1}"

  # What was not looked for is not told to be fine.
  defp sound(%{n: n} = s, _setup) when n < @enough do
    finding(
      "sound",
      "info",
      "Too few examples to look for patterns in the errors",
      "It is off by #{num(s.metrics.mae)} on average#{r2(s)}, on #{n} example#{if n > 1, do: "s"}. Errors that " <>
        "follow the prediction or a feature are looked for from #{@enough} examples on.",
      nil
    )
  end

  defp sound(s, setup) do
    r2 = s.metrics.r2
    poor? = is_number(r2) and r2 < @poor

    finding(
      "sound",
      if(poor?, do: "info", else: "good"),
      if(poor?,
        do: "It explains little of the target, and no pattern was found in its errors",
        else: "Nothing stands out in the errors"
      ),
      "It is off by #{num(s.metrics.mae)} on average#{r2(s)}, " <>
        "#{leaning(s)}, and no pattern by what it says" <>
        "#{if setup.columns != [], do: " or by feature"} was found" <>
        "#{if s.n >= 100, do: ", nor a part of them where the error is #{num(@funnel)} times that of the others"}." <>
        if(poor?,
          do:
            " Always saying the average has a RMSE of " <>
              "#{num(Tycho.Regression.spread(setup.targets))}, and this has #{num(s.metrics.rmse)}.",
          else: ""
        ),
      if(poor?,
        do:
          "The training may have gone wrong or ended early (Health says how it went), or it may be all " <>
            "that the features say, as in what is mostly chance: compare with a simple model on the same rows."
      )
    )
  end

  # An average that is off, but by little next to the error, or in this epoch and not in the
  # ones before it, is no finding: it is told all the same.
  defp leaning(%{metrics: %{bias: bias}} = s) do
    if beyond_chance?(s),
      do: "its mean is #{num(abs(bias))} too #{if bias > 0, do: "high", else: "low"}",
      else: "neither too high nor too low"
  end

  defp r2(%{metrics: %{r2: nil}}), do: ""
  defp r2(%{metrics: %{r2: r2}}), do: " (R² #{num(Float.round(r2 * 1.0, 3))})"

  ## Helpers

  defp finding(id, level, title, detail, nil),
    do: %{id: id, level: level, title: title, detail: detail}

  defp finding(id, level, title, detail, hint),
    do: %{id: id, level: level, title: title, detail: detail, hint: hint}

  defp mean([]), do: 0.0
  defp mean(values), do: Enum.sum(values) / length(values)

  defp sign(v) when v < 0, do: -1
  defp sign(_), do: 1

  defp num(v), do: Slices.num(v)
  defp pct(v), do: "#{round(100 * v)}%"

  defp rise(times) when times >= 100, do: "#{num(times)} times it"
  defp rise(times), do: "+#{round(100 * (times - 1))}%"
end
