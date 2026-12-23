defmodule Tycho.Forecast do
  @moduledoc """
  A model that predicts what comes next in a series: how its error grows with the steps ahead,
  and whether it does better than an answer that needs no model.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      state = Tycho.Axon.model_state(trained)   # trained: what Axon.Loop.run/4 returned
      r = Tycho.Forecast.find(Axon.predict(model, state, x_test), y_test, x: x_test)

      r.metrics       # mean absolute error, RMSE, bias, and the skill against the best answer below
      r.by_step       # the mean absolute error 1 step ahead, 2 steps ahead...
      r.against       # the answers that need no model, with the error of each
      r.findings      # what stands out, in words

  `Tycho.Kino.Forecast` draws the same, live, while the model trains.

  Each row of `y` has the next values of the series (`{rows, steps}`, or `{rows}` for one step
  ahead), and the rows are **in the order of time**.

  ## Compared with what

  An error of 0.32 says nothing by itself. A series that hardly moves is predicted well by its
  last value, and one that repeats every week by what it was a week before. A model that does no
  better than that is of no use, and its chart of predicted and actual values looks right all
  the same. So the forecast is compared with:

    * **the last value** known when each forecast was made, at every step ahead;
    * **a season before**: the last value known at the same point of the season, when the series
      has one. It is found by itself: the shortest period after which the values are much
      closer than after the lengths of time around it. `:season` gives it, in steps
      (`24`, or `[24, 168]`), and `season: false` looks for none;
    * what you give with `:against`: `[agency: tensor]`, forecasts of the shape of `y`.

  The one with the smallest error is the one to beat.

  For the first two the values before each forecast are needed. They are found by themselves
  when the rows follow one another: windows that overlap have most of the series in `y`, and a
  column of `x` (`{rows, past steps}` or `{rows, past steps, columns}`) that has the past of the
  target is recognized by its values, scaled or not. Otherwise give `:past`
  (`x[[.., .., 0]]`, in the units of `y`) or `:every`.

  ## How sure

  Forecasts that start an hour apart are nearly the same forecast. Counted as so many proofs,
  they find a difference where there is none in 5 to 9 of 10 cases. The margins here are those
  of blocks of rows, from as long as the steps ahead on, doubled while six blocks are left: the
  widest margin of them counts. In simulated series with no difference, one was then claimed in 1
  to 5 of 100 with 1000 rows, and in about 10 when the errors change very slowly (a correlation
  of 0.98 from a row to the next). With fewer than six blocks nothing is claimed.

  ## Findings

    * `knows_the_future`: the last past value in `x` is one of the values to predict: the windows
      are off by one or more steps;
    * `beats`, `loses`, `even`: against the best answer that needs no model;
    * `loses_ahead`, `beats_ahead`: the steps ahead where it is the other way around;
    * `repeats_last`: the first step predicted is mostly the last value again;
    * `bias`: too much or too little on average, by 30% of the RMSE or more;
    * `drift`: the errors move from one side to the other along the time of the data;
    * `season_missed`: too much or too little always at the same point of the season;
    * `too_short`, `nothing_to_beat`: what could not be told, and why;
    * `yes_or_no`: the targets are only 0 and 1, and may be labels instead of a series.

  While it trains, the widget reports them to `Tycho.Diagnosis` from the third epoch on.

  ## Options

    * `:x`: the inputs, to find the past in (not of the widget, which has them);
    * `:past`, `:every` (the steps from one row to the next), `:season`, `:against`: see above;
    * `:times`: when the first step of each row is: a list of `DateTime`, `NaiveDateTime` or
      `Date` (the name of the step is then known: hours, days...), or of texts;
    * `:unit`: the name of a step, `"hour"`, when the times do not tell it;
    * `:samples`: how many rows are looked at, the last ones (default 4000);
    * `:inverse`: a function that undoes a transformation of the target (`&Nx.exp/1`), applied to
      everything before it is measured.
  """

  alias Tycho.Seeds

  @options ~w(x past every season against times unit samples inverse)a
  @samples 4000
  # Pairs of rows looked at to find how far apart they are, and where the past is.
  @pairs 400
  @fewest 20
  @follow 0.6
  # Of the values of a column of x that are those of y, moved: a break in the series spoils some.
  @same 0.9
  # The longest season looked for, in how much of the series, and how much closer its values are.
  @longest 1500
  @looked 6000
  @closer 0.8
  @as_good 1.05
  @blocks 6
  @bias 0.3
  @drift 0.5
  @missed 0.1

  @levels %{"critical" => 0, "warning" => 1, "info" => 2, "good" => 3}

  @doc """
  What can be said of predictions you have, for the targets `y`. See the moduledoc for the
  options. Returns `%{metrics, by_step, against, season, every, findings}`: `against` has the
  `name`, `mae` and `by_step` of each answer that needs no model, best first, over the rows that
  have all of them.
  """
  def find(predictions, y, opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Forecast.find/3")
    predictions = predictions |> Tycho.Args.tensor!("predictions") |> finite!()
    y = Tycho.Args.tensor!(y, "y")
    Tycho.Args.same_rows!(predictions, y, {"the predictions", "y"})
    {x, opts} = Keyword.pop(opts, :x)
    x = x && Tycho.Args.tensor!(x, "x")
    setup = setup!(x, y, opts)
    seen = predictions |> last(setup.n) |> observe(setup)

    %{
      metrics: Map.drop(seen.metrics, [:by_step, :bias_by_step]),
      by_step: seen.metrics.by_step,
      against: Enum.map(setup.against, &Map.take(&1, [:name, :mae, :by_step])),
      season: setup.season,
      every: setup.every,
      findings: findings(seen, setup)
    }
  end

  defp finite!(t), do: Tycho.Args.finite!(t, "the predictions")

  ## What does not change from one epoch to the next

  @doc false
  def options, do: @options

  @doc false
  def setup!(x, y, opts) do
    y = grid!(y, "y")
    rows = Nx.axis_size(y, 0)
    if x, do: Tycho.Args.same_rows!(x, y)
    n = samples!(opts[:samples], rows)
    first = rows - n
    own = y |> last(n) |> to_rows("y")
    h = Nx.axis_size(y, 1)
    x = x && last(x, n)

    given = opts[:every] && every!(opts[:every], own, h)
    every = given || overlap(own, h)
    {past, every, future} = past(opts[:past], x, own, h, every, {rows, n})

    place = place(own, past && to_rows(past, "past"), h, every)
    y = last(y, n)
    truth = y |> undo(opts[:inverse]) |> to_rows("y, after inverse:,")
    past = past && past |> undo(opts[:inverse]) |> to_rows("past, after inverse:,")

    series = series(truth, past, place, h, every)
    before = before(series, past, place)
    times = times!(opts[:times], rows, first)
    step = step(times, every)
    unit = to_string(opts[:unit] || unit(step))

    season = season(opts[:season], series, past, truth)
    against = against(truth, h, before, season, unit, given!(opts, rows, n, h))

    %{
      n: n,
      h: h,
      first: first,
      truth: truth,
      every: every,
      place: place,
      series: series,
      before: before,
      season: List.first(season),
      seasons: season,
      times: times,
      step: step,
      unit: unit,
      inverse: opts[:inverse],
      future: future,
      # How many steps before each forecast are known (all that the model sees, of its inputs).
      past: if(past, do: length(hd(past)), else: 0),
      # Rows that share some of what they predict go together.
      together: max(1, ceil(h / (every || h)))
    }
    |> Map.merge(against)
  end

  defp samples!(nil, rows), do: min(rows, @samples)
  defp samples!(all, rows) when all in [:all, :infinity], do: rows
  defp samples!(n, rows) when is_integer(n) and n > 0, do: min(n, rows)

  defp samples!(other, _rows),
    do:
      raise(
        ArgumentError,
        "samples: must be a number of rows, or :all, got: #{inspect(other)}"
      )

  # {rows, steps}: one step ahead may come without its axis, and one series with one of 1.
  defp grid!(t, what) do
    t = Nx.as_type(t, :f32)

    case Nx.shape(t) do
      {n} when n > 0 ->
        Nx.new_axis(t, 1)

      {n, _} when n > 0 ->
        t

      {n, _, 1} when n > 0 ->
        Nx.squeeze(t, axes: [2])

      shape ->
        raise ArgumentError,
              "Tycho.Forecast takes the next values of one series, {rows, steps}, and #{what} " <>
                "has shape #{inspect(shape)}" <>
                if(tuple_size(shape) == 3,
                  do: ": give one series at a time (#{what}[[.., .., 0]])",
                  else: ""
                )
    end
  end

  defp last(t, n), do: Nx.slice_along_axis(t, Nx.axis_size(t, 0) - n, n, axis: 0)

  defp to_rows(t, what) do
    width = Nx.axis_size(t, 1)
    flat = Nx.to_flat_list(t)

    if bad = Enum.find(flat, &(not is_number(&1))),
      do: raise(ArgumentError, "#{what} must be finite numbers, got: #{inspect(bad)}")

    Enum.chunk_every(flat, width)
  end

  # Each step by itself: an inverse may be of the rows (what was taken from each).
  defp undo(t, nil), do: t

  defp undo(t, fun) when is_function(fun, 1) do
    columns =
      for j <- 0..(Nx.axis_size(t, 1) - 1) do
        column = t[[.., j]]
        out = fun.(column)

        unless is_struct(out, Nx.Tensor) and Nx.shape(out) == Nx.shape(column),
          do:
            raise(
              ArgumentError,
              "inverse: must give back a value for each value it is given, got: " <>
                inspect(out, limit: 5)
            )

        Nx.as_type(out, :f32)
      end

    Nx.stack(columns, axis: 1)
  end

  defp undo(_t, other),
    do:
      raise(
        ArgumentError,
        "inverse: must be a function of one tensor, such as &Nx.exp/1, got: #{inspect(other)}"
      )

  ## How far apart the rows are

  # The steps from a row to the next: windows that overlap have the same values, moved.
  defp overlap(_rows, 1), do: nil

  defp overlap(rows, h) do
    pairs = pairs(rows)

    if length(pairs) >= @fewest do
      {share, _, e} =
        for(e <- 1..(h - 1), do: {follow_share(pairs, e), -e, e}) |> Enum.max()

      if share >= @follow, do: e
    end
  end

  defp pairs(rows) do
    all = Enum.zip(rows, tl(rows))
    n = length(all)
    if n <= @pairs, do: all, else: Enum.take_every(all, ceil(n / @pairs))
  end

  defp follow_share(pairs, e),
    do: Enum.count(pairs, fn {a, b} -> follows?(a, b, e) end) / length(pairs)

  defp follows?(a, b, e),
    do: a |> Enum.drop(e) |> Enum.zip(b) |> Enum.all?(fn {u, v} -> u == v end)

  defp every!(e, rows, h) when is_integer(e) and e > 0 do
    pairs = pairs(rows)

    if e < h and pairs != [] and follow_share(pairs, e) < 0.5 do
      other = overlap(rows, h)

      raise ArgumentError,
            "every: #{e} does not fit y: what a row has from its step #{e + 1} on is not what " <>
              "the next row starts with" <>
              if(other, do: " (it is with every: #{other})", else: "")
    end

    e
  end

  defp every!(other, _rows, _h),
    do: raise(ArgumentError, "every: must be a number of steps, got: #{inspect(other)}")

  # Where each row starts: {part, step}. A row that does not follow the one before it (days
  # left out, another series) starts a part.
  defp place(_rows, _past, _h, nil), do: nil

  defp place(rows, past, h, every) do
    # Of rows that do not overlap, it is the past of the next that has the first value of one.
    b = if past, do: length(hd(past)), else: 0
    near = rows |> Enum.map(&hd/1) |> tolerance()

    follows? = fn {a, _}, {b_row, b_past} ->
      cond do
        every < h -> follows?(a, b_row, every)
        every <= b -> abs(Enum.at(b_past, b - every) - hd(a)) <= near
        true -> true
      end
    end

    [first | rest] = Enum.zip(rows, past || rows)

    {places, _} =
      Enum.map_reduce(rest, {first, 0, 0}, fn row, {previous, part, at} ->
        {part, at} = if follows?.(previous, row), do: {part, at + every}, else: {part + 1, 0}
        {{part, at}, {row, part, at}}
      end)

    [{0, 0} | places]
  end

  ## The past of the target

  # {the past of each row or nil, every, the step of y that x already has or nil}
  defp past(nil, nil, _own, _h, every, _), do: {nil, every, nil}

  defp past(nil, x, own, h, every, _) do
    with [_ | _] = columns <- columns(x), true <- length(own) > @fewest do
      future = Enum.find_value(columns, &future(&1, own, h))

      case future == nil && Enum.find_value(columns, &its_past(&1, own, h, every)) do
        {past, every} -> {past, every, nil}
        _ -> {nil, every, future}
      end
    else
      _ -> {nil, every, nil}
    end
  end

  defp past(given, _x, _own, _h, every, {rows, n}) do
    past = grid!(Tycho.Args.tensor!(given, "past"), "past")

    if Nx.axis_size(past, 0) != rows,
      do:
        raise(
          ArgumentError,
          "past: needs one row for each of y: got #{Nx.axis_size(past, 0)} and #{rows}"
        )

    {last(past, n), every, nil}
  end

  # What may be the past of a series: {rows, steps}, or each column of {rows, steps, columns}.
  defp columns(x) do
    case Nx.shape(x) do
      {_, b} when b > 0 ->
        [Nx.as_type(x, :f32)]

      {_, b, f} when b > 0 and f <= 200 ->
        for j <- 0..(f - 1), do: Nx.as_type(x[[.., .., j]], :f32)

      _ ->
        []
    end
  end

  # The step of y that the last value of x is (scaled or not): it should be from before all.
  defp future(column, own, h) do
    inputs = column[[.., -1]] |> Nx.to_flat_list()
    own = Enum.zip(inputs, own) |> Enum.filter(&is_number(elem(&1, 0)))

    Enum.find(0..(h - 1), fn j ->
      ys = Enum.map(own, fn {_, y} -> Enum.at(y, j) end)
      moves?(ys) and same_series(Enum.map(own, &elem(&1, 0)), ys) != nil
    end)
  end

  # Of a series that hardly ever changes, each value is also the one before it.
  defp moves?(ys),
    do: Enum.count(Enum.zip(ys, tl(ys)), fn {a, b} -> a != b end) >= 0.2 * length(ys)

  # x of a row has, `every` steps later, what y of the row before it had.
  defp its_past(column, own, h, every) do
    b = Nx.axis_size(column, 1)
    n = length(own)
    tries = if every, do: [every], else: Enum.to_list(1..min(b, 400))
    # The first value predicted, looked for among the past ones of the next row.
    firsts = own |> Enum.take(n - 1) |> Enum.map(&hd/1)

    Enum.find_value(tries, fn e ->
      if e <= b do
        later = column[[1..-1//1, b - e]] |> Nx.to_flat_list()

        with true <- moves?(firsts),
             {slope, base} <- same_series(later, firsts),
             # As far as the next row reaches: the same scale at another step of y.
             true <- h == 1 or e == 1 or every != nil or second?(column, own, e, {slope, base}) do
          {Nx.add(Nx.multiply(column, slope), base), e}
        else
          _ -> nil
        end
      end
    end)
  end

  defp second?(column, own, e, {slope, base}) do
    later = column[[1..-1//1, Nx.axis_size(column, 1) - e + 1]] |> Nx.to_flat_list()
    ys = Enum.map(own, &Enum.at(&1, 1))
    near = tolerance(ys)
    pairs = Enum.zip(later, ys)
    Enum.count(pairs, fn {u, v} -> close?(u, v, slope, base, near) end) >= @follow * length(pairs)
  end

  # {slope, base} when v = slope * u + base for nearly all the pairs, or nil. The line is that
  # of a few pairs far apart in value; breaks in the series spoil some, so several are tried.
  defp same_series(us, vs) do
    pairs = us |> Enum.zip(vs) |> Enum.filter(fn {u, _} -> is_number(u) end)
    near = tolerance(vs)
    size = max(8, div(length(pairs), 5))

    if length(pairs) >= @fewest and near > 0 do
      pairs
      |> Enum.chunk_every(size, size, :discard)
      |> Enum.find_value(fn some ->
        {{u0, v0}, {u1, v1}} = Enum.min_max_by(some, &elem(&1, 0))

        if u1 > u0 do
          slope = (v1 - v0) / (u1 - u0)
          base = v0 - slope * u0
          hit = Enum.count(pairs, fn {u, v} -> close?(u, v, slope, base, near) end)
          if slope > 0 and hit >= @same * length(pairs), do: {slope, base}
        end
      end)
    end
  end

  defp close?(u, v, slope, base, near), do: is_number(u) and abs(slope * u + base - v) <= near

  defp tolerance(vs), do: 1.0e-3 * Tycho.Regression.spread(vs)

  ## The series, and what was known before each forecast

  defp series(_truth, _past, nil, _h, _every), do: nil

  defp series(truth, past, place, _h, _every) do
    starts =
      if past, do: past |> Enum.zip(place) |> Enum.filter(&match?({_, {_, 0}}, &1)), else: []

    known =
      for {values, {part, 0}} <- starts,
          b = length(values),
          {v, k} <- Enum.with_index(values),
          into: %{},
          do: {{part, k - b}, v}

    for {row, {part, at}} <- Enum.zip(truth, place),
        {v, j} <- Enum.with_index(row),
        into: known,
        do: {{part, at + j}, v}
  end

  # fn row, k -> the value k steps before the first one it predicts, or nil end
  defp before(series, past, place) do
    past = past && past |> Enum.map(&(&1 |> Enum.reverse() |> List.to_tuple())) |> List.to_tuple()
    place = place && List.to_tuple(place)

    fn i, k ->
      cond do
        past && k <= tuple_size(elem(past, i)) ->
          elem(elem(past, i), k - 1)

        series ->
          {part, at} = elem(place, i)
          series[{part, at - k}]

        true ->
          nil
      end
    end
  end

  ## The season

  defp season(false, _series, _past, _truth), do: []

  defp season(given, series, past, truth) when given in [nil, :auto] do
    case stretches(series, past, truth) do
      [] -> []
      stretches -> stretches |> found_season() |> List.wrap()
    end
  end

  defp season(given, _series, _past, _truth) do
    given = List.wrap(given)

    unless given != [] and Enum.all?(given, &(is_integer(&1) and &1 > 1)),
      do:
        raise(
          ArgumentError,
          "season: must be a number of steps above 1 (24 for a day of hours), a list of " <>
            "them, or false, got: #{inspect(given)}"
        )

    given
  end

  # Values one after the other: the longest part of the series or, without it, a few rows each
  # with its past.
  defp stretches(nil, nil, _truth), do: []

  defp stretches(nil, past, truth) do
    rows = Enum.zip_with(past, truth, &(&1 ++ &2))
    for i <- Tycho.Args.evenly(length(rows), 40), do: Enum.at(rows, i)
  end

  defp stretches(series, _past, _truth) do
    {_, part} =
      series
      |> Enum.group_by(fn {{part, _}, _} -> part end, fn {{_, at}, v} -> {at, v} end)
      |> Enum.max_by(fn {_, values} -> length(values) end)

    # (Rows further apart than they are long leave holes: the longest run without one.)
    part
    |> Enum.sort()
    |> Enum.chunk_while([], &run/2, fn acc -> {:cont, acc, []} end)
    |> Enum.max_by(&length/1)
    |> Enum.take(@looked)
    |> Enum.reverse()
    |> Enum.map(&elem(&1, 1))
    |> List.wrap()
    |> then(&[&1])
  end

  defp run({at, _} = v, [{before, _} | _] = acc) when at != before + 1, do: {:cont, acc, [v]}
  defp run(v, acc), do: {:cont, [v | acc]}

  @doc false
  # The shortest period after which the values are nearly as close as after any other, of those
  # after which they are much closer than after the lags around it; nil without one.
  # (That is asked of its multiples too: by one period alone, chance picks 25 or 48 in place of
  # 24 half of the times.)
  def found_season(stretches) do
    t = stretches |> hd() |> length()
    longest = min(div(t, 2), @longest)

    if longest >= 6 do
      tuples = Enum.map(stretches, &(&1 |> level() |> List.to_tuple()))
      apart = Enum.map(1..longest, &apart(tuples, &1))
      # What the lags up to each add to, for the mean of any stretch of them.
      sums = List.to_tuple([0.0 | Enum.scan(apart, &(&1 + &2))])
      apart = List.to_tuple(apart)
      closer = for m <- 1..div(2 * longest, 3), do: closer(apart, sums, m, longest)

      dips =
        for {[a, b, c], m} <- closer |> Enum.chunk_every(3, 1, :discard) |> Enum.with_index(2),
            b < @closer and b < a and b <= c,
            do: {m, elem(apart, m - 1)}

      if dips != [] do
        {_, best} = Enum.min_by(dips, &elem(&1, 1))
        # The least of many is low by chance, by an amount that goes with 1 / sqrt(how many).
        near = best * (@as_good + 2.5 / :math.sqrt(t * length(stretches)))
        {m, _} = Enum.find(dips, fn {_, v} -> v <= near end)
        m
      end
    end
  end

  # Less the line through it: a series that grows is farther apart at each turn.
  defp level(values) do
    middle = (length(values) - 1) / 2
    mean = mean(values)
    at = Enum.with_index(values, fn v, i -> {i - middle, v} end)
    slope = Enum.sum(for {i, v} <- at, do: i * (v - mean)) / Enum.sum(for {i, _} <- at, do: i * i)
    for {i, v} <- at, do: v - slope * i
  end

  # How close the values are at m and its multiples, against the lags of one period around each.
  defp closer(apart, sums, m, longest) do
    half = div(m, 2)

    m
    |> Stream.iterate(&(&1 + m))
    |> Enum.take_while(&(&1 + half <= longest))
    |> Enum.take(10)
    |> Enum.map(fn lag ->
      around = (elem(sums, lag + half) - elem(sums, lag - half - 1)) / (2 * half + 1)
      if around > 0, do: elem(apart, lag - 1) / around, else: 1.0
    end)
    |> mean()
  end

  defp apart(tuples, lag) do
    {sum, count} =
      Enum.reduce(tuples, {0.0, 0}, fn z, acc ->
        Enum.reduce(lag..(tuple_size(z) - 1)//1, acc, fn i, {s, c} ->
          {s + abs(elem(z, i) - elem(z, i - lag)), c + 1}
        end)
      end)

    if count > 0, do: sum / count, else: 0.0
  end

  ## The answers that need no model

  defp given!(opts, rows, n, h) do
    given = opts[:against] || []

    unless is_map(given) or (is_list(given) and Enum.all?(given, &match?({_, _}, &1))),
      do:
        raise(
          ArgumentError,
          "against: must be forecasts by name, such as [agency: tensor], got: " <>
            inspect(given, limit: 5)
        )

    for {name, values} <- given do
      t = grid!(Tycho.Args.tensor!(values, "against: #{name}"), "against: #{name}")

      if Nx.shape(t) != {rows, h},
        do:
          raise(
            ArgumentError,
            "against: #{name} must have the shape of y, #{inspect({rows, h})}, got: " <>
              inspect(Nx.shape(t))
          )

      {to_string(name), t |> last(n) |> undo(opts[:inverse]) |> to_rows("against: #{name}")}
    end
  end

  # %{against: [%{name, rows, mae, by_step}] (best first), common: the rows that have all}
  defp against(truth, h, before, season, unit, given) do
    n = length(truth)

    known = fn back ->
      for i <- 0..(n - 1) do
        row = for j <- 0..(h - 1), do: before.(i, back.(j))
        if Enum.all?(row, &is_number/1), do: row
      end
    end

    # The same point of the season, the last time it was known.
    seasonal =
      for m <- season,
          do: {"the value #{m} #{unit}s before", known.(fn j -> (div(j, m) + 1) * m - j end)}

    simple = [{"the last value", known.(fn _ -> 1 end)} | seasonal]
    own = Enum.map(simple, &elem(&1, 0))

    all =
      simple
      |> Enum.filter(fn {_, rows} -> Enum.count(rows, & &1) >= max(1, n / 2) end)
      |> Kernel.++(given)

    common =
      all
      |> Enum.map(&elem(&1, 1))
      |> Enum.zip_with(fn rows -> Enum.all?(rows) end)
      |> then(&if(all == [], do: List.duplicate(true, n), else: &1))

    against =
      all
      |> Enum.map(fn {name, rows} ->
        errors = keep(Enum.zip_with(rows, truth, &(&1 && apart_by(&1, &2))), common)
        by_step = mean_by_step(errors)

        %{
          name: name,
          said: if(name in own, do: "repeating " <> name, else: name),
          rows: rows,
          errors: errors,
          mae: mean(by_step),
          by_step: by_step
        }
      end)
      |> Enum.sort_by(& &1.mae)

    %{against: against, common: common}
  end

  defp keep(rows, common), do: for({row, true} <- Enum.zip(rows, common), do: row)

  defp apart_by(a, b), do: Enum.zip_with(a, b, &abs(&1 - &2))

  defp mean_by_step(rows) do
    n = length(rows)
    rows |> Enum.zip_with(& &1) |> Enum.map(&(Enum.sum(&1) / n))
  end

  defp mean([]), do: nil
  defp mean(xs), do: Enum.sum(xs) / length(xs)

  ## The time

  defp times!(nil, _rows, _first), do: nil

  defp times!(given, rows, first) do
    given = if is_struct(given, Nx.Tensor), do: Nx.to_flat_list(given), else: Enum.to_list(given)

    if length(given) != rows,
      do:
        raise(
          ArgumentError,
          "times: needs one for each row of y (when its first step is): got #{length(given)} " <>
            "and #{rows}"
        )

    given |> Enum.drop(first) |> Enum.map(&time/1)
  end

  defp time(%Date{} = d), do: {:date, d}
  defp time(%DateTime{} = t), do: {:time, DateTime.to_naive(t)}
  defp time(%NaiveDateTime{} = t), do: {:time, t}
  defp time(other), do: {:text, to_string(other)}

  # The seconds of a step, from the times of rows that follow one another: the middle one.
  defp step(nil, _every), do: nil
  defp step(_times, nil), do: nil

  defp step(times, every) do
    gaps =
      for {{k, a}, {k, b}} when k in [:date, :time] <- Enum.zip(times, tl(times)) do
        if k == :date, do: Date.diff(b, a) * 86_400, else: NaiveDateTime.diff(b, a)
      end

    case gaps |> Enum.sort() |> Enum.at(div(length(gaps), 2)) do
      gap when is_integer(gap) and gap > 0 and rem(gap, every) == 0 -> div(gap, every)
      _ -> nil
    end
  end

  defp unit(3600), do: "hour"
  defp unit(86_400), do: "day"
  defp unit(604_800), do: "week"
  defp unit(60), do: "minute"
  defp unit(1), do: "second"
  defp unit(_), do: "step"

  defp label({:date, d}), do: Date.to_iso8601(d)

  defp label({:time, t}) do
    text = t |> NaiveDateTime.truncate(:second) |> NaiveDateTime.to_string()
    String.replace_suffix(text, ":00", "")
  end

  @doc false
  # For the charts: when the first step of each row is, in milliseconds (or as it was given),
  # and how long a step is.
  def clock(%{times: nil}), do: nil

  def clock(%{times: [{kind, _} | _] = times, step: step}) do
    at =
      for time <- times do
        case time do
          {:text, text} -> text
          {:date, d} -> d |> DateTime.new!(~T[00:00:00]) |> DateTime.to_unix(:millisecond)
          {:time, t} -> t |> DateTime.from_naive!("Etc/UTC") |> DateTime.to_unix(:millisecond)
        end
      end

    %{kind: kind, at: at, step: step && step * 1000}
  end

  @doc false
  # Where each row starts along one line, with room between the parts that do not go on into
  # each other, and the part it is of.
  def along(%{place: nil, n: n}), do: Enum.map(0..(n - 1), &[&1, 0])

  def along(%{place: place, h: h}) do
    ends = Enum.reduce(place, %{}, fn {part, at}, acc -> Map.put(acc, part, at) end)

    starts =
      0..map_size(ends)
      |> Enum.scan({0, 0}, fn part, {_, next} -> {next, next + Map.get(ends, part, 0) + 2 * h} end)
      |> Enum.with_index()
      |> Map.new(fn {{start, _}, part} -> {part, start} end)

    for {part, at} <- place, do: [starts[part] + at, part]
  end

  ## One epoch

  @doc false
  # What the model answers for the rows followed: %{predictions: rows, metrics: %{...}}.
  def observe(output, %{h: h, inverse: inverse} = setup) do
    out = output |> grid!("the model's output")

    if Nx.axis_size(out, 1) != h,
      do:
        raise(
          ArgumentError,
          "y has #{h} step#{if h == 1, do: "", else: "s"} a row, and the model's output " <>
            "#{Nx.axis_size(out, 1)}"
        )

    rows = out |> undo(inverse) |> Nx.to_flat_list() |> Enum.chunk_every(h)
    %{predictions: rows, metrics: metrics(rows, setup)}
  end

  defp metrics(rows, setup) do
    if Enum.all?(rows, fn row -> Enum.all?(row, &is_number/1) end) do
      residuals = Enum.zip_with(rows, setup.truth, fn p, y -> Enum.zip_with(p, y, &(&1 - &2)) end)
      count = setup.n * setup.h
      by_step = residuals |> Enum.map(fn r -> Enum.map(r, &abs/1) end) |> mean_by_step()
      squares = residuals |> Enum.map(fn r -> Enum.sum(Enum.map(r, &(&1 * &1))) end) |> Enum.sum()
      bias = mean_by_step(residuals)

      %{
        mae: mean(by_step),
        rmse: :math.sqrt(squares / count),
        bias: mean(bias),
        by_step: by_step,
        bias_by_step: bias,
        skill: skill(residuals, setup)
      }
    else
      %{mae: nil, rmse: nil, bias: nil, by_step: nil, bias_by_step: nil, skill: nil}
    end
  end

  # How much of the error of the best answer without a model is gone: 0 is as good as it.
  defp skill(_residuals, %{against: []}), do: nil
  defp skill(_residuals, %{against: [%{mae: best} | _]}) when best in [nil, 0.0], do: nil

  defp skill(residuals, %{against: [%{mae: best} | _], common: common}) do
    own = for({r, true} <- Enum.zip(residuals, common), do: mean(Enum.map(r, &abs/1)))
    1 - mean(own) / best
  end

  @doc false
  # To the diagnosis of the run. In the first epochs every model is off: not a finding yet.
  def report(epochs, epoch, findings, run, key) do
    if epochs >= 3,
      do: Tycho.Diagnosis.report(:forecast, findings.(), run: run, epoch: epoch, key: key)

    :ok
  end

  ## In words

  @doc false
  def findings(%{metrics: %{mae: nil}}, _setup), do: []

  def findings(%{predictions: rows, metrics: m}, setup) do
    residuals = Enum.zip_with(rows, setup.truth, fn p, y -> Enum.zip_with(p, y, &(&1 - &2)) end)

    [
      labels(setup),
      future(setup),
      compared(residuals, setup),
      repeats(rows, setup),
      sided(residuals, m, setup),
      drift(residuals, m, setup),
      # (A week has the days in it: the longest one that is seen enough times.)
      setup.seasons |> Enum.sort(:desc) |> Enum.find_value(&missed(residuals, &1, setup))
    ]
    |> List.flatten()
    |> Enum.reject(&is_nil/1)
    |> Enum.sort_by(&@levels[&1.level])
  end

  # (A series of 0 and 1, as whether it rains each hour, is one too.)
  defp labels(%{truth: truth}) do
    if Enum.all?(truth, fn row -> Enum.all?(row, &(&1 in [0, 1, 0.0, 1.0])) end),
      do: %{
        id: "yes_or_no",
        level: "info",
        title: "The targets are only 0 and 1",
        detail:
          "The columns of y are read here as the next steps of one series. If they are " <>
            "different labels of a row, nothing said here is of them.",
        hint:
          "Labels are looked at one at a time: Tycho.Threshold and Tycho.Calibration, with " <>
            "y[[.., 0]] and that column of the model, Axon.nx(model, & &1[[.., 0..0]])."
      }
  end

  defp future(%{future: nil}), do: nil

  defp future(%{future: j, unit: unit}) do
    %{
      id: "knows_the_future",
      level: "critical",
      title: "The inputs have the answer",
      detail:
        "The last past value in x is the one #{ahead(j + 1, unit)}, which is to be predicted: " <>
          "the windows of x end #{count(j + 1, unit)} too late.",
      hint:
        "The past of a row has to end where its forecast starts: x up to step t, y from t + 1 on. " <>
          "Used on new data, the model will not have that value."
    }
  end

  defp compared(_residuals, %{against: []} = setup) do
    %{
      id: "nothing_to_beat",
      level: "info",
      title: "Nothing to compare it with",
      detail:
        if(setup.every,
          do: "The values before each forecast are not known.",
          else:
            "The rows of y were not seen to follow one another, and no column of x has the past " <>
              "of the target."
        ) <> " An error says little until an answer that needs no model has one too.",
      hint:
        "Give the values before each forecast (past: x[[.., .., 0]], in the units of y) or, for " <>
          "rows in the order of time, the steps from one to the next (every: 1)."
    }
  end

  defp compared(residuals, %{against: [best | _]} = setup) do
    own = residuals |> keep(setup.common) |> Enum.map(fn r -> Enum.map(r, &abs/1) end)
    diffs = Enum.zip_with(own, best.errors, fn a, b -> Enum.zip_with(a, b, &(&1 - &2)) end)
    all = Enum.map(diffs, &mean/1)
    {mine, diff} = {own |> mean_by_step() |> mean(), mean(all)}
    margin = margin(all, setup.together, 0.05)

    said =
      "Its mean absolute error is #{num(mine)}, and that of #{best.said} " <>
        "#{num(best.mae)}"

    if margin == nil do
      %{
        id: "too_short",
        level: "info",
        title: "Too short to tell it from #{best.said}",
        detail:
          said <>
            ". #{length(all)} forecasts that share what they predict are fewer than six that " <>
            "do not: too few to say which does better.",
        hint: "Validate on a longer stretch of the series."
      }
    else
      interval =
        "(95% interval of the difference: #{num(diff - margin)} to #{num(diff + margin)})"

      main =
        cond do
          diff + margin < 0 ->
            %{
              id: "beats",
              level: "good",
              title: "Better than #{best.said}",
              detail: "#{said}: #{percent(-diff / best.mae)} less #{interval}."
            }

          diff - margin > 0 ->
            %{
              id: "loses",
              level: "warning",
              title: "#{upper(best.said)} does better",
              detail: "#{said} #{interval}.",
              hint:
                "Give the model that value as an input, or have it predict the difference from " <>
                  "it; then more training, or a longer past."
            }

          true ->
            %{
              id: "even",
              level: if(diff >= 0, do: "warning", else: "info"),
              title: "Not clearly better than #{best.said}",
              detail: "#{said}. Chance alone could make that difference #{interval}.",
              hint:
                "Give the model that value as an input, or have it predict the difference from " <>
                  "it. A longer stretch to validate on would tell smaller differences."
            }
        end

      [main | by_steps(diffs, main.id, best, setup)]
    end
  end

  # The steps ahead where it is the other way around, each more than all of them tried together
  # would give by chance.
  defp by_steps(_diffs, _main, _best, %{h: 1}), do: []

  defp by_steps(diffs, main, best, setup) do
    clear =
      diffs
      |> Enum.zip_with(& &1)
      |> Enum.with_index(1)
      |> Enum.map(fn {ds, step} ->
        margin = margin(ds, setup.together, 0.05 / setup.h)
        d = mean(ds)
        {step, if(margin && abs(d) > margin, do: if(d > 0, do: :worse, else: :better))}
      end)

    worse = for {step, :worse} <- clear, do: step
    better = for {step, :better} <- clear, do: step
    all = Enum.zip(1..setup.h, diffs |> mean_by_step())

    [
      if worse != [] and main != "loses" do
        %{
          id: "loses_ahead",
          level: "warning",
          title: "#{upper(best.said)} does better #{steps(worse, setup)}",
          detail: "There #{gap(all, worse, best)}.",
          hint: "For those steps, use it in place of the model, or give the model that value."
        }
      end,
      if better != [] and main != "beats" do
        %{
          id: "beats_ahead",
          level: "info",
          title: "Better than #{best.said} #{steps(better, setup)}",
          detail: "There #{gap(all, better, best)}."
        }
      end
    ]
  end

  defp gap(all, steps, best) do
    d = mean(for {step, d} <- all, step in steps, do: d)
    b = mean(for {e, step} <- Enum.with_index(best.by_step, 1), step in steps, do: e)
    "its mean absolute error is #{num(b + d)} against #{num(b)}"
  end

  # "1 to 3 and 7 hours ahead"
  defp steps(steps, %{unit: unit}) do
    parts =
      steps
      |> Enum.chunk_while(
        [],
        fn
          s, [p | _] = acc when s == p + 1 -> {:cont, [s | acc]}
          s, [] -> {:cont, [s]}
          s, acc -> {:cont, acc, [s]}
        end,
        &{:cont, &1, []}
      )
      |> Enum.map(fn run ->
        case {List.last(run), hd(run)} do
          {a, a} -> "#{a}"
          {a, b} when b == a + 1 -> "#{a} and #{b}"
          {a, b} -> "#{a} to #{b}"
        end
      end)

    text =
      case parts do
        [one] -> one
        many when length(many) > 4 -> "#{length(steps)} of the"
        many -> Enum.join(Enum.drop(many, -1), ", ") <> ", " <> List.last(many)
      end

    "#{text} #{unit}#{if steps == [1], do: "", else: "s"} ahead"
  end

  # The classic: a chart of predicted and actual that looks right, one step late.
  defp repeats(rows, setup) do
    known =
      for {[p | _], [y | _], i} <- Enum.zip([rows, setup.truth, 0..(setup.n - 1)]),
          last = setup.before.(i, 1),
          do: {p, y, last}

    if length(known) >= max(@fewest, setup.n / 2) do
      moved = mean(for {p, _, last} <- known, do: abs(p - last))
      moves = mean(for {_, y, last} <- known, do: abs(y - last))
      diffs = for {p, y, last} <- known, do: abs(p - y) - abs(last - y)
      margin = margin(diffs, setup.together, 0.05)

      if (moves > 0 and moved < 0.5 * moves and margin) && mean(diffs) + margin >= 0 do
        %{
          id: "repeats_last",
          level: "warning",
          title: "It mostly repeats the last value",
          detail:
            "#{String.capitalize(ahead(1, setup.unit))} the series moves by #{num(moves)} on " <>
              "average, and the prediction by #{num(moved)} from the last value known, with no " <>
              "less error than that value has. Drawn over the actual values it looks right, one " <>
              "#{setup.unit} late.",
          hint:
            "Have it predict the change from the last value, and see whether there is anything " <>
              "in the inputs that tells it."
        }
      end
    end
  end

  defp sided(residuals, m, setup) do
    all = Enum.map(residuals, &mean/1)
    margin = margin(all, setup.together, 0.05)

    if margin != nil and abs(m.bias) > margin and abs(m.bias) >= @bias * m.rmse do
      much = if m.bias > 0, do: "much", else: "little"

      %{
        id: "bias",
        level: "warning",
        title: "It says too #{much} on average",
        detail:
          "By #{num(abs(m.bias))}, with a typical error (RMSE) of #{num(m.rmse)}: " <>
            "#{setup.n} forecasts.",
        hint:
          "The series may be at another level than where it was trained: train on more recent " <>
            "values, or on the difference from the last one."
      }
    end
  end

  # The mean error of a stretch against when it is: a line through the means of the blocks.
  defp drift(residuals, m, setup) do
    all = Enum.map(residuals, &mean/1)

    lines =
      for size <- sizes(setup.n, setup.together), do: all |> blocks(size) |> line()

    with [_ | _] <- lines,
         # (From the first block to the last, by the shortest ones.)
         %{change: change, from: from, to: to} = hd(lines),
         true <- abs(change) >= @drift * m.rmse,
         true <- Enum.all?(lines, & &1.sure?) do
      %{
        id: "drift",
        level: "warning",
        title: "The errors drift with time",
        detail:
          "On average it is off by #{num(from)} at the start of these forecasts and by " <>
            "#{num(to)} at the end (above 0, too much), with a typical error (RMSE) of #{num(m.rmse)}.",
        hint:
          "The series is moving away from what the model was trained on: train it again on " <>
            "recent values from time to time, or on the difference from the last value."
      }
    else
      _ -> nil
    end
  end

  defp line(means) do
    k = length(means)
    xs = Enum.map(0..(k - 1), &(&1 - (k - 1) / 2))
    sxx = Enum.sum(Enum.map(xs, &(&1 * &1)))
    mean = mean(means)
    slope = Enum.sum(Enum.zip_with(xs, means, &(&1 * &2))) / sxx
    rest = Enum.zip_with(xs, means, &(&2 - mean - slope * &1))
    se = :math.sqrt(Enum.sum(Enum.map(rest, &(&1 * &1))) / (k - 2) / sxx)

    %{
      change: slope * (k - 1),
      from: mean + slope * hd(xs),
      to: mean - slope * hd(xs),
      sure?: abs(slope) > Seeds.t_quantile(0.975, k - 2) * se
    }
  end

  # The errors at each point of the season, each turn of it less its own mean.
  defp missed(_residuals, _m, %{place: nil}), do: nil

  defp missed(residuals, m, setup) do
    at =
      for {row, {part, start}} <- Enum.zip(residuals, setup.place),
          {r, j} <- Enum.with_index(row),
          do: {{part, div(start + j, m)}, rem(start + j, m), r}

    turns =
      at
      |> Enum.group_by(&elem(&1, 0), fn {_, p, r} -> {p, r} end)
      |> Enum.sort()
      |> Enum.map(fn {_, seen} ->
        points =
          seen
          |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
          |> Map.new(fn {p, rs} -> {p, mean(rs)} end)

        centre = mean(Map.values(points))
        if map_size(points) >= 0.9 * m, do: Map.new(points, fn {p, v} -> {p, v - centre} end)
      end)
      |> Enum.reject(&is_nil/1)

    total = mean(for {_, _, r} <- at, do: r * r)

    if length(turns) >= @blocks and total > 0 do
      points =
        for p <- 0..(m - 1),
            values = for(t <- turns, v = t[p], do: v),
            margin = margin(values, 1, 0.05 / m),
            do: {p, mean(values), margin, by_chance(values)}

      share = mean([0.0 | Enum.map(points, fn {_, v, _, chance} -> v * v - chance end)]) / total
      sure = Enum.filter(points, fn {_, v, margin, _} -> abs(v) > margin end)

      if share >= @missed and sure != [] do
        {p, v, _, _} = Enum.max_by(sure, fn {_, v, _, _} -> abs(v) end)

        %{
          id: "season_missed",
          level: "warning",
          title: "It errs the same way every #{count(m, setup.unit)}",
          detail:
            "#{point(p, %{setup | season: m})} it says #{num(abs(v))} too #{if v > 0, do: "much", else: "little"}, " <>
              "besides its error in general, on average over #{length(turns)} times. What repeats " <>
              "like this is #{percent(share)} of its squared error.",
          hint:
            "Tell the model where in the season each step is (the hour, the day of the week)" <>
              if(setup.past < m,
                do: ", or give it a past of at least #{count(m, setup.unit)}.",
                else: "."
              )
        }
      end
    end
  end

  # The square of a mean of nothing but chance.
  defp by_chance(values) do
    k = length(values)
    m = mean(values)
    Enum.sum(Enum.map(values, &((&1 - m) ** 2))) / (k - 1) / k
  end

  # What the point of the season is called: the time of day or of the week when it is one.
  defp point(p, %{season: m, step: step, times: [{kind, first} | _]})
       when is_integer(step) and kind in [:date, :time] do
    first = if kind == :date, do: NaiveDateTime.new!(first, ~T[00:00:00]), else: first
    t = NaiveDateTime.add(first, p * step)

    day =
      Enum.at(
        ~w(Mondays Tuesdays Wednesdays Thursdays Fridays Saturdays Sundays),
        Date.day_of_week(t) - 1
      )

    hour = Calendar.strftime(t, "%H:%M")

    case {m * step, step >= 86_400} do
      {86_400, _} ->
        "At #{hour}"

      {604_800, true} ->
        "On #{day}"

      {604_800, false} ->
        "On #{day} at #{hour}"

      _ ->
        "At points such as #{label({kind, if(kind == :date, do: NaiveDateTime.to_date(t), else: t)})}"
    end
  end

  defp point(p, %{season: m, unit: unit}),
    do: "At #{unit} #{p + 1} of each #{m} (counted from the first one predicted)"

  ## More than chance

  @doc false
  # The margin of a mean (`level` in all, both sides) of values one after the other, of which
  # `together` in a row are of the same: the widest of blocks of that many rows, of twice as
  # many... while six are left. nil with fewer. Leaving out how slowly the values change finds a
  # difference where there is none in most cases.
  def margin(values, together, level) do
    case sizes(length(values), together) do
      [] ->
        nil

      sizes ->
        sizes
        |> Enum.map(fn size ->
          means = blocks(values, size)
          k = length(means)
          m = mean(means)
          var = Enum.sum(Enum.map(means, &((&1 - m) ** 2))) / (k - 1)
          quantile(level, k - 1) * :math.sqrt(var / k)
        end)
        |> Enum.max()
    end
  end

  defp sizes(n, together) do
    together |> Stream.iterate(&(&1 * 2)) |> Enum.take_while(&(div(n, &1) >= @blocks))
  end

  # The means of blocks of about `size` values, none left out.
  defp blocks(values, size) do
    n = length(values)
    k = div(n, size)

    {means, []} =
      Enum.map_reduce(1..k, values, fn b, rest ->
        take = div(b * n, k) - div((b - 1) * n, k)
        {block, rest} = Enum.split(rest, take)
        {Enum.sum(block) / take, rest}
      end)

    means
  end

  # The same few are asked for at every epoch and at every step ahead.
  defp quantile(level, df) do
    key = {__MODULE__, level, df}

    Process.get(key) ||
      tap(Seeds.t_quantile(1 - level / 2, df), &Process.put(key, &1))
  end

  ## Numbers

  defp upper(<<c::utf8, rest::binary>>), do: String.upcase(<<c::utf8>>) <> rest

  defp ahead(1, unit), do: "one #{unit} ahead"
  defp ahead(k, unit), do: "#{k} #{unit}s ahead"

  defp count(1, unit), do: "1 #{unit}"
  defp count(k, unit), do: "#{k} #{unit}s"

  defp num(v), do: Tycho.Slices.num(v)
  defp percent(v), do: "#{round(v * 100)}%"
end
