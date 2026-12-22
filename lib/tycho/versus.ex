defmodule Tycho.Versus do
  @moduledoc """
  Two models on the same examples: which one errs less, by how much, how sure that is,
  and where each of them beats the other.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      v =
        Tycho.Versus.models(
          [old: {model, old_params}, new: {model, new_params}],
          x_test, y_test,
          group: {"game", game_ids}, features: feature_names
        )

      IO.puts(v.text)
      Tycho.Kino.Versus.new(v)

  Two averages hide most of it. The same examples went through both models, so the errors
  are compared one by one, and what is hard for both cancels out: a difference far smaller
  than the spread of the errors can be told from chance. And a model that does better on
  average can still lose where it matters.

  With errors you already have, one per example and in the same order for both, the larger
  the worse (a regret, a loss, 0 and 1 for right and wrong):

      Tycho.Versus.compare([old: regrets_a, new: regrets_b], x: x, group: {"game", game_ids})

  The first is the one to beat: a difference is the second's error less the first's,
  negative when the second does better.

  ## Two models, or two ways of training

  Given one model of each, the result is about **those two models**: which of them to use. It
  is not about how they were trained. Trained again with another seed, either could win, and
  more examples do not help: they only make surer a difference that the seed made. (One
  training repeated with 40 seeds on six sets of public data, all the pairs compared: one of
  the two "does better" in 1 to 34 of 100 by the loss on 1000 examples, and in 6 to 70 on
  10000.)

  To compare two ways of training, train each one with several seeds and give all the runs:

      Tycho.Versus.models(
        [old: for(p <- old_runs, do: {model, p}), new: for(p <- new_runs, do: {model, p})],
        x_test, y_test, paired: true
      )

      Tycho.Versus.compare([old: [errors_1, errors_2, errors_3], new: [...]], opts)

  The errors are then the means over the runs, example by example, and the margin counts both
  lucks, that of the examples and that of the seeds. It takes **three runs of each** to say
  anything, and five or more to see a difference that is not large. In the same experiment,
  between trainings that are equal one is then said to do better in 0 to 8 of 100.

  With `paired: true`, run 1 of one is compared with run 1 of the other, run 2 with run 2...:
  for runs given in the order of their seeds, each seed used in both (the same initial
  weights, the same batches), as in `Tycho.Seeds`. The luck they share cancels out. Never with
  runs sorted by how well they did.

  A model as it is can also be compared with the runs of a training, `[old: {model, params},
  new: [run_1, run_2, run_3]]`: does this way of training do better than the model in use?

  When the examples are sure of these runs and the seeds are not, it says that: "new does
  better in these runs, but another seed could change it", and about how many runs it would
  take. So do the groups and the slices: "In these runs, old does better where..." is true of
  the runs given, in how many of them, and not shown of others. `Tycho.Seeds` compares whole
  trainings by a metric, and runs them; this says where they differ, example by example.

  ## How sure

  The margin is the 95% interval of the mean difference. The positions of a game, the visits
  of a patient, the frames of a video are alike: **say which rows go together with
  `:group`**, as in `Tycho.Slices`, and each group counts as one. Without it 40 positions of
  a game count as 40 proofs: in simulations of 60 games of 40 positions, the interval "of
  95%" held the truth 56 to 94 times in 100, by how much the games differed, and 93 to 96
  with `:group`. When no group was given and the difference varies more from one block of
  neighboring rows to the next than independent rows would, the result says so, and by how
  much the margins may be too narrow.

  It is Student's t over the groups (or the rows) with the spread measured by leaving each
  one out in turn, which holds with few groups and, nearly, with groups of very different
  sizes (91 times in 100 with half of the rows in one game of twelve). A model is said to do
  better when the interval leaves out 0 and, besides, the difference would not come from
  flipping at random which model each group favors: six groups that differ are the least that
  can prove anything. Nor when the spread of the differences rests on a few rows (two frauds
  in a thousand transactions, which hold most of it): the mean is then that of how many such
  rows happened to be drawn, and it says so.

  With several runs, the spread of the runs adds its own margin, Student's t over them
  (Welch's when they are not paired), less what both margins would count twice. With three
  runs of each that t is wide, and it has to be.

  ## Where

    * `:by`: groups you give, as in `Tycho.Slices` (by class or by the target's range by
      default when the truth is known), each with its own difference and interval;
    * slices found: searched as `Tycho.Slices` does, for where the difference departs from
      its average, both ways. Each says who does better in it. That is claimed only when it
      would pass for all the slices tried together or, with `confirm: 0.5`, on the rows kept
      aside, which the search did not see. (The rows kept aside went through the same runs:
      they do not check a seed, which always has to pass for all the slices tried.)

  ## Options

  Of both functions: `:group`, `:by`, `:features` (the names of `x`'s columns), `:text` (what
  each row says: the slices are then searched by length and by word), `:discover`
  (`false` to search nothing), `:confirm`, `:min_size`, `:top` and `:metric` (the name of
  the error), all as in `Tycho.Slices`; `:limit`, how many examples to list for each model
  (default 20); and `:paired` (default `false`), for several runs of each. `compare/2` takes `:x` too, for the search; `models/4`, `:classes`,
  `:task`, `:error`, `:output` and `:inverse`.

  ## Result

    * `:names`, `:metric`, `:n`, `:group` (`%{name, count}` or `nil`);
    * `:errors`: the mean error of each, in the order given;
    * `:diff`, the second's less the first's, and `:interval`, `{low, high}` (`nil` with a
      single example);
    * `:better`: the name of the one that does better, `nil` when it is not clear;
    * `:runs`, `nil` with one model of each. With several runs, `%{counts, paired, errors,
      diffs, wins, interval, better}`: how many of each (`false` for a model as it is), the
      mean error of every run, the difference of each seed (when `paired`), in how many seeds
      (or pairs of runs) each errs less, and the interval and the better one **of these very
      runs**, the seeds left out;
    * `:wins`: `%{rows: [first, even, second], groups: the same or nil}`: on how many each
      errs less;
    * `:groupings`: per `:by`, its `name` and `groups`: `%{label, text, count, units, errors,
      diff, interval, better, runs}`, `text` the group as a condition ("age < 30");
    * `:found`: the slices: the same, with `text`, `conditions`, `share`, `rows` and
      `confirm` (the same measures on the rows kept aside, and `held`);
    * `:examples`: for each model, those it beats the other by most: `%{row, errors, diff}`,
      and its `text` when given;
    * `:findings`, as those of `Tycho.Diagnosis`, and `:text`, the same in words.
  """

  alias Tycho.{Seeds, Slices}

  @level 0.05
  # The fewest runs that tell a way of training from the luck of its seeds, as in Tycho.Seeds.
  @least 3

  @doc """
  Compares errors you have: `[first_name: errors, second_name: errors]` (or
  `[{"name", errors}, ...]`), one per example, the larger the worse. A list of lists, `new:
  [errors_1, errors_2, ...]`, is several runs of one way of training. See the moduledoc.
  """
  def compare(pair, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(x by features text discover group confirm metric min_size top limit paired)a,
      "Tycho.Versus.compare/2"
    )

    pair = pair!(pair, "errors", "Tycho.Versus.compare/2")
    sides = for {name, given} <- pair, do: side!(name, given, &several_errors?/1, "errors")
    [%{runs: [errors | _]} | _] = sides
    n = if is_struct(errors, Nx.Tensor), do: Nx.size(errors), else: length(List.wrap(errors))
    if n == 0, do: raise(ArgumentError, "Tycho.Versus.compare/2: there are no errors to compare")
    x = rows!(opts[:x], n, opts)

    sides = each_run(sides, fn _, e -> Slices.given_errors!(e, Nx.axis_size(x, 0)) end)
    all = sides |> Enum.flat_map(& &1.runs) |> Enum.concat()
    setup = Slices.setup!(x, {:errors, all}, setup_options(opts), "Tycho.Versus.compare/2")
    analyze(sides, setup, opts)
  end

  @doc """
  Compares two models on `x` and `y`: `[first_name: {model, params}, second_name: {model,
  params}]`. Each model is an `Axon` model, a `Tycho.Topology` or a prediction function
  (see "When the model is not the whole prediction" in the Getting started guide), and they
  need not be alike. A list of them, `new: [{model, params_1}, {model, params_2}, ...]`, is
  several runs of one way of training. See the moduledoc.
  """
  def models(pair, x, y, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(by features text classes task discover group confirm error metric min_size top output
         inverse limit paired)a,
      "Tycho.Versus.models/4"
    )

    pair = pair!(pair, "{model, params}", "Tycho.Versus.models/4")
    x = Tycho.Args.tensor!(x, "x")
    # All checked before the first prediction, which may take long.
    sides =
      pair
      |> Enum.map(fn {name, given} -> side!(name, given, &is_list/1, "{model, params}") end)
      |> each_run(&model!/2)

    [%{runs: [{first, _} | _]} | _] = sides
    opts = Slices.task_of(opts, first, x, Tycho.Args.tensor!(y, "y"))
    setup = Slices.setup!(x, y, setup_options(opts), "Tycho.Versus.models/4")

    paired!(sides, opts)

    sides
    |> each_run(fn name, {model, params} ->
      Tycho.Predict.check_input!(model, x)

      if opts[:output] == nil,
        do: Tycho.Predict.one_answer!(model, x, "Tycho.Versus.models/4")

      errors = params |> Slices.predictor(model, setup, opts).(x) |> Slices.measure(setup)
      missing = Enum.count(errors, &is_nil/1)

      if missing > 0,
        do:
          raise(
            ArgumentError,
            "#{name} has no error on #{missing} of the #{setup.n} rows: its prediction there " <>
              "is not a finite number"
          )

      errors
    end)
    |> analyze(setup, opts)
  end

  defp setup_options(opts), do: Keyword.drop(opts, [:x, :limit, :paired])

  # What was given under a name: one model, taken as it is, or several runs of a training.
  defp side!(name, given, several?, what) do
    case several?.(given) && given do
      false ->
        %{name: name, several: false, runs: [given]}

      [_, _ | _] = runs ->
        %{name: name, several: true, runs: runs}

      [] ->
        raise ArgumentError, "#{name}: there are no runs in the list"

      [_] ->
        raise ArgumentError,
              "#{name}: one run says nothing about the luck of its seed. Give at least two " <>
                "(three, to tell anything), or the #{what} without the list, to compare that " <>
                "model as it is"
    end
  end

  # Several lists of errors, not one of numbers.
  defp several_errors?([e | _]), do: is_list(e) or is_struct(e, Nx.Tensor)
  defp several_errors?(_), do: false

  # `fun.(name, run)` in place of each run: "new, run 2" when there are several.
  defp each_run(sides, fun) do
    for side <- sides do
      runs =
        for {run, i} <- Enum.with_index(side.runs, 1),
            do: fun.(if(side.several, do: "#{side.name}, run #{i}", else: side.name), run)

      %{side | runs: runs}
    end
  end

  # Do run i of one and run i of the other share their seed?
  defp paired!([a, b], opts) do
    case Keyword.get(opts, :paired, false) do
      paired when paired in [false, nil] ->
        false

      true when a.several and b.several and length(a.runs) == length(b.runs) ->
        true

      true when not (a.several and b.several) ->
        as_is =
          cond do
            a.several -> b.name
            b.several -> a.name
            true -> "each"
          end

        raise ArgumentError,
              "paired: true compares run 1 of one with run 1 of the other, run 2 with run 2... " <>
                "and needs several runs of each, got one model of #{as_is}"

      true ->
        raise ArgumentError,
              "paired: true compares run 1 of one with run 1 of the other, run 2 with run 2... " <>
                "and needs as many runs of each, got: #{length(a.runs)} of #{a.name} and " <>
                "#{length(b.runs)} of #{b.name}"

      other ->
        raise ArgumentError, "paired: must be true or false, got: #{inspect(other)}"
    end
  end

  defp pair!([{a, x}, {b, y}], what, who) do
    [a, b] = names = Enum.map([a, b], &to_string/1)

    if a == b,
      do: raise(ArgumentError, "#{who}: the two #{what} need different names, got: #{a} twice")

    Enum.zip(names, [x, y])
  end

  defp pair!(other, what, who),
    do:
      raise(
        ArgumentError,
        "#{who} expects two names with their #{what}, [old: ..., new: ...], got: " <>
          inspect(other, limit: 5)
      )

  defp model!(_name, {model, params}), do: {model, params}

  defp model!(name, other),
    do:
      raise(
        ArgumentError,
        "#{name}: expected {model, params}, got: #{inspect(other, limit: 5)}"
      )

  # Without x only what is given per row can be used.
  defp rows!(nil, n, opts) do
    by = for {_, f} <- List.wrap(opts[:by]), is_function(f), do: f
    features = for t <- List.wrap(opts[:by]), is_tuple(t), elem(t, 0) == :feature, do: t

    group =
      case opts[:group] do
        {_, f} when is_function(f) -> [f]
        f when is_function(f) -> [f]
        {:feature, _} = f -> [f]
        _ -> []
      end

    if by ++ features ++ group != [] or is_function(opts[:text]) or opts[:features],
      do: raise(ArgumentError, "Tycho.Versus.compare/2: features and functions of a row need x:")

    Nx.broadcast(0, {n, 1})
  end

  defp rows!(x, _n, _opts), do: Tycho.Args.tensor!(x, "x")

  ## The comparison

  defp analyze([%{name: first}, %{name: second}] = sides, setup, opts) do
    names = [first, second]
    paired = paired!(sides, opts)
    limit = Keyword.get(opts, :limit, 20)

    unless is_integer(limit) and limit >= 0,
      do: raise(ArgumentError, "limit: must be a count, got: #{inspect(limit)}")

    rate? = setup.rate?
    sizes!(sides)
    # Several runs count by their mean, example by example.
    [a, b] = for side <- sides, do: mean_of(side.runs)
    diffs = Enum.zip_with(b, a, &(&1 - &2))

    # What is searched is a difference: it has no rate, and goes both ways.
    search = Map.merge(setup, %{rate?: false, sides: 2})

    ctx = %{
      names: names,
      a: List.to_tuple(a),
      b: List.to_tuple(b),
      d: List.to_tuple(diffs),
      units: setup.units,
      text: setup.text,
      runs: if(Enum.any?(sides, & &1.several), do: runs(sides, [a, b], diffs, paired))
    }

    all = Enum.to_list(0..(setup.n - 1)//1)
    overall = margin(all, ctx)
    groupings = groupings(setup, ctx)

    result = %{
      names: names,
      task: setup.task,
      metric: setup.metric,
      rate: rate?,
      n: setup.n,
      group: Slices.group(setup),
      errors: errors(all, ctx),
      diff: overall.mean,
      interval: interval(overall, @level),
      better: better(overall, @level, ctx),
      runs:
        ctx.runs &&
          Map.merge(
            %{counts: for(side <- sides, do: side.several && length(side.runs)), paired: paired},
            by_run(all, overall, @level, ctx)
          ),
      wins: %{rows: wins(diffs), groups: setup.units && wins(overall.totals)},
      groupings: groupings,
      searched: setup.searched,
      conditions: length(setup.candidates),
      confirm: setup.confirm && length(setup.confirm.rows),
      found: found(diffs, overall, search, ctx),
      examples: %{
        first => examples(all, ctx, 1, limit),
        second => examples(all, ctx, -1, limit)
      }
    }

    alike = if setup.units == nil, do: alike(diffs, setup.groupings)
    findings = findings(result, overall, alike, search)

    result
    |> Map.put(:findings, findings)
    |> Map.put(:text, Enum.map_join(findings, "\n", &"#{&1.title}. #{&1.detail}"))
  end

  # Squares of the errors are summed: past 1e100 they would overflow, under 1e-100 vanish.
  defp sizes!(sides) do
    top =
      sides
      |> Enum.flat_map(& &1.runs)
      |> Enum.map(&Enum.max(Enum.map(&1, fn e -> abs(e) end)))
      |> Enum.max()

    if top > 1.0e100 or (top > 0 and top < 1.0e-100),
      do:
        raise(
          ArgumentError,
          "the errors go up to #{top}: to be summed and squared, the largest must be between " <>
            "1.0e-100 and 1.0e100. Multiply them all by a power of ten"
        )
  end

  defp mean_of([one]), do: one

  defp mean_of(runs) do
    n = length(runs)
    Enum.zip_with(runs, &(Enum.sum(&1) / n))
  end

  # The errors of each run, and the spreads that the luck of the seed adds: how far each run
  # is from the mean of its own, example by example. One spread when the runs go in pairs
  # (of their differences), one per training with several runs when not.
  defp runs(sides, means, diffs, paired) do
    spreads =
      if paired do
        [a, b] = Enum.map(sides, & &1.runs)
        [{Enum.zip_with(a, b, fn a, b -> Enum.zip_with(b, a, &(&1 - &2)) end), diffs}]
      else
        for {%{several: true, runs: runs}, mean} <- Enum.zip(sides, means), do: {runs, mean}
      end

    %{
      paired: paired,
      errors: for(side <- sides, do: Enum.map(side.runs, &List.to_tuple/1)),
      spreads:
        for {runs, mean} <- spreads do
          for run <- runs, do: run |> Enum.zip_with(mean, &(&1 - &2)) |> List.to_tuple()
        end,
      enough: Enum.all?(sides, &(not &1.several or length(&1.runs) >= @least))
    }
  end

  defp errors(rows, ctx), do: for(e <- [ctx.a, ctx.b], do: mean(rows, e))

  defp mean(rows, errors),
    do: rows |> Enum.reduce(0.0, &(elem(errors, &1) + &2)) |> Kernel./(max(1, length(rows)))

  # The same rows, run by run; and what can be said of these very runs, with only the
  # examples left to chance.
  defp by_run(_rows, _margin, _level, %{runs: nil}), do: nil

  defp by_run(rows, margin, level, ctx) do
    [a, b] = errors = for side <- ctx.runs.errors, do: Enum.map(side, &mean(rows, &1))
    # Two runs as good on these rows can differ by the last bit of their sums: even.
    apart = fn x, y -> if abs(y - x) <= 1.0e-12 * (abs(x) + abs(y)), do: 0.0, else: y - x end
    diffs = if ctx.runs.paired, do: Enum.zip_with(a, b, apart)
    these = %{margin | seeds: nil}

    %{
      errors: errors,
      diffs: diffs,
      wins: wins(diffs || for(x <- a, y <- b, do: apart.(x, y))),
      interval: interval(these, @level),
      better: better(these, level, ctx)
    }
  end

  # [the first errs less, even, the second does], of some differences or sums of them.
  defp wins(diffs) do
    Enum.reduce(diffs, [0, 0, 0], fn
      d, [first, even, second] when d > 0 -> [first + 1, even, second]
      d, [first, even, second] when d < 0 -> [first, even, second + 1]
      _, [first, even, second] -> [first, even + 1, second]
    end)
  end

  defp examples(rows, ctx, sign, limit) do
    rows
    |> Enum.filter(&(elem(ctx.d, &1) * sign > 0))
    |> Enum.sort_by(&{-elem(ctx.d, &1) * sign, &1})
    |> Enum.take(limit)
    |> Enum.map(fn i ->
      e = %{row: i, errors: [elem(ctx.a, i), elem(ctx.b, i)], diff: elem(ctx.d, i)}
      if ctx.text, do: Map.put(e, :text, elem(ctx.text, i)), else: e
    end)
  end

  defp groupings(setup, ctx) do
    count = setup.groupings |> Enum.map(&length(&1.labels)) |> Enum.sum()

    for g <- setup.groupings do
      rows =
        g.of |> Tuple.to_list() |> Enum.with_index() |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))

      groups =
        for {label, j} <- Enum.with_index(g.labels) do
          rows
          |> Map.get(j, [])
          |> measured(@level / count, ctx)
          |> Map.merge(%{label: label, text: Slices.condition_text(g, label)})
        end

      %{name: g.name, groups: groups}
    end
  end

  # The two on some rows. Who does better is said at `level`, which is shared by all the
  # groups asked about; the interval is of 95% for each. The luck of the seeds may have its
  # own level.
  defp measured(rows, level, ctx), do: measured(rows, level, level, ctx)

  defp measured([], _level, _seeds_level, _ctx),
    do: %{count: 0, units: nil, errors: nil, diff: nil, interval: nil, better: nil, runs: nil}

  defp measured(rows, level, seeds_level, ctx) do
    m = margin(rows, ctx)

    %{
      count: m.n,
      units: ctx.units && length(m.totals),
      errors: errors(rows, ctx),
      diff: m.mean,
      interval: interval(m, @level),
      better: better(m, level, seeds_level, ctx),
      runs: by_run(rows, m, level, ctx)
    }
  end

  ## The slices

  # Where the difference is above its average (the first does better than it usually does)
  # and where it is below.
  defp found(diffs, overall, search, ctx) do
    found =
      for sign <- [1, -1],
          s <- diffs |> Enum.map(&(&1 * sign)) |> Slices.discover(search),
          do: s

    checked = max(1, length(found))
    searched = @level / Slices.tried(search)

    found
    |> Enum.sort_by(&(-&1.count * (&1.error - &1.overall)))
    |> Enum.take(search.top)
    |> Enum.map(fn s ->
      here = measured(s.rows, searched, ctx)

      {confirm, better} =
        case s.confirm do
          nil ->
            {nil, here.better}

          c ->
            # Other rows, the same runs: what a seed did by chance is in both parts.
            there = measured(c.rows, @level / checked, searched, ctx)
            better = if c.held, do: there.better
            {Map.merge(there, %{held: c.held, rows: c.rows, better: better}), better}
        end

      Map.merge(here, %{
        better: better,
        text: s.text,
        conditions: s.conditions,
        share: s.share,
        rows: s.rows,
        # Whose way it departs from the average.
        towards: Enum.at(ctx.names, if(here.diff > overall.mean, do: 0, else: 1)),
        confirm: confirm
      })
    end)
  end

  ## The margin

  # The mean difference over some rows, and how sure it is: over the rows, and over the runs.
  defp margin(rows, ctx),
    do: rows |> over_rows(ctx.d, ctx.units) |> Map.put(:seeds, over_runs(rows, ctx))

  # How much the mean moves with the runs: their variance over how many they are. A run is
  # far from the others for its seed, and also for having been measured on these rows and not
  # on others; that last part (`rows`) is in the margin of the rows too.
  defp over_runs(_rows, %{runs: nil}), do: nil

  defp over_runs(rows, ctx) do
    parts =
      for runs <- ctx.runs.spreads do
        s = length(runs)
        apart = Enum.map(runs, &over_rows(rows, &1, ctx.units))
        share = fn f -> (apart |> Enum.map(f) |> Enum.sum()) / (s * (s - 1)) end
        %{all: share.(&(&1.mean ** 2)), rows: share.(&((&1.se || 0.0) ** 2)), df: s - 1}
      end

    all = parts |> Enum.map(& &1.all) |> Enum.sum()

    # The degrees of freedom of Welch's t.
    df = if all > 0, do: all ** 2 / Enum.sum(for p <- parts, do: p.all ** 2 / p.df), else: 1

    %{
      variance: all,
      rows: parts |> Enum.map(& &1.rows) |> Enum.sum(),
      df: df,
      spreads: length(parts)
    }
  end

  # The mean of some rows, the sum of each group of rows that go together (each row, without
  # :group), and the standard error of the mean: how much it moves when each group is left
  # out in turn (the jackknife, which also holds with groups of unequal size).
  defp over_rows(rows, values, units) do
    sums =
      case units do
        nil ->
          for i <- rows, do: {elem(values, i), 1}

        %{of: of} ->
          rows
          |> Enum.reduce(%{}, fn i, acc ->
            d = elem(values, i)
            Map.update(acc, elem(of, i), {d, 1}, fn {s, c} -> {s + d, c + 1} end)
          end)
          |> Map.values()
      end

    n = length(rows)
    k = length(sums)
    total = sums |> Enum.map(&elem(&1, 0)) |> Enum.sum()
    mean = total / n

    se =
      if k > 1 do
        squares =
          for {s, c} <- sums, reduce: 0.0, do: (acc -> acc + ((total - s) / (n - c) - mean) ** 2)

        :math.sqrt((k - 1) / k * squares)
      end

    %{
      n: n,
      mean: mean,
      se: se,
      totals: Enum.map(sums, &elem(&1, 0)),
      rests_on: rests_on(sums, mean)
    }
  end

  # On how many groups (rows) the spread of the differences rests: (sum of squares)^2 over the
  # sum of fourth powers, of each one's distance from the mean. About a third of them for a
  # normal; 2 for 1000 transactions of which two are frauds, which hold most of the difference.
  # Then the mean is that of how many such rows happened to be drawn, and the interval does not
  # hold: 1000 transactions drawn anew from 11000, two recipes, and "does better" went the
  # wrong way in 318 of 3200 comparisons; under 5, it is not said, and 67 are left, most with
  # one fraud drawn or none. On five other sets it costs 0 to 4 in 100 of what was found.
  # Under 30 the flips of the dozen largest are exact, and a third of a few is few anyway.
  defp rests_on(sums, _mean) when length(sums) < 30, do: nil

  defp rests_on(sums, mean) do
    {two, four} =
      Enum.reduce(sums, {0.0, 0.0}, fn {s, c}, {two, four} ->
        e = s - mean * c
        {two + e * e, four + e ** 4}
      end)

    if four > 0, do: two * two / four
  end

  defp interval(m, level), do: interval(m, level, level)

  defp interval(%{se: nil}, _level, _seeds_level), do: nil

  defp interval(m, level, seeds_level) do
    half = half(m, level, seeds_level)
    {m.mean - half, m.mean + half}
  end

  # The two margins add up as the sides of a right triangle, after taking from that of the
  # rows what the runs count already. (From the rows, which are many, and not from the runs:
  # three of them may be close by chance.) Simulated with 3 to 20 runs and 6 to 600 groups,
  # whatever the share of each luck, paired or not: a winner among equals in 0 to 5 of 100,
  # and the interval held the truth 95 to 100 times. A training is never surer than the runs
  # of it that were seen.
  defp half(%{seeds: nil} = m, level, _seeds_level), do: rows_half(m, m.se, level)

  defp half(m, level, seeds_level) do
    both = :math.sqrt(new_rows_half(m, level) ** 2 + seeds_half(m.seeds, seeds_level) ** 2)
    max(both, rows_half(m, m.se, level))
  end

  # What would be left with any number of runs.
  defp new_rows_half(%{seeds: nil} = m, level), do: rows_half(m, m.se, level)

  defp new_rows_half(m, level),
    do: rows_half(m, :math.sqrt(max(0.0, m.se ** 2 - m.seeds.rows)), level)

  defp rows_half(%{totals: totals}, se, level),
    do: if(se > 0, do: Seeds.t_quantile(1 - level / 2, length(totals) - 1) * se, else: 0.0)

  defp seeds_half(%{variance: v, df: df}, level) when v > 0,
    do: Seeds.t_quantile(1 - level / 2, df) * :math.sqrt(v)

  defp seeds_half(_, _), do: 0.0

  defp better(m, level, ctx), do: better(m, level, level, ctx)

  # Of a way of training, nothing is said from fewer than three runs.
  defp better(%{seeds: %{}}, _level, _seeds_level, %{runs: %{enough: false}}), do: nil

  defp better(m, level, seeds_level, ctx) do
    case interval(m, level, seeds_level) do
      {low, _} when low > 0 -> if sure?(m, level), do: Enum.at(ctx.names, 0)
      {_, high} when high < 0 -> if sure?(m, level), do: Enum.at(ctx.names, 1)
      _ -> nil
    end
  end

  # Neither from a few groups that chance could flip, nor from a spread that rests on a few.
  defp sure?(m, level), do: by_flips(m.totals) < level and not few?(m)

  defp few?(%{rests_on: r}), do: is_number(r) and r < 5

  # If neither were better, each group could as well have favored the other: how often a sum
  # this far from 0 comes from flipping their signs at random. The dozen largest are flipped
  # every way, one by one; the rest, many and smaller, add up close to a normal. (The normal
  # alone is too generous when a handful of groups hold most of the difference.)
  defp by_flips(totals) do
    sizes = for(t <- totals, t != 0, do: abs(t)) |> Enum.sort(:desc)
    seen = totals |> Enum.sum() |> abs()

    case Enum.split(sizes, 12) do
      {[], []} ->
        1.0

      {[first | largest], rest} ->
        # The first sign is fixed: the other half is the same, mirrored.
        sums =
          Enum.reduce(largest, [first], fn t, sums ->
            Enum.flat_map(sums, &[&1 + t, &1 - t])
          end)

        beyond = beyond(rest, seen)
        sums |> Enum.map(beyond) |> Enum.sum() |> Kernel./(length(sums))
    end
  end

  defp beyond([], seen), do: &if(abs(&1) >= seen * (1 - 1.0e-9), do: 1.0, else: 0.0)

  defp beyond(rest, seen) do
    # Differences that go by steps (right and wrong) reach `seen` from half a step before.
    seen = seen - List.last(rest)
    spread = :math.sqrt(2 * Enum.reduce(rest, 0.0, &(&1 * &1 + &2)))
    &((:math.erfc((seen - &1) / spread) + :math.erfc((seen + &1) / spread)) / 2)
  end

  ## In words

  defp findings(r, overall, alike, search) do
    where = groups_findings(r) ++ found_findings(r, search)
    [main(r, overall)] ++ two_models(r) ++ where ++ alike_finding(alike)
  end

  # What is said of two models is easily read as said of two ways of training.
  defp two_models(%{runs: nil} = r) do
    said = [r.better | for(g <- r.groupings, x <- g.groups, do: x.better)]

    if r.found == [] and Enum.all?(said, &is_nil/1) do
      []
    else
      [
        %{
          id: "two_models",
          level: "info",
          title: "That is about these two models, not about how they were trained",
          detail:
            "Trained again with another seed, either could win. To compare two ways of " <>
              "training, give several runs of each."
        }
      ]
    end
  end

  defp two_models(_), do: []

  defp main(%{names: [first, second]} = r, overall) do
    [wins_first, even, wins_second] = r.wins.rows

    size =
      "#{examples_text(r.n)}#{if r.group, do: " (#{r.group.name}: #{r.group.count})", else: ""}"

    [a, b] = Enum.map(r.errors, &value(r, &1))
    these = r.runs && r.runs.better

    cond do
      even == r.n ->
        %{
          id: "same",
          level: "info",
          title: "The two are the same",
          detail: "Same error on every one of the #{size}#{runs_text(r)}: #{r.metric} #{a}."
        }

      r.better ->
        {winner, loser, ahead, behind} =
          if r.better == second,
            do: {b, a, wins_second, wins_first},
            else: {a, b, wins_first, wins_second}

        other = if r.better == second, do: first, else: second

        %{
          id: "better",
          level: "good",
          title: "#{r.better} does better than #{other}",
          detail:
            "Its #{r.metric} is #{amount(r, r.diff)} lower (95% interval#{counting(r)}: " <>
              "#{range(r, r.interval)}): #{winner} against #{loser}, on #{size}#{runs_text(r)}. " <>
              seeds_text(r) <> ahead_text(r, ahead, even, behind)
        }

      # Sure of these runs, not of the next ones.
      these ->
        %{
          id: "seeds",
          level: "info",
          title: "#{these} does better #{in_runs(r, these)}, but another seed could change it",
          detail:
            "The #{r.metric} of #{second} is #{change(r, r.diff)}: #{b} against #{a}, on " <>
              "#{size}#{runs_text(r)}. The examples alone do not explain it (95% interval for these " <>
              "runs: #{range(r, r.runs.interval)}), but the seeds may. " <>
              seeds_text(r) <> other_seeds_text(r, overall),
          hint: more_text(r, overall)
        }

      true ->
        %{
          id: "unclear",
          level: "info",
          title: "Neither is clearly better",
          detail:
            "The #{r.metric} of #{second} is #{change(r, r.diff)}: #{b} against #{a}, on " <>
              "#{size}#{runs_text(r)}. " <> seeds_text(r) <> unclear_text(r, overall),
          hint: more_text(r, overall)
        }
    end
  end

  # On how many of the groups the winner is ahead, or of the examples without any.
  defp ahead_text(%{group: nil}, ahead, even, behind) when behind > ahead,
    do:
      "It errs less on fewer examples (#{ahead} against #{behind}#{if even > 0, do: ", even in #{even}"}), " <>
        "but by more."

  defp ahead_text(%{group: nil}, ahead, even, behind),
    do: "It errs less on #{ahead} examples and more on #{behind}#{even_text(even)}."

  defp ahead_text(r, _, _, _) do
    [first, even, second] = r.wins.groups
    {ahead, behind} = if r.better == hd(r.names), do: {first, second}, else: {second, first}

    "By #{r.group.name}, it is ahead in #{ahead} and behind in #{behind}#{even_text(even)}." <>
      if(behind > ahead,
        do: " It loses more of them than it wins: the mean rests on a few.",
        else: ""
      )
  end

  # A model as it is has no runs: it does better than those of the other.
  defp in_runs(%{names: names, runs: %{counts: counts}}, better) do
    case Enum.zip(names, counts) do
      [{^better, false}, {other, _}] -> "than these runs of #{other}"
      [{other, _}, {^better, false}] -> "than these runs of #{other}"
      _ -> "in these runs"
    end
  end

  defp counting(%{runs: nil}), do: ""
  defp counting(_), do: ", counting the luck of the seeds"

  defp runs_text(%{runs: nil}), do: ""
  defp runs_text(%{runs: %{counts: [n, n]}}), do: ", the mean of #{n} runs of each"

  defp runs_text(%{runs: %{counts: [a, b]}, names: [first, second]}) do
    case {a, b} do
      {false, b} -> ", with #{first} as it is and #{second} the mean of #{b} runs"
      {a, false} -> ", with #{first} the mean of #{a} runs and #{second} as it is"
      {a, b} -> ", the mean of #{a} runs of #{first} and #{b} of #{second}"
    end
  end

  # What the runs say, one by one.
  defp seeds_text(%{runs: nil}), do: ""

  defp seeds_text(%{runs: %{paired: true, diffs: diffs, wins: wins}} = r) do
    [first, even, second] = wins
    name = if first > second, do: hd(r.names), else: List.last(r.names)
    ahead = max(first, second)
    {low, high} = Enum.min_max(diffs)

    "Seed by seed, #{name} is ahead in #{if ahead == length(diffs), do: "all #{ahead}", else: "#{ahead} of #{length(diffs)}"}" <>
      "#{even_text(even)}: the #{r.metric} of #{List.last(r.names)} goes from " <>
      "#{change(r, low)} to #{change(r, high)}. "
  end

  defp seeds_text(%{runs: %{counts: counts, errors: errors}} = r) do
    told =
      for {name, count, errors} <- Enum.zip([r.names, counts, errors]), count do
        {low, high} = Enum.min_max(errors)
        {name, "from #{value(r, low)} to #{value(r, high)}"}
      end

    case told do
      [{a, range}] -> "The runs of #{a} go #{range}. "
      [{a, one}, {b, other}] -> "The runs of #{a} go #{one}, those of #{b} #{other}. "
    end
  end

  # The interval with the seeds, where the examples alone would have made a winner.
  defp other_seeds_text(%{interval: {low, high}} = r, overall) when low <= 0 and high >= 0 do
    "Counting the luck of the seeds, the 95% interval goes from #{amount(r, low)} lower to " <>
      "#{amount(r, high)} higher." <> too_few_runs(r, overall)
  end

  defp other_seeds_text(r, overall), do: String.trim(too_few_runs(r, overall))

  defp too_few_runs(%{runs: %{counts: counts}}, _) do
    if Enum.any?(counts, &(&1 && &1 < @least)),
      do: " Two runs are too few to tell a way of training from its luck: it takes #{@least}.",
      else: ""
  end

  defp examples_text(1), do: "1 example"
  defp examples_text(n), do: "#{n} examples"

  defp even_text(0), do: ""
  defp even_text(n), do: " (even in #{n})"

  defp unclear_text(%{interval: nil}, _), do: "One example proves nothing."

  # The interval itself is not to be trusted: said before anything else of it.
  defp unclear_text(%{interval: {low, high}} = r, overall) do
    cond do
      few?(overall) ->
        of =
          if r.group,
            do: "of the #{r.group.count} #{r.group.name} groups",
            else: "of the #{r.n} examples"

        "The 95% interval#{if r.runs, do: "#{counting(r)},"} goes from #{change(r, low)} to " <>
          "#{change(r, high)}, but the spread of the differences rests on about " <>
          "#{max(1, round(overall.rests_on))} #{of}: the mean is that of how many like them " <>
          "happened to be drawn, and the interval does not hold. It takes more examples, of " <>
          "those most of all."

      low <= 0 and high >= 0 ->
        "Chance alone could do it: the 95% interval#{if r.runs, do: "#{counting(r)},"} goes from " <>
          "#{amount(r, low)} lower to #{amount(r, high)} higher."

      true ->
        differ = Enum.count(overall.totals, &(&1 != 0))

        what =
          if r.group, do: "by #{r.group.name}, only #{differ}", else: "only #{differ} examples"

        "The 95% interval leaves out 0 (#{range(r, r.interval)}), but " <>
          if(differ <= 12,
            do: "#{what} differ, too few to tell from chance.",
            else: "it rests on a few large differences, and chance alone could do it."
          )
    end
  end

  # How much more data the difference seen would take, if it is the real one; or how many
  # more runs, when the examples are enough.
  defp more_text(%{interval: {_, _}, diff: diff} = r, overall) when diff != 0 do
    rows = new_rows_half(overall, @level)
    times = (rows / abs(diff)) ** 2

    cond do
      times > 100 ->
        "The two are about as good here: more data would hardly settle it."

      times > 1 ->
        "If the difference is real, it takes about #{times(times)} as much data to show#{games(r)}" <>
          if(r.runs, do: ", with more runs of each: the runs alone would not do.", else: ".")

      r.runs ->
        more_runs_text(r, overall, rows)

      true ->
        nil
    end
  end

  defp more_text(_, _), do: nil

  defp more_runs_text(%{runs: %{counts: counts}} = r, %{seeds: seeds}, rows) do
    now = counts |> Enum.filter(& &1) |> Enum.min()

    whose =
      case Enum.zip(r.names, counts) do
        [{_, false}, {name, _}] -> name
        [{name, _}, {_, false}] -> name
        _ -> "each"
      end

    enough =
      Enum.find(max(now + 1, @least)..100, fn n ->
        luck = %{variance: seeds.variance * now / n, df: seeds.spreads * (n - 1)}
        rows ** 2 + seeds_half(luck, @level) ** 2 < r.diff ** 2
      end)

    if enough,
      do: "If the difference is real, it takes about #{enough} runs of #{whose} to show.",
      else: "The two are about as good here: more runs would hardly settle it."
  end

  defp times(t) when t < 1.95, do: "#{:erlang.float_to_binary(t, decimals: 1)} times"
  defp times(t), do: "#{ceil(t)} times"

  defp games(%{group: nil}), do: ""
  defp games(%{group: g}), do: ", counted by #{g.name}"

  # The groups given where the one that loses, or neither, on the whole does better.
  defp groups_findings(r) do
    against =
      for g <- r.groupings,
          x <- g.groups,
          x.better != nil and x.better != r.better,
          do: x

    told =
      for {name, list} <- Enum.group_by(against, & &1.better) do
        [x | rest] = Enum.sort_by(list, &(-abs(&1.diff)))

        %{
          id: "group_#{which(r, name)}",
          level: if(r.better, do: "warning", else: "info"),
          title: "#{name} does better where #{x.text}",
          detail: side_by_side(r, x, name) <> by_run_text(r, x, name) <> more(rest)
        }
      end

    told ++ these_groups_findings(r)
  end

  # True of these runs, not shown of others.
  defp these_groups_findings(%{runs: nil}), do: []

  defp these_groups_findings(r) do
    against =
      for g <- r.groupings,
          x <- g.groups,
          x.better == nil and x.count > 0,
          x.runs.better not in [nil, r.runs.better],
          do: x

    for {name, list} <- Enum.group_by(against, & &1.runs.better) do
      [x | rest] = Enum.sort_by(list, &(-abs(&1.diff)))

      %{
        id: "these_group_#{which(r, name)}",
        level: "info",
        title: "In these runs, #{name} does better where #{x.text}",
        detail: side_by_side(r, these(x), name) <> by_run_text(r, x, name) <> more(rest)
      }
    end
  end

  defp which(r, name), do: if(name == hd(r.names), do: "first", else: "second")

  # As seen in these very runs, the seeds left out.
  defp these(%{runs: nil} = x), do: x
  defp these(%{count: 0} = x), do: x
  defp these(x), do: %{x | interval: x.runs.interval, better: x.runs.better}

  # In how many of the runs the one named is ahead there.
  defp by_run_text(%{runs: nil}, _x, _name), do: ""
  defp by_run_text(_r, %{count: 0}, _name), do: ""

  defp by_run_text(r, x, name) do
    [first, _, second] = x.runs.wins
    ahead = if name == hd(r.names), do: first, else: second
    of = Enum.sum(x.runs.wins)
    ahead = if ahead == of, do: "all #{of}", else: "#{ahead} of #{of}"

    " There, #{name} is ahead in #{ahead} " <>
      case r.runs do
        %{paired: true} -> "seeds."
        %{counts: [a, b]} when is_integer(a) and is_integer(b) -> "pairs of runs."
        _ -> "runs."
      end
  end

  defp more([]), do: ""

  defp more(rest),
    do: " Also where #{rest |> Enum.take(4) |> Enum.map_join("; where ", & &1.text)}."

  defp found_findings(%{searched: false}, _search), do: []

  defp found_findings(%{found: []} = r, search) do
    cond do
      r.conditions == 0 or Enum.at(r.wins.rows, 1) == r.n ->
        []

      Slices.too_few_units?(search) ->
        [
          %{
            id: "few",
            level: "info",
            title: "Too few groups to say where",
            detail:
              "With #{r.group.count} of them (#{r.group.name}), no slice of the data could be " <>
                "told from chance."
          }
        ]

      true ->
        [
          %{
            id: "even",
            level: "info",
            title: "The difference is about the same everywhere",
            detail:
              "None of the #{r.conditions} conditions searched" <>
                if(search.pairs, do: ", alone or in pairs,", else: "#{Slices.alone(search)}") <>
                " departs from it by more than chance."
          }
        ]
    end
  end

  defp found_findings(r, _search) do
    {kept, failed} = Enum.split_with(r.found, &(&1.confirm == nil or &1.confirm.held))
    # A group given is told once, as such: found again, it would be judged by the level of
    # all the conditions searched, and could seem to say something else.
    kept = Enum.reject(kept, &(&1.confirm == nil and &1.text in given(r)))

    told =
      kept
      |> Enum.group_by(&{&1.better, told_better(&1), &1.towards})
      |> Enum.sort_by(fn {{better, told, _}, _} ->
        {better == nil, told == nil, told == r.better}
      end)
      |> Enum.map(fn {{better, told, towards}, [s | rest]} ->
        at = s.confirm || s
        # Only of these runs: so it says.
        these? = r.runs != nil and better == nil
        name = told || ahead(r, s) || towards

        title =
          if these?,
            do:
              "In these runs, " <> slice_title(%{r | better: r.runs.better}, %{s | better: told}),
            else: slice_title(r, s)

        %{
          id:
            "#{if these?, do: "these_"}slice_#{if told, do: "wins", else: "varies"}_#{which(r, towards)}",
          level: if(better && r.better && better != r.better, do: "warning", else: "info"),
          title: title,
          detail:
            side_by_side(r, if(these?, do: these(at), else: at), name) <>
              by_run_text(r, at, name) <>
              if(s.confirm, do: " That is on the rows kept to check.", else: "") <>
              more(rest)
        }
      end)

    lost =
      if failed == [],
        do: [],
        else: [
          %{
            id: "not_confirmed",
            level: "info",
            title: "Not all the slices found held",
            detail:
              "On the #{r.confirm} rows kept to check, the difference does not depart from its " <>
                "average where #{Enum.map_join(failed, "; where ", & &1.text)}."
          }
        ]

    told ++ lost
  end

  # What the groups given have told already.
  defp given(r) do
    for g <- r.groupings,
        x <- g.groups,
        better = told_better(x),
        better != if(x.better, do: r.better, else: r.runs.better),
        do: x.text
  end

  # Who does better in it: for sure, or at least in these runs.
  defp told_better(x) do
    at = x[:confirm] || x
    x.better || (at.runs && at.runs.better)
  end

  # The one that does better in all the rows, when it errs less here too.
  defp ahead(r, slice) do
    [first, second] = (slice[:confirm] || slice).errors
    better = if first < second, do: hd(r.names), else: List.last(r.names)
    overall = r.better || (r.runs && r.runs.better)
    if better == overall and first != second, do: better
  end

  defp slice_title(r, %{better: nil, towards: towards, text: text} = slice) do
    cond do
      r.better == nil -> "The difference leans to #{towards} where #{text}"
      towards == r.better -> "#{r.better} looks further ahead where #{text}"
      ahead(r, slice) -> "#{r.better} looks ahead by less where #{text}"
      true -> "#{r.better} is not clearly ahead where #{text}"
    end
  end

  defp slice_title(%{better: better}, %{better: better, towards: better, text: text})
       when better != nil,
       do: "#{better} is further ahead where #{text}"

  defp slice_title(%{better: better}, %{better: better, text: text}) when better != nil,
    do: "#{better} is ahead by less where #{text}"

  defp slice_title(_r, %{better: better, text: text}), do: "#{better} does better where #{text}"

  # The one named in the title comes first.
  defp side_by_side(_r, %{count: 0}, _name), do: "No example of it."

  defp side_by_side(%{names: [first, second]} = r, x, name) do
    [a, b] = Enum.map(x.errors, &value(r, &1))

    {mine, theirs, other, diff} =
      if name == first, do: {a, b, second, -x.diff}, else: {b, a, first, x.diff}

    "#{capital(r.metric)} #{mine} for #{name} against #{theirs} for #{other}, " <>
      "#{change(r, diff)}#{interval_text(r, x.interval)}, on #{examples_text(x.count)}" <>
      "#{units_text(r, x)}."
  end

  defp capital(<<c::utf8, rest::binary>>), do: String.upcase(<<c::utf8>>) <> rest

  defp change(_r, diff) when diff == 0, do: "the same"
  defp change(r, diff), do: "#{amount(r, diff)} #{if diff < 0, do: "lower", else: "higher"}"

  defp interval_text(_r, nil), do: ""
  # Where the two are even on every row.
  defp interval_text(_r, {low, high}) when low == high, do: ""

  defp interval_text(r, {low, high} = i) when low > 0 or high < 0,
    do: " (95% interval: #{range(r, i)})"

  defp interval_text(r, {low, high}),
    do: " (95% interval: ± #{amount(r, (high - low) / 2)})"

  defp units_text(%{group: nil}, _), do: ""
  defp units_text(%{group: g}, x), do: " (#{g.name}: #{x.units} of #{g.count})"

  # Rows that go together, seen from their order alone: the means of blocks of neighboring
  # rows vary more than those of independent rows would, by as much as the variance of the
  # mean is short. Blocks of 2, 4, 8... rows, as long as there are ten of them; the most
  # telling is kept when it is sure (z of 4, the spread of a variance with the tails of the
  # differences) and large (the margin 1.2 times too narrow). The groups given with :by are
  # taken out first: rows sorted by class are not rows that go together. A correlation of
  # next rows only saw the shortest blocks: with forty rows to a game it missed most of them.
  defp alike(diffs, groupings) do
    n = length(diffs)
    d = apart(diffs, groupings)
    top = d |> Enum.map(&abs/1) |> Enum.max(fn -> 0.0 end)
    d = if top > 0, do: d |> Enum.map(&(&1 / top)) |> List.to_tuple(), else: List.to_tuple(d)
    mu = Enum.sum(Tuple.to_list(d)) / n
    var = Enum.sum(for x <- Tuple.to_list(d), do: (x - mu) ** 2) / n

    if n >= 20 and var > 0 do
      excess = Enum.sum(for x <- Tuple.to_list(d), do: (x - mu) ** 4) / n / var ** 2 - 3

      Stream.iterate(2, &(&1 * 2))
      |> Stream.take_while(&(div(n, &1) >= 10))
      |> Enum.map(&blocks(d, &1, var, excess))
      |> Enum.filter(fn %{ratio: r, z: z} -> z >= 4 and r >= 1.44 end)
      |> Enum.max_by(& &1.z, fn -> nil end)
    end
  end

  defp blocks(d, size, var, excess) do
    k = div(tuple_size(d), size)

    means =
      for j <- 0..(k - 1) do
        Enum.sum(for i <- (j * size)..(j * size + size - 1), do: elem(d, i)) / size
      end

    mean = Enum.sum(means) / k
    ratio = size * Enum.sum(for m <- means, do: (m - mean) ** 2) / (k - 1) / var
    spread = :math.sqrt(2 / (k - 1) + max(0.0, excess) / (size * k))
    %{size: size, ratio: ratio, z: (ratio - 1) / spread}
  end

  # Each difference less the mean of the rows that share its groups.
  defp apart(diffs, []), do: diffs

  defp apart(diffs, groupings) do
    keys = for i <- 0..(length(diffs) - 1), do: Enum.map(groupings, &elem(&1.of, i))

    means =
      Enum.zip(keys, diffs)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Map.new(fn {k, v} -> {k, Enum.sum(v) / length(v)} end)

    Enum.zip_with(keys, diffs, &(&2 - means[&1]))
  end

  defp alike_finding(nil), do: []

  defp alike_finding(%{size: size, ratio: ratio}) do
    [
      %{
        id: "alike",
        level: "warning",
        title: "Rows next to each other are alike",
        detail:
          "The mean difference varies #{about(ratio)} times as much from one block of #{size} " <>
            "rows to the next as it would if the rows were independent: if they are of the same " <>
            "game, patient or video, the margins here are about #{about(:math.sqrt(ratio))} " <>
            "times too narrow. Rows sorted by something the difference depends on (a date, a class not " <>
            "given with by:) look alike too.",
        hint: "Say which rows go together with group:."
      }
    ]
  end

  defp about(x) when x < 10, do: :erlang.float_to_binary(x, decimals: 1)
  defp about(x), do: "#{round(x)}"

  defp value(%{rate: true} = r, v), do: percent(r, v) <> "%"
  defp value(_, v), do: Slices.num(v)

  # The size of a difference: points between two rates.
  defp amount(%{rate: true} = r, v), do: percent(r, abs(v)) <> " points"
  defp amount(_, v), do: Slices.num(abs(v * 1.0))

  # As many decimals as the examples give, or as a small number needs not to read as 0.
  defp percent(r, v) do
    decimals = if r.n >= 1000, do: 2, else: 1
    small? = v != 0 and abs(v * 100) < 0.5 * 10 ** -decimals

    :erlang.float_to_binary(v * 100.0, decimals: if(small?, do: decimals + 1, else: decimals))
  end

  # An interval that leaves out 0, as sizes, the smaller first.
  defp range(r, {low, high}) do
    [a, b] = Enum.sort([abs(low), abs(high)])

    if r.rate,
      do: "#{percent(r, a)} to #{percent(r, b)} points",
      else: "#{Slices.num(a)} to #{Slices.num(b)}"
  end
end
