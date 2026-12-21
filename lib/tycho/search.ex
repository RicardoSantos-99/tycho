defmodule Tycho.Search do
  @moduledoc """
  Hyperparameter search: sample configurations, train each one, keep the best.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      space = %{
        lr: {:log, 1.0e-4, 0.3},
        units: {:log_int, 4, 64},
        optimizer: [:adam, :sgd]
      }

      result =
        Tycho.Search.run(space, fn config, run ->
          model(config.units)
          |> Axon.Loop.trainer(:binary_cross_entropy, optimizer(config), log: 0)
          |> Tycho.Axon.attach(run: run, hyperparams: config, validation: {x_val, y_val}, ...)
          |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
        end, trials: 30)

      result.best.config

  The function trains one configuration under the run name it receives; the search
  listens to that run's epoch events and keeps the best value of the metric. (It may also
  just return a number, for training that does not emit events.) `Tycho.Kino.Search`
  draws the trials as they finish, in 3D.

  ## The space

  A map or keyword list, `name => spec`:

    * `{:log, lo, hi}`: a float, uniform on a log scale (learning rates, decays);
    * `{:float, lo, hi}`: a float, uniform;
    * `{:int, lo, hi}`: an integer, uniform, both ends included;
    * `{:log_int, lo, hi}`: an integer, uniform on a log scale (units, batch sizes);
    * a list: one of its elements (`[:adam, :sgd]`);
    * anything else: a fixed value, passed as it is (`{:fixed, value}` for a list).

  The configuration reaches the function as a map with the same keys.

  ## Options

    * `:trials`: how many configurations (default 20);
    * `:sampler`: `:random` (Monte Carlo, the default), `:latin` (Latin hypercube:
      every range cut into `trials` slices, each slice used once) or `:halton` (a
      low-discrepancy sequence, its digits scrambled). The last two cover each range more
      evenly: in simulations of 2 to 15 hyperparameters, ten trials covered at least 83% of
      every range with `:latin`, 59 to 76% at random, and the best trial landed closer to
      the optimum in most cases (by a fifth, in the median);
    * `:seed`: the samples depend only on it (default 0);
    * `:metric`: the measurement to optimize (default: `"validation_loss"` when the
      trial reports it, `"loss"` otherwise);
    * `:mode`: `:min` (lower is better) or `:max` (default: what the trials declare in
      `modes:` of `Tycho.Axon.attach/2`, or the metric's name, see `Tycho.better?/4`);
    * `:max_concurrency`: trials at the same time (default 1). On the CPU without EXLA,
      Nx is plain Elixir, so a few concurrent trials use a few cores;
    * `:prune`: `:median` stops a trial whose best value so far is worse than the
      median of the other trials at the same epoch (the median stopping rule), after
      `:prune_warmup` (default 0.25) of its epochs and once 4 trials got that far. It
      stops through `Tycho.Control`, which `Tycho.Axon.attach/2` honors; a hand-written
      training calls `Tycho.Control.check(run)` after each epoch event, and says how many
      epochs it has in its `:start` event, for `:prune_warmup` (a `Tycho.Loop` does both).
      Default `false`;
    * `:id`: a name for this search, in its events (default: a reference). Two searches at
      the same time need ids of their own, or none.

  ## Result

  `%{trials: [trial], best: trial, metric, mode, importance, beyond_chance}`. Each trial is
  `%{trial, run, config, value, status, epochs, history}`: `status` is `:completed`,
  `:pruned` or `:failed` (with `:error`), `value` the best value of the metric (`nil`
  when it never was a finite number), `history` the value of each epoch that reported the
  metric (`nil` where it was not a number). `importance` is a rough measure of how much
  each hyperparameter mattered (see `importance/3`), `beyond_chance` the names of those
  that chance would not explain (`beyond_chance/3`).

  A trial fails when it raises, when it reported nothing (no epochs under its run name and
  no number returned, or no epoch with the metric), and when it diverged: its metric was
  not a number at the end. A diverged trial keeps, as `value`, the best before (with
  `diverged: true`), but is never the best, and counts as the worst in `importance/3`.
  Without `metric:`, the validation loss is the metric as soon as a trial reports one,
  from the epochs that do (validated every few epochs): a trial that reports none then
  fails rather than be ranked by its training loss.

  ## Events

  `%{type: :search_start}` (with the space), `:trial_start`, `:trial_done` and
  `:search_done`, so widgets draw the search and recordings keep it.
  """

  @doc "Runs the search (see the moduledoc)."
  def run(space, fun, opts \\ []) when is_function(fun, 2) do
    Tycho.Args.options!(
      opts,
      ~w(trials sampler seed metric mode max_concurrency prune prune_warmup id)a,
      "Tycho.Search.run/3"
    )

    space = normalize_space(space)
    trials = trials!(Keyword.get(opts, :trials, 20))
    metric = Keyword.get(opts, :metric, :auto)
    given = Tycho.Metric.mode!(opts[:mode], "Tycho.Search.run/3")
    mode = given || default_mode(metric)
    id = Keyword.get(opts, :id, make_ref())
    prune = prune_options(opts)

    # Two searches under one id would hear each other's trials.
    if Tycho.hold({__MODULE__, id}) == :held,
      do:
        raise(
          ArgumentError,
          "Tycho.Search.run/3: id: #{inspect(id)} is the id of a search running now; give " <>
            "each search at the same time its own"
        )

    configs =
      sample(space, trials, Keyword.get(opts, :sampler, :random), Keyword.get(opts, :seed, 0))

    # Per run, what it reported; the mode, which a trial may declare; and whether any trial
    # reported a validation loss (the metric of `:auto`, from the epochs that have it).
    {:ok, state} = Agent.start_link(fn -> %{mode: mode, validation: false} end)
    listener = {__MODULE__, id}
    # Present from before the names are chosen until the listener takes over: two searches
    # that start together each see the other.
    naming = {__MODULE__, :naming, id}
    Tycho.listen(naming, fn _, _ -> :ok end)
    prefix = run_prefix(id)

    runs =
      configs
      |> Enum.with_index(1)
      |> Map.new(fn {config, i} -> {"#{prefix}#{i}", %{trial: i, config: config}} end)

    Tycho.listen(listener, &observe(&1, &2, state, runs, metric, given, prune))
    Tycho.stop(naming)

    Tycho.emit(%{}, %{
      type: :search_start,
      search: id,
      space: describe(space),
      spec: space,
      trials: trials,
      metric: metric_name(metric),
      mode: mode
    })

    {results, mode} =
      try do
        results =
          runs
          |> Enum.sort_by(fn {_, r} -> r.trial end)
          |> Task.async_stream(&trial(&1, fun, state, id, metric),
            max_concurrency: Keyword.get(opts, :max_concurrency, 1),
            timeout: :infinity,
            ordered: true
          )
          |> Enum.map(fn {:ok, trial} -> trial end)

        {results |> one_metric(metric, Agent.get(state, & &1.validation)),
         Agent.get(state, & &1.mode)}
      after
        Tycho.stop(listener)
        Tycho.let_go({__MODULE__, id})
        Agent.stop(state)
      end

    best = best(results, mode)
    importance = importance(results, space, mode)
    standing = beyond_chance(results, space, mode)

    Tycho.emit(%{}, %{
      type: :search_done,
      search: id,
      best: best && best.run,
      importance: importance,
      beyond_chance: standing,
      mode: mode
    })

    %{
      trials: results,
      best: best,
      metric: metric_name(metric),
      mode: mode,
      importance: importance,
      beyond_chance: standing
    }
  end

  # "trial 1" and on; when another search without an `:id` is running, which would hear the
  # same names, "trial 1 of search N".
  defp run_prefix(id) when is_reference(id) do
    others =
      for %{id: handler} <- :telemetry.list_handlers(Tycho.event()),
          other = searching(handler),
          other != nil and other != id,
          do: other

    if others == [], do: "trial ", else: "search #{:erlang.unique_integer([:positive])} trial "
  end

  defp run_prefix(id), do: "#{id} "

  defp searching({__MODULE__, ref}) when is_reference(ref), do: ref
  defp searching({__MODULE__, :naming, ref}) when is_reference(ref), do: ref
  defp searching(_), do: nil

  defp trials!(n) when is_integer(n) and n > 0, do: n

  defp trials!(n),
    do: raise(ArgumentError, "trials must be a positive integer, got: #{inspect(n)}")

  defp trial({run, %{trial: i, config: config}}, fun, state, id, metric) do
    # The names repeat from a search to the next: a trial stopped in the last one would
    # stop this one, if the training does not say it starts.
    Tycho.Control.reset(run)
    Tycho.emit(%{}, %{type: :trial_start, search: id, run: run, trial: i, config: config})

    {returned, error} =
      try do
        {fun.(config, run), nil}
      rescue
        e -> {nil, Exception.message(e)}
      catch
        kind, reason -> {nil, Exception.format_banner(kind, reason)}
      end

    {seen, mode, validation} =
      Agent.get(
        state,
        &{Map.get(&1, run, %{measured: [], names: MapSet.new(), pruned: false}), &1.mode,
         &1.validation}
      )

    measured = Enum.reverse(seen.measured)

    name =
      metric_name(metric, validation or Enum.any?(measured, &Map.has_key?(&1, "validation_loss")))

    entries = entries(measured, name)

    {value, error, diverged} =
      cond do
        error != nil -> {entries |> finite() |> pick(mode), error, false}
        is_number(returned) -> {returned * 1.0, nil, false}
        true -> outcome(entries, seen, {metric, name}, run, returned, mode)
      end

    status =
      cond do
        error != nil -> :failed
        seen.pruned -> :pruned
        true -> :completed
      end

    result = %{
      trial: i,
      run: run,
      config: config,
      value: value,
      status: status,
      epochs: length(measured),
      history: history(entries),
      metric: name
    }

    result = if error, do: Map.put(result, :error, error), else: result
    result = if diverged, do: Map.put(result, :diverged, true), else: result

    Tycho.emit(
      if(is_number(value), do: %{"value" => value}, else: %{}),
      Map.merge(Map.drop(result, [:history, :metric]), %{
        type: :trial_done,
        search: id,
        mode: mode
      })
    )

    result
  end

  # What a trial that returned no number measured: the best of its epochs, or why there is
  # nothing; a metric that is not a number at the end is a training that diverged.
  defp outcome(entries, seen, {metric, name}, run, returned, mode) do
    reported = for {e, i} <- Enum.with_index(entries, 1), e != :absent, do: {e, i}
    best = reported |> Enum.map(&elem(&1, 0)) |> finite() |> pick(mode)
    tail = reported |> Enum.reverse() |> Enum.take_while(&(elem(&1, 0) == :nan))

    cond do
      entries == [] ->
        {nil,
         "no epochs under its run name #{inspect(run)}, and it returned #{short(returned)}, " <>
           "not a number: give the run name to the training (run: run in Tycho.Axon.attach/2)",
         false}

      reported == [] and metric == :auto and name == "validation_loss" ->
        {nil, "reported no validation_loss, where other trials did", false}

      reported == [] ->
        had = seen.names |> Enum.sort() |> Enum.map_join(", ", &inspect/1)

        {nil, "no #{inspect(name)} in its epochs (they had #{had}): give metric: one of those",
         false}

      tail != [] ->
        {_, from} = List.last(tail)
        before = if best, do: " (#{Float.round(best, 4)} before)", else: ""

        {best,
         "diverged: #{name} was not a number from epoch #{from} of #{length(entries)}#{before}",
         true}

      true ->
        {best, nil, false}
    end
  end

  defp short(v), do: v |> inspect(limit: 3, printable_limit: 40) |> String.slice(0, 60)

  # A trial whose epochs had no validation loss, where other trials had one, measured
  # itself on another metric: it cannot be ranked with them.
  defp one_metric(trials, :auto, true) do
    Enum.map(trials, fn
      %{metric: "loss", status: status} = t when status != :failed ->
        Map.merge(t, %{
          status: :failed,
          value: nil,
          history: [],
          error: "reported no validation_loss, where other trials did"
        })

      t ->
        t
    end)
    |> Enum.map(&Map.delete(&1, :metric))
  end

  defp one_metric(trials, _metric, _validation), do: Enum.map(trials, &Map.delete(&1, :metric))

  defp pick([], _mode), do: nil
  defp pick(values, :min), do: Enum.min(values)
  defp pick(values, :max), do: Enum.max(values)

  @doc false
  # The measurements an epoch keeps for the metric: under `:auto` the validation loss and
  # the loss, which one decides once the trials are known.
  def keys(:auto), do: ["validation_loss", "loss"]
  def keys(metric), do: [to_string(metric)]

  @doc false
  # The metric's name: under `:auto` the validation loss, once any epoch reported one.
  def metric_name(:auto, validation?), do: if(validation?, do: "validation_loss", else: "loss")
  def metric_name(metric, _), do: to_string(metric)

  @doc false
  # Each epoch's value of the metric: a number, `:nan` when it was not a finite number, or
  # `:absent` when that epoch did not report it (validated every few epochs).
  def entries(measured, name) do
    Enum.map(measured, fn m ->
      case Map.fetch(m, name) do
        :error -> :absent
        {:ok, v} when is_float(v) or is_integer(v) -> v * 1.0
        {:ok, _} -> :nan
      end
    end)
  end

  @doc false
  # The curve of a trial: the value of each epoch that reported the metric (nil if not a number).
  def history(entries),
    do: for(e <- entries, e != :absent, do: if(e == :nan, do: nil, else: e))

  defp finite(entries), do: Enum.filter(entries, &is_float/1)

  defp metric_name(:auto), do: "auto"
  defp metric_name(metric), do: to_string(metric)

  defp default_mode(:auto), do: :min
  defp default_mode(metric), do: Tycho.Metric.mode(metric)

  ## Listening and pruning

  defp prune_options(opts) do
    warmup = Keyword.get(opts, :prune_warmup, 0.25)

    unless is_number(warmup) and warmup >= 0 and warmup <= 1,
      do:
        raise(
          ArgumentError,
          "prune_warmup must be a share of the epochs, from 0 to 1, got: #{inspect(warmup)}"
        )

    case Keyword.get(opts, :prune, false) do
      false -> nil
      :median -> %{warmup: warmup, min_trials: 4}
      other -> raise ArgumentError, "prune must be false or :median, got: #{inspect(other)}"
    end
  end

  defp observe(measurements, meta, state, runs, metric, given, prune) do
    run = Map.get(meta, :run)

    case {Map.has_key?(runs, run), Map.get(meta, :type)} do
      {true, :start} ->
        Agent.update(state, fn all ->
          all
          |> Map.update!(:mode, &Tycho.Metric.adopt(&1, given, metric, meta))
          |> Map.put(run, %{
            measured: [],
            names: MapSet.new(),
            pruned: false,
            epochs: meta[:epochs]
          })
        end)

      {true, :epoch} ->
        kept = Map.take(measurements, keys(metric))

        stop? =
          Agent.get_and_update(state, fn all ->
            all = Map.update!(all, :mode, &Tycho.Metric.adopt(&1, given, metric, meta))
            all = %{all | validation: all.validation or Map.has_key?(kept, "validation_loss")}

            entry =
              Map.get(all, run, %{measured: [], names: MapSet.new(), pruned: false, epochs: nil})

            names = for {k, _} <- measurements, is_binary(k), into: entry.names, do: k
            entry = %{entry | measured: [kept | entry.measured], names: names}
            name = metric_name(metric, all.validation)

            stop? =
              prune != nil and not entry.pruned and
                prune?(entry, run, all, all.mode, prune, name)

            entry = if stop?, do: %{entry | pruned: true}, else: entry
            {stop?, Map.put(all, run, entry)}
          end)

        if stop?, do: Tycho.Control.request(run, :stop)

      _ ->
        :ok
    end

    :ok
  end

  # The median stopping rule: worse than the median of the others' best values at the
  # same epoch. Epochs that did not measure the metric (validated every few epochs) wait.
  defp prune?(entry, run, all, mode, %{warmup: warmup, min_trials: min_trials}, name) do
    k = length(entry.measured)
    warm = max(2, ceil(warmup * (entry.epochs || 0)))
    mine = entries(entry.measured, name)
    best = mine |> finite() |> pick(mode)

    others =
      for {other, %{measured: m}} <- all,
          other != run,
          length(m) >= k,
          best = m |> Enum.reverse() |> Enum.take(k) |> entries(name) |> finite() |> pick(mode),
          best != nil,
          do: best

    cond do
      k < warm or length(others) + 1 < min_trials -> false
      best == nil -> Enum.any?(mine, &(&1 == :nan))
      true -> worse?(best, median(others), mode)
    end
  end

  defp worse?(a, b, :min), do: a > b
  defp worse?(a, b, :max), do: a < b

  defp median(values) do
    sorted = Enum.sort(values)
    n = length(sorted)
    mid = div(n, 2)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, mid),
      else: (Enum.at(sorted, mid - 1) + Enum.at(sorted, mid)) / 2
  end

  ## The space

  @doc false
  def normalize_space(space) when is_map(space) or is_list(space) do
    twice =
      space
      |> Enum.map(&to_string(elem(&1, 0)))
      |> Enum.frequencies()
      |> Enum.filter(&(elem(&1, 1) > 1))

    if twice != [],
      do:
        raise(
          ArgumentError,
          "a hyperparameter given twice: #{twice |> Enum.map_join(", ", &elem(&1, 0))}"
        )

    space
    |> Enum.map(fn {name, spec} -> {name, spec(name, spec)} end)
    |> Enum.sort_by(fn {name, _} -> to_string(name) end)
  end

  defp spec(_name, {:choice, [_ | _]} = spec), do: spec
  defp spec(_name, {:fixed, _} = spec), do: spec

  defp spec(_name, {:log, lo, hi}) when is_number(lo) and is_number(hi) and lo > 0 and hi > lo,
    do: {:log, lo * 1.0, hi * 1.0}

  defp spec(_name, {:float, lo, hi}) when is_number(lo) and is_number(hi) and hi > lo,
    do: {:float, lo * 1.0, hi * 1.0}

  defp spec(_name, {:int, lo, hi}) when is_integer(lo) and is_integer(hi) and hi >= lo,
    do: {:int, lo, hi}

  defp spec(_name, {:log_int, lo, hi})
       when is_integer(lo) and is_integer(hi) and lo > 0 and hi >= lo,
       do: {:log_int, lo, hi}

  defp spec(name, {kind, _, _} = spec) when kind in [:log, :float, :int, :log_int],
    do: raise(ArgumentError, "invalid range for #{inspect(name)}: #{inspect(spec)}")

  defp spec(_name, [_ | _] = choices), do: {:choice, choices}

  defp spec(name, []),
    do:
      raise(
        ArgumentError,
        "no choices for #{inspect(name)}: for an empty list as such, {:fixed, []}"
      )

  defp spec(_name, value), do: {:fixed, value}

  @doc false
  # The space for the browser: [%{name, kind, lo, hi, choices}].
  def describe(space) do
    for {name, spec} <- space do
      base = %{name: to_string(name), kind: Atom.to_string(elem(spec, 0))}

      case spec do
        {:choice, choices} -> Map.put(base, :choices, Enum.map(choices, &label/1))
        {:fixed, value} -> Map.put(base, :value, label(value))
        {_, lo, hi} -> Map.merge(base, %{lo: lo, hi: hi})
      end
    end
  end

  @doc false
  def label(v) when is_binary(v), do: v
  def label(v) when is_atom(v), do: Atom.to_string(v)
  def label(v) when is_number(v), do: v
  def label(v), do: inspect(v)

  @doc """
  `n` configurations from the space, with the given sampler (`:random`, `:latin` or
  `:halton`) and seed. The same arguments always give the same configurations.

      iex> space = %{layers: [1, 2, 3], activation: [:relu, :tanh]}
      iex> Tycho.Search.sample(space, 3, :halton)
      [
        %{layers: 2, activation: :relu},
        %{layers: 1, activation: :tanh},
        %{layers: 3, activation: :relu}
      ]
  """
  def sample(space, n, sampler \\ :random, seed \\ 0) do
    space = normalize_space(space)
    dims = length(space)
    units = units(sampler, n, dims, seed)

    for u <- units do
      space
      |> Enum.zip(u)
      |> Map.new(fn {{name, spec}, x} -> {name, value(spec, x)} end)
    end
  end

  defp units(:random, n, dims, seed) do
    state = :rand.seed_s(:exsss, {seed, 7, 13})

    {points, _} =
      Enum.map_reduce(1..n//1, state, fn _, st ->
        Enum.map_reduce(1..dims//1, st, fn _, st -> :rand.uniform_s(st) end)
      end)

    points
  end

  defp units(:latin, n, dims, seed) do
    state = :rand.seed_s(:exsss, {seed, 17, 29})

    {columns, _} =
      Enum.map_reduce(1..dims//1, state, fn _, st ->
        {order, st} = shuffle(Enum.to_list(0..(n - 1)), st)

        Enum.map_reduce(order, st, fn slice, st ->
          {u, st} = :rand.uniform_s(st)
          {(slice + u) / n, st}
        end)
      end)

    if dims == 0,
      do: List.duplicate([], n),
      else: columns |> Enum.zip() |> Enum.map(&Tuple.to_list/1)
  end

  defp units(:halton, n, dims, seed) do
    primes = Enum.take([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47], dims)

    if length(primes) < dims,
      do: raise(ArgumentError, "the :halton sampler supports up to 15 hyperparameters")

    # Every digit of every dimension goes through a permutation drawn from the seed (random
    # digit scrambling, as scipy's). Plain, the dimensions of the larger primes rise together
    # when there are fewer trials than the prime: with 8 hyperparameters and 10 trials, two
    # of them moved as one and one covered half of its range.
    {perms, _} =
      Enum.map_reduce(primes, :rand.seed_s(:exsss, {seed, 3, 5}), fn p, st ->
        Enum.map_reduce(1..ceil(53 / :math.log2(p)), st, fn _, st ->
          {perm, st} = shuffle(Enum.to_list(0..(p - 1)), st)
          {List.to_tuple(perm), st}
        end)
      end)

    for i <- 0..(n - 1)//1 do
      Enum.zip_with(primes, perms, &scrambled(i, &1, &2))
    end
  end

  defp units(other, _, _, _),
    do: raise(ArgumentError, "sampler must be :random, :latin or :halton, got: #{inspect(other)}")

  # The radical inverse of i in base p, each digit through its permutation.
  defp scrambled(i, p, perms) do
    {x, _, _} =
      Enum.reduce(perms, {0.0, i, 1 / p}, fn perm, {acc, rest, f} ->
        {acc + f * elem(perm, rem(rest, p)), div(rest, p), f / p}
      end)

    min(x, 1.0)
  end

  defp shuffle(list, st) do
    {keyed, st} =
      Enum.map_reduce(list, st, fn x, st ->
        {u, st} = :rand.uniform_s(st)
        {{u, x}, st}
      end)

    {keyed |> Enum.sort() |> Enum.map(&elem(&1, 1)), st}
  end

  defp value({:log, lo, hi}, u),
    do: :math.exp(:math.log(lo) + u * (:math.log(hi) - :math.log(lo)))

  defp value({:float, lo, hi}, u), do: lo + u * (hi - lo)
  defp value({:int, lo, hi}, u), do: min(hi, lo + floor(u * (hi - lo + 1)))

  defp value({:log_int, lo, hi}, u) do
    x = :math.exp(:math.log(lo) + u * (:math.log(hi + 1) - :math.log(lo)))
    x |> floor() |> max(lo) |> min(hi)
  end

  defp value({:choice, choices}, u),
    do: Enum.at(choices, min(length(choices) - 1, floor(u * length(choices))))

  defp value({:fixed, value}, _u), do: value

  ## Results

  @doc """
  The best trial with a value (`nil` if none has one), leaving out the failed ones (a
  training that diverged is one). `mode` is `:min` or `:max`.

      iex> trials = [%{run: "a", value: 0.3}, %{run: "b", value: 0.2}, %{run: "c", value: nil}]
      iex> Tycho.Search.best(trials, :min).run
      "b"
  """
  def best(trials, mode) do
    trials
    |> Enum.filter(&(is_number(&1.value) and Map.get(&1, :status) != :failed))
    |> case do
      [] -> nil
      ok -> if mode == :min, do: Enum.min_by(ok, & &1.value), else: Enum.max_by(ok, & &1.value)
    end
  end

  @doc """
  How much each hyperparameter seems to matter, from 0 to 1, over the completed and
  pruned trials (at least 5; a pruned trial counts with its value when it stopped, which
  is why it stopped; one that diverged, or has no value, as the worst): the multiple
  correlation between the hyperparameter and the rank of the result, for numbers with a
  curve through their ranks (a learning rate is often best in the middle of its range), for
  choices with the mean of each one. It is adjusted for what chance explains, so one that
  does nothing is mostly at 0, but not always: with few trials chance explains a lot.
  `beyond_chance/3` says which ones chance would not explain. Blind to interactions: a hint
  of where to look, not a verdict.
  """
  def importance(trials, space, mode) do
    trials |> fits(space, mode) |> Map.new(fn {name, {r, _p}} -> {name, r} end)
  end

  @doc """
  The hyperparameters whose `importance/3` chance would not explain: an F test of each
  fit, at 5% for all of them together (Bonferroni), names sorted.

  In simulations with ten trials and four hyperparameters that do nothing, one of them
  reached an importance of 0.5 or more in nearly half of the searches, and stood out from
  chance in 4 in 100. With thirty trials an effect as large as the noise stands out in 90
  searches in 100, with ten in 13. On searches of 30 trials over real trainings (six sets of public data), the
  learning rate stood out in 56 to 98 of 100, a hyperparameter that did nothing in 0 to 2.
  """
  def beyond_chance(trials, space, mode) do
    fits = fits(trials, space, mode)

    for {name, {_r, p}} <- fits, p <= 0.05 / max(map_size(fits), 1), do: name
  end

  defp fits(trials, space, mode) do
    done =
      Enum.filter(trials, &(&1.status in [:completed, :pruned] or Map.get(&1, :diverged, false)))

    if length(done) < 5 do
      %{}
    else
      worst = if mode == :min, do: :infinity, else: :neg_infinity

      scores =
        done
        |> Enum.map(&if(Map.get(&1, :diverged, false), do: worst, else: &1.value || worst))
        |> ranks(mode)

      for {name, spec} <- normalize_space(space), elem(spec, 0) != :fixed, into: %{} do
        values = Enum.map(done, &Map.fetch!(&1.config, name))
        {to_string(name), score(spec, values, scores)}
      end
    end
  end

  # 0 for the best result, rising toward the worst; ties share their mean rank.
  defp ranks(values, mode) do
    key = fn
      :infinity -> {1, 0}
      :neg_infinity -> {1, 0}
      # + 0.0: -0.0 and 0.0 are a tie.
      v -> {0, if(mode == :min, do: v, else: -v) * 1.0 + 0.0}
    end

    numeric_ranks(Enum.map(values, key))
  end

  defp numeric_ranks(keys) do
    keys
    |> Enum.with_index()
    |> Enum.sort()
    |> Enum.chunk_by(&elem(&1, 0))
    |> Enum.reduce({[], 0}, fn group, {acc, start} ->
      mean = start + (length(group) - 1) / 2
      {acc ++ Enum.map(group, fn {_, i} -> {i, mean} end), start + length(group)}
    end)
    |> elem(0)
    |> Enum.sort()
    |> Enum.map(&elem(&1, 1))
  end

  defp score({:choice, _}, values, scores) do
    mean = Enum.sum(scores) / length(scores)
    total = scores |> Enum.map(&((&1 - mean) ** 2)) |> Enum.sum()
    terms = length(Enum.uniq(values)) - 1

    between =
      values
      |> Enum.zip(scores)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Enum.map(fn {_, group} ->
        length(group) * (Enum.sum(group) / length(group) - mean) ** 2
      end)
      |> Enum.sum()

    if total > 0, do: fit(between / total, length(scores), terms), else: {0.0, 1.0}
  end

  # The logs have the same ranks, so the scale makes no difference here.
  defp score(_, values, scores) do
    x = values |> Enum.map(&{0, &1 * 1.0 + 0.0}) |> numeric_ranks() |> centered()
    x2 = x |> Enum.map(&(&1 * &1)) |> centered()
    y = centered(scores)

    # What the square adds to the line: what is left of it without the line.
    lean = if dot(x, x) > 0, do: dot(x, x2) / dot(x, x), else: 0.0
    bend = Enum.zip_with(x, x2, &(&2 - lean * &1))

    # With two values the square is a line too.
    terms = Enum.filter([x, bend], &(dot(&1, &1) > 1.0e-9 * (1 + dot(x2, x2))))

    if dot(y, y) > 0 do
      terms
      |> Enum.map(&(dot(&1, y) ** 2 / dot(&1, &1) / dot(y, y)))
      |> Enum.sum()
      |> fit(length(y), length(terms))
    else
      {0.0, 1.0}
    end
  end

  # The adjusted multiple correlation, from the share of the variance that `terms` explain of
  # `n` trials, and the F test's p of that share; with nothing left to judge by, {0, 1}.
  defp fit(_share, n, terms) when terms == 0 or n - terms - 1 <= 0, do: {0.0, 1.0}

  defp fit(share, n, terms) do
    rest = n - terms - 1
    adjusted = 1 - (1 - share) * (n - 1) / rest

    p =
      if share >= 1,
        do: 0.0,
        else: Tycho.Seeds.f_tail(share / terms / ((1 - share) / rest), terms, rest)

    {adjusted |> max(0.0) |> min(1.0) |> :math.sqrt() |> Float.round(6), p}
  end

  defp centered(values) do
    mean = Enum.sum(values) / length(values)
    Enum.map(values, &(&1 - mean))
  end

  defp dot(a, b), do: a |> Enum.zip_with(b, &(&1 * &2)) |> Enum.sum()

  @doc """
  The trials as plain rows (one map per trial, hyperparameters as columns, best first),
  for `Kino.DataTable.new/1` or a CSV.
  """
  def rows(%{trials: trials, mode: mode}) do
    own = ~w(trial value status epochs)

    trials
    |> Enum.sort_by(&{&1.value == nil, if(mode == :min, do: &1.value, else: -(&1.value || 0))})
    |> Enum.map(fn t ->
      t.config
      |> Map.new(fn {k, v} ->
        k = to_string(k)
        # A hyperparameter named like a column of the trial keeps its own column.
        {if(k in own, do: "hyperparameter #{k}", else: k), label(v)}
      end)
      |> Map.merge(%{
        "trial" => t.trial,
        "value" => t.value,
        "status" => Atom.to_string(t.status),
        "epochs" => t.epochs
      })
    end)
  end
end
