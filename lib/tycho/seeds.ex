defmodule Tycho.Seeds do
  @moduledoc """
  Is the difference real, or luck of the seed? Trains each configuration over several
  seeds and compares them as distributions, not as single runs.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      result =
        Tycho.Seeds.run(
          [adam: Polaris.Optimizers.adam(learning_rate: 1.0e-3),
           sgd: Polaris.Optimizers.sgd(learning_rate: 1.0e-2)],
          fn optimizer, seed, run ->
            model
            |> Axon.Loop.trainer(:binary_cross_entropy, optimizer, seed: seed, log: 0)
            |> Tycho.Axon.attach(run: run, validation: {x_val, y_val})
            |> Axon.Loop.run(batches(seed), Axon.ModelState.empty(), epochs: 20)
          end,
          seeds: 20, max_concurrency: 4)

      Tycho.Seeds.verdict(result)
      #=> "sgd is better than adam in 18 of 20 seeds, by 0.4 to 1.1 points of
      #    validation_accuracy (95% interval of the mean gain)."

  The function trains one configuration with one seed, under the run name it receives,
  as in `Tycho.Search.run/3`: the comparison listens to that run's epoch events (or
  takes the number the function returns). `Tycho.Kino.Seeds` draws it as it runs.
  To see on which examples two of them differ, give their models to `Tycho.Versus`, all the
  runs of each.

  ## Seeds that are shared

  Each seed is given to every configuration. When the function uses it for everything
  random in the training (the initial weights: `seed:` of `Axon.Loop.trainer/4`; the
  order of the batches; dropout), two configurations with the same seed start from the
  same weights and see the same batches, and the comparison is **paired**: seed by
  seed, which removes the luck they share and finds smaller differences with fewer
  seeds. When they do not share seeds (runs from elsewhere, `from_runs/2`), or share
  fewer than half of them, the comparison is between the two distributions, over all their
  runs.

  The intervals are Student's t (Welch's when the seeds are not shared). When every seed
  gives the same gain (accuracies on a few examples), the interval has no width and says
  nothing: then how many seeds agree decides (the sign test). How sure, in simulations of
  equal configurations (normal, skewed, heavy tailed, in steps, one run in ten that stalls,
  two basins), compared seed by seed or apart, with 2 to 10 configurations: one was called
  better in 0 to 7 of 100 from 5 seeds; with 3 seeds and runs that land in one of two
  places, up to 18.

  Runs are started seed by seed (every configuration with seed 1, then with seed 2...),
  so with `max_concurrency` the configurations share the machine evenly and their times
  can be compared.

  The configurations are a keyword list (or a list of `{name, config}`), in the order
  they are compared, or a map, sorted by name; the first is the baseline. A
  configuration can be anything the function knows what to do with: an optimizer, a
  map of hyperparameters, a model.

  ## Many configurations

  Of ten configurations that are equally good, one looks better or worse than the baseline
  about three times in ten when each is judged on its own. The intervals of the comparisons are as much
  wider as it takes to hold for all of them together 95% of the time, so each one more
  configuration asks for a larger difference, or for more seeds. To choose among many, narrow
  them down first (`Tycho.Search`) and compare the few that are left here, on new seeds.

  ## Options

    * `:seeds`: how many (`20`: the seeds 1 to 20) or which (`[7, 11, 42]`); default 10;
    * `:metric`: the measurement compared (default: `"validation_loss"` when reported,
      from the epochs that report it, `"loss"` otherwise);
    * `:mode`: `:min` (lower is better) or `:max` (default: what the runs declare in
      `modes:` of `Tycho.Axon.attach/2`, or the metric's name, see `Tycho.better?/4`);
    * `:value`: which epoch's value is a run's result: `:last` (default) or `:best`
      (as if stopped early at the best epoch: flatters every run alike);
    * `:baseline`: the configuration the others are compared with (default: the
      first);
    * `:confidence`: of the intervals (default 0.95; those of the comparisons hold for all of
      them together, see "Many configurations"); `:resamples`: no longer used (the
      intervals were a bootstrap; they are Student's t), accepted as it was;
    * `:max_concurrency`: runs at the same time (default 1);
    * `:id`: a name for this comparison, in its events and run names. Two comparisons at
      the same time need ids of their own, or none.

  ## Result

  `%{runs: [run], groups: [group], comparisons: [comparison], baseline, metric, mode,
  value, confidence, resamples, scale}` (`scale` is 100 when the metric is told in
  points):

    * a run is `%{config, seed, run, value, status, epochs, history, seconds}`, `status`
      `:completed` or `:failed` (with `:error`), `value` `nil` when the metric was never
      a finite number (the run diverged);
    * a group sums up one configuration's runs: `n` (runs with a value), `diverged`,
      `failed`, `error` (of the first run that failed), `mean`, `std`, `median`, `q1`, `q3`,
      `min`, `max`, `ci` (`{lo, hi}`, Student's t interval of the mean, `nil` below 3),
      `best` and `worst` (`%{seed, run, value}`),
      `seconds` (mean time per run) and `curve` (per epoch: `n`, `mean`, `std`, `min`,
      `max` over the seeds);
    * a comparison is each other configuration against the baseline: `paired`, `n`,
      `wins`, `losses`, `ties` (seeds where `other` is better, worse, equal), `gain`
      (the mean gain of `other` over `baseline`, positive when `other` is better, in the
      metric's units), `ci`, `p` (the sign test, paired only), `superiority` (the share
      of pairs of runs where `other` is better), `time_ratio`, `better` (the name of
      the better one, `nil` within the noise) and `verdict`.

  ## Events

  `%{type: :seeds_start}`, `:seed_start`, `:seed_done` and `:seeds_done`, each with
  `seeds:` (the id).
  """

  @doc "Runs every configuration over every seed and compares them (see the moduledoc)."
  def run(configs, fun, opts \\ []) when is_function(fun, 3) do
    Tycho.Args.options!(
      opts,
      ~w(seeds metric mode value baseline confidence resamples max_concurrency id)a,
      "Tycho.Seeds.run/3"
    )

    configs = normalize_configs(configs)
    seeds = seeds(Keyword.get(opts, :seeds, 10))
    metric = Keyword.get(opts, :metric, :auto)
    given = Tycho.Metric.mode!(opts[:mode], "Tycho.Seeds.run/3")
    mode = given || default_mode(metric)
    id = Keyword.get(opts, :id, make_ref())
    pick = value_option(Keyword.get(opts, :value, :last))

    # Two comparisons under one id would hear each other's runs.
    if Tycho.hold({__MODULE__, id}) == :held,
      do:
        raise(
          ArgumentError,
          "Tycho.Seeds.run/3: id: #{inspect(id)} is the id of a comparison running now; " <>
            "give each comparison at the same time its own"
        )

    prefix = run_prefix(id)

    jobs =
      for seed <- seeds, {name, config} <- configs do
        %{config: name, value: config, seed: seed, run: "#{prefix}#{name} seed #{seed}"}
      end

    by_run = Map.new(jobs, &{&1.run, &1})
    # Per run, what it reported; and the mode, which a run may declare.
    {:ok, state} = Agent.start_link(fn -> %{mode: mode} end)
    listener = {__MODULE__, id}
    Tycho.listen(listener, &observe(&1, &2, state, by_run, metric, given))

    Tycho.emit(%{}, %{
      type: :seeds_start,
      seeds: id,
      configs: Enum.map(configs, &elem(&1, 0)),
      seed_list: seeds,
      total: length(jobs),
      metric: metric_name(metric),
      mode: mode,
      value: pick,
      baseline: opts |> Keyword.get(:baseline, elem(hd(configs), 0)) |> label(),
      confidence: Keyword.get(opts, :confidence, 0.95),
      resamples: Keyword.get(opts, :resamples, 2000)
    })

    {runs, mode} =
      try do
        runs =
          jobs
          |> Task.async_stream(&one(&1, fun, state, pick, id, metric),
            max_concurrency: Keyword.get(opts, :max_concurrency, 1),
            timeout: :infinity,
            ordered: true
          )
          |> Enum.map(fn {:ok, run} -> run end)

        {one_metric(runs), Agent.get(state, & &1.mode)}
      after
        Tycho.stop(listener)
        Tycho.let_go({__MODULE__, id})
        Agent.stop(state)
      end

    result =
      summarize(
        runs,
        opts
        |> Keyword.take([:baseline, :confidence, :resamples])
        |> Keyword.merge(
          metric: resolved_metric(metric, runs),
          mode: mode,
          value: pick,
          configs: Enum.map(configs, &elem(&1, 0))
        )
      )

    Tycho.emit(%{}, %{
      type: :seeds_done,
      seeds: id,
      verdicts: Enum.map(result.comparisons, & &1.verdict)
    })

    result
  end

  defp normalize_configs(configs) when is_map(configs),
    do: configs |> Enum.sort_by(&to_string(elem(&1, 0))) |> normalize_configs()

  defp normalize_configs([_, _ | _] = configs) do
    if Keyword.keyword?(configs) or Enum.all?(configs, &match?({_, _}, &1)) do
      names = Enum.map(configs, fn {name, _} -> label(name) end)

      if length(Enum.uniq(names)) < length(names),
        do: raise(ArgumentError, "configuration names must differ, got: #{inspect(names)}")

      Enum.zip(names, Enum.map(configs, &elem(&1, 1)))
    else
      raise ArgumentError, "configurations must be name => config pairs, got: #{inspect(configs)}"
    end
  end

  defp normalize_configs(configs),
    do:
      raise(
        ArgumentError,
        "give at least two configurations, as a map or keyword list, got: #{inspect(configs)}"
      )

  defp seeds(n) when is_integer(n) and n > 0, do: Enum.to_list(1..n)

  defp seeds([_ | _] = list) do
    if Enum.all?(list, &is_integer/1) and length(Enum.uniq(list)) == length(list),
      do: list,
      else: raise(ArgumentError, "seeds must be distinct integers, got: #{inspect(list)}")
  end

  defp seeds(other),
    do: raise(ArgumentError, "seeds must be a count or a list, got: #{inspect(other)}")

  defp value_option(v) when v in [:last, :best], do: v

  defp value_option(v),
    do: raise(ArgumentError, "value must be :last or :best, got: #{inspect(v)}")

  # "adam seed 1"; when another comparison without an `:id` is running, which would hear
  # the same names, "seeds N adam seed 1". Each holds its id from before the names are
  # chosen, so two that start together each see the other.
  defp run_prefix(id) when is_reference(id) do
    others = Tycho.holders(&match?({__MODULE__, ref} when is_reference(ref) and ref != id, &1))
    if others == [], do: "", else: "seeds #{:erlang.unique_integer([:positive])} "
  end

  defp run_prefix(id), do: "#{id} "

  defp metric_name(:auto), do: "auto"
  defp metric_name(metric), do: to_string(metric)

  defp default_mode(:auto), do: :min
  defp default_mode(metric), do: Tycho.Metric.mode(metric)

  # Some runs reported a validation loss and others only the loss: those cannot be
  # compared, and are left out.
  defp one_metric(runs) do
    if Enum.any?(runs, &(&1[:metric] == "validation_loss")) do
      Enum.map(runs, fn
        %{metric: "loss", status: :completed} = run ->
          Map.merge(run, %{
            value: nil,
            status: :failed,
            error: "reported no validation_loss, where other runs did"
          })

        run ->
          run
      end)
    else
      runs
    end
  end

  defp resolved_metric(:auto, runs) do
    if Enum.any?(runs, &(&1[:metric] == "validation_loss")),
      do: "validation_loss",
      else: "loss"
  end

  defp resolved_metric(metric, _runs), do: to_string(metric)

  @doc false
  def label(v) when is_binary(v), do: v
  def label(v) when is_atom(v), do: Atom.to_string(v)
  def label(v), do: inspect(v)

  defp observe(measurements, meta, state, by_run, metric, given) do
    run = Map.get(meta, :run)

    case {Map.has_key?(by_run, run), Map.get(meta, :type)} do
      {true, :start} ->
        Agent.update(state, fn all ->
          all
          |> Map.update!(:mode, &Tycho.Metric.adopt(&1, given, metric, meta))
          |> Map.put(run, %{epochs: []})
        end)

      {true, :epoch} ->
        Agent.update(state, fn all ->
          all = Map.update!(all, :mode, &Tycho.Metric.adopt(&1, given, metric, meta))
          entry = Map.get(all, run, %{epochs: []})
          Map.put(all, run, %{entry | epochs: [measurements | entry.epochs]})
        end)

      _ ->
        :ok
    end

    :ok
  end

  defp one(job, fun, state, pick, id, metric) do
    # The names repeat from a comparison to the next: one stopped in the last would stop
    # this one, if the training does not say it starts.
    Tycho.Control.reset(job.run)

    Tycho.emit(%{}, %{
      type: :seed_start,
      seeds: id,
      run: job.run,
      config: job.config,
      seed: job.seed
    })

    t0 = System.monotonic_time()

    {returned, error} =
      try do
        {fun.(job.value, job.seed, job.run), nil}
      rescue
        e -> {nil, Exception.message(e)}
      catch
        kind, reason -> {nil, Exception.format_banner(kind, reason)}
      end

    seconds =
      System.convert_time_unit(System.monotonic_time() - t0, :native, :microsecond) / 1.0e6

    {seen, mode} = Agent.get(state, &{Map.get(&1, job.run, %{epochs: []}), &1.mode})
    epochs = Enum.reverse(seen.epochs)
    {entries, name} = entries(epochs, metric)
    history = Enum.map(entries, &finite/1)

    # A number that is not one is an answer too: the run diverged.
    diverged? = returned in [:nan, :infinity, :neg_infinity]

    error =
      cond do
        error != nil or is_number(returned) or diverged? ->
          error

        # Neither a number nor an epoch: the training did not say which run it is.
        epochs == [] ->
          "no epoch event for run #{inspect(job.run)} and no number returned: give the run " <>
            "name to the training (Tycho.Axon.attach(run: run)) or return the metric"

        true ->
          absent(entries, name, epochs)
      end

    value =
      cond do
        error != nil or diverged? -> nil
        is_number(returned) -> returned * 1.0
        true -> pick_value(entries, pick, mode)
      end

    run = %{
      config: job.config,
      seed: job.seed,
      run: job.run,
      value: value,
      status: if(error, do: :failed, else: :completed),
      epochs: length(history),
      history: history,
      seconds: seconds,
      metric: name
    }

    run = if error, do: Map.put(run, :error, error), else: run

    Tycho.emit(
      if(is_number(value), do: %{"value" => value}, else: %{}),
      Map.merge(Map.drop(run, [:history]), %{type: :seed_done, seeds: id, mode: mode})
    )

    run
  end

  # Per epoch, the metric's value as reported (`:absent` when that epoch did not report it),
  # and its name. Without `metric:`, the validation loss if any epoch reported one, the loss
  # otherwise: never the one for some epochs and the other for the rest (the training loss
  # of an epoch without validation would be taken for its result, or for its best).
  defp entries(epochs, metric) do
    name =
      case metric do
        :auto ->
          if Enum.any?(epochs, &Map.has_key?(&1, "validation_loss")),
            do: "validation_loss",
            else: "loss"

        m ->
          to_string(m)
      end

    {Enum.map(epochs, &Map.get(&1, name, :absent)), name}
  end

  defp finite(v) when is_number(v), do: v * 1.0
  defp finite(_), do: nil

  # Epochs that never reported the metric are not a run that diverged.
  defp absent(entries, name, epochs) do
    if entries != [] and Enum.all?(entries, &(&1 == :absent)) do
      seen = epochs |> Enum.flat_map(&Map.keys/1) |> Enum.uniq() |> Enum.map(&to_string/1)

      "no #{inspect(name)} in its epochs (they had #{Enum.map_join(seen, ", ", &inspect/1)}): " <>
        "give metric: one of those"
    end
  end

  # A run's result: the last value reported (nil if it is not finite: the run ended
  # diverged), or the best.
  defp pick_value(entries, pick, mode) do
    case Enum.reject(entries, &(&1 == :absent)) do
      [] ->
        nil

      reported when pick == :last ->
        finite(List.last(reported))

      reported ->
        case Enum.filter(reported, &is_number/1) do
          [] -> nil
          values -> if mode == :min, do: Enum.min(values), else: Enum.max(values)
        end
    end
  end

  ## From recorded runs

  @doc """
  The same comparison over runs already trained and recorded (`Tycho.Runs.list/2`):
  grouped by a hyperparameter, with the seed from another.

      "runs"
      |> Tycho.Runs.list(tag: "optimizers")
      |> Tycho.Seeds.from_runs(group: :optimizer, seed: :seed)

  Options:
    * `:group`: a hyperparameter's name, or a function of the run (default: the run's
      name without its `" seed N"` ending, as `run/3` names runs);
    * `:seed`: a hyperparameter's name, or a function of the run (default `:seed`, else
      the `"seed N"` in the run's name); runs of two groups with the same seed are
      paired;
    * `:metric`, `:mode`, `:value`, `:baseline`, `:confidence`, `:resamples`: as in
      `run/3`.

  A run's time is its recorded duration; runs that did not complete (`:interrupted`,
  `:stopped`, `:running`) count as failed.
  """
  def from_runs(runs, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(group seed metric mode value baseline confidence resamples)a,
      "Tycho.Seeds.from_runs/2"
    )

    metric = Keyword.get(opts, :metric, :auto)
    modes = Enum.reduce(runs, %{}, &Map.merge(&1.modes, &2))

    mode =
      Tycho.Metric.mode!(opts[:mode], "Tycho.Seeds.from_runs/2") ||
        if(metric == :auto, do: :min, else: Tycho.Metric.mode(metric, modes))

    pick = value_option(Keyword.get(opts, :value, :last))
    group = Keyword.get(opts, :group, &default_group/1)
    seed = Keyword.get(opts, :seed, :seed)

    runs =
      runs
      |> Enum.sort_by(&(&1.started_at && DateTime.to_unix(&1.started_at, :microsecond)))
      |> Enum.with_index()
      |> Enum.map(fn {run, i} ->
        epochs = Enum.map(run.history, & &1.metrics)
        {entries, name} = entries(epochs, metric)

        error =
          if run.status in [:completed, :halted],
            do: absent(entries, name, epochs),
            else: "it ended #{run.status}"

        completed? = error == nil

        config =
          case attribute(run, group) do
            nil ->
              raise ArgumentError,
                    "run #{inspect(run.name)} has no #{inspect(group)} to group it by " <>
                      "(its hyperparameters: #{inspect(run.hyperparams)})"

            value ->
              label(value)
          end

        %{
          config: config,
          seed: attribute(run, seed) || seed_from_name(run.name) || -i - 1,
          run: run.name,
          value: if(completed?, do: pick_value(entries, pick, mode)),
          status: if(completed?, do: :completed, else: :failed),
          epochs: length(entries),
          history: Enum.map(entries, &finite/1),
          seconds: run.duration_ms && run.duration_ms / 1000,
          metric: name
        }
        |> then(&if(error, do: Map.put(&1, :error, error), else: &1))
      end)
      |> one_metric()

    configs = runs |> Enum.map(& &1.config) |> Enum.uniq()

    summarize(
      runs,
      opts
      |> Keyword.take([:baseline, :confidence, :resamples])
      |> Keyword.merge(
        metric: resolved_metric(metric, runs),
        mode: mode,
        value: pick,
        configs: configs
      )
    )
  end

  defp attribute(run, fun) when is_function(fun, 1), do: fun.(run)

  defp attribute(run, key) do
    Enum.find_value(run.hyperparams, fn {k, v} -> to_string(k) == to_string(key) && v end)
  end

  defp default_group(run), do: String.replace(to_string(run.name), ~r/ seed -?\d+$/, "")

  defp seed_from_name(nil), do: nil

  defp seed_from_name(name) do
    case Regex.run(~r/ seed (-?\d+)$/, name) do
      [_, n] -> String.to_integer(n)
      nil -> nil
    end
  end

  ## Statistics

  @doc """
  Groups, comparisons and verdicts from a list of runs (`%{config, seed, value, ...}`, as
  in the result of `run/3`). `run/3` and `from_runs/2` call it; it is public for runs
  gathered some other way. Options: `:metric` (its name, for the verdicts), `:mode`,
  `:value`, `:baseline`, `:confidence`, `:resamples`, `:configs` (the order of the
  groups).
  """
  def summarize(runs, opts \\ []) do
    metric = to_string(Keyword.get(opts, :metric, "loss"))
    mode = Tycho.Metric.mode!(opts[:mode], "Tycho.Seeds.summarize/2") || default_mode(metric)
    confidence = Keyword.get(opts, :confidence, 0.95)
    resamples = Keyword.get(opts, :resamples, 2000)

    unless is_float(confidence) and confidence > 0 and confidence < 1,
      do: raise(ArgumentError, "confidence must be between 0 and 1, got: #{inspect(confidence)}")

    if runs == [] and opts[:configs] in [nil, []],
      do: raise(ArgumentError, "no runs to summarize")

    if bad = Enum.find(runs, &(Map.get(&1, :config) == nil)),
      do: raise(ArgumentError, "every run needs a :config, got: #{inspect(bad)}")

    runs =
      Enum.map(runs, &Map.merge(%{status: :completed, seconds: nil, history: [], run: nil}, &1))

    configs =
      Keyword.get_lazy(opts, :configs, fn -> runs |> Enum.map(& &1.config) |> Enum.uniq() end)

    by_config = Enum.group_by(runs, & &1.config)
    stats = %{mode: mode, confidence: confidence, resamples: resamples}

    groups = Enum.map(configs, &group(&1, Map.get(by_config, &1, []), stats))
    baseline = Keyword.get(opts, :baseline) || List.first(configs)
    baseline = label(baseline)

    unless baseline in configs,
      do: raise(ArgumentError, "no configuration named #{inspect(baseline)} to compare with")

    scale = scale(metric, runs)

    # Of ten that are equally good, one looks better or worse than the baseline about three
    # times in ten if each is judged on its own: the intervals hold for all the comparisons
    # together (Bonferroni).
    many = max(length(configs) - 1, 1)
    stats = %{stats | confidence: 1 - (1 - confidence) / many}

    comparisons =
      for other <- configs, other != baseline do
        compare(
          Enum.find(groups, &(&1.name == baseline)),
          Enum.find(groups, &(&1.name == other)),
          Map.get(by_config, baseline, []),
          Map.get(by_config, other, []),
          Map.merge(stats, %{metric: metric, scale: scale, told: confidence, many: many})
        )
      end

    %{
      runs: runs,
      groups: groups,
      comparisons: comparisons,
      baseline: baseline,
      metric: metric,
      mode: mode,
      value: Keyword.get(opts, :value, :last),
      confidence: confidence,
      resamples: resamples,
      scale: scale
    }
  end

  @doc "The verdicts of a result, one line per comparison."
  def verdict(%{comparisons: comparisons}), do: Enum.map_join(comparisons, "\n", & &1.verdict)

  defp group(name, runs, stats) do
    with_value = Enum.filter(runs, &is_number(&1.value))
    values = Enum.map(with_value, & &1.value)
    sorted = Enum.sort(values)
    n = length(values)
    times = runs |> Enum.map(& &1.seconds) |> Enum.filter(&is_number/1)

    ranked =
      Enum.sort_by(with_value, & &1.value, if(stats.mode == :min, do: :asc, else: :desc))

    %{
      name: name,
      runs: length(runs),
      n: n,
      failed: Enum.count(runs, &(&1.status == :failed)),
      error: Enum.find_value(runs, &(&1.status == :failed and Map.get(&1, :error))),
      diverged: Enum.count(runs, &(&1.status != :failed and not is_number(&1.value))),
      mean: mean(values),
      std: std(values),
      median: quantile(sorted, 0.5),
      q1: quantile(sorted, 0.25),
      q3: quantile(sorted, 0.75),
      min: List.first(sorted),
      max: List.last(sorted),
      ci: interval([values], &mean_se/1, stats),
      best: ranked |> List.first() |> brief(),
      worst: ranked |> List.last() |> brief(),
      seconds: mean(times),
      curve: curve(runs)
    }
  end

  defp brief(nil), do: nil
  defp brief(run), do: %{seed: run.seed, run: run.run, value: run.value}

  @doc false
  def curve(runs) do
    histories = Enum.map(runs, &Map.get(&1, :history, []))
    longest = histories |> Enum.map(&length/1) |> Enum.max(fn -> 0 end)

    for e <- 0..(longest - 1)//1 do
      values = for h <- histories, v = Enum.at(h, e), is_number(v), do: v

      %{
        epoch: e,
        n: length(values),
        mean: mean(values),
        std: std(values),
        min: Enum.min(values, fn -> nil end),
        max: Enum.max(values, fn -> nil end)
      }
    end
  end

  defp compare(a, b, runs_a, runs_b, stats) do
    xs = for r <- runs_a, is_number(r.value), do: r.value
    ys = for r <- runs_b, is_number(r.value), do: r.value
    # By seed, the seeds a configuration has once (no seed, or one given twice, pairs nothing).
    by_seed = fn runs ->
      runs
      |> Enum.filter(&(is_number(&1.value) and &1.seed != nil))
      |> Enum.group_by(& &1.seed, & &1.value)
      |> Map.filter(&match?({_, [_]}, &1))
      |> Map.new(fn {seed, [v]} -> {seed, v} end)
    end

    va = by_seed.(runs_a)
    vb = by_seed.(runs_b)
    shared = va |> Map.keys() |> Enum.filter(&Map.has_key?(vb, &1)) |> Enum.sort()
    # Paired on the seeds both have, when they are most of the runs: two seeds in common
    # out of twenty would leave out the other eighteen.
    paired = length(shared) >= 3 and 2 * length(shared) >= min(length(xs), length(ys))

    # Equal but for the last bits of a sum (0.7 summed six times and five) is equal.
    gain = fn x, y ->
      d = if stats.mode == :min, do: x - y, else: y - x
      if abs(d) <= 1.0e-12 * (abs(x) + abs(y)), do: 0.0, else: d
    end

    base = %{
      baseline: a.name,
      other: b.name,
      paired: paired,
      time_ratio: if(a.seconds && b.seconds && a.seconds > 0, do: b.seconds / a.seconds)
    }

    superiority =
      if xs != [] and ys != [] do
        wins =
          for x <- xs, y <- ys, reduce: 0.0 do
            acc -> acc + sign_score(gain.(x, y))
          end

        wins / (length(xs) * length(ys))
      end

    numbers =
      if paired do
        gains = Enum.map(shared, &gain.(va[&1], vb[&1]))
        wins = Enum.count(gains, &(&1 > 0))
        losses = Enum.count(gains, &(&1 < 0))

        %{
          n: length(gains),
          wins: wins,
          losses: losses,
          ties: length(gains) - wins - losses,
          gain: mean(gains),
          ci: interval([gains], &mean_se/1, stats),
          p: sign_test(wins, losses),
          gains: Enum.zip(shared, gains) |> Enum.map(fn {s, g} -> %{seed: s, gain: g} end)
        }
      else
        %{
          n: min(length(xs), length(ys)),
          wins: nil,
          losses: nil,
          ties: nil,
          gain: if(xs != [] and ys != [], do: gain.(mean(xs), mean(ys))),
          ci:
            if(xs != [] and ys != [],
              do:
                interval(
                  [xs, ys],
                  fn [x, y] ->
                    {gain.(mean(x), mean(y)),
                     :math.sqrt(std(x) ** 2 / length(x) + std(y) ** 2 / length(y))}
                  end,
                  stats
                )
            ),
          p: nil,
          gains: []
        }
      end

    c = base |> Map.merge(numbers) |> Map.put(:superiority, superiority)

    # With no spread at all (the same gain in every seed: accuracies on a few examples),
    # the interval has no width and says nothing; how many agree does: the sign test, or
    # how rarely every run of one would fall on one side by chance.
    flat_p =
      if c.paired,
        do: c.p,
        else: min(1.0, 2 / binomial(length(xs) + length(ys), length(xs)))

    sure = fn lo, hi ->
      hi - lo > 1.0e-9 * max(abs(lo), abs(hi)) or flat_p <= 1 - stats.confidence
    end

    better =
      case c.ci do
        {lo, hi} when c.n >= 3 and lo > 0 -> if sure.(lo, hi), do: b.name
        {lo, hi} when c.n >= 3 and hi < 0 -> if sure.(lo, hi), do: a.name
        _ -> nil
      end

    c = Map.put(c, :better, better)
    Map.put(c, :verdict, verdict_text(c, a, b, stats))
  end

  defp binomial(n, k), do: Enum.reduce(1..k//1, 1.0, fn i, acc -> acc * (n - k + i) / i end)

  defp sign_score(g) when g > 0, do: 1.0
  defp sign_score(g) when g == 0, do: 0.5
  defp sign_score(_), do: 0.0

  @doc false
  def sign_test(wins, losses) do
    n = wins + losses

    if n == 0 do
      1.0
    else
      k = min(wins, losses)

      {tail, _} =
        Enum.reduce(0..k//1, {0.0, :math.pow(0.5, n)}, fn i, {sum, p} ->
          {sum + p, p * (n - i) / (i + 1)}
        end)

      min(1.0, 2 * tail)
    end
  end

  ## The verdict

  defp verdict_text(%{n: n}, a, b, _stats) when n < 3 do
    all_failed = Enum.filter([a, b], &(&1.runs > 0 and &1.failed == &1.runs))
    diverged = Enum.filter([a, b], &(&1.n < 3 and &1.diverged >= 3 and 2 * &1.diverged > &1.runs))

    case diverged do
      # More seeds would fail the same way.
      [] when all_failed != [] ->
        said =
          Enum.map_join(
            all_failed,
            "; ",
            &"every run of #{&1.name} failed (#{&1.error || "no error given"})"
          )

        "Nothing to compare between #{a.name} and #{b.name}: #{said}."

      [] ->
        "Too few seeds to compare #{a.name} and #{b.name} (#{n} with a value in both): run " <>
          "more." <> lost(a, b)

      # More seeds would say the same.
      often ->
        said = Enum.map_join(often, ", and ", &"#{&1.name} in #{&1.diverged} of #{&1.runs} runs")

        "Nothing to compare between #{a.name} and #{b.name}: the training diverged with #{said}. " <>
          "Lower the learning rate there first."
    end
  end

  defp verdict_text(c, a, b, stats) do
    {lo, hi} = c.ci
    unit = unit(stats)
    of = " #{unit}#{stats.metric}"
    pct = round(stats.told * 100)

    interval =
      "#{pct}% interval of the mean gain" <>
        if(stats.many > 1, do: ", for the #{stats.many} comparisons together", else: "")

    main =
      case c.better do
        nil when hi - lo <= 1.0e-9 * max(abs(lo), abs(hi)) ->
          flat(c, a, b, lo, stats)

        nil ->
          {w, total} = if c.paired, do: {c.wins, c.n}, else: {nil, nil}

          share =
            if c.paired,
              do: "#{b.name} is better in #{w} of #{total} seeds",
              else: "#{b.name} is better in #{round(c.superiority * 100)}% of pairs of runs"

          "The difference between #{a.name} and #{b.name} is within the seeds' noise: " <>
            "#{share}, and the mean gain is between #{range(lo, hi, stats.scale, "and")}#{of}." <>
            often(c, b, stats)

        winner ->
          {loser, lo, hi, wins} =
            if winner == b.name,
              do: {a.name, lo, hi, c.wins},
              else: {b.name, -hi, -lo, c.losses}

          how =
            if c.paired,
              do: "in #{wins} of #{c.n} seeds, ",
              else: ""

          "#{winner} is better than #{loser} #{how}by #{range(lo, hi, stats.scale)}#{of} " <>
            "(#{interval}#{if c.paired, do: "", else: "; the seeds were not shared"})." <>
            disagree(c, stats)
      end

    main <> lost(a, b) <> time(c, a, b)
  end

  defp flat(c, a, b, gain, stats) do
    {winner, loser} = if gain > 0, do: {b.name, a.name}, else: {a.name, b.name}
    by = "#{range(abs(gain), abs(gain), stats.scale)} #{unit(stats)}#{stats.metric}"

    cond do
      gain == 0 and c.paired ->
        "No difference between #{a.name} and #{b.name}: they end at the same " <>
          "#{stats.metric} with every seed."

      gain == 0 ->
        "No difference between #{a.name} and #{b.name}: all their runs end at the same " <>
          "#{stats.metric}."

      c.paired ->
        "The difference between #{a.name} and #{b.name} is within the seeds' noise: " <>
          "#{winner} is better with each of the #{c.n} seeds, by #{by} every time, but so few " <>
          "seeds can agree by chance."

      true ->
        "The difference between #{a.name} and #{b.name} is within the seeds' noise: every " <>
          "run of #{winner} is #{by} better than every run of #{loser}, but so few runs can " <>
          "fall that way by chance."
    end
  end

  # The mean can be carried by a few seeds: say so when the seeds do not agree.
  defp disagree(%{paired: true, p: p} = c, stats) when p > 1 - stats.told do
    against = if c.better == c.other, do: c.losses, else: c.wins

    if against > 0,
      do:
        " But #{against} of #{c.n} seeds go the other way (sign test p = #{num(p, 2)}): " <>
          "the mean may rest on a few seeds.",
      else: ""
  end

  defp disagree(_, _), do: ""

  # The sign test sees what the mean does not: one side wins more often, by little or
  # unevenly.
  defp often(%{paired: true, p: p} = c, b, stats) when p <= 1 - stats.confidence do
    side = if c.wins > c.losses, do: b.name, else: c.baseline

    " The sign test does see a difference (p = #{num(p, 3)}): #{side} is better more often " <>
      "than not, but by too little, or too unevenly, for the mean to be sure."
  end

  defp often(_, _, _), do: ""

  defp lost(a, b) do
    for g <- [a, b], g.diverged + g.failed > 0 do
      parts =
        [
          g.diverged > 0 && "#{g.diverged} diverged",
          g.failed > 0 && "#{g.failed} failed"
        ]
        |> Enum.filter(& &1)
        |> Enum.join(" and ")

      " #{parts} of the #{g.runs} runs of #{g.name} (left out)."
    end
    |> Enum.join()
  end

  # Only when the runs take long enough for their times to mean something.
  defp time(%{time_ratio: r}, a, b)
       when is_float(r) and (r >= 1.15 or r <= 1 / 1.15) and a.seconds >= 0.05 do
    if r >= 1,
      do: " #{b.name} takes #{num(r, 1)}× the time of #{a.name}.",
      else: " #{a.name} takes #{num(1 / r, 1)}× the time of #{b.name}."
  end

  defp time(_, _, _), do: ""

  # Accuracies and the like between 0 and 1 are told in points (percent).
  defp scale(metric, runs) do
    values = runs |> Enum.map(& &1.value) |> Enum.filter(&is_number/1)

    if Regex.match?(~r/accuracy|precision|recall|f1|auc/, metric) and values != [] and
         Enum.all?(values, &(&1 >= 0 and &1 <= 1)),
       do: 100,
       else: 1
  end

  defp unit(%{scale: 100}), do: "points of "
  defp unit(_), do: "of "

  defp range(lo, hi, scale, joiner \\ "to") do
    {lo, hi} = {lo * scale, hi * scale}
    top = max(abs(lo), abs(hi))

    if top >= 1.0e9 or (top > 0 and top < 1.0e-6),
      do: Enum.uniq([sci(lo), sci(hi)]) |> Enum.join(" #{joiner} "),
      else: fixed(lo, hi, joiner)
  end

  # 3.25e-301, 1.2e12
  defp sci(x) do
    [mantissa, exponent] = String.split(to_string(:io_lib.format("~.3e", [x * 1.0])), "e")
    mantissa = mantissa |> String.trim_trailing("0") |> String.trim_trailing(".")
    String.replace("#{mantissa}e#{String.to_integer(exponent)}", "-", "−")
  end

  defp fixed(lo, hi, joiner) do
    # By the width of the interval; one number alone, to three figures.
    {ref, figures} = if hi > lo, do: {hi - lo, 1}, else: {max(abs(lo), abs(hi)), 2}
    d = if ref > 0, do: (figures - floor(:math.log10(ref))) |> max(0) |> min(8), else: 2
    # Both with the same decimals, dropping the zeros they both end with.
    d = Enum.find(d..0//-1, 0, &(not (zero_end?(lo, &1) and zero_end?(hi, &1))))
    {a, b} = {num(lo, d), num(hi, d)}
    if a == b, do: a, else: "#{a} #{joiner} #{b}"
  end

  defp zero_end?(_x, 0), do: false
  defp zero_end?(x, d), do: String.ends_with?(:erlang.float_to_binary(x * 1.0, decimals: d), "0")

  @doc false
  def num(x, d) do
    s = :erlang.float_to_binary(x * 1.0, decimals: d)

    s =
      if String.contains?(s, "."),
        do: s |> String.trim_trailing("0") |> String.trim_trailing("."),
        else: s

    if s == "-0", do: "0", else: String.replace(s, "-", "−")
  end

  ## Numbers

  defp mean([]), do: nil
  defp mean(xs), do: Enum.sum(xs) / length(xs)

  defp std(xs) when length(xs) < 2, do: if(xs == [], do: nil, else: 0.0)

  defp std(xs) do
    m = mean(xs)
    # The same value every time has no spread, whatever the last bits of its mean.
    if Enum.min(xs) == Enum.max(xs), do: 0.0, else: spread(xs, m)
  end

  # In units of the largest distance from the mean, so that 1e300 squared does not overflow.
  defp spread(xs, m) do
    far = xs |> Enum.map(&abs(&1 - m)) |> Enum.max()
    units = Enum.map(xs, &((&1 - m) / far))
    far * :math.sqrt(Enum.sum(Enum.map(units, &(&1 ** 2))) / (length(xs) - 1))
  end

  defp quantile([], _q), do: nil

  defp quantile(sorted, q) do
    pos = q * (length(sorted) - 1)
    i = floor(pos)
    lo = Enum.at(sorted, i)
    hi = Enum.at(sorted, min(i + 1, length(sorted) - 1))
    lo + (hi - lo) * (pos - i)
  end

  defp mean_se([xs]), do: {mean(xs), std(xs) / :math.sqrt(length(xs))}

  # Student's t interval of the mean (Welch's for two samples), nil below 3 values.
  #
  # It was a bootstrap-t from 5 values. Read at the far ends that many comparisons ask for, it
  # came out of a few resamples: between ten configurations that were equal, with accuracies
  # in steps, one was called better than the baseline in 24 of 100 simulations with 5 seeds;
  # with one seed in ten that stalls, or a skewed spread, 11 to 15 of 100 with 10 to 30
  # seeds. Student's t, in the same simulations: 0 to 7 from 5 seeds, with about as much power.
  defp interval(samples, stat, %{confidence: c}) do
    if Enum.any?(samples, &(length(&1) < 3)), do: nil, else: in_range(samples, stat, c)
  end

  # Variances squared (Welch's degrees of freedom) overflow from values of 1e77: beyond 1e50,
  # or under 1e-50, in units of the largest.
  defp in_range(samples, stat, c) do
    top = samples |> List.flatten() |> Enum.map(&abs/1) |> Enum.max()

    if top > 1.0e50 or (top > 0 and top < 1.0e-50) do
      units = Enum.map(samples, fn s -> Enum.map(s, &(&1 / top)) end)
      {lo, hi} = t_interval(units, stat, c)
      {lo * top, hi * top}
    else
      t_interval(samples, stat, c)
    end
  end

  defp t_interval(samples, stat, c) do
    {theta, se} = stat.(samples)

    if se == 0 do
      {theta, theta}
    else
      q = t_quantile(1 - (1 - c) / 2, t_df(samples))
      {theta - q * se, theta + q * se}
    end
  end

  # The degrees of freedom: n - 1 for one sample, Welch-Satterthwaite for two.
  defp t_df([xs]), do: length(xs) - 1

  defp t_df([xs, ys]) do
    {a, b} = {std(xs) ** 2 / length(xs), std(ys) ** 2 / length(ys)}

    if a + b == 0,
      do: length(xs) + length(ys) - 2,
      else: (a + b) ** 2 / (a ** 2 / (length(xs) - 1) + b ** 2 / (length(ys) - 1))
  end

  # Student's t: the quantile by bisection on its distribution function, which is the
  # regularized incomplete beta function (continued fraction, as in Numerical Recipes).
  @doc false
  def t_quantile(p, df) when p > 0.5 do
    Enum.reduce(1..100, {0.0, 1.0e4}, fn _, {lo, hi} ->
      mid = (lo + hi) / 2
      if t_cdf(mid, df) < p, do: {mid, hi}, else: {lo, mid}
    end)
    |> then(fn {lo, hi} -> (lo + hi) / 2 end)
  end

  def t_quantile(p, df), do: -t_quantile(1 - p, df)

  @doc false
  def t_cdf(t, df) do
    tail = 0.5 * beta_inc(df / 2, 0.5, df / (df + t * t))
    if t >= 0, do: 1 - tail, else: tail
  end

  @doc false
  # How often a chi-squared with `df` degrees of freedom is above `chi2` (the approximation of
  # Wilson and Hilferty, close enough for a threshold).
  def chi2_tail(chi2, df) do
    v = 2 / (9 * df)
    0.5 * :math.erfc((:math.pow(chi2 / df, 1 / 3) - (1 - v)) / :math.sqrt(2 * v))
  end

  @doc false
  # How often an F with `d1` and `d2` degrees of freedom (which need not be whole) is above `f`.
  def f_tail(f, _d1, _d2) when f <= 0, do: 1.0
  def f_tail(f, d1, d2), do: beta_inc(d2 / 2, d1 / 2, d2 / (d2 + d1 * f))

  defp beta_inc(_a, _b, x) when x <= 0, do: 0.0
  defp beta_inc(_a, _b, x) when x >= 1, do: 1.0

  defp beta_inc(a, b, x) do
    front =
      :math.exp(
        log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * :math.log(x) +
          b * :math.log(1 - x)
      )

    if x < (a + 1) / (a + b + 2),
      do: front * beta_cf(a, b, x) / a,
      else: 1 - front * beta_cf(b, a, 1 - x) / b
  end

  defp beta_cf(a, b, x) do
    tiny = 1.0e-300
    fix = fn v -> if abs(v) < tiny, do: tiny, else: v end
    d = 1 / fix.(1 - (a + b) * x / (a + 1))

    Enum.reduce_while(1..300, {1.0, d, d}, fn m, {c, d, h} ->
      num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
      d = 1 / fix.(1 + num * d)
      c = fix.(1 + num / c)
      h = h * d * c
      num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
      d = 1 / fix.(1 + num * d)
      c = fix.(1 + num / c)
      delta = d * c
      h = h * delta
      if abs(delta - 1) < 1.0e-12, do: {:halt, {c, d, h}}, else: {:cont, {c, d, h}}
    end)
    |> elem(2)
  end

  # Lanczos (g = 7, n = 9).
  @lanczos [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ]

  defp log_gamma(z) when z < 0.5,
    do: :math.log(:math.pi() / abs(:math.sin(:math.pi() * z))) - log_gamma(1 - z)

  defp log_gamma(z) do
    z = z - 1
    [c0 | cs] = @lanczos

    x =
      cs
      |> Enum.with_index(1)
      |> Enum.reduce(c0, fn {c, i}, acc -> acc + c / (z + i) end)

    t = z + 7.5
    0.5 * :math.log(2 * :math.pi()) + (z + 0.5) * :math.log(t) - t + :math.log(x)
  end

  @doc """
  The runs as plain rows (one per run, by configuration then seed), for
  `Kino.DataTable.new/1` or a CSV.
  """
  def rows(%{runs: runs}) do
    runs
    |> Enum.sort_by(&{&1.config, &1.seed})
    |> Enum.map(fn r ->
      %{
        "config" => r.config,
        "seed" => r.seed,
        "value" => r.value,
        "status" => Atom.to_string(r.status),
        "epochs" => Map.get(r, :epochs, length(r.history)),
        "seconds" => r.seconds
      }
    end)
  end
end
