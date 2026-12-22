defmodule Tycho.WhatIf do
  @moduledoc """
  "What if I had changed it at epoch 12?", answered against chance.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  Two trainings that start from the same weights drift apart even without any
  change: another order of the batches, other dropout masks. So a branch with a
  change, compared with the training it came from, measures the change *and* that
  drift, and a small difference says nothing. Here every change is tried in several
  branches, and as many **placebo** branches start from the same state without it:

      fork = Tycho.Fork.start(run: "base", build: build, data: train,
                                 attach: [model: model, loss: loss, validation: {x_val, y_val}])

      Tycho.WhatIf.ask(fork, [learning_rate: 3.0e-4], at: 12, epochs: 3, seeds: 3)
      Tycho.Kino.WhatIf.new(fork, model: model, examples: {x_val, y_val})

  At the end of the thirteenth epoch of "base" (`at:` counts from 0; the panels say "epoch
  13"), six branches start from its state: three with the learning rate of 3.0e-4 (the **treatment**) and three without a change (the
  **placebo**), each trained 3 epochs. Seed 1 of the treatment and seed 1 of the
  placebo see the same batches in the same order, with the same dropout masks: the
  only difference between them is the change. Between seeds, the order and the masks
  differ: the placebo branches spread as far as chance alone takes this training from
  this point.

  The result says how much the change moved the metric (the mean of the differences
  within each pair of seeds, with its 95% interval as `Tycho.Seeds` computes it:
  Student's t), whether that is beyond the
  spread of the placebo, and, with a model and examples, which examples the change
  moved the same way in every pair, against how many chance alone moves.

  ## A training written by hand

  The fork can be of a `Tycho.Loop`, a training of yours without `Axon.Loop`: the function that
  trains one epoch and the state it starts from. What is said here of a fork holds for it, with
  the change read by the function from `run.hyperparams`:

      loop = Tycho.Loop.new(train, state, run: "base", epochs: 20, hyperparams: [learning_rate: 1.0e-2])
      fork = Tycho.Fork.start(loop)
      Tycho.WhatIf.ask(fork, [learning_rate: 3.0e-3], at: 12, epochs: 3, seeds: 3)
      Tycho.Loop.run(loop)

  ## Randomness, and what the seed does

  A branch of an experiment gets `:seed` in its variant, next to the change. With data
  that is not a function, the batches are read once and shuffled again at every epoch
  from the seed (the batches themselves keep their rows: give `data: fn variant ->
  ... end` to shuffle the rows with `variant.seed` instead). The dropout keys of the
  state are folded with the seed. In a `Tycho.Loop` the seed goes to `:rand` and to
  `Tycho.Loop.key/1`. A training with neither shuffling nor dropout is
  deterministic: its placebo branches end identical, and the result says that chance
  could not be measured.

  ## Limits

    * The horizon is short by design (`epochs:`, 2 by default), and a short horizon
      can mislead: a lower learning rate almost always looks better over a few epochs,
      and may still end worse (Wu et al., 2018, short-horizon bias). The result warns
      about it.
    * Every branch trains at the same time as the base, on the same machine: 2 ×
      `seeds` trainings for the length of the horizon. (From Python, `run.what_if`
      trains them one after the other while the training waits.)

  ## Followed from events, and from Python

  Each branch says what it is in its `:start` event (`forked_from.what_if`: the
  experiment, its role, its seed), so an experiment can be followed from the events
  alone, wherever it trains. A training in Python asks its own with `run.what_if` (see
  `guides/from_python.md`): `follow/1` follows them, and `result/3`, `await/4` and
  `Tycho.Kino.WhatIf` read the process it returns as they read a fork. `recorded/2`
  reads the experiments of a recording.

  A training in Python given its epoch function and its state (`run.start(train=...,
  state=...)`) branches itself when asked: `ask/3` on the process of `follow/1` sends
  it the experiment, which it trains at the end of its current epoch while it waits,
  and `continue/2` has it go on with the change. A breakpoint of `Tycho.Diagnosis`
  asks it the same way, with that process in place of a fork.

  ## Functions

    * `ask/3`: starts an experiment; `experiments/1` lists them; `continue/2` goes on
      with its change;
    * `result/3`: what an experiment shows so far (live while it trains), and
      `await/3` waits for its end and returns the same;
    * `examples/6`: the examples it changed, from the final weights of its branches;
    * `follow/1` and `recorded/2`: experiments run elsewhere, followed from their
      events or read from a recording.

  When an experiment ends, its verdict goes to `Tycho.Diagnosis` as a finding of
  source `what_if`.
  """

  @doc """
  Starts an experiment: `change` (a keyword list or a map) tried in `seeds` treatment
  branches against as many placebo branches, all from the same state. `fork` is a
  `Tycho.Fork` process (the change is a variant of it), or a training followed with
  `follow/1` that branches itself: in Python, a run given `train=` and `state=` in
  `run.start()`. Options:

    * `:at`: the epoch whose end the branches start from (default: the end of the
      current epoch);
    * `:from`: a branch to start from instead of the base (a fork only);
    * `:epochs`: how many epochs each branch trains (default 2);
    * `:seeds`: how many pairs, or a list of seeds (default 3; at least 2, and 3 or
      more for a verdict; 5 tell smaller effects, with a narrower interval).

  Returns the experiment: `%{id, label, change, at, epochs, seeds, treatment, placebo,
  ...}`, `treatment` and `placebo` being the names of its branches. Asked of a followed
  training, the request goes to it (as a change of `Tycho.Control`): it runs the
  branches at the end of that epoch, one after the other, while it waits. Until they
  start, the experiment has no branches and its `:asked` ref finds it: `result/3` and
  `await/4` take the map returned.
  """
  def ask(fork, change, opts \\ []) when is_pid(fork) do
    Tycho.Args.options!(opts, ~w(at from epochs seeds)a, "Tycho.WhatIf.ask/3")

    opts = [
      at: at!(Keyword.get(opts, :at)),
      from: Keyword.get(opts, :from),
      epochs: epochs!(Keyword.get(opts, :epochs, 2)),
      seeds: seeds!(Keyword.get(opts, :seeds, 3))
    ]

    if Tycho.WhatIf.Follower.follower?(fork) do
      case GenServer.call(fork, {:ask, change!(change), opts}) do
        {:ok, experiment} -> experiment
        {:error, message} -> raise ArgumentError, "Tycho.WhatIf.ask/3: " <> message
      end
    else
      ask_fork(fork, change, opts)
    end
  end

  defp ask_fork(fork, change, opts) do
    change = Tycho.Fork.variant!(change)

    if Map.drop(change, [:name, :seed]) == %{},
      do: raise(ArgumentError, "Tycho.WhatIf.ask/3 needs a change, got: #{inspect(change)}")

    case Tycho.Fork.what_if(fork, Map.drop(change, [:name, :seed]), opts) do
      {:error, message} -> raise ArgumentError, "Tycho.WhatIf.ask/3: " <> message
      experiment -> experiment
    end
  end

  defp continue_fork(fork, e), do: Tycho.Fork.fork(fork, [e.change], from: e.from)

  @doc false
  # A change for a training followed from its events: plain keys and values, which go to
  # Python as they are.
  def change!(change) when is_list(change) or is_map(change) do
    plain =
      Map.new(change, fn
        {k, v} when (is_atom(k) or is_binary(k)) and (is_number(v) or is_boolean(v)) ->
          {k, v}

        {k, v} when (is_atom(k) or is_binary(k)) and (is_binary(v) or is_atom(v)) ->
          {k, if(is_atom(v) and v != nil, do: to_string(v), else: v)}

        other ->
          raise ArgumentError,
                "a change is a setting and its value (a number, a boolean or a string), " <>
                  "got: #{inspect(other)}"
      end)

    if Map.drop(plain, [:name, :seed, "name", "seed"]) != plain,
      do: raise(ArgumentError, "a change does not name its branch or its seed")

    if plain == %{},
      do: raise(ArgumentError, "Tycho.WhatIf.ask/3 needs a change, got: #{inspect(change)}")

    Map.new(plain, fn
      {:lr, v} -> {:learning_rate, v}
      {"lr", v} -> {:learning_rate, v}
      other -> other
    end)
  end

  def change!(other),
    do: raise(ArgumentError, "a change is a keyword list or a map, got: #{inspect(other)}")

  defp at!(at) do
    unless at == nil or (is_integer(at) and at >= 0),
      do: raise(ArgumentError, "at: must be an epoch (an integer >= 0), got: #{inspect(at)}")

    at
  end

  defp epochs!(epochs) do
    unless is_integer(epochs) and epochs > 0,
      do: raise(ArgumentError, "epochs: must be a positive integer, got: #{inspect(epochs)}")

    epochs
  end

  defp seeds!(n) when is_integer(n) and n >= 2, do: Enum.to_list(1..n)

  defp seeds!([_, _ | _] = list) do
    if Enum.all?(list, &is_integer/1) and Enum.uniq(list) == list,
      do: list,
      else: raise(ArgumentError, "seeds: must be distinct integers, got: #{inspect(list)}")
  end

  defp seeds!(other),
    do:
      raise(
        ArgumentError,
        "seeds: must be a number of pairs (2 or more) or a list of seeds, got: #{inspect(other)}"
      )

  @doc """
  Goes on with the change of experiment `id` (**Continue with it** in
  `Tycho.Kino.WhatIf`). On a fork: a new branch of the training it came from, with
  the change, from the end of its current epoch (`Tycho.Fork.fork/3`). On a
  training followed that branches itself: the training itself, from the end of its
  current epoch: its optimizers take the settings of the change (a learning rate,
  weight decay...), and `run.change` the rest, for its epoch function to read.
  """
  def continue(fork, id) do
    e = experiment!(fork, id)

    if Tycho.WhatIf.Follower.follower?(fork) do
      case GenServer.call(fork, {:adopt, e.id}) do
        :ok -> :ok
        {:error, message} -> raise ArgumentError, "Tycho.WhatIf.continue/2: " <> message
      end
    else
      continue_fork(fork, e)
      :ok
    end
  end

  @doc """
  The experiments asked of a fork (or followed: `follow/1`), in order, each with its
  `:status`: `:waiting` (for the epoch it starts from), `:running`, `:done`, or
  `:missed` (the training it was to start from ended before that epoch).
  """
  def experiments(fork) do
    branches = Map.new(GenServer.call(fork, :branches), &{&1.name, &1})
    for e <- GenServer.call(fork, :experiments), do: Map.put(e, :status, status(e, branches))
  end

  defp status(%{error: error}, _branches) when is_binary(error), do: :missed

  defp status(%{epoch: nil, from: from}, branches) do
    case branches[from] do
      %{status: s} when s in [:waiting, :starting, :running] -> :waiting
      _ -> :missed
    end
  end

  defp status(e, branches) do
    running =
      Enum.any?(e.treatment ++ e.placebo, fn n ->
        match?(%{status: s} when s in [:running, :starting], branches[n])
      end)

    if running, do: :running, else: :done
  end

  @doc """
  What experiment `id` shows so far (see `analyze/3` for the keys). Options: `:metric`
  (default the validation loss, or the loss) and `:mode` (`:min` or `:max`, which way it
  is better; default what the run's `modes:` or the metric's name say).
  """
  def result(fork, id, opts \\ []) do
    Tycho.Args.options!(opts, [:metric, :mode], "Tycho.WhatIf.result/3")
    branches = GenServer.call(fork, :branches)
    analyze(experiment!(fork, id), branches, opts)
  end

  @doc "Waits (up to `timeout` ms) for experiment `id` to end, and returns its result."
  def await(fork, id, timeout \\ :infinity, opts \\ []) do
    e = experiment!(fork, id)

    if Tycho.WhatIf.Follower.follower?(fork),
      do: GenServer.call(fork, {:await_experiment, key(e)}, timeout),
      else: GenServer.call(fork, {:await, e.treatment ++ e.placebo}, timeout)

    result(fork, key(e), opts)
  end

  # An experiment asked of a training followed is found by its ref: its number is the
  # training's to give.
  defp key(%{asked: ref}) when is_binary(ref), do: %{asked: ref}
  defp key(e), do: e.id

  defp experiment!(fork, id) do
    es = GenServer.call(fork, :experiments)

    found =
      case id do
        %{asked: ref} when is_binary(ref) -> Enum.find(es, &(Map.get(&1, :asked) == ref))
        %{id: id} -> Enum.find(es, &(&1.id == id))
        id -> Enum.find(es, &(&1.id == id))
      end

    found || raise ArgumentError, "no experiment #{inspect(id)} in this fork"
  end

  ## The result

  @doc """
  Follows the experiments that branch from run `run`, from the events of their
  branches: for a training whose experiments are not asked of a `Tycho.Fork` here
  (a training in Python that calls `run.what_if`, or a recording replayed). Returns a
  process that `experiments/1`, `result/3`, `await/4` and `Tycho.Kino.WhatIf.new/2`
  take as they take a fork; it keeps no weights, so `examples/6` needs a fork. As a
  fork does, it sends the verdict of each experiment that ends to `Tycho.Diagnosis`.

  Options: `:run` (required), `:id` (the listener's id). `stop/1` ends it.
  """
  def follow(opts), do: Tycho.WhatIf.Follower.start(opts)

  @doc "Stops a process of `follow/1`."
  def stop(follower), do: Tycho.WhatIf.Follower.stop(follower)

  @doc """
  The results of the experiments recorded in `paths` (files, folders or wildcards, as
  `Tycho.Runs.list/2` takes them), as `analyze/3` gives them. Options: `:run` (only
  the experiments that branched from this run), `:metric` and `:mode`.

  An experiment whose recording stops before its last branch ended is `:running`, its
  verdict `:pending`.
  """
  def recorded(paths, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run metric mode)a, "Tycho.WhatIf.recorded/2")
    only = opts[:run] && to_string(opts[:run])

    {cores, _} =
      paths
      |> Tycho.Runs.files()
      |> Stream.flat_map(&Tycho.Recorder.stream/1)
      |> Enum.reduce({%{}, %{}}, fn {_t, m, meta}, acc -> fold(acc, m, meta) end)

    for {base, core} <- Enum.sort(cores),
        only in [nil, base],
        e <- Tycho.WhatIf.Follower.experiments(core) do
      analyze(e, Tycho.WhatIf.Follower.branches(core), Keyword.take(opts, [:metric, :mode]))
    end
  end

  # Events to the run they belong to: a branch to the run it branched from.
  defp fold({cores, owners}, m, %{run: run} = meta) when is_binary(run) do
    base =
      case meta do
        %{type: :start, forked_from: %{run: from, what_if: %{}}} -> from
        %{type: :start} -> Map.get(owners, run, run)
        _ -> Map.get(owners, run)
      end

    if base do
      core = Map.get_lazy(cores, base, fn -> Tycho.WhatIf.Follower.new(base) end)
      core = Tycho.WhatIf.Follower.add(core, m, meta)
      {Map.put(cores, base, core), Map.put(owners, run, base)}
    else
      {cores, owners}
    end
  end

  defp fold(acc, _m, _meta), do: acc

  @doc """
  The result of an experiment from its branches (as `Tycho.Fork.branches/1` gives
  them). A map with:

    * `:status`: `:waiting`, `:running`, `:done` or `:missed`;
    * `:metric`, `:epoch` (the epoch the branches started after), `:reached` (the epoch
      compared: the last one the pairs reached; while they train, the last one that
      the most pairs have reached);
    * `:curve`: one entry per epoch: the placebo's `min`, `max` and `mean`, the
      treatment's, and the base's value;
    * `:diff`: the mean, over the pairs, of treatment minus placebo at `:reached`, in
      the metric's units, with `:interval` its 95% interval, `:wins` the pairs where
      the treatment did better, `:n` the pairs;
    * `:spread`: how far apart the placebo branches end (max − min), and `:sd`;
    * `:reported`: the names of the metrics the branches report, to pick another `:metric`;
      `:moved`, those (but the one compared) that differ between a treatment and its placebo,
      and `:chance`, those that differ among the placebos;
    * `:diverged`: `%{treatment: n, placebo: n}`, the branches whose metric became NaN
      or infinite (left out of the pairs);
    * `:verdict`: `:helped`, `:hurt`, `:unclear` (the interval holds 0, or fewer than 3
      pairs; or, the same difference in every pair, too few pairs agree: 6 at least, as
      `Tycho.Seeds` says) or `:pending` (not ended, or missed). Branches with the change that
      diverged where none without it did: `:hurt`, whatever the other pairs say;
    * `:text`: all that in a few sentences, and `:warnings`;
    * `:finding`: the same as a finding of `Tycho.Diagnosis` (nil while pending, and when no
      branch reports the metric).
  """
  def analyze(experiment, branches, opts \\ []) do
    e = experiment
    by_name = Map.new(branches, &{&1.name, &1})
    treatment = for n <- e.treatment, b = by_name[n], do: b
    placebo = for n <- e.placebo, b = by_name[n], do: b
    base = by_name[e.from]
    metric = opts[:metric] && to_string(opts[:metric])
    # The branches' own metrics decide (the base may validate where they do not).
    reported = Enum.filter(treatment ++ placebo, &(&1.history != []))
    metric = metric || auto_metric(if(reported != [], do: reported, else: List.wrap(base)))
    mode = Tycho.Metric.mode!(opts[:mode], "Tycho.WhatIf")
    mode = mode || Tycho.Metric.mode(metric, Map.get(e, :modes, %{}))
    lower = mode == :min
    status = status(e, by_name)

    value = fn b, epoch ->
      with %{history: h} <- b,
           {_, m} <- List.keyfind(h, epoch, 0),
           v when is_number(v) <- m[metric],
           do: v,
           else: (_ -> nil)
    end

    epochs = if e.epoch, do: Enum.to_list((e.epoch + 1)..(e.epoch + e.epochs)//1), else: []
    origin = e.epoch && value.(base, e.epoch)

    curve =
      for epoch <- epochs,
          p = for(b <- placebo, v = value.(b, epoch), v != nil, do: v),
          t = for(b <- treatment, v = value.(b, epoch), v != nil, do: v),
          p != [] or t != [] do
        %{
          epoch: epoch,
          placebo: band(p),
          treatment: band(t),
          base: value.(base, epoch),
          seeds:
            for(
              b <- treatment ++ placebo,
              v = value.(b, epoch),
              v != nil,
              do: [b.seed, b.role, v]
            )
        }
      end

    pairs = fn epoch ->
      for s <- e.seeds,
          t = Enum.find(treatment, &(&1.seed == s)),
          p = Enum.find(placebo, &(&1.seed == s)),
          tv = value.(t, epoch),
          pv = value.(p, epoch),
          tv != nil and pv != nil,
          do: {s, tv, pv}
    end

    counts = for epoch <- epochs, do: {epoch, length(pairs.(epoch))}
    most = counts |> Enum.map(&elem(&1, 1)) |> Enum.max(fn -> 0 end)

    reached =
      cond do
        most == 0 -> nil
        status == :done -> counts |> Enum.filter(&(elem(&1, 1) > 0)) |> List.last() |> elem(0)
        true -> counts |> Enum.filter(&(elem(&1, 1) == most)) |> List.last() |> elem(0)
      end

    at = if reached, do: pairs.(reached), else: []

    base_result = %{
      id: e.id,
      label: e.label,
      change: e.change,
      from: e.from,
      at: Map.get(e, :at),
      epoch: e.epoch,
      epochs: e.epochs,
      seeds: e.seeds,
      hyperparams: Map.get(e, :hyperparams, %{}),
      asked: Map.get(e, :asked),
      error: Map.get(e, :error),
      metric: metric,
      lower_is_better: lower,
      status: status,
      origin: origin,
      curve: curve,
      reached: reached,
      branches:
        for b <- treatment ++ placebo do
          %{name: b.name, role: b.role, seed: b.seed, status: b.status}
        end
    }

    also = also(treatment ++ placebo, metric, reached, e.seeds)
    base_result = Map.merge(base_result, also)
    numbers = compare(at, lower)
    diverged = diverged(treatment ++ placebo, metric)

    lost = %{
      treatment: Enum.count(diverged, &(&1.role == :treatment)),
      placebo: Enum.count(diverged, &(&1.role == :placebo))
    }

    # Pairs where a branch diverged are not compared: no other pair says "the same".
    numbers = %{numbers | same: numbers.same and diverged == []}
    result = base_result |> Map.merge(numbers) |> Map.put(:diverged, lost)
    verdict = verdict(result, status)
    warnings = warnings(result, verdict, diverged)
    text = text(result, verdict)

    result
    |> Map.merge(%{verdict: verdict, text: text, warnings: warnings})
    |> Map.put(:finding, finding(result, verdict, text, warnings))
  end

  # The other metrics of the branches: what there is to compare when none of them has the one
  # asked, and which of them moved, for one that did not (an accuracy in steps of one
  # example): with the change (treatment against placebo), and by chance (among the placebos).
  defp also(branches, metric, reached, seeds) do
    reported =
      branches
      |> Enum.flat_map(fn b ->
        Enum.flat_map(b.history, fn {_, m} -> Map.keys(m) end) ++ Map.get(b, :diverged, [])
      end)
      |> Enum.uniq()
      |> Enum.sort()

    at =
      for %{history: h} = b <- branches, {_, m} <- [List.keyfind(h, reached, 0)], into: %{} do
        {{b.role, b.seed}, m}
      end

    differ = fn name, one, other ->
      a = at[one][name]
      b = at[other][name]
      is_number(a) and is_number(b) and a != b
    end

    others = List.delete(reported, metric)

    %{
      reported: reported,
      moved:
        Enum.filter(others, fn name ->
          Enum.any?(seeds, &differ.(name, {:treatment, &1}, {:placebo, &1}))
        end),
      chance:
        Enum.filter(others, fn name ->
          Enum.any?(seeds, &differ.(name, {:placebo, &1}, {:placebo, hd(seeds)}))
        end)
    }
  end

  defp unreported?(r), do: r.reported != [] and r.metric not in r.reported

  defp unreported(r) do
    "#{r.label}, from epoch #{r.epoch + 1}: no branch reports #{inspect(r.metric)} (they " <>
      "report #{Enum.map_join(r.reported, ", ", &inspect/1)}). Say which one to compare, " <>
      "with metric: in Tycho.Kino.WhatIf.new/2 or in result/3 and await/4."
  end

  defp auto_metric(branches) do
    if Enum.any?(branches, fn b ->
         "validation_loss" in Map.get(b, :diverged, []) or
           Enum.any?(b.history, fn {_, m} -> Map.has_key?(m, "validation_loss") end)
       end),
       do: "validation_loss",
       else: "loss"
  end

  defp band([]), do: nil

  defp band(vs),
    do: %{min: Enum.min(vs), max: Enum.max(vs), mean: Enum.sum(vs) / length(vs), n: length(vs)}

  # The pairs at the epoch compared: differences within each seed, their mean and
  # interval (as Tycho.Seeds pairs them), and the placebo's spread.
  defp compare([], _lower),
    do: %{
      better: nil,
      n: 0,
      diff: nil,
      interval: nil,
      wins: 0,
      losses: 0,
      p: nil,
      spread: nil,
      sd: nil,
      same: false
    }

  defp compare(pairs, lower) do
    runs =
      Enum.flat_map(pairs, fn {s, t, p} ->
        [%{config: "placebo", seed: s, value: p}, %{config: "treatment", seed: s, value: t}]
      end)

    summary =
      Tycho.Seeds.summarize(runs,
        metric: if(lower, do: "loss", else: "accuracy"),
        mode: if(lower, do: :min, else: :max),
        configs: ["placebo", "treatment"],
        baseline: "placebo"
      )

    c = hd(summary.comparisons)
    placebo = Enum.find(summary.groups, &(&1.name == "placebo"))
    # Seeds's gain is positive when the treatment does better; in the metric's units,
    # the difference is the other way round for a metric to lower.
    to_diff = fn g -> if lower, do: -g, else: g end

    interval =
      case c.ci do
        {lo, hi} -> Enum.sort([to_diff.(lo), to_diff.(hi)]) |> List.to_tuple()
        _ -> nil
      end

    %{
      n: c.n,
      diff: c.gain && to_diff.(c.gain),
      interval: interval,
      wins: c.wins || 0,
      losses: c.losses || 0,
      p: c.p,
      spread: placebo.max - placebo.min,
      sd: placebo.std,
      # As Tycho.Seeds decides it: the interval leaves 0, and when it has no width (the
      # same difference in every pair: accuracies in steps of one example), enough pairs
      # agree that chance would rarely do it.
      better:
        case c.better do
          "treatment" -> :treatment
          "placebo" -> :placebo
          _ -> nil
        end,
      # The treatment ended exactly where its placebo did, in every pair.
      same: Enum.all?(pairs, fn {_, t, p} -> t == p end)
    }
  end

  # A fork keeps the numbers and names the metrics that were not; a run followed from
  # its events keeps them as they came (:nan).
  defp diverged(branches, metric) do
    for b <- branches,
        metric in Map.get(b, :diverged, []) or
          Enum.any?(b.history, fn {_, m} ->
            Map.has_key?(m, metric) and not is_number(m[metric])
          end),
        do: b
  end

  defp verdict(_r, status) when status != :done, do: :pending
  # The change made trainings diverge that, without it, did not.
  defp verdict(%{diverged: %{treatment: t, placebo: 0}}, :done) when t > 0, do: :hurt
  defp verdict(%{n: n}, :done) when n < 3, do: :unclear
  defp verdict(%{better: :treatment}, :done), do: :helped
  defp verdict(%{better: :placebo}, :done), do: :hurt
  defp verdict(_r, :done), do: :unclear

  ## Words

  defp text(r, :pending) when r.status == :waiting,
    do: "Waiting for the end of #{at_text(r)} of #{r.from} to start the branches."

  defp text(%{error: error} = r, :pending) when is_binary(error),
    do: "#{r.from} did not run it: #{error}."

  defp text(r, :pending) when r.status == :missed,
    do: "#{r.from} ended before the end of #{at_text(r)}: the experiment did not start."

  defp text(r, :pending) do
    if unreported?(r), do: unreported(r), else: so_far(r)
  end

  defp text(%{diverged: %{treatment: t, placebo: 0}} = r, :hurt) when t > 0 do
    k = length(r.seeds)

    rest =
      cond do
        r.n == 0 ->
          ""

        r.diff == 0 ->
          " In the #{r.n} pair#{plural(r.n)} where both trained on, it left the " <>
            "#{name(r.metric)} where the placebo had it."

        true ->
          " In the #{r.n} pair#{plural(r.n)} where both trained on, it #{moved(r)} the " <>
            "#{name(r.metric)} by #{num(abs(r.diff))} on average#{spread_text(r)}."
      end

    "#{r.label}, from epoch #{r.epoch + 1}: #{t} of #{k} branches with the change diverged " <>
      "(the #{name(r.metric)} became NaN or infinite), none of the #{k} without it." <> rest
  end

  defp text(%{n: 0} = r, :unclear) do
    if unreported?(r),
      do: unreported(r),
      else:
        "#{r.label}, from epoch #{r.epoch + 1}: no pair of branches has a value of the " <>
          "#{name(r.metric)} to compare."
  end

  defp text(%{same: true} = r, :unclear),
    do:
      "#{r.label}, from epoch #{r.epoch + 1}, left the #{name(r.metric)} exactly where " <>
        "the placebo had it, in each of the #{r.n} pair#{plural(r.n)}: " <>
        if(r.moved == [], do: "no effect at all.", else: "no effect on it.")

  defp text(%{n: n} = r, :unclear) when n < 3 do
    "#{r.label}, from epoch #{r.epoch + 1}, #{moved(r)} the #{name(r.metric)} by " <>
      "#{num(abs(r.diff))} after #{epochs_text(r.reached - r.epoch)}, over #{n} " <>
      "pair#{plural(n)}#{spread_text(r)}: too few to tell from chance (3 pairs at least)."
  end

  defp text(r, verdict) do
    {lo, hi} = r.interval || {nil, nil}
    k = r.reached - r.epoch

    head =
      "#{r.label}, from epoch #{r.epoch + 1}, #{moved(r)} the #{name(r.metric)} by " <>
        "#{num(abs(r.diff))} after #{epochs_text(k)} (95% interval #{num(lo)} to #{num(hi)}), " <>
        "#{pairs_text(r, verdict)}."

    case verdict do
      v when v in [:helped, :hurt] ->
        head <>
          " Without the change, the placebo branches end within #{num(r.spread)} " <>
          "of each other#{ratio(r)}."

      :unclear when lo == hi ->
        head <>
          " Every pair moved by the same amount, and #{r.n} pairs that agree happen by " <>
          "chance one time in #{2 ** (r.n - 1)}: the change cannot be told from chance " <>
          "here#{spread_text(r)}. More seeds say more."

      :unclear ->
        head <>
          " The interval holds 0: the change cannot be told from chance here" <>
          spread_text(r) <> ". More seeds narrow the interval."
    end
  end

  defp so_far(r) do
    if r.reached do
      "So far, after #{epochs_text(r.reached - r.epoch)}: #{r.label} #{moved(r)} the " <>
        "#{name(r.metric)} by #{signed(r.diff)} on average over #{r.n} " <>
        "pair#{plural(r.n)}#{spread_text(r)}."
    else
      "The branches started after epoch #{r.epoch + 1}; waiting for their first epoch."
    end
  end

  defp pairs_text(r, :hurt), do: "worse in #{r.losses} of #{r.n} pairs"
  defp pairs_text(r, _), do: "better in #{r.wins} of #{r.n} pairs"

  defp at_text(%{at: a}) when is_integer(a), do: "epoch #{a + 1}"
  defp at_text(_), do: "the current epoch"

  defp moved(%{diff: d}) when is_number(d) and d < 0, do: "lowered"
  defp moved(%{diff: d}) when is_number(d) and d > 0, do: "raised"
  defp moved(_), do: "moved"

  defp spread_text(%{spread: s}) when is_number(s),
    do: " (the placebo branches end within #{num(s)} of each other)"

  defp spread_text(_), do: ""

  defp ratio(%{spread: s, diff: d}) when is_number(s) and s > 0 and is_number(d),
    do: ": the effect is #{num(abs(d) / s)} times that"

  defp ratio(_), do: ""

  defp warnings(r, verdict, diverged) do
    [
      cond do
        not r.same or r.n < 1 ->
          nil

        r.moved == [] ->
          "The treatment ended exactly where its placebo did, in every pair: the change " <>
            "did nothing. Does the training read #{keys(r.change)} (the build function of a " <>
            "fork of Axon, run.hyperparams in a Tycho.Loop)?"

        true ->
          "The change did reach the training: #{differs(r.moved)} between the treatment and " <>
            "its placebo. The #{name(r.metric)} is too coarse to show it, or stays at one value: " <>
            "compare by another metric (metric:), or over more epochs."
      end,
      cond do
        r.spread != 0 or r.n < 2 ->
          nil

        r.chance == [] ->
          "The placebo branches ended identical: in this training the seed changes nothing " <>
            "(no shuffling, no dropout), so chance was not measured. Shuffle the data " <>
            "with the seed (data: fn variant -> ... end, with variant.seed; in a Tycho.Loop, " <>
            "Enum.shuffle/1 or Tycho.Loop.key/1)."

        true ->
          "The placebo branches ended with the same #{name(r.metric)}, though not the same " <>
            "#{hd(r.chance)}: chance was not measured in it."
      end,
      if(verdict == :helped and lower_rate?(r),
        do:
          "A lower learning rate almost always looks better over a few epochs and can " <>
            "still end worse (short-horizon bias): this measured #{epochs_text(r.epochs)}."
      ),
      if(verdict == :hurt or (verdict == :helped and not lower_rate?(r)),
        do:
          "Measured #{epochs_text(r.epochs)} after the change, not at the end of the " <>
            "training: a longer horizon (epochs:) says more about where it ends."
      ),
      if(failed(r) != [],
        do:
          "#{length(failed(r))} branch#{if length(failed(r)) == 1, do: "", else: "es"} stopped " <>
            "with an error (#{Enum.join(failed(r), ", ")}): see the log."
      ),
      if(diverged != [],
        do:
          "#{length(diverged)} branch#{if length(diverged) == 1, do: "", else: "es"} " <>
            "diverged (#{Enum.map_join(diverged, ", ", & &1.name)}): " <>
            "left out of the comparison."
      )
    ]
    |> Enum.reject(&is_nil/1)
  end

  defp differs([one]), do: "#{one} differs"
  defp differs(many), do: "#{many |> Enum.take(3) |> Enum.join(", ")} differ"

  defp failed(r), do: for(b <- r.branches, b.status == :failed, do: b.name)

  defp keys(change),
    do: change |> Map.keys() |> Enum.map_join(" and ", &inspect/1)

  defp lower_rate?(%{change: change, hyperparams: hyper}) do
    new = Map.get(change, :learning_rate)
    old = Map.get(hyper, :learning_rate, Map.get(hyper, "learning_rate"))
    # Lower than a rate known: of one unknown, nothing is said.
    is_number(new) and is_number(old) and new < old
  end

  defp finding(_r, :pending, _text, _warnings), do: nil

  # The fork sends it to the diagnosis, and does not know the metric a panel was given.
  defp finding(r, verdict, text, warnings) do
    unless unreported?(r), do: found(r, verdict, text, warnings)
  end

  defp found(r, verdict, text, warnings) do
    {level, how} =
      case verdict do
        :helped -> {"good", "helped"}
        :hurt -> {"warning", "made it worse"}
        :unclear when r.n == 0 -> {"info", "nothing to compare"}
        :unclear -> {"info", "cannot be told from chance"}
      end

    %{
      id: "what_if_#{r.id}",
      level: level,
      title: "What if #{r.label} from epoch #{r.epoch + 1}: #{how}",
      detail: text,
      hint: if(warnings != [], do: Enum.join(warnings, " "))
    }
  end

  defp name(metric), do: String.replace(metric, "_", " ")
  defp plural(1), do: ""
  defp plural(_), do: "s"
  defp epochs_text(1), do: "1 epoch"
  defp epochs_text(n), do: "#{n} epochs"

  defp signed(v) when is_number(v) and v > 0, do: "+" <> num(v)
  defp signed(v) when is_number(v), do: num(v)
  defp signed(_), do: "-"

  @doc false
  # Three significant digits, without trailing zeros.
  def num(v) when v == 0, do: "0"

  def num(v) when is_number(v) do
    a = abs(v)

    cond do
      a >= 1.0e4 or a < 1.0e-3 ->
        [m, e] = :erlang.float_to_binary(v * 1.0, scientific: 2) |> String.split("e")
        trim(m) <> "e" <> to_string(String.to_integer(e))

      true ->
        digits = max(0, 2 - floor(:math.log10(a)))
        (v * 1.0) |> Float.round(digits) |> :erlang.float_to_binary(decimals: digits) |> trim()
    end
  end

  def num(_), do: "-"

  defp trim(s) do
    if String.contains?(s, "."),
      do: s |> String.trim_trailing("0") |> String.trim_trailing("."),
      else: s
  end

  ## The examples

  @doc """
  The examples experiment `id` changed: with the final weights of every branch, the
  prediction of `model` on `x`, compared with `y`.

  An example **improved** when the change moved it up in every pair of seeds: for
  classes, a higher probability of the right class in every treatment branch than in
  the placebo branch of its seed, and right more often with the change than without
  (its answer changed); for numbers (`y` of one column of floats), a smaller error in
  every pair. **Worsened** the other way.

  By chance alone an example moves the same way in every pair one time in 2ⁿ⁻¹ (n
  pairs), so with many examples some always do. The test is the pairs' own: if the
  change did nothing, the treatment and the placebo of a seed could be swapped
  without changing anything. `:expected` is how many examples move each way with
  the roles swapped in some of the pairs (every way to swap some but not all: 6 with
  3 pairs, 30 with 5; at most 400), `:p` how often such a swap moves as many as the
  change did. With 3 pairs `:p` cannot go below 1/7: say so rather than call it
  significant.

  Options: `:classes` (names, for `by_class`), `:limit` (rows listed, default 50),
  `:kind` (`:class` or `:number`, when `y` does not say it: integer-valued floats are
  read as classes, unless the model gives a single number and they go beyond 0 and 1).

  Returns `nil` while a branch trains (and raises when one stopped with an error), else `%{kind, n, seeds, improved, worsened,
  expected, p, swaps, as_many, rows: %{improved, worsened}, by_class, text}`; `rows`
  are the row indices, the most changed first.
  """
  def examples(fork, id, model, x, y, opts \\ []) do
    Tycho.Args.options!(opts, ~w(limit classes kind)a, "Tycho.WhatIf.examples/6")

    unless is_integer(Keyword.get(opts, :limit, 50)) and Keyword.get(opts, :limit, 50) >= 0,
      do: raise(ArgumentError, "limit: must be an integer >= 0, got: #{inspect(opts[:limit])}")

    e = experiment!(fork, id)
    names = e.treatment ++ e.placebo

    states =
      case GenServer.call(fork, {:model_states, names}) do
        :none ->
          raise ArgumentError,
                "Tycho.WhatIf.examples/6 needs the weights of the branches: a " <>
                  "Tycho.Fork keeps them, a run followed from its events does not"

        states ->
          states
      end

    missing = Enum.filter(names, &is_nil(states[&1]))

    failed =
      for b <- GenServer.call(fork, :branches), b.name in missing, b.status == :failed, do: b

    cond do
      failed != [] ->
        raise ArgumentError,
              "Tycho.WhatIf.examples/6: #{length(failed)} branch#{if length(failed) == 1, do: "", else: "es"} " <>
                "of experiment #{inspect(e.id)} stopped with an error (#{Enum.map_join(failed, ", ", & &1.name)}): " <>
                "there are no final weights to compare"

      missing != [] ->
        nil

      true ->
        kind =
          Keyword.get_lazy(opts, :kind, fn ->
            if Tycho.Predict.number?(model, x, y), do: :number, else: kind(y)
          end)

        unless kind in [:class, :number],
          do: raise(ArgumentError, "kind: must be :class or :number, got: #{inspect(kind)}")

        scores = Enum.map(names, &score(kind, model, states[&1], x, y))
        changes(Nx.stack(scores), length(e.treatment), labels(kind, y), opts)
    end
  end

  defp kind(y) do
    case Tycho.Args.targets(y) do
      :column -> if Nx.Type.float?(Nx.type(y)) and not integral?(y), do: :number, else: :class
      :classes -> :class
      :columns -> :number
    end
  end

  defp integral?(y),
    do: Nx.to_number(Nx.all(Nx.equal(y, Nx.round(y)))) == 1

  defp labels(:number, _y), do: nil

  defp labels(:class, y) do
    y |> Tycho.Examples.labels!("Tycho.WhatIf.examples/6") |> Nx.tensor(type: :s64)
  end

  # Higher is better: the probability of the right class (an answer is right when it
  # is above every other class's), or minus the squared error (its mean, of several).
  defp score(:class, model, state, x, y) do
    probs = Tycho.Predict.build(model).(state, x)
    right = labels(:class, y)
    p = Nx.take_along_axis(probs, Nx.new_axis(right, 1), axis: 1) |> Nx.squeeze(axes: [1])
    correct = Nx.equal(Nx.argmax(probs, axis: 1), right)
    # Right answers above wrong ones; within each, by the probability of the right class.
    Nx.add(Nx.as_type(correct, :f32), Nx.multiply(p, 0.5))
  end

  defp score(:number, model, state, x, y) do
    rows = {Nx.axis_size(y, 0), :auto}
    out = Tycho.Predict.run(model).(state, x) |> Nx.as_type(:f32) |> Nx.reshape(rows)

    if Nx.size(out) != Nx.size(y) and Tycho.Args.positions?(Nx.shape(y)),
      do:
        raise(
          ArgumentError,
          "Tycho.WhatIf.examples/6: y has shape #{inspect(Nx.shape(y))}, and the model gives " <>
            "#{Nx.axis_size(out, 1)} numbers a row. Classes for each position go one-hot"
        )

    out |> Nx.subtract(Nx.reshape(y, rows)) |> Nx.pow(2) |> Nx.mean(axes: [1]) |> Nx.negate()
  end

  @doc false
  # scores: {2k, n}: the k treatment branches, then the k placebo branches in the same
  # order of seeds (row s and row k + s are a pair). Higher is better; for classes the
  # integer part of a score says whether the answer is right.
  #
  # An example improved when the change raised its score in every pair and, for
  # classes, made it right more often; worsened, the other way. Chance: the same count
  # with the change and the placebo swapped within some of the pairs (all the ways,
  # or 400 of them), what chance alone could do when the change does nothing.
  def changes(scores, k, labels, opts \\ []) do
    kind = if labels, do: :class, else: :number
    limit = Keyword.get(opts, :limit, 50)
    rows = Nx.axis_size(scores, 0)
    n = Nx.axis_size(scores, 1)

    unless rows == 2 * k and k >= 1,
      do: raise(ArgumentError, "changes/4 needs k treatment rows then k placebo rows")

    t = scores[0..(k - 1)]
    pl = scores[k..(rows - 1)]
    d = Nx.subtract(t, pl)
    # Right minus wrong in each pair: +1, 0 or -1 (none for numbers).
    dc = if kind == :class, do: Nx.subtract(Nx.floor(t), Nx.floor(pl))

    {improved, worsened} = moved(d, dc, List.duplicate(1, k))
    {up, down} = {count(improved), count(worsened)}

    others =
      for f <- swaps(k) do
        {i, w} = moved(d, dc, f)
        {count(i), count(w)}
      end

    changed = up + down
    expected = if others == [], do: nil, else: mean(Enum.flat_map(others, &Tuple.to_list/1))
    as_many = Enum.count(others, fn {i, w} -> i + w >= changed end)
    p = if others == [], do: nil, else: (as_many + 1) / (length(others) + 1)

    # How much: the mean difference within the pairs.
    gain = d |> Nx.mean(axes: [0]) |> Nx.to_flat_list()

    rank = fn mask, dir ->
      mask
      |> Nx.to_flat_list()
      |> Enum.zip(gain)
      |> Enum.with_index()
      |> Enum.filter(fn {{m, _}, _} -> m == 1 end)
      |> Enum.sort_by(fn {{_, g}, _} -> g end, dir)
      |> Enum.take(limit)
      |> Enum.map(&elem(&1, 1))
    end

    by_class =
      if labels do
        classes = Keyword.get(opts, :classes)

        [Nx.to_flat_list(labels), Nx.to_flat_list(improved), Nx.to_flat_list(worsened)]
        |> Enum.zip()
        |> Enum.group_by(&elem(&1, 0))
        |> Enum.map(fn {c, xs} ->
          %{
            class: c,
            name: if(classes, do: to_string(Enum.at(classes, c, c)), else: to_string(c)),
            total: length(xs),
            improved: Enum.count(xs, &(elem(&1, 1) == 1)),
            worsened: Enum.count(xs, &(elem(&1, 2) == 1))
          }
        end)
        |> Enum.sort_by(& &1.class)
      end

    result = %{
      kind: kind,
      n: n,
      seeds: k,
      improved: up,
      worsened: down,
      expected: expected,
      p: p,
      swaps: length(others),
      as_many: as_many,
      rows: %{improved: rank.(improved, :desc), worsened: rank.(worsened, :asc)},
      by_class: by_class
    }

    Map.put(result, :text, examples_text(result))
  end

  # With the pairs' roles as f says (1 as they are, -1 swapped): the examples moved up
  # in every pair (and, for classes, right more often), and down.
  defp moved(d, dc, f) do
    f = Nx.tensor(f, type: :f32) |> Nx.new_axis(1)
    fd = Nx.multiply(d, f)
    up = fd |> Nx.greater(0) |> Nx.all(axes: [0])
    down = fd |> Nx.less(0) |> Nx.all(axes: [0])

    case dc do
      nil ->
        {up, down}

      dc ->
        net = dc |> Nx.multiply(f) |> Nx.sum(axes: [0])
        {Nx.logical_and(up, Nx.greater(net, 0)), Nx.logical_and(down, Nx.less(net, 0))}
    end
  end

  defp count(mask), do: mask |> Nx.sum() |> Nx.to_number()

  # Every way to swap some of the k pairs but not none or all (those are the actual
  # result and its mirror), up to 400 of them (drawn at random beyond).
  defp swaps(k) when k < 2, do: []

  defp swaps(k) do
    all =
      for m <- 1..(2 ** k - 2)//1 do
        for s <- 0..(k - 1), do: if(Bitwise.band(m, Bitwise.bsl(1, s)) == 0, do: 1, else: -1)
      end

    if length(all) <= 400,
      do: all,
      else: all |> Enum.sort_by(&:erlang.phash2({&1, :what_if})) |> Enum.take(400)
  end

  defp mean([]), do: nil
  defp mean(xs), do: Enum.sum(xs) / length(xs)

  defp examples_text(%{kind: kind} = r) do
    {up, down, how} =
      if kind == :class,
        do:
          {"became right", "became wrong",
           "moved that way in every pair of seeds, and their answer changed"},
        else: {"got closer", "got further", "in every pair of seeds"}

    cond do
      r.improved + r.worsened == 0 ->
        "With the change, none of the #{r.n} examples #{up} or #{down} in every pair of seeds."

      r.expected == nil ->
        "With the change, #{r.improved} of #{r.n} examples #{up} and #{r.worsened} " <>
          "#{down} (#{how}). One pair cannot tell that from chance."

      true ->
        "With the change, #{r.improved} of #{r.n} examples #{up} and #{r.worsened} " <>
          "#{down} (#{how}). With the change and the placebo swapped in some of the " <>
          "pairs, as chance alone could do, #{chance_count(r.expected)}; " <>
          "#{r.as_many} of #{r.swaps} such swaps move as many examples."
    end
  end

  defp chance_count(e) when e < 0.5, do: "almost none move each way"
  defp chance_count(e), do: "about #{num(e)} move each way"

  ## Randomness of the branches

  @doc false
  # Batches that are not a function of the variant: read once, and in another order at
  # every epoch, drawn from the seed (and the count of times they were read, kept in
  # the branch's process).
  def reorder(data, seed) do
    batches = if is_list(data), do: data, else: Enum.to_list(data)
    key = {__MODULE__, make_ref()}

    Stream.resource(
      fn ->
        n = Process.get(key, 0)
        Process.put(key, n + 1)
        shuffle(batches, seed, n)
      end,
      fn
        [] -> {:halt, []}
        [b | rest] -> {[b], rest}
      end,
      fn _ -> :ok end
    )
  end

  defp shuffle(list, seed, n) do
    state = :rand.seed_s(:exsss, {seed, n, 104_729})

    {keyed, _} =
      Enum.map_reduce(list, state, fn x, s ->
        {u, s} = :rand.uniform_s(s)
        {{u, x}, s}
      end)

    keyed |> Enum.sort_by(&elem(&1, 0)) |> Enum.map(&elem(&1, 1))
  end

  @doc false
  # The random keys of the model's state (Axon keeps one per dropout layer) folded
  # with the seed.
  def reseed(%{__struct__: Axon.ModelState, data: data, state: state} = ms, seed) do
    data =
      Enum.reduce(state, data, fn {layer, names}, data ->
        Enum.reduce(List.wrap(names), data, fn name, data ->
          case get_in(data, [layer, name]) do
            %Nx.Tensor{shape: {2}, type: {:u, 32}} = key ->
              put_in(data, [layer, name], Nx.Random.fold_in(key, seed))

            _ ->
              data
          end
        end)
      end)

    %{ms | data: data}
  end

  def reseed(other, _seed), do: other
end
