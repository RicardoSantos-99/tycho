defmodule Tycho.Fork do
  @moduledoc """
  Forks of a training while it runs: at the end of an epoch, its state (weights,
  optimizer's state, step count) is copied into new trainings, each with one change,
  which train on side by side from there and are drawn live, as runs of their own.
  The ones that fall behind are stopped by hand or by a rule.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

      fork =
        Tycho.Fork.start(
          run: "base",
          build: fn v ->
            opt = Polaris.Optimizers.adam(learning_rate: v[:learning_rate] || 1.0e-3)
            Axon.Loop.trainer(model, :categorical_cross_entropy, opt)
          end,
          data: train_batches,
          attach: [validation: {x_val, y_val}],
          keep: [best: 1, by: "validation_loss", after: 3]
        )

      Tycho.Fork.fork(fork, [[learning_rate: 3.0e-4], [learning_rate: 3.0e-3]], at: 5)

      # the base training, as usual: the loop `build.(%{})` gives, attached
      build.(%{})
      |> Tycho.Axon.attach(run: "base")
      |> Axon.Loop.run(train_batches, Axon.ModelState.empty(), epochs: 20)

  A training written by hand, without `Axon.Loop`, is forked when it is given as a
  `Tycho.Loop`, the function that trains one epoch and the state it starts from:

      loop = Tycho.Loop.new(train, state, run: "base", epochs: 20, hyperparams: [learning_rate: 1.0e-2])
      fork = Tycho.Fork.start(loop, keep: [best: 1, after: 3])
      Tycho.Loop.run(loop)

  At the end of the sixth epoch of "base" (`at:` counts from 0; the panels say "epoch 6"), two
  branches start from its state: "base › learning_rate=3.0e-4" and "base › learning_rate=0.003",
  while "base" goes on unchanged. Three epochs later the rule keeps the best of the three by the validation loss and stops the others.

  ## The branches

  A variant is a keyword list or a map (`:name` names the branch). Its loop is
  `build.(variant)`, the base's variant merged with this one (a branch of a branch
  adds to its parent's changes); the data is `data`, or `data.(variant)` when it is a
  function. Each branch is attached with `Tycho.Axon.attach/2` and the `:attach`
  options, named `"<parent> › <change>"`, with the base's hyperparameters merged with
  the variant, and its `:start` event says where it comes from (`forked_from`, kept by
  a recording as `Tycho.Run`'s `:forked_from`).

  A branch keeps the optimizer's state of the base part by part. A part of the same shape
  goes on (Adam's moments), but for the learning rate, which is the branch's own; a part of
  another shape starts as the branch's optimizer starts it, a schedule at the step the
  training is at. A branch with another learning rate, or with a schedule where the base
  had a constant rate (or the other way), trains as the base would have with that rate from
  that step: measured to the last bit. Another optimizer, with other parts, starts its own
  state; but in Polaris, Adam, AdamW, AdaBelief and RAdam keep states of the same shape,
  and a branch from one to another goes on with the moments of the base.

  A branch trains until the epoch the base was to reach, or for `epochs:` more.

  A branch with no change (`[]`, named `"base › no change"`) goes on exactly as the base
  does, when the data comes in the same order.

  Of a `Tycho.Loop`, a branch goes on from a copy of its whole state with the same function,
  which reads the change from its `run.hyperparams`.

  Each branch is a process, and they train at once, with the Nx backend and compiler of the
  training they come from.

  ## Functions

    * `start/1`, or `start/2` with a `Tycho.Loop`: the fork process, listening to the base
      run;
    * `fork/3`: branch now (at the end of the current epoch) or `at:` an epoch;
      `from:` a branch instead of the base;
    * `branches/1`: `[%{name, parent, variant, epoch, status, metrics}]`, with the
      base first;
    * `stop/2` a branch, `keep/2` one and stop the others;
    * `await/2`: waits for the branches to end and returns their final model states (or the
      states of a `Tycho.Loop`);
    * `close/1`.

  `Tycho.Kino.Fork` draws the branches and has the buttons. Starting another fork
  process for the same base run (a cell evaluated again) closes the previous one.

  ## Options of `start/1`

  With a `Tycho.Loop` only `:epochs` and `:keep`: the rest is in the loop.

    * `:run`: the base run (required);
    * `:build`: `fn variant -> loop end`, the loop not yet attached (required);
    * `:data`: the training data, or `fn variant -> data end` (required);
    * `:attach`: options for `Tycho.Axon.attach/2` of every branch;
    * `:epochs`: how many epochs a branch trains (default: up to the base's last);
    * `:keep`: `[best: n, by: metric, after: k]`: `k` epochs after a fork, keep the
      `n` best of its group (the branches and the one they forked from) by `metric`
      (default the validation loss, or the loss), and stop the others. Those that have
      ended by then are not ranked; one whose metric is not a number (NaN) is behind the
      others; a metric that none of them has stops none, and the log says so. A stop
      is taken at the next step of the training stopped.
  """

  use GenServer

  @separator " › "

  @doc """
  Starts the fork process of a base run (see the options above), or of a `Tycho.Loop`.
  """
  def start(loop_or_opts, opts \\ [])

  def start(%Tycho.Loop{} = loop, opts) do
    Tycho.Args.options!(opts, [:epochs, :keep], "Tycho.Fork.start/2")

    serve(%{
      base: loop.run,
      loop: loop,
      epochs: epochs!(opts[:epochs]),
      keep: prepare_keep(opts[:keep]),
      hyper: loop.hyperparams,
      modes: loop.modes
    })
  end

  if Code.ensure_loaded?(Axon.Loop) do
    def start(opts, []) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        [:run, :build, :data, :attach, :epochs, :keep],
        "Tycho.Fork.start/1"
      )

      Keyword.get(opts, :run) || raise(ArgumentError, "Tycho.Fork.start/1 needs run:")

      unless is_function(opts[:build], 1),
        do: raise(ArgumentError, "Tycho.Fork.start/1 needs build: fn variant -> loop end")

      unless Keyword.has_key?(opts, :data),
        do: raise(ArgumentError, "Tycho.Fork.start/1 needs data:")

      serve(%{
        base: to_string(opts[:run]),
        loop: nil,
        build: opts[:build],
        data: opts[:data],
        attach: Keyword.get(opts, :attach, []),
        epochs: epochs!(opts[:epochs]),
        keep: prepare_keep(opts[:keep]),
        hyper: %{},
        modes: Tycho.Metric.modes!(opts[:attach][:modes], "Tycho.Fork.start/1 (attach:)")
      })
    end
  else
    def start(opts, _) when is_list(opts) do
      raise ArgumentError,
            "Tycho.Fork.start/1: build: gives a loop of Axon, which is not installed; a " <>
              "training written by hand is forked as a Tycho.Loop"
    end
  end

  def start(other, _) do
    raise ArgumentError,
          "Tycho.Fork.start expects a Tycho.Loop, or the options run:, build: and data:, got: " <>
            inspect(other, limit: 5)
  end

  # One fork process per base run: starting another (a cell evaluated again) replaces it, so
  # that the base is not asked the same forks twice.
  defp serve(state) do
    key = {__MODULE__, state.base}

    with pid when is_pid(pid) <- :persistent_term.get(key, nil),
         true <- Process.alive?(pid),
         do: close(pid)

    {:ok, pid} = GenServer.start(__MODULE__, state)
    :persistent_term.put(key, pid)
    pid
  end

  @doc false
  # What a training's process has that its branches need in theirs.
  def process, do: %{backend: Nx.default_backend(), defn: Nx.Defn.default_options()}

  @doc false
  def settle(%{backend: backend, defn: defn}) do
    Nx.default_backend(backend)
    Nx.Defn.default_options(defn)
  end

  def settle(%{process: process}), do: settle(process)
  def settle(_snapshot), do: :ok

  @doc """
  Branches with `variants` (a list of keyword lists or maps): at the end of the current
  epoch of the base, or of the branch `from:`, or at the end of epoch `at:` (an epoch
  already past is the current one). Returns the names of the branches it will start: the
  same change asked again is numbered, `"base › learning_rate=0.001 (2)"`.

  The training it branches from has to be running, or about to start. A fork asked for an
  epoch it does not reach does not happen, and the log says so when it ends.
  """
  def fork(fork, variants, opts \\ []) do
    Tycho.Args.options!(opts, [:at, :from, :epochs], "Tycho.Fork.fork/3")

    unless is_list(variants) and (variants == [] or not Keyword.keyword?(variants)),
      do:
        raise(
          ArgumentError,
          "Tycho.Fork.fork/3 takes a list of variants, as [[learning_rate: 1.0e-3]], got: " <>
            inspect(variants, limit: 5)
        )

    variants = Enum.map(variants, &variant!/1)
    at = at!(Keyword.get(opts, :at))
    epochs = epochs!(Keyword.get(opts, :epochs))

    case GenServer.call(fork, {:fork, variants, at, Keyword.get(opts, :from), epochs}) do
      {kind, message} when kind in [:refused, :error] ->
        raise ArgumentError, "Tycho.Fork.fork/3: " <> message

      names ->
        names
    end
  end

  @doc false
  # The changes a widget offers, refused when it is made and not at the click.
  def check!(fork, changes, who) do
    case GenServer.call(fork, {:check, changes}) do
      :ok -> :ok
      {:refused, message} -> raise ArgumentError, who <> ": " <> message
    end
  catch
    # Of a fork that is gone, the widget says so itself.
    :exit, _ -> :ok
  end

  @doc false
  def at!(at) do
    unless at == nil or (is_integer(at) and at >= 0),
      do: raise(ArgumentError, "at: must be an epoch (an integer >= 0), got: #{inspect(at)}")

    at
  end

  @doc false
  def epochs!(epochs) do
    unless epochs == nil or (is_integer(epochs) and epochs > 0),
      do: raise(ArgumentError, "epochs: must be a positive integer, got: #{inspect(epochs)}")

    epochs
  end

  @doc """
  The branches: the base first, then in the order they started. Each is `%{name,
  parent, variant, epoch, forked_at, status, metrics, history, role, experiment,
  seed, diverged}`; `role` is `:base`, `:branch`, or for the branches of `Tycho.WhatIf`,
  `:treatment` or `:placebo`. `metrics` and `history` keep the numbers; `diverged` names
  the metrics that became NaN or infinite.
  """
  def branches(fork), do: GenServer.call(fork, :branches)

  @doc false
  # The experiments of Tycho.WhatIf asked of this fork, in order.
  def experiments(fork), do: GenServer.call(fork, :experiments)

  @doc false
  # Which way the metrics are better, as the base run or attach: say.
  def modes(fork), do: GenServer.call(fork, :modes)

  @doc false
  # The final model states of these branches (nil for one still training).
  def model_states(fork, names), do: GenServer.call(fork, {:model_states, names})

  @doc false
  # Asks an experiment of Tycho.WhatIf: `seeds` treatment branches with `change` and
  # as many placebo branches without it, from the same state, paired by seed.
  def what_if(fork, change, opts), do: GenServer.call(fork, {:what_if, change, opts})

  @doc "Stops a branch (or the base)."
  def stop(fork, name) do
    name = to_string(name)
    known!(branches(fork), name, "Tycho.Fork.stop/2")
    GenServer.call(fork, {:stop, [name]})
  end

  @doc "Keeps one branch and stops all the others that are running."
  def keep(fork, name) do
    name = to_string(name)
    branches = branches(fork)
    known!(branches, name, "Tycho.Fork.keep/2")
    others = for b <- branches, b.status == :running, b.name != name, do: b.name
    GenServer.call(fork, {:stop, others})
  end

  # A name not among the branches would stop nothing, or, kept, all of them.
  defp known!(branches, name, who) do
    unless Enum.any?(branches, &(&1.name == name)),
      do: raise(ArgumentError, who <> ": " <> no_branch(name, Enum.map(branches, & &1.name)))
  end

  defp no_branch(name, names),
    do:
      "no branch named #{inspect(name)}; the branches are #{Enum.map_join(names, ", ", &inspect/1)}"

  @doc """
  Waits (up to `timeout` ms, default `:infinity`) until no branch is running or about to
  start, and returns `%{name => model_state}` of the branches it started (stopped ones
  included, as they were when stopped).
  """
  def await(fork, timeout \\ :infinity), do: GenServer.call(fork, {:await, :all}, timeout)

  @doc false
  # Waits for these branches only.
  def await(fork, names, timeout), do: GenServer.call(fork, {:await, names}, timeout)

  @doc "Stops every branch it started and the process."
  def close(fork) do
    for b <- branches(fork),
        b.parent != nil and b.status == :running,
        do: Tycho.Control.request(b.name, :stop)

    GenServer.stop(fork)
  end

  @doc false
  def name(parent, variant) do
    case Map.get(variant, :name) do
      nil ->
        case change_label(variant) do
          "" -> parent <> @separator <> "no change"
          label -> parent <> @separator <> label
        end

      name ->
        to_string(name)
    end
  end

  @doc false
  # A change in words: "learning_rate=3.0e-4, dropout=0.3".
  def change_label(variant) do
    variant
    |> Map.drop([:name, :seed])
    |> Enum.sort()
    |> Enum.map_join(", ", fn {k, v} -> "#{k}=#{Tycho.Search.label(v)}" end)
  end

  @doc false
  def variant!(v) when is_map(v), do: v
  def variant!(v) when is_list(v), do: Map.new(v)

  def variant!(v),
    do: raise(ArgumentError, "a variant is a keyword list or a map, got: #{inspect(v)}")

  defp prepare_keep(nil), do: nil

  defp prepare_keep(other) when not is_list(other),
    do:
      raise(
        ArgumentError,
        "keep: is [best: n, by: metric, after: k], got: #{inspect(other, limit: 5)}"
      )

  defp prepare_keep(opts) when is_list(opts) do
    Tycho.Args.options!(opts, [:best, :by, :after], "keep:")
    best = Keyword.get(opts, :best, 1)
    after_ = Keyword.get(opts, :after, 3)

    unless is_integer(best) and best > 0 and is_integer(after_) and after_ > 0,
      do: raise(ArgumentError, "keep: best: and after: must be positive integers")

    %{best: best, by: opts[:by] && to_string(opts[:by]), after: after_}
  end

  ## Server

  @impl true
  def init(%{base: base} = given) do
    me = self()

    # Every event of a branch or the base goes to this process, but the steps; the
    # :start of the base waits for its pending forks to be asked (a run clears what
    # was asked of it before it started).
    Tycho.listen({__MODULE__, me}, fn measurements, meta ->
      if Map.get(meta, :type) in [:start, :epoch, :done] and Map.get(meta, :run) != nil do
        message = {:event, to_string(meta.run), measurements, meta}

        if meta.type == :start, do: tell(me, message), else: send(me, message)
      end
    end)

    state =
      Map.merge(given, %{
        branches: %{base => branch(base, nil, %{}, nil, :waiting, %{role: :base})},
        order: [base],
        # Forks asked, by ref: %{from, variants, names, at}
        asked: %{},
        # Groups for the rule: [%{names, epoch, done}]
        groups: [],
        waiting: [],
        pids: %{},
        experiments: [],
        # The batches, read once for every branch of every experiment (with data that
        # is not a function): their tensors are shared, not copied per branch.
        batches: nil
      })

    {:ok, state}
  end

  # The fork may be closed as another training starts.
  defp tell(fork, message) do
    GenServer.call(fork, message, 30_000)
  catch
    :exit, _ -> :ok
  end

  defp branch(name, parent, variant, epoch, status, meta),
    do: %{
      name: name,
      parent: parent,
      variant: variant,
      epoch: epoch,
      forked_at: epoch,
      status: status,
      metrics: %{},
      history: [],
      diverged: [],
      model_state: nil,
      weights: nil,
      role: Map.get(meta, :role, :branch),
      experiment: Map.get(meta, :experiment),
      seed: Map.get(meta, :seed)
    }

  @impl true
  def handle_call({:fork, variants, at, from, epochs}, _from, state) do
    from = if from, do: to_string(from), else: state.base

    with %{} <- asked(state, from, variants),
         {:ok, names} <- new_names(state, from, variants) do
      metas = Enum.map(variants, fn _ -> %{role: :branch} end)

      ask = %{
        from: from,
        variants: variants,
        names: names,
        metas: metas,
        at: at,
        epochs: epochs
      }

      {:reply, names, ask(state, ask)}
    else
      refused -> {:reply, refused, state}
    end
  end

  def handle_call({:what_if, change, opts}, _from, state) do
    from = if opts[:from], do: to_string(opts[:from]), else: state.base

    case asked(state, from, [change]) do
      {_, message} ->
        {:reply, {:error, message}, state}

      parent ->
        id = length(state.experiments) + 1
        label = change_label(change)
        prefix = "#{from}#{@separator}what if #{id}: "
        seeds = opts[:seeds]

        roles =
          for role <- [:treatment, :placebo], seed <- seeds do
            what = if role == :treatment, do: label, else: "placebo"
            variant = if role == :treatment, do: change, else: %{}
            name = "#{prefix}#{what} · seed #{seed}"

            {Map.merge(variant, %{name: name, seed: seed}), name,
             %{role: role, experiment: id, seed: seed}}
          end

        {variants, names, metas} = unzip3(roles)

        experiment = %{
          id: id,
          from: from,
          change: Map.delete(change, :name),
          label: label,
          at: opts[:at],
          epochs: opts[:epochs],
          seeds: seeds,
          epoch: nil,
          hyperparams: Map.merge(state.hyper, parent.variant),
          modes: state.modes,
          treatment: for({n, %{role: :treatment}} <- Enum.zip(names, metas), do: n),
          placebo: for({n, %{role: :placebo}} <- Enum.zip(names, metas), do: n),
          reported: false
        }

        ask = %{
          from: from,
          variants: variants,
          names: names,
          metas: metas,
          at: opts[:at],
          epochs: opts[:epochs],
          experiment: id
        }

        state = %{state | experiments: state.experiments ++ [experiment]}
        {:reply, experiment, ask(state, ask)}
    end
  end

  def handle_call({:check, changes}, _from, state),
    do: {:reply, Enum.find_value(changes, :ok, &refused(state.loop, &1)), state}

  def handle_call({:model_states, names}, _from, state) do
    states = for n <- names, into: %{}, do: {n, get_in(state.branches, [n, :weights])}
    {:reply, states, state}
  end

  def handle_call(:branches, _from, state), do: {:reply, list(state), state}
  def handle_call(:experiments, _from, state), do: {:reply, state.experiments, state}
  def handle_call(:modes, _from, state), do: {:reply, state.modes, state}

  def handle_call({:stop, names}, _from, state) do
    for n <- names, state.branches[n], do: Tycho.Control.request(n, :stop)
    {:reply, :ok, state}
  end

  def handle_call({:await, names}, from, state) do
    state = %{state | waiting: [{from, names} | state.waiting]}
    {:noreply, reply_waiting(state)}
  end

  # The :start of a run: ask it the forks waiting for it, before it takes its first step.
  def handle_call({:event, name, measurements, meta}, _from, state) do
    {:noreply, state} = handle_info({:event, name, measurements, meta}, state)
    {:reply, :ok, state}
  end

  @impl true
  def handle_info({:event, name, measurements, meta}, state) do
    case state.branches[name] do
      nil -> {:noreply, state}
      b -> {:noreply, event(state, b, meta.type, measurements, meta)}
    end
  end

  def handle_info({:tycho_fork, ref, _run, snapshot}, state) do
    case Map.pop(state.asked, ref) do
      {nil, _} ->
        {:noreply, state}

      {ask, asked} ->
        state = %{state | asked: asked}

        if is_map_key(snapshot, :loop) == (state.loop != nil),
          do: {:noreply, branch_out(state, ask, snapshot)},
          else: {:noreply, state |> not_this_training(ask, snapshot) |> reply_waiting()}
    end
  end

  def handle_info({:branch_done, name, model_state, weights}, state) do
    state = update_branch(state, name, &%{&1 | model_state: model_state, weights: weights})
    {:noreply, state |> report_experiments() |> reply_waiting()}
  end

  def handle_info({:DOWN, _ref, :process, pid, reason}, state) do
    case Map.pop(state.pids, pid) do
      {nil, _} ->
        {:noreply, state}

      {name, pids} ->
        state =
          update_branch(%{state | pids: pids}, name, fn b ->
            cond do
              b.status in [:running, :starting] and reason != :normal ->
                %{b | status: :failed}

              b.status in [:running, :starting] ->
                %{b | status: :completed}

              true ->
                b
            end
          end)

        {:noreply, state |> report_experiments() |> reply_waiting()}
    end
  end

  @impl true
  def terminate(_reason, _state) do
    Tycho.stop({__MODULE__, self()})
  end

  defp event(state, b, :start, _m, meta) do
    state =
      update_branch(state, b.name, &%{&1 | status: :running, epoch: Map.get(meta, :epoch)})

    state =
      if b.name == state.base,
        do: %{
          state
          | hyper:
              Tycho.WhatIf.Follower.with_rate(Map.new(Map.get(meta, :hyperparams) || %{}), meta),
            modes: Map.merge(Tycho.Metric.of_event(meta), state.modes)
        },
        else: state

    for {ref, %{from: from} = ask} <- state.asked, from == b.name, do: send_ask(ref, ask)
    state
  end

  defp event(state, b, :epoch, measurements, meta) do
    numbers = for {k, v} <- measurements, is_number(v), into: %{}, do: {to_string(k), v}
    lost = for {k, v} <- measurements, v in [:nan, :infinity, :neg_infinity], do: to_string(k)
    epoch = Map.get(meta, :epoch)

    state
    |> update_branch(b.name, fn b ->
      %{
        b
        | epoch: epoch,
          metrics: numbers,
          history: b.history ++ [{epoch, numbers}],
          diverged: Enum.uniq(b.diverged ++ lost)
      }
    end)
    |> apply_rule()
  end

  defp event(state, b, :done, _m, meta) do
    status = Map.get(meta, :status) || :completed

    # A fork asked of a run that ended before reaching its epoch will not happen.
    {dropped, asked} = Enum.split_with(state.asked, fn {_, ask} -> ask.from == b.name end)
    asked = Map.new(asked)

    for {_, ask} <- dropped do
      require Logger

      Logger.warning(
        "Tycho.Fork: #{inspect(b.name)} ended (#{status}) at epoch #{inspect(b.epoch)}, " <>
          "before the end of #{if ask.at, do: "epoch #{ask.at}", else: "its epoch"}: " <>
          if(ask[:experiment],
            do: "experiment #{ask.experiment} of Tycho.WhatIf did not start",
            else: "#{Enum.map_join(ask.names, ", ", &inspect/1)} did not start"
          )
      )
    end

    %{state | asked: asked}
    |> update_branch(
      b.name,
      &%{&1 | status: if(&1.status == :running, do: status, else: &1.status)}
    )
    |> report_experiments()
    |> reply_waiting()
  end

  # The names of new branches. One given (name:) that is taken is refused; one made of the
  # change gets a number when the same change was asked before, as two runs of the same
  # name would be counted as one.
  defp new_names(state, from, variants) do
    taken = Map.keys(state.branches) ++ Enum.flat_map(state.asked, fn {_, a} -> a.names end)

    variants
    |> Enum.reduce_while({[], taken}, fn variant, {names, taken} ->
      name = name(from, variant)

      cond do
        name not in taken ->
          {:cont, {[name | names], [name | taken]}}

        Map.has_key?(variant, :name) ->
          {:halt, {:refused, "a branch named #{inspect(name)} is there already"}}

        true ->
          name =
            Stream.iterate(2, &(&1 + 1))
            |> Stream.map(&"#{name} (#{&1})")
            |> Enum.find(&(&1 not in taken))

          {:cont, {[name | names], [name | taken]}}
      end
    end)
    |> case do
      {:refused, _} = refused -> refused
      {names, _taken} -> {:ok, Enum.reverse(names)}
    end
  end

  # The branch to start from, or why it cannot be asked this.
  defp asked(state, from, changes) do
    case state.branches[from] do
      nil ->
        {:error, no_branch(from, state.order)}

      %{status: status} = parent when status in [:waiting, :starting, :running] ->
        Enum.find_value(changes, parent, &refused(state.loop, &1))

      parent ->
        {:error,
         "#{inspect(from)} has ended (#{parent.status}, at epoch #{inspect(parent.epoch)}): " <>
           "a training is forked while it runs; one of its checkpoints can be trained on " <>
           "with Tycho.Checkpoint.resume/2"}
    end
  end

  defp refused(nil, _change), do: nil

  defp refused(loop, change) do
    with {:error, message} <- Tycho.Loop.check_change(loop, change),
         do: {:refused, message},
         else: (:ok -> nil)
  end

  # The run of that name is of the other kind: its state is not one the branches can take.
  defp not_this_training(state, ask, snapshot) do
    {is, needs} =
      if state.loop,
        do: {"not run by Tycho.Loop.run/2", "the Tycho.Loop given to Tycho.Fork.start/2"},
        else: {"a Tycho.Loop", "a loop with Tycho.Axon.attach/2, as build: gives"}

    require Logger
    Logger.error("Tycho.Fork: the training #{inspect(ask.from)} is #{is}: it needs #{needs}")
    epoch = snapshot.epoch

    [ask.variants, ask.names, ask.metas]
    |> Enum.zip()
    |> Enum.reduce(state, fn {variant, name, meta}, state ->
      put_branch(state, branch(name, ask.from, variant, epoch, :failed, meta))
    end)
    |> started(ask, snapshot)
  end

  defp ask(state, ask) do
    ref = make_ref()
    state = put_in(state.asked[ref], ask)
    if state.branches[ask.from].status == :running, do: send_ask(ref, ask)
    state
  end

  defp send_ask(ref, %{from: from, variants: variants, at: at}),
    do: Tycho.Control.change(from, {:fork, self(), ref, variants, at})

  defp branch_out(state, %{from: from, variants: variants, names: names} = ask, snapshot) do
    parent = state.branches[from]
    epoch = snapshot.epoch
    total = if state.epochs, do: epoch + 1 + state.epochs, else: snapshot.max_epoch
    remaining = if ask.epochs, do: ask.epochs, else: total - (epoch + 1)
    experiment = Map.get(ask, :experiment)

    state =
      if experiment && state.loop == nil && state.batches == nil && not is_function(state.data, 1),
        do: %{state | batches: Enum.to_list(state.data)},
        else: state

    # What a branch needs of this process: not the weights of the others.
    given = Map.take(state, [:loop, :build, :data, :batches, :attach, :hyper, :modes])

    state =
      [variants, names, ask.metas]
      |> Enum.zip()
      |> Enum.reduce(state, fn {variant, name, meta}, state ->
        change = Map.delete(variant, :name)
        variant = Map.merge(parent.variant, change)
        b = branch(name, from, variant, epoch, :starting, meta)

        if remaining <= 0 do
          put_branch(state, %{b | status: :completed})
        else
          me = self()

          job = %{
            name: name,
            change: change,
            variant: variant,
            parent_variant: parent.variant,
            forked_from: forked_from(from, epoch, what_if_meta(state, experiment, meta)),
            epochs: remaining
          }

          {pid, _} =
            spawn_monitor(fn ->
              settle(snapshot)
              {model_state, weights} = train(given, job, snapshot)
              send(me, {:branch_done, name, model_state, weights})
            end)

          state |> put_branch(b) |> put_in([:pids, pid], name)
        end
      end)

    started(state, ask, snapshot)
  end

  # The branches of an experiment are not ranked by the rule: they end at its horizon.
  defp started(state, %{experiment: id}, %{epoch: epoch} = snapshot) do
    experiments =
      Enum.map(state.experiments, fn
        # The settings the training has by then: those the snapshot says (a Tycho.Loop), or
        # those declared or seen at its start, with the learning rate its optimizer has now.
        %{id: ^id} = e ->
          hyper = Map.get_lazy(snapshot, :hyperparams, fn -> settings(state, e, snapshot) end)
          %{e | epoch: epoch, hyperparams: hyper}

        e ->
          e
      end)

    %{state | experiments: experiments}
  end

  defp started(state, %{from: from, names: names}, %{epoch: epoch}) do
    group = %{names: [from | names], epoch: epoch, done: false}
    %{state | groups: state.groups ++ [group]}
  end

  defp settings(state, e, snapshot) do
    hyper = Map.merge(state.hyper, e.hyperparams)

    rate =
      with %{step_state: step_state} <- snapshot,
           true <-
             Code.ensure_loaded?(Tycho.Axon) and function_exported?(Tycho.Axon, :learning_rate, 1),
           do: apply(Tycho.Axon, :learning_rate, [step_state]),
           else: (_ -> nil)

    if is_number(rate), do: Map.put(hyper, :learning_rate, rate), else: hyper
  end

  defp forked_from(run, epoch, nil), do: %{run: run, epoch: epoch}
  defp forked_from(run, epoch, what_if), do: %{run: run, epoch: epoch, what_if: what_if}

  # What a branch of an experiment says of itself in its :start event.
  defp what_if_meta(_state, nil, _meta), do: nil

  defp what_if_meta(state, id, meta) do
    e = Enum.find(state.experiments, &(&1.id == id))

    %{
      experiment: id,
      role: meta.role,
      seed: meta.seed,
      seeds: e.seeds,
      change: e.label,
      variant: e.change,
      epochs: e.epochs
    }
  end

  defp put_branch(state, b) do
    order = if b.name in state.order, do: state.order, else: state.order ++ [b.name]
    %{state | branches: Map.put(state.branches, b.name, b), order: order}
  end

  defp update_branch(state, name, fun) do
    case state.branches[name] do
      nil -> state
      b -> %{state | branches: Map.put(state.branches, name, fun.(b))}
    end
  end

  # Trains a branch: its final state, and the weights in it.
  defp train(%{loop: %Tycho.Loop{} = loop, modes: modes}, job, snapshot) do
    about = %{name: job.name, seed: job.variant[:seed], forked_from: job.forked_from}
    change = Map.delete(job.change, :seed)
    state = Tycho.Loop.branch(%{loop | modes: modes}, snapshot, change, about, job.epochs)
    {state, Tycho.Loop.weights(loop, state)}
  end

  if Code.ensure_loaded?(Axon.Loop) do
    defp train(given, %{variant: variant} = job, snapshot) do
      seed = Map.get(variant, :seed)

      data =
        cond do
          is_function(given.data, 1) -> given.data.(variant)
          seed != nil -> Tycho.WhatIf.reorder(given.batches || given.data, seed)
          true -> given.data
        end

      attach =
        Keyword.merge(given.attach,
          run: job.name,
          hyperparams: Map.merge(given.hyper, variant),
          modes: given.modes,
          forked_from: job.forked_from
        )

      loop = given.build.(variant)
      parent = given.build.(job.parent_variant)
      step_state = adapt(loop, parent, data, snapshot.step_state)

      # The same seed draws the same dropout masks in a treatment and its placebo, and
      # other ones in the other pairs.
      step_state =
        if seed != nil,
          do: %{step_state | model_state: Tycho.WhatIf.reseed(step_state.model_state, seed)},
          else: step_state

      snapshot = %{snapshot | step_state: step_state}

      model_state =
        loop
        |> Tycho.Axon.attach(attach)
        |> Tycho.Checkpoint.resume(snapshot)
        |> Axon.Loop.run(data, %{}, epochs: job.epochs)
        |> Tycho.Axon.model_state()

      {model_state, model_state}
    end

    @doc false
    # The captured step state for the branch's loop. Its optimizer's state goes on part by
    # part: a part of the same shape in the branch's optimizer is kept (Adam's moments), but
    # for the learning rate it holds (Polaris keeps a constant one in its state, as
    # %{scale: -lr}), which is the branch's where its loop changes it from the parent's. A
    # part of another shape starts as the branch's optimizer starts it, a schedule at the
    # step the training is at. Another optimizer, with other parts, starts its own state.
    def adapt(%Axon.Loop{init: init}, %Axon.Loop{init: parent_init}, data, captured) do
      batch = data |> Enum.take(1) |> List.first()
      fresh = Nx.Defn.jit_apply(init, [batch, captured.model_state])
      mine = Tuple.to_list(fresh.optimizer_state)
      kept = Tuple.to_list(captured.optimizer_state)

      if length(mine) == length(kept) and
           Enum.any?(Enum.zip(mine, kept), fn {m, k} -> template(m) == template(k) end) do
        built = Nx.Defn.jit_apply(parent_init, [batch, captured.model_state])

        optimizer_state =
          [mine, Tuple.to_list(built.optimizer_state), kept]
          |> Enum.zip_with(fn [mine, was, kept] ->
            cond do
              template(mine) != template(kept) -> at_step(mine, captured.i)
              rate?(mine) and Nx.to_number(Nx.all_close(mine.scale, was.scale)) == 0 -> mine
              true -> kept
            end
          end)
          |> List.to_tuple()

        %{captured | optimizer_state: optimizer_state}
      else
        optimizer_state =
          mine |> Enum.map(&at_step(&1, captured.i)) |> List.to_tuple()

        %{captured | optimizer_state: optimizer_state}
      end
    end

    defp rate?(%{scale: _} = part), do: map_size(part) == 1
    defp rate?(_part), do: false

    # A schedule's count, which Polaris keeps alone in its part, at the training's step.
    defp at_step(%{count: %Nx.Tensor{} = count} = part, step) when map_size(part) == 1,
      do: %{part | count: Nx.as_type(step, Nx.type(count))}

    defp at_step(part, _step), do: part

    defp template(%Nx.Tensor{} = t), do: {Nx.type(t), Nx.shape(t)}

    defp template(%{__struct__: _} = s) do
      if Nx.Container.impl_for(s),
        do: s |> Nx.Defn.Composite.flatten_list() |> Enum.map(&template/1),
        else: s
    end

    defp template(%{} = m), do: Map.new(m, fn {k, v} -> {k, template(v)} end)
    defp template(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&template/1)
    defp template(n) when is_number(n), do: :number
    defp template(v), do: v
  end

  # `keep:`: `after` epochs past a fork, once every running member of its group has
  # reached that epoch, the best `n` stay.
  defp apply_rule(%{keep: nil} = state), do: state

  defp apply_rule(%{keep: keep} = state) do
    groups =
      Enum.map(state.groups, fn
        %{done: true} = g ->
          g

        g ->
          target = g.epoch + keep.after
          members = Enum.map(g.names, &state.branches[&1])
          running = Enum.filter(members, &(&1.status in [:running, :starting]))

          if running != [] and Enum.all?(running, &reached?(&1, target)) do
            prune(running, target, keep, state.modes)
            %{g | done: true}
          else
            g
          end
      end)

    %{state | groups: groups}
  end

  defp reached?(b, target), do: Enum.any?(b.history, fn {e, _} -> e >= target end)

  defp prune(running, target, keep, modes) do
    metric = keep.by || auto_metric(running)

    measured =
      Enum.map(running, fn b ->
        {e, m} = Enum.find(b.history, fn {e, _} -> e >= target end)
        {b, e, m}
      end)

    if Enum.any?(measured, fn {_, _, m} -> is_number(m[metric]) end) do
      Tycho.Metric.warn_assumed(metric, modes, "Tycho.Fork: keep: keeps the branches with")

      # One whose metric is not a number (NaN, infinite) is behind all the others.
      ranked =
        measured
        |> Enum.map(fn {b, _, m} -> {b.name, m[metric]} end)
        |> Enum.sort(fn {_, a}, {_, b} ->
          cond do
            not is_number(a) -> false
            not is_number(b) -> true
            true -> Tycho.Metric.better?(metric, a, b, modes) or a == b
          end
        end)

      for {name, _} <- Enum.drop(ranked, keep.best), do: Tycho.Control.request(name, :stop)
    else
      not_ranked(measured, metric)
    end
  end

  # A metric that none of them has as a number ranks nothing: none is stopped, and the log
  # says why.
  defp not_ranked([{_, epoch, m} | _] = measured, metric) do
    names = Enum.map_join(measured, ", ", fn {b, _, _} -> inspect(b.name) end)

    why =
      if Enum.any?(measured, fn {b, _, _} -> metric in b.diverged end),
        do: "is not a number (NaN or infinite) in any of them",
        else:
          "is not in their epochs, which have " <>
            Enum.map_join(Enum.sort(Map.keys(m)), ", ", &inspect/1)

    require Logger

    Logger.warning(
      "Tycho.Fork: keep: stops none of #{names} at epoch #{epoch}: #{inspect(metric)} #{why}"
    )
  end

  defp auto_metric(branches) do
    if Enum.any?(branches, fn b ->
         Enum.any?(b.history, fn {_, m} -> Map.has_key?(m, "validation_loss") end)
       end),
       do: "validation_loss",
       else: "loss"
  end

  defp list(state) do
    for name <- state.order do
      b = state.branches[name]
      Map.drop(b, [:model_state, :weights])
    end
  end

  defp reply_waiting(%{waiting: []} = state), do: state

  defp reply_waiting(state) do
    waiting =
      Enum.reject(state.waiting, fn {from, names} ->
        if busy?(state, names) do
          false
        else
          wanted = if names == :all, do: Map.keys(state.branches) -- [state.base], else: names

          result =
            for n <- wanted, b = state.branches[n], into: %{}, do: {n, b.model_state}

          GenServer.reply(from, result)
          true
        end
      end)

    %{state | waiting: waiting}
  end

  defp busy?(state, :all) do
    map_size(state.asked) > 0 or map_size(state.pids) > 0 or
      Enum.any?(state.branches, fn {name, b} ->
        name != state.base and b.status in [:running, :starting]
      end)
  end

  defp busy?(state, names) do
    pending = Enum.flat_map(state.asked, fn {_, ask} -> ask.names end)
    running = Map.values(state.pids)

    Enum.any?(names, fn n ->
      n in pending or n in running or
        match?(%{status: s} when s in [:running, :starting], state.branches[n])
    end)
  end

  defp unzip3(triples) do
    {a, b, c} =
      Enum.reduce(triples, {[], [], []}, fn {x, y, z}, {a, b, c} ->
        {[x | a], [y | b], [z | c]}
      end)

    {Enum.reverse(a), Enum.reverse(b), Enum.reverse(c)}
  end

  # Once every branch of an experiment has ended, its verdict goes to the diagnosis.
  defp report_experiments(state) do
    experiments =
      Enum.map(state.experiments, fn e ->
        names = e.treatment ++ e.placebo

        done =
          not e.reported and e.epoch != nil and
            Enum.all?(names, fn n ->
              match?(%{status: s} when s not in [:running, :starting], state.branches[n])
            end) and not busy?(state, names)

        if done do
          branches = for n <- [e.from | names], b = state.branches[n], do: b
          report_experiment(e, branches)
          %{e | reported: true}
        else
          e
        end
      end)

    %{state | experiments: experiments}
  end

  # A result that cannot be read leaves the fork process running.
  defp report_experiment(e, branches) do
    result = Tycho.WhatIf.analyze(e, branches)

    if result.finding,
      do:
        Tycho.Diagnosis.report(:what_if, [result.finding],
          run: e.from,
          key: {:what_if, e.id},
          epoch: e.epoch
        )
  rescue
    error ->
      require Logger
      Logger.warning("Tycho.Fork: experiment #{e.id}: #{Exception.message(error)}")
  end
end
