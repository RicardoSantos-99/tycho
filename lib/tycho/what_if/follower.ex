defmodule Tycho.WhatIf.Follower do
  @moduledoc false
  # The experiments of Tycho.WhatIf followed from events, wherever their branches
  # train (a Tycho.Fork, or `Run.what_if` in Python): each branch says what it is in
  # its :start event (`forked_from.what_if`). The process answers :branches,
  # :experiments and {:await, names} as a Tycho.Fork does, so that Tycho.WhatIf
  # and Tycho.Kino.WhatIf read either; it has no weights.
  #
  # A training that branches itself (`branchable` in its :start: train= and state= in
  # Python) is also asked from here: the request goes to it as a change of
  # Tycho.Control, with a ref that its branches carry back (`what_if.asked`). Until
  # they start, the experiment waits under that ref, with the number it asked for; the
  # training gives another if a what_if of its own took that one meanwhile.

  use GenServer

  @separator " › "

  ## Process

  def start(opts) do
    Tycho.Args.options!(opts, ~w(run id)a, "Tycho.WhatIf.follow/1")

    base =
      case opts[:run] do
        nil -> raise ArgumentError, "Tycho.WhatIf.follow/1 needs run: (the run branched)"
        run -> to_string(run)
      end

    id = Keyword.get(opts, :id, {__MODULE__, base})
    {:ok, pid} = GenServer.start(__MODULE__, {base, id})
    # Every run: the branches have their own names.
    Tycho.listen(id, fn m, meta -> GenServer.cast(pid, {:event, m, meta}) end)
    pid
  end

  def stop(pid) do
    id = GenServer.call(pid, :id)
    Tycho.stop(id)
    GenServer.stop(pid)
  catch
    :exit, _ -> :ok
  end

  def follower?(pid) when is_pid(pid),
    do: match?({__MODULE__, _, _}, :proc_lib.initial_call(pid))

  def follower?(_), do: false

  @impl true
  def init({base, id}), do: {:ok, %{core: new(base), id: id, reported: MapSet.new(), waiting: []}}

  @impl true
  def handle_cast({:event, m, meta}, state) do
    core = add(state.core, m, meta)
    {:noreply, state |> Map.put(:core, core) |> report() |> reply_waiting()}
  end

  @impl true
  def handle_call(:id, _from, state), do: {:reply, state.id, state}
  def handle_call(:branches, _from, state), do: {:reply, branches(state.core), state}
  def handle_call(:experiments, _from, state), do: {:reply, experiments(state.core), state}
  def handle_call({:model_states, _names}, _from, state), do: {:reply, :none, state}

  def handle_call({:ask, change, opts}, _from, state) do
    ref = Base.url_encode64(:crypto.strong_rand_bytes(9))

    case ask(state.core, change, opts, ref) do
      {:ok, e, core} ->
        request = %{
          ref: ref,
          id: e.id,
          change: change,
          at: e.at,
          seeds: e.seeds,
          epochs: e.epochs
        }

        Tycho.Control.change(state.core.base, {:what_if, request})
        {:reply, {:ok, e}, %{state | core: core}}

      {:error, _} = error ->
        {:reply, error, state}
    end
  end

  def handle_call({:adopt, id}, _from, state) do
    core = state.core

    case core.experiments[id] do
      nil ->
        {:reply, {:error, "no experiment #{inspect(id)} has started"}, state}

      _ when core.status != :running ->
        {:reply, {:error, "#{core.base} is not training"}, state}

      _ when not core.branchable ->
        {:reply, {:error, "#{core.base} takes no change from here (train= and state=)"}, state}

      e ->
        ref = Base.url_encode64(:crypto.strong_rand_bytes(9))
        request = %{ref: ref, change: e.change, experiment: id, at: nil}
        Tycho.Control.change(core.base, {:adopt, request})
        {:reply, :ok, state}
    end
  end

  def handle_call({:await_experiment, key}, from, state) do
    {:noreply, reply_waiting(%{state | waiting: [{from, {:experiment, key}} | state.waiting]})}
  end

  def handle_call({:await, names}, from, state) do
    {:noreply, reply_waiting(%{state | waiting: [{from, names} | state.waiting]})}
  end

  defp reply_waiting(state) do
    waiting =
      Enum.reject(state.waiting, fn {from, names} ->
        busy = busy?(state.core, names)
        unless busy, do: GenServer.reply(from, %{})
        not busy
      end)

    %{state | waiting: waiting}
  end

  defp busy?(core, :all), do: busy?(core, Map.keys(core.branches))

  # An experiment asked of the training waits for it to start, and then for its branches.
  defp busy?(core, {:experiment, key}) do
    case find(core, key) do
      nil -> false
      %{error: error} when is_binary(error) -> false
      %{epoch: nil} -> core.status == :running
      e -> busy?(core, e.treatment ++ e.placebo)
    end
  end

  defp busy?(core, names) do
    Enum.any?(names, fn n ->
      match?(%{status: s} when s in [:running, :starting], core.branches[n])
    end)
  end

  # Once every branch of an experiment has ended, its verdict goes to the diagnosis (as
  # Tycho.Fork does for its own: the same key, so a finding is not doubled).
  defp report(state) do
    done =
      for e <- Map.values(state.core.experiments),
          not MapSet.member?(state.reported, e.id),
          not busy?(state.core, e.treatment ++ e.placebo),
          do: e

    Enum.reduce(done, state, fn e, state ->
      report_experiment(e, branches(state.core))
      %{state | reported: MapSet.put(state.reported, e.id)}
    end)
  end

  # A result that cannot be read leaves the follower (and its widget) running.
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
      Logger.warning("Tycho.WhatIf.follow/1: experiment #{e.id}: #{Exception.message(error)}")
  end

  ## The experiments, from events

  def new(base) do
    %{
      base: base,
      hyper: %{},
      modes: %{},
      status: :waiting,
      epoch: nil,
      history: [],
      branches: %{},
      order: [],
      experiments: %{},
      # Can it be asked from here (train= and state= in Python)?
      branchable: false,
      # The experiments asked of it that have not started, by ref.
      asked: %{},
      # The experiments it went on with (Continue with it).
      adopted: MapSet.new()
    }
  end

  @doc false
  # An experiment asked of the training: {:ok, experiment, core} or {:error, why}.
  def ask(core, change, opts, ref) do
    cond do
      core.status == :waiting ->
        {:error,
         "#{core.base} is not training (or started before it was followed: a follower " <>
           "sees the trainings that start after it)"}

      core.status != :running ->
        {:error, "#{core.base} is not training"}

      not core.branchable ->
        {:error,
         "#{core.base} cannot be asked from here: in Python, give train= and state= to " <>
           "run.start() (or call run.what_if in the training)"}

      opts[:from] not in [nil, core.base] ->
        {:error, "the experiments of #{core.base} start from it, not from #{opts[:from]}"}

      true ->
        ids = Map.keys(core.experiments) ++ Enum.map(Map.values(core.asked), & &1.id)

        e = %{
          id: Enum.max(ids, fn -> 0 end) + 1,
          from: core.base,
          change: change,
          label: label(change),
          at: opts[:at],
          epoch: nil,
          epochs: opts[:epochs],
          seeds: opts[:seeds],
          hyperparams: core.hyper,
          modes: core.modes,
          treatment: [],
          placebo: [],
          asked: ref
        }

        {:ok, e, %{core | asked: Map.put(core.asked, ref, e)}}
    end
  end

  @doc false
  # As the training in Python names the change (its own label replaces this one when
  # the branches start): `learning_rate=0.0003, weight_decay=1e-05`.
  def label(change) do
    change
    |> Enum.sort_by(fn {k, _} -> to_string(k) end)
    |> Enum.map_join(", ", fn {k, v} -> "#{k}=#{python(v)}" end)
  end

  defp python(true), do: "True"
  defp python(false), do: "False"
  defp python(nil), do: "None"
  defp python(v) when is_float(v), do: python_float(v)
  defp python(v) when is_binary(v), do: v
  defp python(v), do: to_string(v)

  # Python's repr of a float: the shortest digits, fixed from 1e-4 to 1e16, otherwise
  # 1.5e-05 and 1e+16.
  defp python_float(v) when v == 0, do: if(1 / v < 0, do: "-0.0", else: "0.0")

  defp python_float(v) do
    {mantissa, e} =
      case String.split(Float.to_string(abs(v)), "e") do
        [m] -> {m, 0}
        [m, e] -> {m, String.to_integer(e)}
      end

    [int, frac] = String.split(mantissa, ".")
    all = int <> frac
    lead = byte_size(all) - byte_size(String.trim_leading(all, "0"))
    digits = all |> String.trim_leading("0") |> String.trim_trailing("0")
    # The decimal point comes after `point` digits of `digits`.
    point = byte_size(int) + e - lead
    x = point - 1
    n = byte_size(digits)

    body =
      cond do
        x < -4 or x >= 16 ->
          {first, rest} = String.split_at(digits, 1)
          sign = if x < 0, do: "-", else: "+"
          exp = x |> abs() |> Integer.to_string() |> String.pad_leading(2, "0")
          first <> if(rest == "", do: "", else: "." <> rest) <> "e" <> sign <> exp

        point <= 0 ->
          "0." <> String.duplicate("0", -point) <> digits

        point >= n ->
          digits <> String.duplicate("0", point - n) <> ".0"

        true ->
          {a, b} = String.split_at(digits, point)
          a <> "." <> b
      end

    if v < 0, do: "-" <> body, else: body
  end

  @doc false
  # An experiment by its number, or by the ref it was asked with (%{asked: ref}).
  def find(core, %{asked: ref}) when is_binary(ref) do
    core.asked[ref] || Enum.find(Map.values(core.experiments), &(Map.get(&1, :asked) == ref))
  end

  def find(core, id), do: core.experiments[id]

  # The base and the branches of it that an experiment started.
  def add(%{base: base} = core, m, %{type: type, run: run} = meta) do
    what_if = branch_of(meta, base)

    cond do
      run == base -> base_event(core, type, m, meta)
      what_if != nil and type == :start -> start_branch(core, run, meta, what_if)
      Map.has_key?(core.branches, run) -> branch_event(core, run, type, m, meta)
      true -> core
    end
  end

  def add(core, _m, _meta), do: core

  defp branch_of(%{type: :start, forked_from: %{run: from, what_if: %{} = w}}, base)
       when from == base,
       do: w

  defp branch_of(_meta, _base), do: nil

  # A new start of the base is another training: what was followed is forgotten.
  defp base_event(core, :start, _m, meta) do
    hyper = with_rate(Map.get(meta, :hyperparams) || %{}, meta)

    %{
      new(core.base)
      | hyper: hyper,
        modes: Tycho.Metric.of_event(meta),
        status: :running,
        branchable: Map.get(meta, :branchable) == true
    }
  end

  # A new learning rate: the next experiments start from it.
  defp base_event(core, :change, _m, %{change: :learning_rate, value: lr})
       when is_number(lr),
       do: %{
         core
         | hyper: core.hyper |> Map.delete("learning_rate") |> Map.put(:learning_rate, lr)
       }

  # An experiment the training could not run.
  defp base_event(core, :change, _m, %{change: :what_if, asked: ref, error: error})
       when is_binary(error) do
    case core.asked[ref] do
      nil -> core
      e -> put_in(core.asked[ref], Map.put(e, :error, error))
    end
  end

  defp base_event(core, :change, _m, %{change: :adopt, experiment: id} = meta)
       when not is_map_key(meta, :error),
       do: %{core | adopted: MapSet.put(core.adopted, id)}

  defp base_event(core, :epoch, m, meta) do
    epoch = Map.get(meta, :epoch)
    %{core | epoch: epoch, history: core.history ++ [{epoch, m}]}
  end

  defp base_event(core, :done, _m, meta) do
    # The branches that never started will not start now.
    branches =
      Map.new(core.branches, fn
        {n, %{status: :starting} = b} -> {n, %{b | status: :missed}}
        other -> other
      end)

    %{core | status: Map.get(meta, :status) || :completed, branches: branches}
  end

  defp base_event(core, _type, _m, _meta), do: core

  # The learning rate the training had, when its hyperparameters do not say it: whether
  # a change lowers it decides a warning of Tycho.WhatIf.
  @doc false
  def with_rate(hyper, %{learning_rate: lr}) when is_number(lr) do
    if Map.has_key?(hyper, :learning_rate) or Map.has_key?(hyper, "learning_rate"),
      do: hyper,
      else: Map.put(hyper, :learning_rate, lr)
  end

  def with_rate(hyper, _meta), do: hyper

  defp branch_event(core, run, :epoch, m, meta) do
    update(core, run, fn b ->
      epoch = Map.get(meta, :epoch)
      %{b | epoch: epoch, metrics: m, history: b.history ++ [{epoch, m}]}
    end)
  end

  defp branch_event(core, run, :done, _m, meta),
    do: update(core, run, &%{&1 | status: Map.get(meta, :status) || :completed})

  defp branch_event(core, _run, _type, _m, _meta), do: core

  defp update(core, name, fun), do: %{core | branches: Map.update!(core.branches, name, fun)}

  defp start_branch(core, name, meta, w) do
    forked_from = meta.forked_from
    id = w.experiment
    label = to_string(Map.get(w, :change, ""))
    seeds = Map.get(w, :seeds) || [w.seed]
    # Asked from here: it waited under its ref.
    {asked, waiting} = Map.pop(core.asked, Map.get(w, :asked))
    core = %{core | asked: waiting}

    e =
      core.experiments[id] ||
        %{
          id: id,
          from: core.base,
          change: variant(Map.get(w, :variant, %{})),
          label: label,
          at: asked && asked.at,
          epoch: forked_from.epoch,
          epochs: Map.get(w, :epochs),
          seeds: seeds,
          hyperparams: core.hyper,
          modes: core.modes,
          treatment: [],
          placebo: [],
          asked: asked && asked.asked
        }

    e = if w.seed in e.seeds, do: e, else: %{e | seeds: e.seeds ++ [w.seed]}

    # A placebo starts at the rate the training had at that point.
    e =
      case meta do
        %{learning_rate: lr} when w.role == :placebo and is_number(lr) ->
          %{
            e
            | hyperparams:
                e.hyperparams |> Map.delete("learning_rate") |> Map.put(:learning_rate, lr)
          }

        _ ->
          e
      end

    # The branches the experiment will start, by the names Tycho.Fork and the
    # Python package give them: waiting until they do.
    planned =
      for role <- [:treatment, :placebo], seed <- e.seeds do
        {role, seed,
         branch_name(core.base, id, if(role == :treatment, do: label, else: "placebo"), seed)}
      end

    planned =
      if Enum.any?(planned, fn {_, _, n} -> n == name end),
        do: planned,
        else: planned ++ [{w.role, w.seed, name}]

    {core, e} =
      Enum.reduce(planned, {core, e}, fn {role, seed, n}, {core, e} ->
        status = if n == name, do: :running, else: :starting
        known = core.branches[n]

        core =
          if known != nil and n != name,
            do: core,
            else:
              put_branch(core, branch(n, core.base, role, seed, id, forked_from.epoch, status))

        key = if role == :treatment, do: :treatment, else: :placebo
        e = if n in Map.fetch!(e, key), do: e, else: Map.update!(e, key, &(&1 ++ [n]))
        {core, e}
      end)

    %{core | experiments: Map.put(core.experiments, id, e)}
  end

  defp branch(name, parent, role, seed, experiment, epoch, status),
    do: %{
      name: name,
      parent: parent,
      variant: %{},
      epoch: epoch,
      forked_at: epoch,
      status: status,
      metrics: %{},
      history: [],
      role: role,
      experiment: experiment,
      seed: seed
    }

  defp put_branch(core, b) do
    order = if b.name in core.order, do: core.order, else: core.order ++ [b.name]
    %{core | branches: Map.put(core.branches, b.name, b), order: order}
  end

  @doc false
  def branch_name(base, id, what, seed),
    do: "#{base}#{@separator}what if #{id}: #{what} · seed #{seed}"

  # The change as Tycho.Fork keeps it: atom keys where Tycho has the atom (a
  # learning rate), the others as they came.
  defp variant(v) when is_map(v) do
    Map.new(v, fn
      {k, val} when is_binary(k) ->
        key =
          try do
            String.to_existing_atom(k)
          rescue
            ArgumentError -> k
          end

        {key, val}

      other ->
        other
    end)
  end

  defp variant(_), do: %{}

  ## As Tycho.Fork gives them

  def branches(core) do
    base = %{
      name: core.base,
      parent: nil,
      variant: %{},
      epoch: core.epoch,
      forked_at: nil,
      status: core.status,
      metrics: (List.last(core.history) || {nil, %{}}) |> elem(1),
      history: core.history,
      role: :base,
      experiment: nil,
      seed: nil,
      branchable: core.branchable
    }

    [base | Enum.map(core.order, &core.branches[&1])]
  end

  # Those that started, then those asked that wait for the training.
  def experiments(core) do
    started =
      for e <- Enum.sort_by(Map.values(core.experiments), & &1.id),
          do: Map.put(e, :adopted, MapSet.member?(core.adopted, e.id))

    started ++ Enum.sort_by(Map.values(core.asked), & &1.id)
  end
end
