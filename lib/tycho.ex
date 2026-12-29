defmodule Tycho do
  @moduledoc """
  Watch, diagnose and steer neural network training. This module is the core: training
  only *emits* events, and what draws, diagnoses or records them only *listens*.

  Every event goes to `[:tycho, :event]` through `:telemetry`, with:

    * measurements: a map of numbers (`%{loss: 0.3, accuracy: 0.9}`), possibly empty;
    * metadata: `%{type: :start | :step | :epoch | :generation | :findings | :done, ...}`. Epoch events carry
      `:params`, a nested map of tensors (layer => %{"kernel" => t, ...}), and their
      measurements may include `"validation_<metric>"` for the held-out set;
      generation events (see `Tycho.Genetic`) carry `:fitness` and `:diversity`;
      findings events carry what an analysis found (see `Tycho.Diagnosis`).
      Any event may say which way its metrics are better, when their names do not:
      `modes: %{"regret" => :min}` (see `better?/4`).

  This way the same visualizer works for a hand-written perceptron, an `Axon.Loop`
  or a genetic algorithm: each of them just calls `emit/2`. (One given to `Tycho.Loop` as a
  function that trains an epoch can also be forked.)
  """

  @event [:tycho, :event]
  @waited {Tycho, :waited}

  def event, do: @event

  @doc """
  Emits a training event. A `:start` event also clears what `Tycho.Control` was asked of
  the run before it started: a training stopped by a button trains again when its cell is
  evaluated again.

  An `%Axon.ModelState{}` given as `:params` or `:gradients` goes out as the map of weights in
  it, which is what every listener reads; a measurement given as a tensor of one number goes
  out as that number. An `:epoch` event of a training that was paused
  since the one before goes out with `:held`, for how many seconds.
  """
  def emit(measurements, metadata) when is_map(measurements) and is_map(metadata) do
    metadata =
      case metadata do
        %{type: :start} ->
          Tycho.Control.reset(Map.get(metadata, :run))
          Tycho.Control.take_held()
          metadata

        %{type: :epoch} ->
          if held = Tycho.Control.take_held(), do: Map.put(metadata, :held, held), else: metadata

        _ ->
          metadata
      end

    metadata = metadata |> weights(:params) |> weights(:gradients)

    if Map.get(metadata, :type) == :done do
      Process.delete(@waited)
      relay(numbers(measurements), metadata)
      waited(Process.delete(@waited), metadata)
    else
      relay(numbers(measurements), metadata)
    end
  end

  # At the end the training waits for the widgets that are behind (Tycho.Kino.Relay), after
  # the last event that carries a timing: it is said apart.
  defp waited(ms, metadata) when is_integer(ms) do
    case Tycho.Performance.at_end(ms / 1000) do
      nil ->
        :ok

      finding ->
        about = %{type: :findings, source: :performance, findings: [finding]}
        about = Map.merge(about, Map.take(metadata, [:run, :language]))
        relay(%{}, Map.put(about, :epoch, Map.get(metadata, :epoch) || 0))
    end
  end

  defp waited(_, _), do: :ok

  defp numbers(measurements) do
    if Enum.any?(measurements, &match?({_, %Nx.Tensor{shape: {}}}, &1)) do
      Map.new(measurements, fn
        {k, %Nx.Tensor{shape: {}} = t} -> {k, Nx.to_number(t)}
        other -> other
      end)
    else
      measurements
    end
  end

  defp weights(metadata, key) do
    case metadata do
      %{^key => %{__struct__: Axon.ModelState, data: data}} -> %{metadata | key => data}
      _ -> metadata
    end
  end

  @doc false
  # An event of a recording, or of a training elsewhere: a run of that name which trains
  # here keeps what was asked of it.
  def relay(measurements, metadata), do: :telemetry.execute(@event, measurements, metadata)

  @doc """
  Everything the analyses of a recorded run found, most serious first: see
  `Tycho.Diagnosis.run/2`.
  """
  defdelegate diagnose(run, opts \\ []), to: Tycho.Diagnosis, as: :run

  @doc """
  Registers `fun.(measurements, metadata)` as a listener. Reusing the same `id`
  replaces the previous listener (handy when re-evaluating Livebook cells).

  With `run: name`, it only receives events whose `:run` metadata is `name`, and the
  listener is kept per run: listeners with the same `id` and different runs live side
  by side. That is why two widgets of the same kind, one per run, need no `id:` of
  their own, while re-evaluating a widget's cell still replaces it.

  With `replaced: fun`, `fun.()` is called if another listener takes this one's place: how
  a widget that stopped following the training says so.
  """
  def listen(id, fun, opts \\ []) when is_function(fun, 2) do
    Tycho.Args.options!(opts, [:run, :replaced], "Tycho.listen/3")
    filter = Keyword.get(opts, :run)
    handler = if filter == nil, do: id, else: {id, {:run, to_string(filter)}}
    replaced = for %{id: ^handler, config: {_, _, f}} <- :telemetry.list_handlers(@event), do: f
    :telemetry.detach(handler)
    config = {fun, filter, Keyword.get(opts, :replaced)}
    attach(handler, config)
    for f <- replaced, f != nil, do: f.()
    :ok
  end

  # Two processes may register the same id at once: the last one stays, as one after the
  # other.
  defp attach(handler, config) do
    case :telemetry.attach(handler, @event, &__MODULE__.__dispatch__/4, config) do
      :ok ->
        :ok

      {:error, :already_exists} ->
        :telemetry.detach(handler)
        attach(handler, config)
    end
  end

  @held [:tycho, :held]

  @doc false
  # Marks `key` as taken by this process while it runs (a search or a comparison of seeds
  # under one id), so that another one at the same time can tell. `:ok`, or `:held` when a
  # live process holds it; one that ended without letting go holds nothing.
  def hold(key) do
    me = self()

    case :telemetry.attach({:tycho_held, key}, @held, &__MODULE__.__held__/4, me) do
      :ok ->
        :ok

      {:error, :already_exists} ->
        case holders(&(&1 == key)) do
          [pid] when pid != me ->
            :held

          [^me] ->
            :ok

          _gone ->
            :telemetry.detach({:tycho_held, key})
            hold(key)
        end
    end
  end

  @doc false
  def let_go(key), do: :telemetry.detach({:tycho_held, key})

  @doc false
  # The live processes that hold a key for which `pick?` is true.
  def holders(pick?) do
    for %{id: {:tycho_held, key}, config: pid} <- :telemetry.list_handlers(@held),
        pick?.(key),
        alive?(pid),
        do: pid
  end

  @doc false
  def __held__(_event, _measurements, _metadata, _pid), do: :ok

  # A process in another node is taken as alive.
  defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
  defp alive?(_pid), do: true

  @doc "Removes the listeners registered with `id`, for every run."
  def stop(id) do
    for %{id: handler} <- :telemetry.list_handlers(@event),
        handler == id or match?({^id, {:run, _}}, handler),
        do: :telemetry.detach(handler)

    :ok
  end

  @doc false
  def __dispatch__(_event, measurements, metadata, {fun, nil, _}),
    do: fun.(measurements, metadata)

  def __dispatch__(_event, measurements, metadata, {fun, filter, _}) do
    if same_run?(Map.get(metadata, :run), filter), do: fun.(measurements, metadata), else: :ok
  end

  # `run: :good` and `run: "good"` name the same run.
  defp same_run?(run, run), do: true
  defp same_run?(nil, _filter), do: false
  defp same_run?(run, filter), do: to_string(run) == to_string(filter)

  @doc """
  Whether `a` is better than `b` for the metric `name`.

      iex> Tycho.better?("validation_loss", 0.31, 0.35)
      true
      iex> Tycho.better?(:accuracy, 0.88, 0.91)
      false

  Lower is better for the names that say so (`loss`, `error`, `mse`, `mae`,
  `perplexity`, `regret`, `cost`, `distance`, `divergence`, `cross_entropy`, `nll`,
  `wer`, `brier`...), higher for everything else. For a metric of yours, say it in
  `modes`, as in the `modes:` of `Tycho.Axon.attach/2`; it holds for its validation
  value too:

      iex> Tycho.better?("validation_moves", 12, 15, moves: :min)
      true
  """
  def better?(name, a, b, modes \\ %{}) do
    Tycho.Metric.better?(name, a, b, Tycho.Metric.modes!(modes, "Tycho.better?/4"))
  end

  @doc "Records events to a file. See `Tycho.Recorder.start/2`."
  defdelegate record(path, opts \\ []), to: Tycho.Recorder, as: :start

  @doc "Plays recorded events back. See `Tycho.Recorder.replay/2`."
  defdelegate replay(paths, opts \\ []), to: Tycho.Recorder

  @doc """
  Converts scalar tensors into Elixir numbers; other values are kept.

      iex> Tycho.to_numbers(%{"loss" => Nx.tensor(0.5), "epoch" => 3})
      %{"epoch" => 3, "loss" => 0.5}
  """
  def to_numbers(map) do
    Map.new(map, fn
      {k, %Nx.Tensor{} = t} -> {k, Nx.to_number(t)}
      {k, v} -> {k, v}
    end)
  end
end
