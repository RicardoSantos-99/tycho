defmodule Tycho.Run do
  @moduledoc """
  One training as a thing to keep: its events in a recording, and what is needed to
  understand them weeks later.

  `Tycho.Runs.list/2` returns these; nothing here needs the run's events, so listing
  a folder of large recordings stays fast.

    * `:key`: unique: the file, the recording session and the run name;
    * `:name`: the `run:` of the training (`nil` if it had none);
    * `:path`, `:session`: where it is (a file can hold several recordings);
    * `:parts`: the recording sessions its events are in: more than one when it was stopped
      (or the machine was) and went on from an epoch, under the same name and in the same
      file. They are one run, without the epochs that were done again;
    * `:status`: `:completed`, `:halted` (stopped early: early stopping, the Stop
      button), `:stopped` (the recorder was stopped before the training ended),
      `:running` (its recorder is open, here: of a training that raised too, until another
      starts from the same cell or the cell is gone), `:failed` (a `Tycho.Loop` that raised) or
      `:interrupted` (the recording ends without an end: the node went down, the cell was
      stopped, the training raised and was started again, or something that says nothing of it
      halted the loop: `Axon.Loop.early_stop/3` without `Tycho.Axon.run/4`);
    * `:started_at`, `:ended_at` (`DateTime`), `:duration_ms` (from the start to the
      last event, the time it was paused included);
    * `:epochs` (completed), `:epochs_planned`, `:steps`;
    * `:hyperparams`: given to `Tycho.Axon.attach/2` or `Tycho.record/2`;
    * `:learning_rate`: of a training that lets it be changed (`Tycho.Control.change/2`), the
      last one it was given;
    * `:paused`: whether the last it said is that it is paused;
    * `:metrics`: the last epoch's metrics; `:best`: per metric, `{value, epoch}` of the
      best epoch (lowest or highest, as `:modes` and then the metric's name say: see
      `Tycho.better?/4`);
    * `:modes`: `%{"regret" => :min}`: which way its metrics are better, as given to
      `Tycho.Axon.attach/2` (or later, to `Tycho.Runs.annotate/2`);
    * `:history`: `[%{epoch: e, metrics: %{...}}]`, one per epoch (or generation), the
      numbers only; an epoch whose metrics were not numbers (NaN, infinite) has them in
      `:lost` as well, `%{"loss" => :nan}`, and one whose training loss could not be read
      (see `Tycho.Axon`) has in `:unread` the limit it is below, `%{"loss" => 13.0}`: such a
      metric has no `:best`;
    * `:diverged`: `%{"loss" => {3, :nan}}`, per metric that was not a number at some
      epoch, the first such epoch and what it was (`:nan`, `:infinity`, `:neg_infinity`);
      `:metrics` and `:best` hold numbers only, so a run whose loss ended as NaN has no
      final loss there, and its `:diverged` says why;
    * `:has`: what the events hold, which decides the analyses a run can be opened
      in: `:steps`, `:epochs`, `:validation`, `:params`, `:gradients`, `:timing`,
      `:generations`, `:start`, `:findings`, `:checkpoints` (`Tycho.Checkpoint`),
      `:changes` (made while it trained: see `Tycho.Control.change/2`);
    * `:forked_from`: `%{run: name, epoch: e}` for a branch of `Tycho.Fork`;
    * `:params`: the number of parameters of the model, when the weights went by;
    * `:topology`: the model's layers, when the recording was given a chain of dense
      layers;
    * `:architecture`: the map of the model's layers (`Tycho.Architecture`), when the
      recording was given an Axon model;
    * `:data`: `%{fingerprint: ..., shapes: [...]}` of the data given as `data:`;
    * `:backend`, `:compiler`, `:versions` (Elixir, OTP, Nx, Axon, Tycho);
    * `:git`: `%{commit: sha, dirty: boolean}` of the folder it was recorded in, if it
      is a git repository;
    * `:note`, `:tags`, `:artifacts` (`[%{kind: ..., path: ...}]`): set when recording
      or later with `Tycho.Runs.annotate/2`;
    * `:events`: how many events the run has.
  """

  defstruct [
    :key,
    :name,
    :path,
    :session,
    :status,
    :started_at,
    :ended_at,
    :duration_ms,
    :epochs,
    :epochs_planned,
    :steps,
    :params,
    :learning_rate,
    :topology,
    :architecture,
    :data,
    :backend,
    :compiler,
    :versions,
    :git,
    :note,
    :forked_from,
    paused: false,
    parts: [],
    events: 0,
    diverged: %{},
    hyperparams: %{},
    modes: %{},
    metrics: %{},
    best: %{},
    history: [],
    has: [],
    tags: [],
    artifacts: []
  ]

  @doc false
  # What a run's events add up to, built one event at a time (by the recorder, as it
  # writes) or from the events of a recording that has no summary.
  def summary_new, do: %{}

  @doc false
  def summary_add(acc, t, measurements, meta, has) do
    name = Map.get(meta, :run)
    run = Map.get(acc, name, %{first: t, events: 0, history: [], has: MapSet.new()})
    numbers = for {k, v} <- measurements, is_number(v), into: %{}, do: {to_string(k), v}

    lost =
      for {k, v} <- measurements,
          v in [:nan, :infinity, :neg_infinity],
          into: %{},
          do: {to_string(k), v}

    run = if Map.get(meta, :type) == :start, do: again(run, Map.get(meta, :epoch)), else: run

    run =
      %{run | events: run.events + 1, has: Enum.into(has, run.has)}
      |> Map.put(:last, t)
      |> put_new_value(:hyperparams, hyperparams(meta))
      |> put_new_value(:modes, modes(meta))
      |> step(meta)
      |> by_type(Map.get(meta, :type), {numbers, lost}, meta)

    Map.put(acc, name, run)
  end

  # It starts again under the same name: what counts is the new training, and, when it goes
  # on from an epoch (a resumed state), the epochs before that one.
  defp again(run, epoch) when is_integer(epoch) and epoch > 0 do
    %{run | history: Enum.filter(run.history, &(is_integer(&1.epoch) and &1.epoch < epoch))}
    |> Map.drop([:status, :done_epoch, :paused])
  end

  defp again(run, _epoch) do
    %{first: run.first, events: run.events, history: [], has: MapSet.new()}
  end

  @doc false
  def has(measurements, meta) do
    type = Map.get(meta, :type)

    [
      type == :step && :steps,
      type == :epoch && :epochs,
      type == :generation && :generations,
      type == :start && :start,
      (is_map(Map.get(meta, :params)) and type in [:epoch, :start]) && :params,
      Map.has_key?(meta, :gradients) && :gradients,
      # Measured where it trains, in Python.
      match?(%{layers: [_ | _]}, meta) && :layers,
      match?(%{layers: [%{weights: _} | _]}, meta) && :weights,
      Map.has_key?(meta, :timing) && :timing,
      type == :findings && :findings,
      type == :checkpoint && :checkpoints,
      (type == :change and Map.get(meta, :change) not in [:pause, :resume]) && :changes,
      Enum.any?(Map.keys(measurements), &String.starts_with?(to_string(&1), "validation_")) &&
        :validation
      | predicted(meta)
    ]
    |> Enum.filter(& &1)
  end

  # What the training sent of its predictions (Tycho.Predictions), and for which widgets.
  # (Of several labels, the widgets of classes and the slices take one at a time.)
  defp predicted(%{type: :predictions, predictions: %{task: "labels"}}), do: [:labels]
  defp predicted(%{type: :predictions, predictions: %{task: "copies"}}), do: [:copies]

  defp predicted(%{type: :predictions, predictions: %{shape: [_, k]} = p}) do
    [
      if(p[:task] == "regression", do: :values, else: :classes),
      (p[:task] != "regression" and k <= 2) && :two_classes,
      (p[:inputs] || p[:texts]) && :inputs
    ]
  end

  defp predicted(%{type: :examples}), do: [:examples]
  defp predicted(%{type: :samples}), do: [:samples]
  defp predicted(_), do: []

  @doc false
  def count_params(%Nx.Tensor{} = t), do: Nx.size(t)

  def count_params(%{} = map) when not is_struct(map),
    do: map |> Map.values() |> Enum.map(&count_params/1) |> Enum.sum()

  def count_params(%{data: data}), do: count_params(data)
  def count_params(_), do: 0

  defp hyperparams(meta) do
    case Map.get(meta, :hyperparams) do
      h when is_map(h) and map_size(h) > 0 -> h
      h when is_list(h) and h != [] -> Map.new(h)
      _ -> nil
    end
  end

  defp modes(meta) do
    case Tycho.Metric.of_event(meta) do
      modes when map_size(modes) > 0 -> modes
      _ -> nil
    end
  end

  defp put_new_value(run, _key, nil), do: run
  defp put_new_value(run, key, value), do: Map.put_new(run, key, value)

  defp step(run, meta) do
    case Map.get(meta, :step) do
      s when is_integer(s) -> run |> Map.update(:steps, s, &max(&1, s)) |> first_step(meta, s)
      _ -> run
    end
  end

  defp first_step(run, %{type: :step}, s), do: Map.put_new(run, :first_step, s)
  defp first_step(run, _meta, _s), do: run

  defp by_type(run, :start, _values, meta) do
    run
    |> Map.put_new(:from, Map.get(meta, :epoch) || 0)
    |> Map.put_new(:from_step, Map.get(meta, :step) || 0)
    |> put_new_value(:epochs_planned, Map.get(meta, :epochs))
    |> put_new_value(:params, params_count(meta))
    |> put_new_value(:forked_from, Map.get(meta, :forked_from))
    |> rate(Map.get(meta, :learning_rate))
  end

  defp by_type(run, :change, _values, %{change: :learning_rate} = meta),
    do: rate(run, Map.get(meta, :value))

  defp by_type(run, :change, _values, %{change: change}) when change in [:pause, :resume],
    do: Map.put(run, :paused, change == :pause)

  # Epochs make the history; a run with generations only (Tycho.Genetic without a
  # topology) has its generations instead.
  defp by_type(run, :epoch, {numbers, lost}, meta) do
    entry = %{epoch: Map.get(meta, :epoch), metrics: numbers}
    entry = if lost == %{}, do: entry, else: Map.put(entry, :lost, lost)
    unread = for {k, %{under: limit}} <- Tycho.Metric.unread(meta), into: %{}, do: {k, limit}
    entry = if unread == %{}, do: entry, else: Map.put(entry, :unread, unread)

    run
    |> Map.put(:history, [entry | run.history])
    |> ended_at(entry.epoch, Map.get(meta, :step))
    |> put_new_value(:params, params_count(meta))
  end

  defp by_type(run, :generation, {numbers, _lost}, meta) do
    entry = %{epoch: Map.get(meta, :generation), metrics: numbers}
    Map.update(run, :generations, [entry], &[entry | &1])
  end

  defp by_type(run, :done, _values, meta) do
    run
    |> Map.put(:status, Map.get(meta, :status) || :completed)
    |> Map.put(:done_epoch, Map.get(meta, :epoch))
    |> Map.delete(:paused)
  end

  defp by_type(run, _type, _values, _meta), do: run

  # A start says it only when it can be changed.
  defp rate(run, lr) when is_number(lr), do: Map.put(run, :learning_rate, lr)
  defp rate(run, _), do: run

  # The step each epoch ended at: where another session goes on from it.
  defp ended_at(run, epoch, step) when is_integer(epoch) and is_integer(step),
    do: Map.update(run, :ends, %{epoch => step}, &Map.put(&1, epoch, step))

  defp ended_at(run, _epoch, _step), do: run

  defp params_count(meta) do
    case Map.get(meta, :params_count) || Map.get(meta, :params) do
      n when is_integer(n) -> n
      %{} = params -> if (n = count_params(params)) > 0, do: n
      _ -> nil
    end
  end

  @doc false
  def summary_finish(acc) do
    Map.new(acc, fn {name, run} ->
      history =
        case run.history do
          [] -> run |> Map.get(:generations, []) |> Enum.reverse()
          epochs -> Enum.reverse(epochs)
        end

      {name,
       %{
         status: Map.get(run, :status),
         first_ms: run.first,
         last_ms: run.last,
         events: run.events,
         epochs: length(history),
         epochs_planned: Map.get(run, :epochs_planned),
         steps: Map.get(run, :steps),
         from: Map.get(run, :from),
         from_step: Map.get(run, :from_step),
         first_step: Map.get(run, :first_step),
         ends: Map.get(run, :ends, %{}),
         hyperparams: Map.get(run, :hyperparams, %{}),
         modes: Map.get(run, :modes, %{}),
         params: Map.get(run, :params),
         learning_rate: Map.get(run, :learning_rate),
         paused: Map.get(run, :paused, false),
         forked_from: Map.get(run, :forked_from),
         history: history,
         has: run.has |> MapSet.to_list() |> Enum.sort()
       }}
    end)
  end

  @doc false
  def final_and_best(history, modes \\ %{})
  def final_and_best([], _modes), do: {%{}, %{}}

  def final_and_best(history, modes) do
    final = List.last(history).metrics

    best =
      Enum.reduce(history, %{}, fn %{epoch: e, metrics: m}, best ->
        Enum.reduce(m, best, fn {k, v}, best ->
          case best do
            %{^k => {b, _}} ->
              if Tycho.Metric.better?(k, v, b, modes), do: Map.put(best, k, {v, e}), else: best

            _ ->
              Map.put(best, k, {v, e})
          end
        end)
      end)

    # The best epoch may be one whose value could not be read.
    unread = Enum.flat_map(history, fn entry -> entry |> Map.get(:unread, %{}) |> Map.keys() end)
    {final, Map.drop(best, unread)}
  end

  @doc false
  # Per metric that was not a number at some epoch: the first such epoch, and what it was.
  def diverged(history) do
    Enum.reduce(history, %{}, fn entry, acc ->
      entry
      |> Map.get(:lost, %{})
      |> Enum.reduce(acc, fn {k, v}, acc -> Map.put_new(acc, k, {entry.epoch, v}) end)
    end)
  end

  @doc false
  # For the browser: which way each of these metrics is better.
  def directions(names, modes),
    do: Map.new(names, &{to_string(&1), Tycho.Metric.direction(&1, modes)})

  @doc false
  # What Tycho.Kino.Graph draws for a recorded run: its topology and its map.
  def model(%__MODULE__{topology: t, architecture: a}), do: %{topology: t, architecture: a}

  @doc false
  # The analyses a run's events allow, in the order they are shown (by
  # Tycho.Kino.Runs and Tycho.Report).
  def analyses(%__MODULE__{has: has} = run) do
    has = MapSet.new(has)

    [
      {:curves, MapSet.member?(has, :steps) or MapSet.member?(has, :epochs)},
      # (From the steps too: a training can end, by what they say, before its first epoch does.)
      {:diagnosis, Enum.any?([:epochs, :steps, :findings], &MapSet.member?(has, &1))},
      {:health, MapSet.member?(has, :epochs) or MapSet.member?(has, :steps)},
      {:histograms, MapSet.member?(has, :params) or MapSet.member?(has, :weights)},
      {:gradient_flow, MapSet.member?(has, :gradients) or MapSet.member?(has, :layers)},
      {:performance, MapSet.member?(has, :timing)},
      {:samples, MapSet.member?(has, :samples)},
      {:confusion, MapSet.member?(has, :classes)},
      {:calibration, MapSet.member?(has, :classes)},
      {:threshold, MapSet.member?(has, :two_classes)},
      {:regression, MapSet.member?(has, :values)},
      {:labels, MapSet.member?(has, :labels)},
      {:anomaly, MapSet.member?(has, :copies)},
      {:slices, MapSet.member?(has, :inputs)},
      {:examples, MapSet.member?(has, :examples) or MapSet.member?(has, :classes)},
      {:generations, MapSet.member?(has, :generations)},
      {:graph, (run.topology != nil or run.architecture != nil) and MapSet.member?(has, :params)}
    ]
    |> Enum.filter(&elem(&1, 1))
    |> Enum.map(&elem(&1, 0))
  end

  @doc false
  def to_json(%__MODULE__{} = run) do
    last = List.last(run.history, %{})
    lost = Map.merge(Map.get(last, :lost, %{}), Map.get(last, :unread, %{}))

    %{
      key: run.key,
      name: run.name && to_string(run.name),
      file: run.path && Path.basename(run.path),
      session: run.session && to_string(run.session),
      sessions: max(length(run.parts), 1),
      status: run.status && to_string(run.status),
      started_at: run.started_at && DateTime.to_iso8601(run.started_at),
      duration_ms: run.duration_ms,
      epochs: run.epochs,
      epochs_planned: run.epochs_planned,
      steps: run.steps,
      events: run.events,
      forked_from:
        run.forked_from &&
          %{run: text(run.forked_from[:run]), epoch: run.forked_from[:epoch]},
      params: run.params,
      hyperparams: Map.new(run.hyperparams, fn {k, v} -> {to_string(k), text(v)} end),
      metrics: numbers(run.metrics),
      directions:
        directions(Map.keys(run.metrics) ++ Map.keys(run.best) ++ Map.keys(lost), run.modes),
      best: Map.new(run.best, fn {k, {v, e}} -> {k, %{value: finite(v), epoch: e}} end),
      history: Enum.map(run.history, fn %{epoch: e, metrics: m} -> [e, numbers(m)] end),
      diverged:
        Map.new(run.diverged, fn {k, {e, v}} -> {k, %{epoch: e, value: lost_text(v)}} end),
      lost: Map.new(lost, fn {k, v} -> {k, lost_text(v)} end),
      has: Enum.map(run.has, &to_string/1),
      analyses: run |> analyses() |> Enum.map(&to_string/1),
      layers: run.topology && Enum.map(run.topology.layers, & &1.units),
      data:
        run.data &&
          %{
            fingerprint: text(run.data.fingerprint),
            shapes: Enum.map(run.data.shapes, &shape/1)
          },
      backend: run.backend,
      compiler: run.compiler,
      versions:
        run.versions && Map.new(run.versions, fn {k, v} -> {to_string(k), to_string(v)} end),
      git: run.git && %{commit: run.git.commit, dirty: run.git.dirty},
      note: run.note,
      tags: run.tags,
      artifacts: Enum.map(run.artifacts, &%{kind: text(&1.kind), path: &1.path})
    }
  end

  defp numbers(map), do: Map.new(map, fn {k, v} -> {to_string(k), finite(v)} end)

  # Numbers only: Nx gives NaN and infinities as atoms, which JSON cannot carry.
  defp finite(v) when is_number(v), do: v
  defp finite(_), do: nil

  defp lost_text(:nan), do: "NaN"
  defp lost_text(:infinity), do: "∞"
  defp lost_text(:neg_infinity), do: "-∞"
  defp lost_text(limit) when is_number(limit), do: "< #{Tycho.Control.number(limit)}"
  defp lost_text(other), do: inspect(other)

  defp shape(shape), do: shape |> Tuple.to_list() |> Enum.join("×")

  defp text(v) when is_binary(v), do: v
  defp text(v) when is_atom(v) or is_number(v), do: to_string(v)
  defp text(v), do: inspect(v)
end
