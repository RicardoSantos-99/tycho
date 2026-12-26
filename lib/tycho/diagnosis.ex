defmodule Tycho.Diagnosis do
  @moduledoc """
  Everything the analyses of a training found, in one list, most serious first.

      Tycho.diagnose("runs/adam.tycho")     # a recorded run
      Tycho.Kino.Diagnosis.new()          # live, in Livebook

  The findings come from two places:

    * computed here from the training's own events: `Tycho.Health` (from the loss,
      the metrics, the weights and the gradients) and `Tycho.Performance` (from
      their timing); and, when the training sends the images it was evaluated on
      (`Tycho.Predictions`), whether their channels are in the right order;
    * reported by the analyses that need the model and data to look at, as `:findings`
      events: `Tycho.Calibration`, `Tycho.Regression`, `Tycho.Slices` and their widgets, and
      `Tycho.Kino.Forecast`, `Tycho.Kino.Labels` and `Tycho.Kino.Anomaly`, report theirs at
      every epoch, under the run of the epoch they looked at. Being events, they are recorded with the run
      (`Tycho.record/2`) and follow it to another machine (`Tycho.Remote`), so a diagnosis read
      weeks later still has them.

  Anything else can report findings too, with `report/3`: the checks of the data
  before training, your own.

      report = Tycho.Data.check(x, y)
      Tycho.Diagnosis.report(:data, report.findings, run: "adam")

  Each finding is a map with `:source` (`"health"`, `"calibration"`...), `:id`,
  `:level` (`"critical"`, `"warning"`, `"info"` or `"good"`), `:title`, `:detail`,
  `:hint` (what to try, when there is one), `:epoch` (as of which epoch it was found,
  when known), `:active` (`false` for a problem of the health checks that went away),
  and `:widget`, the module that shows it. A source that reports again replaces what it
  reported before: the list is the latest word of each.

  Dead ReLU neurons are not among them: to see one takes the model and some inputs, which only
  `Tycho.Health.new/1` and `Tycho.Kino.Health.new/1` are given.
  """

  alias Tycho.{Health, Performance}

  @levels %{"critical" => 0, "warning" => 1, "info" => 2, "good" => 3}

  # In the dictionary of a process: see reporting/2.
  @to {__MODULE__, :to}

  @widgets %{
    "health" => Tycho.Kino.Health,
    "performance" => Tycho.Kino.Performance,
    "calibration" => Tycho.Kino.Calibration,
    "regression" => Tycho.Kino.Regression,
    "forecast" => Tycho.Kino.Forecast,
    "labels" => Tycho.Kino.Labels,
    "anomaly" => Tycho.Kino.Anomaly,
    "slices" => Tycho.Kino.Slices,
    "data" => Tycho.Kino.Data,
    "inputs" => Tycho.Kino.Examples,
    "what_if" => Tycho.Kino.WhatIf
  }

  # The sources that look at what the model answers.
  @answers ~w(calibration regression slices forecast labels anomaly)

  @doc """
  A new diagnosis. Options: `:loss` (the name of the loss, for `Tycho.Health`) and
  `:batch_size` (for `Tycho.Performance`).
  """
  def new(opts \\ []) do
    Tycho.Args.options!(opts, ~w(loss batch_size)a, "Tycho.Diagnosis.new/1")

    %{
      health: Health.new(Keyword.take(opts, [:loss])),
      perf: Performance.new(Keyword.take(opts, [:batch_size])),
      opts: opts,
      reported: %{},
      order: 0,
      epoch: nil,
      # {its name}, once a training said that it starts.
      run: nil
    }
  end

  @doc "Updates the diagnosis with one event."
  def observe(state, measurements, meta) do
    case meta do
      %{type: :start} ->
        fresh = new(state.opts)
        # The same training, going on from an epoch, is not another one.
        same? = state.run != nil and state.run == {meta[:run]}
        health = if same?, do: state.health, else: fresh.health

        %{
          fresh
          | reported: drop_computed(state.reported),
            run: {meta[:run]},
            health:
              if(Tycho.Kino.Follow.goes_on?(meta),
                do: Health.goes_on(health, meta),
                else: fresh.health
              ),
            perf: Performance.observe(fresh.perf, meta)
        }

      %{type: :findings, findings: findings} ->
        source = to_string(Map.get(meta, :source, "other"))
        key = {source, Map.get(meta, :key)}

        entry = %{
          source: source,
          epoch: Map.get(meta, :epoch),
          # An event of one's own may hold anything: only maps are findings.
          findings: findings |> List.wrap() |> Enum.filter(&is_map/1),
          order: Map.get(state.reported, key, %{order: state.order}).order
        }

        %{state | reported: Map.put(state.reported, key, entry), order: state.order + 1}

      %{type: :predictions, predictions: %{inputs: %{}}} ->
        found = Tycho.Predictions.misread(meta)
        epoch = Map.get(meta, :epoch) || 0
        entry = %{source: "inputs", epoch: epoch, findings: List.wrap(found), order: state.order}

        %{
          state
          | reported: Map.put(state.reported, {"inputs", nil}, entry),
            order: state.order + 1
        }

      %{type: type} when type in [:step, :epoch] ->
        %{
          state
          | health: Health.observe(state.health, measurements, meta),
            perf: Performance.observe(state.perf, meta),
            epoch: if(type == :epoch, do: Map.get(meta, :epoch), else: state.epoch)
        }

      %{type: :samples} ->
        %{state | health: Health.observe(state.health, measurements, meta)}

      _ ->
        state
    end
  end

  # A new training starts the computed findings over; what was reported before it (the
  # data checks) stays.
  defp drop_computed(reported),
    do: Map.reject(reported, fn {_, e} -> e.epoch != nil end)

  @doc "The findings, most serious first (see the moduledoc for their keys)."
  def findings(state) do
    health =
      for a <- Health.alerts(state.health) do
        normalize("health", a, nil, a.order)
        |> Map.merge(%{active: a.active, since: a.since, epoch: epoch_of(a.last)})
      end

    perf =
      case Performance.summary(state.perf) do
        %{findings: [_ | _] = fs} ->
          fs
          |> Enum.with_index()
          |> Enum.map(fn {f, i} -> normalize("performance", f, state.epoch, i) end)

        _ ->
          []
      end

    # Two reporters of the same source (two calibration widgets, say) may find the same
    # thing: it is listed once.
    reported =
      for(
        {_, e} <- state.reported,
        {f, i} <- Enum.with_index(e.findings),
        do: normalize(e.source, f, e.epoch, 1000 + e.order * 100 + i)
      )
      |> Enum.sort_by(& &1.order)
      |> Enum.uniq_by(&{&1.source, &1.id, &1.title, &1.detail})

    (health ++ perf ++ reported)
    |> Enum.sort_by(&{@levels[&1.level] || 2, not &1.active, &1.order})
    |> Enum.map(&Map.delete(&1, :order))
  end

  defp normalize(source, f, epoch, order) do
    %{
      source: source,
      id: text(get(f, :id) || "finding"),
      level: level(get(f, :level)),
      title: text(get(f, :title)),
      detail: text(get(f, :detail)),
      hint: with(h when h != nil <- get(f, :hint), do: text(h)),
      epoch: epoch,
      active: true,
      widget: Map.get(@widgets, source),
      order: order
    }
  end

  defp get(f, key), do: Map.get(f, key, Map.get(f, to_string(key)))

  defp text(nil), do: ""
  defp text(v) when is_binary(v), do: v
  defp text(v) when is_atom(v) or is_number(v), do: to_string(v)
  defp text(v), do: inspect(v)

  defp level(l) when is_atom(l) and l != nil, do: level(to_string(l))
  defp level(l) when is_map_key(@levels, l), do: l
  defp level(_), do: "info"

  # The alerts count epochs from 1, as people read them; the events from 0.
  defp epoch_of(where) when is_binary(where) do
    case Regex.run(~r/epoch (\d+)/, where) do
      [_, e] -> String.to_integer(e) - 1
      _ -> nil
    end
  end

  defp epoch_of(_), do: nil

  @doc """
  The diagnosis in short: `%{headline, counts, epoch, findings}`. `counts` has the
  number of active findings of each level; `headline` says the most serious in a line.

  A loss that goes down does not tell whether the model is any good: with the targets out
  of step with the rows, it still learns their average. When nothing serious was found and
  no analysis of the answers reported (`Tycho.Calibration`, `Tycho.Regression`,
  `Tycho.Slices`...), the headline says that the answers were not looked at. It says the
  same of overfitting when no validation loss came.
  """
  def summary(state) do
    findings = findings(state)
    active = Enum.filter(findings, & &1.active)
    counts = Map.new(Map.keys(@levels), fn l -> {l, Enum.count(active, &(&1.level == l))} end)

    %{
      headline: headline(active, counts, unseen?(state), overfit_unseen?(state)),
      counts: counts,
      epoch: state.epoch,
      findings: findings
    }
  end

  defp not_looked(false, false), do: "."
  defp not_looked(true, false), do: "; its answers were not looked at."

  defp not_looked(false, true),
    do: "; overfitting was not looked for (no validation loss)."

  defp not_looked(true, true),
    do: "; its answers were not looked at, nor was overfitting (no validation loss)."

  # Whether the model trained and nothing that looks at its answers told what it saw.
  defp unseen?(state) do
    state.epoch != nil and
      not Enum.any?(state.reported, fn {_, e} -> e.source in @answers end)
  end

  # Without a validation loss nothing tells what it learned from what it knows by heart.
  defp overfit_unseen?(%{health: %{epochs: [_ | _] = epochs}}),
    do: not Enum.any?(epochs, fn {_, _, v} -> v != nil end)

  defp overfit_unseen?(_), do: false

  # Trained, and nothing to say of it: then what was not looked at is all there is to say.
  defp headline([], _, unseen?, overfit?) when unseen? or overfit?,
    do: "Nothing found" <> not_looked(unseen?, overfit?)

  defp headline([], _, _, _), do: "Nothing found yet."

  defp headline(active, counts, unseen?, overfit?) do
    case Enum.find(active, &(&1.level in ["critical", "warning"])) do
      nil ->
        notes = if counts["info"] > 0, do: " (#{plural(counts["info"], "note")})", else: ""

        "Nothing serious found#{if unseen?, do: " in how it trained"}#{notes}" <>
          not_looked(unseen?, overfit?)

      top ->
        serious =
          [
            counts["critical"] > 0 && plural(counts["critical"], "critical problem"),
            counts["warning"] > 0 && plural(counts["warning"], "warning")
          ]
          |> Enum.filter(& &1)
          |> Enum.join(" and ")

        "#{String.capitalize(serious)}. First: #{top.title}."
    end
  end

  defp plural(1, word), do: "1 #{word}"
  defp plural(n, word), do: "#{n} #{word}s"

  @doc """
  The diagnosis of a recorded run (a `Tycho.Run` or a recording's path): its events
  read again through `observe/3`, and the predictions it sent (`Tycho.Predictions`), through
  `Tycho.Calibration`, `Tycho.Slices` and `Tycho.Regression`. Options: `:run` (the name of the run, when a file
  holds several; default the last one), and those of `new/1`. Returns `summary/1`.
  """
  def run(run, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run loss batch_size)a, "Tycho.diagnose/2")
    run = Tycho.Report.resolve(run, opts[:run])

    state =
      run
      |> Tycho.Recorder.of_run()
      |> Enum.reduce(new(Keyword.drop(opts, [:run])), fn {_, m, meta}, acc ->
        observe(acc, m, meta)
      end)

    # What the training sent of its predictions says the rest, unless it was said then.
    said = for %{source: source} <- findings(state), uniq: true, do: source

    run
    |> Tycho.Predictions.findings(said)
    |> Enum.reduce(state, fn {source, epoch, found}, acc ->
      meta = %{type: :findings, run: run.name, epoch: epoch, source: source, findings: found}
      observe(acc, %{}, meta)
    end)
    |> summary()
  end

  @doc """
  Reports `findings` (maps with `:id`, `:level`, `:title`, `:detail`, and optionally
  `:hint`) from `source` (an atom or a string), as a `:findings` event. Options: `:run`,
  `:epoch` (as of which epoch), `:key`, which tells apart two reporters of the same
  source (two calibration widgets on different sets): each replaces only its own, and
  `:wait` (`true`: for findings reported from the training process, the training waits
  for the actions of `act/2` on them, as it does at the end of an epoch).
  """
  def report(source, findings, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run epoch key wait)a, "Tycho.Diagnosis.report/3")

    unless is_list(findings) and Enum.all?(findings, &is_map/1) do
      raise ArgumentError,
            "Tycho.Diagnosis.report/3 takes a list of findings, maps with :id, :level, " <>
              ":title and :detail, got: #{inspect(findings)}"
    end

    meta = %{
      type: :findings,
      source: to_string(source),
      key: opts[:key],
      findings: Enum.map(findings, &plain/1),
      run: opts[:run],
      epoch: opts[:epoch],
      wait: opts[:wait] == true
    }

    case Process.get(@to) do
      nil -> Tycho.emit(%{}, meta)
      fun -> fun.(meta)
    end

    :ok
  end

  @doc false
  # Where the findings of the widgets made in `fun` go, instead of to every listener
  # (`Tycho.Report`, which only looks at a recording). Each takes it to its own process.
  def reporting(to, fun) do
    Process.put(@to, to)

    try do
      fun.()
    after
      Process.delete(@to)
    end
  end

  @doc false
  def reports_to, do: Process.get(@to)
  @doc false
  def report_to(nil), do: :ok
  def report_to(fun), do: Process.put(@to, fun)

  ## Findings that act

  @doc """
  Acts when a finding appears in a training: keeps a checkpoint, lowers the learning
  rate, stops, breaks, asks what if. `on` maps a finding's id (or `{source, id}`) to an
  action, or to a list of them:

      Tycho.Diagnosis.act(
        %{"overfitting" => :checkpoint, "plateau" => {:learning_rate_by, 0.5}, "nan" => :stop},
        run: "adam"
      )

  The actions: `:checkpoint` (the state now, with the finding's id as its reason: see
  `Tycho.Checkpoint`), `{:learning_rate, x}`, `{:learning_rate_by, f}` (see
  `Tycho.Control.change/2`), `:pause`, `:stop`, `:break`, `{:what_if, fork, change}`
  or `{:what_if, fork, change, opts}`, or `fun.(finding)`. Each acts once per finding
  and training, when the finding first shows up active (a "good" finding never acts).
  An action that fails (a function that raises) is logged as a warning, and the others
  still act. `Tycho.Kino.Diagnosis` does the same with its `:on` option.

  ## Breakpoints

  A finding seen at the end of an epoch acts before the next epoch starts: the
  training waits for the decision. So `:break` stops the training *at the end of that
  epoch*: it keeps a checkpoint there (the finding's id as its reason; `:checkpoint` next
  to it adds no second one), pauses, and says
  why (a `:change` event of kind `:break`, which `Tycho.Kino.Progress` lists). While
  it is paused there, the widgets show that moment, the learning rate can be changed,
  and the forks and experiments asked start from that very state; Resume (or
  `Tycho.Control.request(run, :resume)`) goes on. The training waits 5 seconds at
  most for a decision: a function given as an action should be quick, or hand its work
  to another process.

  Findings that the training reports itself, as it goes, are decided the same way: a
  `"loss_spike"` of `Tycho.Flight` (`flight: true` in `Tycho.Axon.attach/2` or
  `Tycho.Loop.new/3`) with `:break` pauses the training right after the step whose loss
  jumped, with the weights it left. (A `:what_if` asked there starts at the end of that epoch.)

  `{:what_if, fork, change}` asks `Tycho.WhatIf.ask/3` on `fork` (a
  `Tycho.Fork` process following the run, or, for a training in Python that
  branches itself, a process of `Tycho.WhatIf.follow/1`), from the run of the
  finding, at the end of that epoch: the change in a few branches, against as many
  placebo branches.
  `opts` are those of `Tycho.WhatIf.ask/3` (`seeds:`, `epochs:`):

      Tycho.Diagnosis.act(
        %{"overfitting" => [:break, {:what_if, fork, [dropout: 0.3], seeds: 5}]},
        run: "base"
      )

  stops the training at the first epoch it overfits, and tests more dropout against
  chance from there while it waits.

  Returns the pid of the process that listens; options: `:run` (only this run; otherwise
  every run is diagnosed on its own, a base and its forks too, and the actions go to the
  run of the finding), `:id` (listener id), and those of `new/1`.
  """
  def act(on, opts \\ []) do
    Tycho.Args.options!(opts, ~w(run id loss batch_size)a, "Tycho.Diagnosis.act/2")
    on = actions!(on)
    id = Keyword.get(opts, :id, {__MODULE__, :act, opts[:run]})
    Tycho.stop(id)
    # Acting again with the same id replaces the previous one.
    with pid when is_pid(pid) <- :persistent_term.get({__MODULE__, id}, nil), do: send(pid, :stop)

    pid = spawn(fn -> acting(%{}, Keyword.take(opts, [:loss, :batch_size]), on, opts[:run]) end)

    :persistent_term.put({__MODULE__, id}, pid)

    Tycho.listen(
      id,
      fn m, meta ->
        case meta[:type] do
          # The training waits for the decision on its epoch (see Breakpoints).
          :epoch -> decide(pid, m, meta)
          :findings when meta.wait == true -> decide(pid, m, meta)
          type when type in [:start, :step, :findings] -> send(pid, {:event, m, meta})
          _ -> :ok
        end
      end,
      Keyword.take(opts, [:run])
    )

    pid
  end

  # Sends the event to the process that acts, and waits (5 s at most) until it has.
  defp decide(pid, m, meta) do
    ref = Process.monitor(pid)
    send(pid, {:event, m, meta, {self(), ref}})

    receive do
      {^ref, :acted} -> Process.demonitor(ref, [:flush])
      {:DOWN, ^ref, :process, _, _} -> :ok
    after
      5_000 -> Process.demonitor(ref, [:flush])
    end

    :ok
  end

  # A diagnosis per run: without `run:`, several can train at once (a base and its
  # forks), and the start of one must not clear what was seen of the others.
  defp acting(runs, new_opts, on, run) do
    receive do
      {:event, m, meta} ->
        acting(act_on(runs, new_opts, on, run, m, meta), new_opts, on, run)

      {:event, m, meta, {from, ref}} ->
        runs = act_on(runs, new_opts, on, run, m, meta)
        send(from, {ref, :acted})
        acting(runs, new_opts, on, run)

      :stop ->
        :ok
    end
  end

  defp act_on(runs, new_opts, on, run, m, meta) do
    name = run || meta[:run]
    {state, acted} = Map.get_lazy(runs, name, fn -> {new(new_opts), MapSet.new()} end)
    {state, acted} = step_acting(state, acted, on, name, m, meta)
    Map.put(runs, name, {state, acted})
  end

  @doc false
  def step_acting(state, acted, on, run, measurements, meta) do
    acted = if meta[:type] == :start, do: MapSet.new(), else: acted
    state = observe(state, measurements, meta)
    {due, acted} = due(state, acted, on)

    for {actions, f} <- due,
        action <- once(List.wrap(actions)),
        do: safely(run, action, Map.put(f, :epoch, meta[:epoch]))

    {state, acted}
  end

  @doc false
  def due(state, acted, on) do
    state
    |> findings()
    |> Enum.filter(&(&1.active and &1.level != "good"))
    |> Enum.reduce({[], acted}, fn f, {due, acted} ->
      action = Map.get(on, {f.source, f.id}) || Map.get(on, f.id)

      if action && not MapSet.member?(acted, {f.source, f.id}),
        do: {due ++ [{action, f}], MapSet.put(acted, {f.source, f.id})},
        else: {due, acted}
    end)
  end

  @doc false
  def actions!(on) when is_map(on) or is_list(on) do
    Map.new(on, fn
      {key, action} ->
        key =
          case key do
            {source, id}
            when (is_binary(source) or is_atom(source)) and (is_binary(id) or is_atom(id)) ->
              {to_string(source), to_string(id)}

            id when is_binary(id) or (is_atom(id) and id != nil) ->
              to_string(id)

            other ->
              raise ArgumentError,
                    "a finding is named by its id (\"overfitting\") or by {source, id} " <>
                      "({\"health\", \"overfitting\"}), got: #{inspect(other)}"
          end

        Enum.each(List.wrap(action), &check_action!/1)
        {key, action}

      other ->
        raise ArgumentError,
              "the actions map a finding's id to what to do, as " <>
                "%{\"overfitting\" => :checkpoint}, got: #{inspect(other)}"
    end)
  end

  def actions!(other) do
    raise ArgumentError,
          "the actions map a finding's id to what to do, as " <>
            "%{\"overfitting\" => :checkpoint}, got: #{inspect(other)}"
  end

  defp check_action!(action) when action in [:checkpoint, :pause, :stop, :break], do: :ok
  defp check_action!(fun) when is_function(fun, 1), do: :ok

  defp check_action!({:what_if, fork, change}), do: check_action!({:what_if, fork, change, []})

  defp check_action!({:what_if, fork, change, opts})
       when is_pid(fork) and (is_list(change) or is_map(change)) and is_list(opts) do
    if change == [] or change == %{},
      do: raise(ArgumentError, "a :what_if action needs a change, got: #{inspect(change)}")

    :ok
  end

  defp check_action!({kind, _} = change) when kind in [:learning_rate, :learning_rate_by],
    do: Tycho.Control.check_change!(change)

  defp check_action!(other),
    do:
      raise(
        ArgumentError,
        "an action is :checkpoint, {:learning_rate, x}, {:learning_rate_by, f}, :pause, " <>
          ":stop, :break, {:what_if, fork, change}, {:what_if, fork, change, opts} or a " <>
          "function of the finding (or a list of these), got: #{inspect(other)}"
      )

  # :break keeps a checkpoint itself: a second one there would be the same state again.
  defp once(actions) do
    actions = Enum.uniq(actions)
    if :break in actions, do: actions -- [:checkpoint], else: actions
  end

  # An action that fails (a function of yours that raises) is said, and the others, of
  # this finding and of those to come, still act.
  defp safely(run, action, f) do
    perform(run, action, f)
  rescue
    error -> warn(run, action, f, Exception.message(error))
  catch
    kind, reason -> warn(run, action, f, "#{kind}: #{inspect(reason)}")
  end

  defp warn(run, action, f, message) do
    require Logger

    Logger.warning(
      "Tycho.Diagnosis: the action #{inspect(action)} on #{inspect(f.id)} of " <>
        "#{inspect(run)} failed: #{message}"
    )
  end

  defp perform(run, :checkpoint, f), do: Tycho.Control.change(run, {:checkpoint, f.id})

  defp perform(run, :break, f) do
    Tycho.Control.change(run, {:checkpoint, f.id})
    Tycho.Control.request(run, :pause)

    Tycho.emit(%{}, %{
      type: :change,
      change: :break,
      run: run,
      epoch: f.epoch,
      finding: f.id,
      source: f.source,
      title: f.title
    })
  end

  defp perform(run, {:what_if, fork, change}, f),
    do: perform(run, {:what_if, fork, change, []}, f)

  defp perform(run, {:what_if, fork, change, opts}, _f) do
    # Tycho.WhatIf needs Axon; a fork that is gone, or that does not follow this run,
    # leaves the training as it is.
    apply(Tycho.WhatIf, :ask, [fork, change, Keyword.merge([from: run], opts)])
  rescue
    error ->
      require Logger

      Logger.warning("Tycho.Diagnosis: :what_if on #{inspect(run)}: #{Exception.message(error)}")
  catch
    :exit, _ -> :ok
  end

  defp perform(run, action, _f) when action in [:pause, :stop],
    do: Tycho.Control.request(run, action)

  defp perform(_run, fun, f) when is_function(fun, 1), do: fun.(f)
  defp perform(run, change, _f), do: Tycho.Control.change(run, change)

  # Only what a finding says, so that the event is small and recordable.
  defp plain(f) do
    for key <- [:id, :level, :title, :detail, :hint],
        v = get(f, key),
        v != nil,
        into: %{},
        do: {key, if(key in [:id, :level], do: to_string(v), else: v)}
  end
end
