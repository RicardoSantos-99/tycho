defmodule Tycho.Terminal do
  @moduledoc """
  Training progress in the terminal, for scripts (`mix run`) and servers, where there is
  no Livebook.

      Tycho.Terminal.start()

      model
      |> Axon.Loop.trainer(:categorical_cross_entropy, :adam)
      |> Tycho.Axon.attach(run: "mnist", validation: {x_test, y_test})
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5)

  prints

      ▶ mnist · 2 epochs · 5.3 k parameters · batch=128 lr=0.001 optimizer=:adam
      ✓ epoch 1/2  loss 0.4713 ▄  accuracy 0.8701  val_loss 0.1988  val_accuracy 0.9410  2.4 s  ETA 2.4 s
      ✓ epoch 2/2  loss 0.1357 █▁  accuracy 0.9592  val_loss 0.1322  val_accuracy 0.9570  1.7 s
      ■ mnist completed in 4.1 s · best val_loss 0.1322 (epoch 2)

  One line per epoch with its metrics, a sparkline of the loss over the epochs, the
  epoch's duration and the time left (estimated as `Tycho.Kino.Progress` does: after the
  first epoch, which carries the compilation, it is too long); the problems `Tycho.Health` finds, and the
  findings that calibration, regression and slices report (`Tycho.Diagnosis`), when they appear;
  the changes made while it trains (`Tycho.Control.change/2`: `↳ learning rate 0.001 →
  0.0005`); and a last line when the run ends, which also says what became NaN or
  infinite (`loss NaN from epoch 3`). On an interactive terminal a progress bar is
  redrawn in place during the epoch, within the terminal's width. It listens to every
  run (or to `run:`), like a widget: while two train at the same time, each line starts
  with its run's name.

  Epochs count from 1 everywhere it writes them, in the places the health checks name
  too. A run resumed from a checkpoint (`Tycho.Checkpoint.resume/2`) goes on from its
  epoch, and its time left is of the epochs still ahead. Events read from a recording
  (`Tycho.Remote.tail/2`) are timed when they were recorded, not when they were read.
  If the device goes away (a file closed), the training goes on and the terminal stops,
  with a warning in the log.

  Options:
    * `:run`: only this run;
    * `:id`: the listener's id (default `:tycho_terminal`); `stop/1` takes it;
    * `:device`: where to write (default `:stdio`);
    * `:progress`: the progress bar during an epoch (default: when the device is an
      ANSI terminal, `IO.ANSI.enabled?/0`); `false` on CI logs;
    * `:color`: ANSI colors (default: `IO.ANSI.enabled?/0`);
    * `:health`: report the problems found (default `true`);
    * `:metrics`: the metrics to print, by name (default: all of them).
  """

  use GenServer
  require Logger

  @options ~w(run id device progress color health metrics)a
  @bars "▁▂▃▄▅▆▇█"

  @doc "Starts printing training events. Returns `{:ok, pid}`. See the module docs."
  def start(opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Terminal.start/1")
    ansi = IO.ANSI.enabled?()

    config = %{
      id: Keyword.get(opts, :id, :tycho_terminal),
      device: device!(Keyword.get(opts, :device) || :stdio),
      progress: boolean!(opts, :progress, ansi),
      color: boolean!(opts, :color, ansi),
      health: boolean!(opts, :health, true),
      metrics: metrics!(opts[:metrics])
    }

    stop(config.id)
    {:ok, pid} = GenServer.start(__MODULE__, config, name: name(config.id))

    Tycho.listen(
      config.id,
      fn
        # Steps do not hold the training back; the rest waits for its line, so that
        # everything is printed when the loop returns.
        m, %{type: :step} = meta -> GenServer.cast(pid, {:event, m, meta})
        m, meta -> GenServer.call(pid, {:event, m, meta}, :infinity)
      end,
      Keyword.take(opts, [:run])
    )

    {:ok, pid}
  end

  defp boolean!(opts, key, default) do
    case opts[key] do
      nil ->
        default

      b when is_boolean(b) ->
        b

      other ->
        raise ArgumentError,
              "Tycho.Terminal.start/1: #{key}: is true or false, got: #{inspect(other)}"
    end
  end

  defp metrics!(nil), do: nil

  defp metrics!(names) when is_list(names) do
    if Enum.all?(names, &(is_atom(&1) or is_binary(&1))),
      do: Enum.map(names, &to_string/1),
      else: metrics!({:bad, names})
  end

  defp metrics!(other) do
    other = with {:bad, names} <- other, do: names

    raise ArgumentError,
          "Tycho.Terminal.start/1: metrics: is a list of metric names, got: #{inspect(other)}"
  end

  # A device that does not exist would end the terminal at its first line, silently.
  defp device!(device) when device in [:stdio, :stderr, :standard_io, :standard_error], do: device

  defp device!(device) when is_pid(device) do
    if Process.alive?(device), do: device, else: device!({:bad, device})
  end

  defp device!(device) when is_atom(device) do
    if Process.whereis(device), do: device, else: device!({:bad, device})
  end

  defp device!(device) do
    device = with {:bad, d} <- device, do: d

    raise ArgumentError,
          "Tycho.Terminal.start/1: device: is :stdio, :stderr, or an IO device that is " <>
            "running (a pid, or a registered name), got: #{inspect(device)}"
  end

  @doc "Stops the terminal started with `id` (default `:tycho_terminal`), or `pid`."
  def stop(id_or_pid \\ :tycho_terminal)

  def stop(pid) when is_pid(pid) do
    id = GenServer.call(pid, :id)
    stop(id)
  catch
    # Already ended.
    :exit, _ -> :ok
  end

  def stop(id) do
    Tycho.stop(id)

    case GenServer.whereis(name(id)) do
      nil -> :ok
      pid -> GenServer.stop(pid)
    end
  end

  defp name(id), do: {:global, {__MODULE__, id}}

  ## Server

  @impl true
  def init(config), do: {:ok, %{config: config, runs: %{}}}

  @impl true
  def handle_call(:id, _from, state), do: {:reply, state.config.id, state}

  def handle_call({:event, m, meta}, _from, state) do
    {:reply, :ok, event(state, m, meta)}
  end

  @impl true
  def handle_cast({:event, m, meta}, state), do: {:noreply, event(state, m, meta)}

  defp event(state, m, meta) do
    name = Map.get(meta, :run)
    now = time(meta)
    run = run(state, name, meta, now)
    run = %{run | modes: Map.merge(run.modes, Tycho.Metric.of_event(meta))}
    run = observe_health(run, m, meta)

    # With another run training at the same time, each line says whose it is.
    others = Enum.count(state.runs, fn {n, r} -> n != name and r.active end)
    config = Map.put(state.config, :tag, if(others > 0, do: "#{label(name)} · ", else: ""))

    {run, out} = handle(Map.get(meta, :type), run, m, meta, now, config, name)
    {run, alerts} = new_alerts(run, config)
    write(config, run, [out, alerts])
    %{state | runs: Map.put(state.runs, name, run)}
  end

  # When the event happened, on this clock: events read from a recording all at once
  # (Tycho.Remote) carry the time they were recorded, as Tycho.Kino.Progress takes them.
  defp time(%{emitted_at: at}) when is_integer(at),
    do: System.monotonic_time(:millisecond) - max(0, System.os_time(:millisecond) - at)

  defp time(_meta), do: System.monotonic_time(:millisecond)

  # The training of that name: another one when it starts again, which has nothing of the
  # first, or only the epochs before the one it goes on from.
  defp run(state, name, meta, now) do
    new = new_run(state.config, now)

    case {state.runs[name], Map.get(meta, :type)} do
      {nil, _} ->
        new

      {run, :start} ->
        # What was found before it starts (in the data) was said.
        new = %{new | health: run.health, seen: run.seen, announced: true}
        if Tycho.Kino.Follow.goes_on?(meta), do: goes_on(new, run, meta.epoch), else: new

      {run, type} when type in [:step, :epoch, :generation] ->
        seen = %{
          active: not run.ended,
          started: run.announced,
          step: run.last_step,
          epoch: run.epoch
        }

        at = %{step: meta[:step], epoch: meta[:epoch] || meta[:generation]}
        if Tycho.Kino.Follow.again?(seen, at), do: new, else: run

      {run, _} ->
        run
    end
  end

  defp goes_on(new, run, from) do
    history = Enum.filter(run.history, fn {epoch, _} -> is_integer(epoch) and epoch < from end)

    %{
      new
      | history: history,
        losses: for({_, %{"loss" => loss}} <- history, is_number(loss), do: loss),
        lost: Map.filter(run.lost, fn {_, {epoch, _}} -> is_integer(epoch) and epoch < from end),
        unread: run.unread,
        completed: from
    }
  end

  defp new_run(config, now) do
    %{
      # Whether it said that it starts, and that it ended.
      announced: false,
      ended: false,
      epoch: nil,
      started: now,
      epoch_started: now,
      epochs: nil,
      iterations: nil,
      steps_per_epoch: nil,
      first_step: nil,
      last_step: nil,
      done_epochs: 0,
      completed: 0,
      lost: %{},
      unread: [],
      held: 0,
      ends: [],
      generation: nil,
      losses: [],
      history: [],
      modes: %{},
      health: if(config.health, do: Tycho.Diagnosis.new()),
      seen: %{},
      bar_at: nil,
      bar: false,
      active: false
    }
  end

  defp handle(:start, run, _m, meta, now, config, name) do
    run = %{
      run
      | started: now,
        active: true,
        announced: true,
        epoch_started: now,
        epochs: meta[:epochs],
        iterations: meta[:iterations]
    }

    params =
      case meta do
        %{params_count: n} when is_integer(n) -> n
        %{params: %{} = p} -> Tycho.Run.count_params(p)
        _ -> nil
      end

    hyper = meta |> Map.get(:hyperparams) |> hyper_text()

    line =
      [
        label(name),
        run.epochs && "#{run.epochs} epoch#{if run.epochs == 1, do: "", else: "s"}",
        params && params > 0 && "#{count(params)} parameters",
        hyper
      ]
      |> Enum.filter(& &1)
      |> Enum.join(" · ")

    {run, [color(config, :cyan, "▶ "), line, "\n"]}
  end

  defp handle(:step, run, m, meta, now, config, _name) do
    step = meta[:step]
    epoch = meta[:epoch] || run.epoch
    run = %{run | first_step: run.first_step || step, last_step: step, epoch: epoch}

    # At most ten times a second (monotonic time can be negative: no 0 to start from).
    if config.progress and (run.bar_at == nil or now - run.bar_at >= 100) do
      {%{run | bar_at: now, bar: true}, ["\r\e[2K", bar(run, m, meta, now, config)]}
    else
      {run, []}
    end
  end

  # A genetic algorithm's generation, then the weights of its best as an epoch of the same
  # number: the generation's line is enough.
  defp handle(:epoch, %{generation: n} = run, _m, %{epoch: n}, _now, _config, _name)
       when n != nil,
       do: {run, []}

  defp handle(:epoch, run, m, meta, now, config, _name) do
    epoch = meta[:epoch]
    held = if is_number(meta[:held]) and meta[:held] > 0, do: round(1000 * meta[:held]), else: 0
    took = now - run.epoch_started - held
    numbers = numbers(m, config)
    loss = Map.get(numbers, "loss")
    losses = if is_number(loss), do: run.losses ++ [loss], else: run.losses
    # Of what could not be read, the best epoch is not known.
    limits = Tycho.Metric.unread(meta)
    unread = Enum.uniq(Map.keys(limits) ++ run.unread)

    # Steps count from the start of the training, also in a run resumed from a
    # checkpoint: after the epoch e, (e + 1) epochs of them.
    steps_per_epoch =
      run.steps_per_epoch ||
        with step when is_integer(step) and step > 0 <- meta[:step],
             true <- is_integer(epoch) and epoch >= 0 and rem(step, epoch + 1) == 0 do
          div(step, epoch + 1)
        else
          _ -> nil
        end

    run = %{
      run
      | epoch_started: now,
        epoch: epoch || run.epoch,
        done_epochs: run.done_epochs + 1,
        held: run.held + held,
        ends: Enum.take([now - run.held - held | run.ends], Tycho.TimeLeft.kept()),
        # Of a run resumed from a checkpoint, the epochs before are done too.
        completed: if(is_integer(epoch), do: epoch + 1, else: run.done_epochs + 1),
        lost: lost(run.lost, m, epoch, config),
        losses: losses,
        steps_per_epoch: steps_per_epoch,
        unread: unread,
        history: for({e, m} <- run.history ++ [{epoch, numbers}], do: {e, Map.drop(m, unread)})
    }

    left = eta(run)

    line = [
      color(config, :green, "✓ "),
      config.tag,
      "epoch #{(epoch || run.done_epochs - 1) + 1}#{if run.epochs, do: "/#{run.epochs}", else: ""}  ",
      metrics_text(Map.merge(numbers, limits), losses),
      color(
        config,
        :faint,
        "  #{duration(took)}#{if left, do: "  ETA #{duration(left)}", else: ""}"
      ),
      "\n"
    ]

    {%{run | bar: false}, [clear(run), line]}
  end

  defp handle(:generation, run, m, meta, _now, config, _name) do
    numbers = numbers(m, config)
    text = numbers |> Enum.sort() |> Enum.map_join("  ", fn {k, v} -> "#{short(k)} #{num(v)}" end)

    {%{run | generation: meta[:generation], epoch: meta[:generation] || run.epoch},
     [
       clear(run),
       color(config, :green, "✓ "),
       config.tag,
       "generation #{meta[:generation]}  ",
       text,
       "\n"
     ]}
  end

  defp handle(:done, run, _m, meta, now, config, name) do
    status = meta[:status] || :completed
    best = best_text(run.history, run.modes)

    line = [
      clear(run),
      color(config, if(status == :completed, do: :green, else: :yellow), "■ "),
      "#{label(name)} #{status} in #{duration(now - run.started)}",
      if(best, do: " · best #{best}", else: ""),
      lost_text(run.lost),
      "\n"
    ]

    {%{run | bar: false, active: false, ended: true}, line}
  end

  defp handle(:change, run, _m, meta, _now, config, _name) do
    case change_text(meta) do
      nil ->
        {run, []}

      text ->
        where = "epoch #{(meta[:epoch] || 0) + 1}, step #{meta[:step]}"
        tint = if meta[:error], do: :yellow, else: :cyan

        line = [
          clear(run),
          color(config, tint, "↳ "),
          config.tag,
          text,
          color(config, :faint, "  #{where}"),
          "\n"
        ]

        {%{run | bar: false}, line}
    end
  end

  defp handle(_type, run, _m, _meta, _now, _config, _name), do: {run, []}

  defp change_text(%{error: error}) when is_binary(error), do: error

  defp change_text(%{change: :learning_rate, value: v, previous: p}),
    do: "learning rate #{rate(p)} → #{rate(v)}"

  defp change_text(%{change: :checkpoint, reason: reason}), do: "checkpoint (#{reason})"
  defp change_text(%{change: :checkpoint}), do: "checkpoint"

  defp change_text(%{change: :fork, variants: variants}) when is_list(variants),
    do: "forked into #{length(variants)} branch#{if length(variants) == 1, do: "", else: "es"}"

  defp change_text(%{change: :pause}), do: "paused"
  defp change_text(%{change: :resume}), do: "resumed"
  defp change_text(_), do: nil

  # A learning rate in its shortest form, to six digits: 0.001, 0.0005, 1.0e-5, and 7.29e-5
  # for the 7.290000000000001e-5 of a schedule.
  defp rate(v) when is_float(v) do
    v
    |> :erlang.float_to_binary([{:scientific, 5}])
    |> String.to_float()
    |> :erlang.float_to_binary([:short])
  end

  defp rate(v), do: to_string(v)

  defp bar(run, m, meta, now, config) do
    epoch = meta[:epoch] || 0
    per = run.steps_per_epoch || run.iterations
    done = (run.last_step || 0) - epoch * (per || 0)
    elapsed = now - run.epoch_started
    loss = m |> numbers(config) |> Map.get("loss")
    f = if per && per > 0, do: min(max(done / per, 0.0), 1.0)

    # Wider than the terminal, the line would wrap, and only its last row be redrawn:
    # what does not fit is left out, from the end, then the bar is made shorter.
    head = "  #{config.tag}epoch #{epoch + 1}#{if run.epochs, do: "/#{run.epochs}", else: ""}"
    head = if f, do: head <> "  ", else: head

    tail =
      [
        f && " #{round(f * 100)}%",
        "  step #{run.last_step}",
        is_number(loss) && "  loss #{num(loss)}",
        "  #{duration(elapsed)}"
      ]
      |> Enum.filter(& &1)

    {width, tail} = fit(columns(config.device) - 1, String.length(head), f && 24, tail)

    bar =
      if width && width > 0 do
        n = round(f * width)
        color(config, :cyan, String.duplicate("█", n) <> String.duplicate("░", width - n))
      end

    [
      head,
      bar || [],
      Enum.take(tail, 3),
      Enum.drop(tail, 3) |> Enum.map(&color(config, :faint, &1))
    ]
  end

  defp fit(room, used, width, tail) do
    wide = used + (width || 0) + Enum.sum(Enum.map(tail, &String.length/1))

    cond do
      wide <= room or room <= 0 -> {width, tail}
      length(tail) > 1 -> fit(room, used, width, Enum.drop(tail, -1))
      width && width > 4 -> {max(4, width - (wide - room)), tail}
      true -> {width, tail}
    end
  end

  defp columns(device) do
    case :io.columns(erlang_device(device)) do
      {:ok, n} when is_integer(n) and n > 0 -> n
      _ -> 1_000
    end
  end

  defp clear(%{bar: true}), do: "\r\e[2K"
  defp clear(_), do: []

  # The same estimate as Tycho.Kino.Progress.
  defp eta(%{epochs: total, completed: done} = run) when is_integer(total) and done < total,
    do: Tycho.TimeLeft.estimate(run.ends, run.started, total - done)

  defp eta(_), do: nil

  defp observe_health(%{health: nil} = run, _m, _meta), do: run

  defp observe_health(run, m, meta),
    do: %{run | health: Tycho.Diagnosis.observe(run.health, m, meta)}

  # Findings of the health checks and of the analyses that report theirs (calibration,
  # regression, slices), raised for the first time, or again after they went away. The timing's are
  # left to the last line: they change from one epoch to the next.
  defp new_alerts(%{health: nil} = run, _config), do: {run, []}

  defp new_alerts(run, config) do
    alerts =
      for a <- Tycho.Diagnosis.findings(run.health),
          a.source != "performance" and a.level != "good",
          do: a

    key = &{&1.source, &1.id}

    fresh =
      for a <- alerts, a.active, Map.get(run.seen, key.(a)) != true, do: a

    seen =
      run.seen
      |> Map.new(fn {k, _} -> {k, false} end)
      |> Map.merge(Map.new(alerts, &{key.(&1), &1.active}))

    lines =
      for a <- fresh do
        since =
          cond do
            a.source == "health" -> a.since
            a.epoch != nil -> "#{a.source}, epoch #{shown(a.epoch)}"
            true -> a.source
          end

        {mark, c} =
          case a.level do
            "critical" -> {"✗ critical", :red}
            "warning" -> {"⚠ warning", :yellow}
            _ -> {"ℹ info", :blue}
          end

        [clear(run), color(config, c, mark), " · #{config.tag}#{since} · #{a.title}\n"] ++
          for text <- [if(a.source != "health", do: a.detail), a.hint], text not in [nil, ""] do
            color(config, :faint, "    #{text}\n")
          end
      end

    {%{run | seen: seen, bar: if(lines == [], do: run.bar, else: false)}, lines}
  end

  defp write(config, _run, out) do
    text = IO.chardata_to_string(out)

    cond do
      text == "" or Process.get(:tycho_terminal_gone) -> :ok
      # A device that is not in unicode mode (stdout of `mix run` without a UTF-8
      # locale) would print "\\x{2713}" for ✓: give it the UTF-8 bytes as they are.
      latin1?(config.device) -> IO.binwrite(config.device, text)
      true -> IO.write(config.device, text)
    end
  rescue
    e -> gone(config, e)
  catch
    :exit, reason -> gone(config, reason)
  end

  # The device went away (a file closed, a pipe ended): the training goes on, without it.
  defp gone(config, why) do
    Process.put(:tycho_terminal_gone, true)

    Logger.warning(
      "Tycho.Terminal: cannot write to #{inspect(config.device)} any more " <>
        "(#{Exception.format_banner(:error, why) |> String.slice(0, 200)}): it stops printing"
    )

    Tycho.stop(config.id)
    :ok
  end

  defp latin1?(device) do
    case :io.getopts(erlang_device(device)) do
      opts when is_list(opts) -> Keyword.get(opts, :encoding) == :latin1
      _ -> false
    end
  end

  # Elixir's names of the standard devices, in Erlang's.
  defp erlang_device(:stdio), do: :standard_io
  defp erlang_device(:stderr), do: :standard_error
  defp erlang_device(device), do: device

  ## Text

  defp numbers(m, config) do
    for {k, v} <- m,
        is_number(v) or v in [:nan, :infinity, :neg_infinity],
        k = to_string(k),
        config.metrics == nil or k in config.metrics or
          String.replace_prefix(k, "validation_", "") in config.metrics,
        into: %{},
        do: {k, v}
  end

  defp metrics_text(numbers, losses) do
    numbers
    # Training before validation; in each, the losses first.
    |> Enum.sort_by(fn {k, _} ->
      {String.starts_with?(k, "validation_"), not String.contains?(k, "loss"), k}
    end)
    |> Enum.map(fn
      {k, %{under: limit}} -> "#{short(k)} < #{num(limit)}"
      {"loss", v} -> String.trim_trailing("loss #{num(v)} #{spark(losses)}")
      {k, v} -> "#{short(k)} #{num(v)}"
    end)
    |> Enum.join("  ")
  end

  defp best_text(history, modes) do
    names = history |> Enum.flat_map(fn {_, m} -> Map.keys(m) end) |> Enum.uniq() |> Enum.sort()

    # Without those, a metric the run says the direction of.
    preferred =
      ~w(validation_loss validation_accuracy loss accuracy) ++
        (names
         |> Enum.filter(&Tycho.Metric.declared?(&1, modes))
         |> Enum.sort_by(&(not String.starts_with?(&1, "validation_"))))

    with name when name != nil <- Enum.find(preferred, &(&1 in names)) do
      {epoch, value} =
        history
        |> Enum.filter(fn {_, m} -> is_number(m[name]) end)
        |> Enum.map(fn {e, m} -> {e, m[name]} end)
        |> Enum.reduce(nil, fn
          {e, v}, nil ->
            {e, v}

          {e, v}, {be, bv} ->
            if Tycho.Metric.better?(name, v, bv, modes), do: {e, v}, else: {be, bv}
        end) || {nil, nil}

      value && "#{short(name)} #{num(value)} (epoch #{shown(epoch)})"
    else
      _ -> nil
    end
  end

  # The epochs in the terminal's lines count from 1 ("epoch 1/3"), as in the panels.
  defp shown(epoch) when is_integer(epoch), do: epoch + 1
  defp shown(epoch), do: epoch

  # Metrics that stopped being numbers: the first epoch they did, while they still are not.
  defp lost(lost, m, epoch, config) do
    Enum.reduce(numbers(m, config), lost, fn
      {k, v}, acc when is_number(v) -> Map.delete(acc, k)
      {k, v}, acc -> Map.put_new(acc, k, {epoch, v})
    end)
  end

  defp lost_text(lost) when map_size(lost) == 0, do: ""

  defp lost_text(lost) do
    {name, {epoch, v}} =
      Enum.min_by(lost, fn {k, {e, _}} -> {not String.contains?(k, "loss"), e || 0, k} end)

    more = map_size(lost) - 1

    " · #{short(name)} #{num(v)} from epoch #{shown(epoch)}" <>
      if(more > 0, do: " (and #{more} other metric#{if more > 1, do: "s"})", else: "")
  end

  defp spark([]), do: ""

  defp spark(values) do
    values = values |> Enum.filter(&is_number/1) |> Enum.take(-20)

    case values do
      [] ->
        ""

      _ ->
        {lo, hi} = Enum.min_max(values)
        bars = String.graphemes(@bars)

        Enum.map_join(values, fn v ->
          i = if hi == lo, do: 3, else: round((v - lo) / (hi - lo) * 7)
          Enum.at(bars, i)
        end)
    end
  end

  defp short("validation_" <> k), do: "val_" <> k
  defp short(k), do: k

  @doc false
  def num(v)
  def num(v) when is_integer(v), do: Integer.to_string(v)

  def num(v) when is_float(v) do
    a = abs(v)

    cond do
      a == 0 -> "0"
      a < 0.001 or a >= 100_000 -> :io_lib.format("~.3e", [v]) |> to_string()
      # 59,998 right of 60,000 are not all of them.
      a < 1 and a >= 0.99995 -> :erlang.float_to_binary(v, decimals: 7)
      true -> :erlang.float_to_binary(v, decimals: 4)
    end
  end

  def num(:nan), do: "NaN"
  def num(:infinity), do: "∞"
  def num(:neg_infinity), do: "-∞"
  def num(v), do: to_string(v)

  defp count(n) when n >= 1_000_000, do: "#{Float.round(n / 1_000_000, 1)} M"
  defp count(n) when n >= 1_000, do: "#{Float.round(n / 1_000, 1)} k"
  defp count(n), do: to_string(n)

  @doc false
  def duration(ms)
  def duration(ms) when ms < 1_000, do: "#{ms} ms"
  def duration(ms) when ms < 60_000, do: "#{Float.round(ms / 1000, 1)} s"

  def duration(ms) do
    s = div(ms, 1000)
    m = div(s, 60)
    if m < 60, do: "#{m}m #{rem(s, 60)}s", else: "#{div(m, 60)}h #{rem(m, 60)}m"
  end

  defp hyper_text(nil), do: nil

  defp hyper_text(h) when is_map(h) or is_list(h) do
    one_line = &String.replace(&1, ~r/\s+/, " ")

    case Enum.map(h, fn {k, v} ->
           "#{k}=#{if is_binary(v), do: one_line.(v), else: inspect(v)}"
         end) do
      [] -> nil
      parts -> Enum.join(Enum.sort(parts), " ")
    end
  end

  defp hyper_text(_), do: nil

  defp label(nil), do: "training"
  defp label(name), do: to_string(name)

  defp color(%{color: true}, :faint, text), do: [IO.ANSI.faint(), text, IO.ANSI.reset()]
  defp color(%{color: true}, c, text), do: [apply(IO.ANSI, c, []), text, IO.ANSI.reset()]
  defp color(_, _, text), do: text
end
