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
      ■ mnist completed in 4.1 s · best val_loss 0.1322 (epoch 1)

  One line per epoch with its metrics, a sparkline of the loss over the epochs, the
  epoch's duration and the time left (estimated as `Tycho.Kino.Progress` does: after the
  first epoch, which carries the compilation, it is too long); the problems `Tycho.Health` finds, and the
  findings that calibration, regression and slices report (`Tycho.Diagnosis`), when they appear;
  the changes made while it trains (`Tycho.Control.change/2`: `↳ learning rate 0.001 →
  0.0005`); and a last line when the run ends. On an interactive terminal a progress bar
  is redrawn in place during the epoch. It listens to every run (or to `run:`), like a
  widget.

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

  @options ~w(run id device progress color health metrics)a
  @bars "▁▂▃▄▅▆▇█"

  @doc "Starts printing training events. Returns `{:ok, pid}`. See the module docs."
  def start(opts \\ []) do
    Tycho.Args.options!(opts, @options, "Tycho.Terminal.start/1")
    ansi = IO.ANSI.enabled?()

    config = %{
      id: Keyword.get(opts, :id, :tycho_terminal),
      device: Keyword.get(opts, :device, :stdio),
      progress: Keyword.get(opts, :progress, ansi),
      color: Keyword.get(opts, :color, ansi),
      health: Keyword.get(opts, :health, true),
      metrics: opts[:metrics] && Enum.map(opts[:metrics], &to_string/1)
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

  @doc "Stops the terminal started with `id` (default `:tycho_terminal`), or `pid`."
  def stop(id_or_pid \\ :tycho_terminal)

  def stop(pid) when is_pid(pid) do
    id = GenServer.call(pid, :id)
    stop(id)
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
    now = System.monotonic_time(:millisecond)
    run = Map.get(state.runs, name) || new_run(state.config, now)
    run = %{run | modes: Map.merge(run.modes, Tycho.Metric.of_event(meta))}
    run = observe_health(run, m, meta)

    {run, out} = handle(Map.get(meta, :type), run, m, meta, now, state.config, name)
    {run, alerts} = new_alerts(run, state.config)
    write(state.config, run, [out, alerts])
    %{state | runs: Map.put(state.runs, name, run)}
  end

  defp new_run(config, now) do
    %{
      started: now,
      epoch_started: now,
      epochs: nil,
      iterations: nil,
      steps_per_epoch: nil,
      first_step: nil,
      last_step: nil,
      done_epochs: 0,
      held: 0,
      ends: [],
      generation: nil,
      losses: [],
      history: [],
      modes: %{},
      health: if(config.health, do: Tycho.Diagnosis.new()),
      seen: %{},
      bar_at: nil,
      bar: false
    }
  end

  defp handle(:start, run, _m, meta, now, config, name) do
    run = %{
      run
      | started: now,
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
    run = %{run | first_step: run.first_step || step, last_step: step}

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

    steps_per_epoch =
      run.steps_per_epoch || (is_integer(meta[:step]) && epoch == 0 && meta[:step]) || nil

    run = %{
      run
      | epoch_started: now,
        done_epochs: run.done_epochs + 1,
        held: run.held + held,
        ends: Enum.take([now - run.held - held | run.ends], Tycho.TimeLeft.kept()),
        losses: losses,
        steps_per_epoch: steps_per_epoch,
        history: run.history ++ [{epoch, numbers}]
    }

    left = eta(run)

    line = [
      color(config, :green, "✓ "),
      "epoch #{(epoch || run.done_epochs - 1) + 1}#{if run.epochs, do: "/#{run.epochs}", else: ""}  ",
      metrics_text(numbers, losses),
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

    {%{run | generation: meta[:generation]},
     [clear(run), color(config, :green, "✓ "), "generation #{meta[:generation]}  ", text, "\n"]}
  end

  defp handle(:done, run, _m, meta, now, config, name) do
    status = meta[:status] || :completed
    best = best_text(run.history, run.modes)

    line = [
      clear(run),
      color(config, if(status == :completed, do: :green, else: :yellow), "■ "),
      "#{label(name)} #{status} in #{duration(now - run.started)}",
      if(best, do: " · best #{best}", else: ""),
      "\n"
    ]

    {%{run | bar: false}, line}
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

  defp change_text(_), do: nil

  # A learning rate in its shortest exact form: 0.001, 0.0005, 1.0e-5.
  defp rate(v) when is_float(v), do: :erlang.float_to_binary(v, [:short])
  defp rate(v), do: to_string(v)

  defp bar(run, m, meta, now, config) do
    epoch = meta[:epoch] || 0
    per = run.steps_per_epoch || run.iterations
    done = (run.last_step || 0) - epoch * (per || 0)
    elapsed = now - run.epoch_started

    {bar, pct} =
      if per && per > 0 do
        f = min(max(done / per, 0.0), 1.0)
        n = round(f * 24)
        {String.duplicate("█", n) <> String.duplicate("░", 24 - n), " #{round(f * 100)}%"}
      else
        {nil, ""}
      end

    loss = m |> numbers(config) |> Map.get("loss")

    [
      "  epoch #{epoch + 1}#{if run.epochs, do: "/#{run.epochs}", else: ""}  ",
      bar && color(config, :cyan, bar),
      pct,
      "  step #{run.last_step}",
      if(is_number(loss), do: "  loss #{num(loss)}", else: ""),
      color(config, :faint, "  #{duration(elapsed)}")
    ]
    |> Enum.filter(& &1)
  end

  defp clear(%{bar: true}), do: "\r\e[2K"
  defp clear(_), do: []

  # The same estimate as Tycho.Kino.Progress.
  defp eta(%{epochs: total, done_epochs: done} = run) when is_integer(total) and done < total,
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
            a.epoch != nil -> "#{a.source}, epoch #{a.epoch}"
            true -> a.source
          end

        {mark, c} =
          case a.level do
            "critical" -> {"✗ critical", :red}
            "warning" -> {"⚠ warning", :yellow}
            _ -> {"ℹ info", :blue}
          end

        [clear(run), color(config, c, mark), " · #{since} · #{a.title}\n"] ++
          for text <- [if(a.source != "health", do: a.detail), a.hint], text not in [nil, ""] do
            color(config, :faint, "    #{text}\n")
          end
      end

    {%{run | seen: seen, bar: if(lines == [], do: run.bar, else: false)}, lines}
  end

  defp write(config, _run, out) do
    text = IO.chardata_to_string(out)

    cond do
      text == "" -> :ok
      # A device that is not in unicode mode (stdout of `mix run` without a UTF-8
      # locale) would print "\\x{2713}" for ✓: give it the UTF-8 bytes as they are.
      latin1?(config.device) -> IO.binwrite(config.device, text)
      true -> IO.write(config.device, text)
    end
  end

  defp latin1?(device) do
    device = if device == :stdio, do: :standard_io, else: device

    case :io.getopts(device) do
      opts when is_list(opts) -> Keyword.get(opts, :encoding) == :latin1
      _ -> false
    end
  end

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
      {"loss", v} -> "loss #{num(v)} #{spark(losses)}"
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

      value && "#{short(name)} #{num(value)} (epoch #{epoch})"
    else
      _ -> nil
    end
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

  defp num(v) when is_integer(v), do: Integer.to_string(v)

  defp num(v) when is_float(v) do
    a = abs(v)

    cond do
      a == 0 -> "0"
      a < 0.001 or a >= 100_000 -> :io_lib.format("~.3e", [v]) |> to_string()
      true -> :erlang.float_to_binary(v, decimals: 4)
    end
  end

  defp num(v), do: to_string(v)

  defp count(n) when n >= 1_000_000, do: "#{Float.round(n / 1_000_000, 1)} M"
  defp count(n) when n >= 1_000, do: "#{Float.round(n / 1_000, 1)} k"
  defp count(n), do: to_string(n)

  defp duration(ms) when ms < 1_000, do: "#{ms} ms"
  defp duration(ms) when ms < 60_000, do: "#{Float.round(ms / 1000, 1)} s"

  defp duration(ms) do
    s = div(ms, 1000)
    m = div(s, 60)
    if m < 60, do: "#{m}m #{rem(s, 60)}s", else: "#{div(m, 60)}h #{rem(m, 60)}m"
  end

  defp hyper_text(nil), do: nil

  defp hyper_text(h) when is_map(h) or is_list(h) do
    case Enum.map(h, fn {k, v} -> "#{k}=#{if is_binary(v), do: v, else: inspect(v)}" end) do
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
