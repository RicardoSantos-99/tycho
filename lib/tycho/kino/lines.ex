defmodule Tycho.Kino.Lines do
  @moduledoc false
  # The curves of one training or of several, for `Tycho.Kino.Curves` and
  # `Tycho.Kino.Compare` (drawn by lines.js): the points of each metric by step and by epoch,
  # its last and best values, and what happened on the way.
  #
  # Everything here is a pure function of the state, but `later/2`, `tell/2` and `connect/2`,
  # the part of a widget that both share: the page is told of what is new at most every
  # @every ms, however fast the steps come.

  @compile {:no_warn_undefined, Kino.JS.Live.Context}

  @every 100
  # What is kept of the changes and the alerts of a run.
  @marks 40
  # How many of the last epochs are kept with all they gave.
  @log 1000
  # What of an event's metadata is used: the rest (weights, gradients) stays where it is.
  @meta ~w(type run step epoch epochs hyperparams modes status emitted_at first_loss
           validation_parts baseline frozen change value previous title variants error unread)a

  @doc """
  Nothing drawn yet. `window` is how many points a chart keeps, `modes` the directions asked
  for, `metrics` the names of the charts (`nil`: whatever comes).
  """
  def new(window, modes, metrics \\ nil) do
    %{
      window: window,
      modes: modes,
      metrics: metrics,
      runs: %{},
      # The names, in the order they came: the place of each is its color.
      order: [],
      next: 1,
      # How many points each chart has.
      sizes: %{},
      new: nothing()
    }
  end

  defp nothing, do: %{gone: [], runs: MapSet.new(), points: [], whole: MapSet.new()}

  @doc "What of an event a widget needs."
  def meta(meta), do: Map.take(meta, @meta)

  @doc "Only what a chart or the table can show: numbers, and what is not one."
  def measured(measurements) do
    for {name, v} <- measurements,
        is_number(v) or v in [:nan, :infinity, :neg_infinity],
        into: %{},
        do: {to_string(name), v}
  end

  @doc "When an event happened, in milliseconds: when it was recorded, for one replayed."
  def time(%{emitted_at: at}) when is_number(at), do: at
  def time(_meta), do: System.os_time(:millisecond)

  ## The runs

  @doc """
  The training `name` starts. One of that name that was there goes, unless this one goes on
  from an epoch: then it keeps what came before that epoch.
  """
  def start(state, name, meta, at) do
    case state.runs[name] do
      nil ->
        add(state, name, meta, at)

      run ->
        if Tycho.Kino.Follow.goes_on?(Map.take(meta, [:epoch])) or middle(run, meta) != nil,
          do: goes_on(state, run, meta, at),
          else: state |> drop(name) |> add(name, meta, at)
    end
  end

  @doc "Without the run `name`."
  def drop(state, name) do
    case Map.pop(state.runs, name) do
      {nil, _} -> state
      {run, runs} -> sized(%{state | runs: runs, new: gone(state.new, run.key)})
    end
  end

  defp sized(state) do
    sizes =
      for {_, r} <- state.runs, {{_, metric}, {n, _}} <- r.lines, reduce: %{} do
        sizes -> Map.update(sizes, base(metric), n, &(&1 + n))
      end

    %{state | sizes: sizes}
  end

  # What was to be told of it is no longer of use.
  defp gone(new, key) do
    %{
      new
      | gone: [key | new.gone],
        runs: MapSet.delete(new.runs, key),
        points: Enum.reject(new.points, fn {{k, _, _}, _} -> k == key end),
        whole: MapSet.reject(new.whole, fn {k, _, _} -> k == key end)
    }
  end

  @doc "Without any run."
  def clear(state), do: Enum.reduce(Map.keys(state.runs), %{state | order: []}, &drop(&2, &1))

  defp add(state, name, meta, at) do
    order = if name in state.order, do: state.order, else: state.order ++ [name]

    run = %{
      key: state.next,
      name: name,
      color: Enum.find_index(order, &(&1 == name)),
      hyper: %{},
      modes: state.modes,
      status: "training",
      # Whether it said that it starts.
      announced: meta[:type] == :start,
      started: at,
      # The last step and the last epoch (from 1), and how many epochs came.
      step: nil,
      epoch: nil,
      epochs: 0,
      last_t: nil,
      # {kind, metric} => {how many, points, the newest first}. By :step, [step, t, value];
      # by :epoch, [epoch, step, t, value]; the :ends of the epochs, [epoch, step, t].
      lines: %{},
      last: %{},
      best: %{},
      # The last epoch that gave each metric, a number or not, and what it was there.
      given: %{},
      final: %{},
      # What each of the last epochs gave, and the last values at its end, the newest first. The
      # charts have no NaN and lose points: a training that goes on from an epoch is told
      # by these what was last and best there.
      log: [],
      # Those that at some point could not be read (`meta.unread`): their best is not known.
      unread: MapSet.new(),
      # What it reports, drawn or not.
      names: MapSet.new(),
      marks: [],
      health:
        if(meta[:type] == :start and Tycho.Kino.Follow.goes_on?(meta),
          do: Tycho.Health.goes_on(Tycho.Health.new([]), meta),
          else: Tycho.Health.new([])
        )
    }

    %{state | order: order, next: state.next + 1} |> put(told(run, meta))
  end

  # The step it goes on from, and when it came, if that is in the middle of an epoch (see
  # `Tycho.Runs`, which reads it so).
  defp middle(run, %{epoch: epoch, step: from}) when is_integer(epoch) and is_integer(from) do
    ends = for [e, step | _] <- points(run, {:ends, ""}), e <= epoch, is_integer(step), do: step
    ended = Enum.max(ends, fn -> 0 end)

    if from > ended and 2 * ((run.step || 0) - ended) >= from - ended do
      times = for {{:step, _}, {_, ps}} <- run.lines, [_, t, _] <- [upto(ps, from)], do: t
      {from, Enum.max(times, fn -> run.last_t || 0 end)}
    end
  end

  defp middle(_run, _meta), do: nil

  defp upto(points, step), do: Enum.find(points, fn [s | _] -> s <= step end)

  # The epochs from the one it goes on from are to come again.
  defp goes_on(state, run, meta, at) do
    kept = Enum.filter(points(run, {:ends, ""}), fn [epoch | _] -> epoch <= meta.epoch end)

    {step, t} =
      case {middle(run, meta), kept} do
        {{step, t}, _} -> {step, t}
        {nil, [[_, step, t] | _]} -> {step, t}
        {nil, []} -> {nil, nil}
      end

    # Its epochs were not told: nothing says what to leave out.
    known? = t != nil

    keep? = fn
      _, _ when not known? -> true
      :step, [s | _] -> step == nil or s <= step
      _, [epoch | _] -> epoch <= meta.epoch
    end

    lines =
      Map.new(run.lines, fn {{kind, _} = id, {_, points}} ->
        points = Enum.filter(points, &keep?.(kind, &1))
        {id, {length(points), points}}
      end)

    new = %{
      run
      | key: state.next,
        lines: lines,
        status: "training",
        announced: true,
        health: Tycho.Health.goes_on(run.health, meta),
        # Its clock goes on from there, without the time in between.
        started: at - (t || run.last_t || 0),
        step: if(known?, do: step, else: run.step),
        epoch: if(known?, do: meta.epoch, else: run.epoch),
        epochs: if(known?, do: min(run.epochs, meta.epoch), else: run.epochs),
        marks: Enum.filter(run.marks, &(not known? or before?(&1, meta)))
    }

    new = if known?, do: as_of(new, meta), else: new
    state = %{state | next: state.next + 1, new: gone(state.new, run.key)}
    state = state |> put(told(new, meta)) |> sized()

    whole = Enum.into(Map.keys(lines), state.new.whole, fn {kind, m} -> {new.key, kind, m} end)
    put_in(state.new.whole, whole)
  end

  # Whether something was in an epoch that does not come again.
  defp before?(%{epoch: epoch}, meta), do: is_integer(epoch) and epoch <= meta.epoch

  # The last and the best values as of the epoch it goes on from.
  defp as_of(run, meta) do
    whole? = length(run.log) < @log
    log = Enum.filter(run.log, fn {epoch, _, _, _, _} -> epoch <= meta.epoch end)

    # The charts first, for what is older than the log.
    told =
      for(
        {{:epoch, m}, {_, ps}} <- run.lines,
        [e, s, t, v] <- Enum.reverse(ps),
        do: {m, e, s, t, v}
      ) ++
        for {e, s, t, metrics, _} <- Enum.reverse(log), {m, v} <- metrics, do: {m, e, s, t, v}

    final = for {m, _, _, _, v} <- told, into: %{}, do: {m, v}
    unread = for {m, _, _, _, %{under: _}} <- told, into: MapSet.new(), do: m
    unread = if whole?, do: unread, else: run.unread

    by_step =
      for {{:step, m}, {_, points}} <- run.lines,
          not is_map_key(final, m),
          [s, t, v] <- Enum.reverse(points),
          do: {m, epoch_at(run, s) || meta.epoch + 1, s, t, v}

    best =
      for {m, e, s, t, v} <- told ++ by_step,
          is_number(v) and not MapSet.member?(unread, m),
          reduce: Map.filter(run.best, &kept?(&1, unread, meta)) do
        best ->
          at = %{value: v, epoch: e, step: s, t: t}
          Map.update(best, m, at, &better(&1, m, at, run.modes))
      end

    given = for {m, e, _, _, _} <- told, into: %{}, do: {m, e}

    # What was last at the end of that epoch, and the steps after it, of a training that goes on
    # from the middle of the next.
    {ended, last} =
      case log do
        [{_, step, _, _, last} | _] -> {step || 0, last}
        [] -> {-1, final}
      end

    last =
      for {{:step, m}, {_, [[s, _, v] | _]}} <- run.lines, s > ended, into: last, do: {m, v}

    %{run | log: log, given: given, final: final, last: last, unread: unread, best: best}
  end

  # Whether the best value there was still counts: of an epoch that does not come again.
  defp kept?({metric, best}, unread, meta),
    do: not MapSet.member?(unread, metric) and before?(best, meta)

  # The epoch a step was in, by where the epochs ended.
  defp epoch_at(run, step) do
    run
    |> points({:ends, ""})
    |> Enum.reverse()
    |> Enum.find_value(fn [epoch, s, _] -> (is_integer(s) and step <= s) && epoch end)
  end

  # What an event says of its run.
  defp told(run, meta) do
    hyper =
      case Map.get(meta, :hyperparams) do
        h when is_map(h) and map_size(h) > 0 -> h
        h when is_list(h) and h != [] -> Map.new(h)
        _ -> run.hyper
      end

    # What was asked of the widget wins over what the run declares.
    modes = meta |> Tycho.Metric.of_event() |> Map.merge(run.modes)
    %{run | hyper: hyper, modes: modes}
  end

  defp put(state, run) do
    %{
      state
      | runs: Map.put(state.runs, run.name, run),
        new: %{state.new | runs: MapSet.put(state.new.runs, run.key)}
    }
  end

  defp run(state, name, meta, at) do
    state =
      case state.runs[name] do
        nil -> add(state, name, meta, at)
        run -> if again?(run, meta), do: state |> drop(name) |> add(name, meta, at), else: state
      end

    {state, told(state.runs[name], meta)}
  end

  # Another training of that name, that did not say it starts.
  defp again?(run, meta) do
    seen = %{
      active: run.status == "training",
      started: run.announced,
      step: run.step,
      epoch: run.epoch && run.epoch - 1
    }

    Tycho.Kino.Follow.again?(seen, meta)
  end

  ## What they report

  @doc "A step of the training `name`."
  def step(state, name, measurements, meta, at) do
    {state, run} = run(state, name, meta, at)
    step = if is_integer(meta[:step]), do: meta.step, else: (run.step || 0) + 1
    epoch = if is_integer(meta[:epoch]), do: meta.epoch + 1, else: run.epoch
    t = elapsed(run, at)
    run = reported(%{run | step: step, last_t: t}, measurements)

    measurements
    |> Enum.reduce({state, run}, fn {metric, v}, {state, run} ->
      run = %{run | last: Map.put(run.last, metric, v)}

      # NaN and infinity are the last value, and no point of the curve.
      if is_number(v) do
        at = %{value: v, epoch: epoch, step: step, t: t}
        run = if is_map_key(run.final, metric), do: run, else: seen(run, metric, at)
        draw(state, run, {:step, metric}, [step, t, v])
      else
        {state, run}
      end
    end)
    |> unread(:step, epoch, meta)
    |> checked(measurements, meta)
  end

  @doc "The end of an epoch of the training `name`."
  def epoch(state, name, measurements, meta, at) do
    {state, run} = run(state, name, meta, at)
    epoch = if is_integer(meta[:epoch]), do: meta.epoch + 1, else: (run.epoch || 0) + 1
    step = if is_integer(meta[:step]) and meta.step > 0, do: meta.step, else: run.step
    t = elapsed(run, at)
    # The same number again (a genetic algorithm's generation, then the weights of its best):
    # one epoch, not two.
    epochs = if run.epoch == epoch, do: run.epochs, else: run.epochs + 1

    run =
      reported(%{run | step: step, epoch: epoch, epochs: max(epochs, 1), last_t: t}, measurements)

    gave = Map.merge(measurements, Tycho.Metric.unread(meta))
    {state, run} = draw(state, run, {:ends, ""}, [epoch, step, t])

    measurements
    |> Enum.reduce({state, run}, fn {metric, v}, {state, run} ->
      # The last of a metric of the steps is that of its steps. The best is of the epochs,
      # once one gave it: a step is a few rows, and the lowest of many says who has the
      # smaller batches, not who learned more.
      own? = not is_map_key(run.lines, {:step, metric})
      run = if own?, do: %{run | last: Map.put(run.last, metric, v)}, else: run
      best = if is_map_key(run.final, metric), do: run.best, else: Map.delete(run.best, metric)
      final = Map.put(run.final, metric, v)
      run = %{run | given: Map.put(run.given, metric, epoch), final: final, best: best}

      if is_number(v) do
        run = seen(run, metric, %{value: v, epoch: epoch, step: step, t: t})
        draw(state, run, {:epoch, metric}, [epoch, step, t, v])
      else
        {state, run}
      end
    end)
    |> unread(:epoch, epoch, meta)
    |> logged({epoch, step, t, gave})
    |> checked(measurements, meta)
  end

  defp logged({state, run}, {epoch, step, t, gave}),
    do: {state, %{run | log: Enum.take([{epoch, step, t, gave, run.last} | run.log], @log)}}

  # What could not be read: the last value of before is not that of now.
  defp unread({state, run}, kind, epoch, meta) do
    run =
      for {metric, limit} <- Tycho.Metric.unread(meta), reduce: run do
        run ->
          own? = kind == :step or not is_map_key(run.lines, {:step, metric})
          run = if own?, do: %{run | last: Map.put(run.last, metric, limit)}, else: run

          if kind == :epoch,
            do: %{
              run
              | final: Map.put(run.final, metric, limit),
                given: Map.put(run.given, metric, epoch),
                best: Map.delete(run.best, metric),
                unread: MapSet.put(run.unread, metric)
            },
            else: run
      end

    {state, run}
  end

  @doc "The training `name` ended."
  def done(state, name, meta) do
    case state.runs[name] do
      nil ->
        state

      run ->
        status =
          case meta[:status] do
            :halted -> "stopped"
            :failed -> "failed"
            _ -> "done"
          end

        put(state, %{run | status: status})
    end
  end

  @doc "Something was changed in the training `name` while it ran."
  def change(state, _name, %{error: _}, _at), do: state

  def change(state, name, meta, at) do
    with %{} = run <- state.runs[name], text when is_binary(text) <- Tycho.Control.told(meta) do
      step = if is_integer(meta[:step]), do: meta.step, else: run.step
      epoch = if is_integer(meta[:epoch]), do: meta.epoch + 1, else: run.epoch

      mark = %{
        kind: "change",
        id: nil,
        level: nil,
        text: text,
        step: step,
        epoch: epoch,
        t: elapsed(run, at),
        over: false,
        times: 1,
        first: nil
      }

      put(state, %{run | marks: Enum.take([mark | run.marks], @marks)})
    else
      _ -> state
    end
  end

  # The rules of Tycho.Health that need no more than the metrics.
  defp checked({state, run}, measurements, meta) do
    before = run.health.alerts
    health = Tycho.Health.observe(run.health, measurements, meta)
    run = %{run | health: health}
    put(state, if(health.alerts == before, do: run, else: alerted(run, before)))
  end

  # One mark for each alert, where it last came: one that comes and goes with every epoch
  # would fill the chart.
  defp alerted(run, before) do
    active? = fn alerts, id -> match?(%{active: true}, alerts[id]) end

    new =
      for a <- Tycho.Health.alerts(run.health),
          a.active and a.level in ~w(critical warning) and not active?.(before, a.id) do
        at = %{step: run.step, epoch: run.epoch, t: run.last_t}
        was = Enum.find(run.marks, %{times: 0, first: at}, &(&1.id == a.id))

        Map.merge(at, %{
          kind: "alert",
          id: a.id,
          level: a.level,
          text: a.title,
          over: false,
          times: was.times + 1,
          first: was.first
        })
      end

    marks =
      for m <- run.marks, m.id == nil or not Enum.any?(new, &(&1.id == m.id)) do
        if m.id && not active?.(run.health.alerts, m.id), do: %{m | over: true}, else: m
      end

    %{run | marks: Enum.take(new ++ marks, @marks)}
  end

  defp elapsed(run, at), do: max(0, round(at - run.started))

  defp reported(run, measurements),
    do: %{run | names: Enum.into(Map.keys(measurements), run.names)}

  defp seen(run, metric, at) do
    if MapSet.member?(run.unread, metric),
      do: run,
      else: %{run | best: Map.update(run.best, metric, at, &better(&1, metric, at, run.modes))}
  end

  defp better(nil, _metric, at, _modes), do: at

  defp better(best, metric, at, modes),
    do: if(Tycho.Metric.better?(metric, at.value, best.value, modes), do: at, else: best)

  ## The points

  defp points(run, id), do: run.lines |> Map.get(id, {0, []}) |> elem(1)

  # Adds a point, if there is a chart for it, and thins the chart that goes past the window.
  defp draw(state, run, {kind, metric} = id, point) do
    if drawn?(state, kind, metric) do
      {n, points} = Map.get(run.lines, id, {0, []})

      # The end of an epoch told twice: the last one holds.
      {more, points} =
        case points do
          [[x | _] | rest] when kind != :step and x == hd(point) -> {0, [point | rest]}
          _ -> {1, [point | points]}
        end

      run = %{run | lines: Map.put(run.lines, id, {n + more, points})}
      size = Map.get(state.sizes, base(metric), 0) + more

      state = %{
        state
        | runs: Map.put(state.runs, run.name, run),
          sizes: Map.put(state.sizes, base(metric), size),
          new: %{state.new | points: [{{run.key, kind, metric}, point} | state.new.points]}
      }

      if size > state.window, do: thin(state, run, metric), else: {state, run}
    else
      {state, run}
    end
  end

  defp drawn?(_state, :ends, _metric), do: true
  defp drawn?(%{metrics: nil}, _kind, _metric), do: true
  defp drawn?(%{metrics: metrics}, _kind, metric), do: base(metric) in metrics

  @doc "The metric whose chart has `metric`: that of training."
  def base("validation_" <> metric), do: metric
  def base(metric), do: metric

  # Past the window, until the chart holds half of it: the lines with more than their share
  # keep every other point (their first and last always), so that the curves keep their shape
  # at a coarser step, and short runs keep all of theirs.
  defp thin(state, run, metric) do
    lines =
      for {name, r} <- state.runs, {{_, m} = id, line} <- r.lines, base(m) == base(metric) do
        {{name, id}, line}
      end

    share = max(div(state.window, 2 * length(lines)), 1)

    state =
      lines
      |> halve(share, div(state.window, 2))
      |> Enum.zip(lines)
      |> Enum.reject(fn {{_, {n, _}}, {_, {was, _}}} -> n == was end)
      |> Enum.reduce(state, fn {{{name, {kind, m} = id}, line}, _}, state ->
        state = put_in(state.runs[name].lines[id], line)
        update_in(state.new.whole, &MapSet.put(&1, {state.runs[name].key, kind, m}))
      end)
      |> sized()

    {state, state.runs[run.name]}
  end

  defp count(lines), do: lines |> Enum.map(fn {_, {n, _}} -> n end) |> Enum.sum()

  defp halve(lines, share, enough) do
    lines = for {id, line} <- lines, do: {id, halve(line, share)}

    if count(lines) > enough and share > 2,
      do: halve(lines, div(share, 2), enough),
      else: lines
  end

  defp halve({n, points}, share) when n <= max(share, 2), do: {n, points}

  defp halve({_, points}, share) do
    first = List.last(points)
    kept = Enum.take_every(points, 2)
    kept = if List.last(kept) == first, do: kept, else: kept ++ [first]
    halve({length(kept), kept}, share)
  end

  ## The page

  @doc "All there is, for a page that opens."
  def all(state) do
    runs = Enum.sort_by(Map.values(state.runs), & &1.key)

    points =
      for r <- runs, {{kind, metric}, {_, points}} <- r.lines do
        line({r.key, kind, metric}, Enum.reverse(points), true)
      end

    %{gone: [], runs: Enum.map(runs, &about/1), points: points}
  end

  @doc "What is new since the last time, or `nil`, and the state with it told."
  def new(state) do
    if state.new == nothing() do
      {nil, state}
    else
      new = state.new
      by_key = Map.new(state.runs, fn {_, r} -> {r.key, r} end)

      whole =
        for {key, kind, metric} = line <- new.whole do
          line(line, by_key[key] |> points({kind, metric}) |> Enum.reverse(), true)
        end

      points =
        new.points
        |> Enum.reverse()
        |> Enum.reject(fn {line, _} -> MapSet.member?(new.whole, line) end)
        |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
        |> Enum.map(fn {line, points} -> line(line, points, false) end)

      runs = for key <- Enum.sort(new.runs), run = by_key[key], do: about(run)
      {%{gone: new.gone, runs: runs, points: whole ++ points}, %{state | new: nothing()}}
    end
  end

  defp line({key, kind, metric}, points, whole),
    do: %{run: key, kind: kind, metric: metric, points: points, whole: whole}

  @doc "What the page is told of a run, but its points."
  def about(run) do
    %{
      key: run.key,
      name: run.name,
      color: run.color,
      hyper: for({k, v} <- Enum.sort(run.hyper), do: [to_string(k), value(v)]),
      status: run.status,
      step: run.step,
      epoch: run.epoch,
      epochs: run.epochs,
      last: run.last,
      final: run.final,
      best: run.best,
      directions: Map.new(run.names, &{&1, Tycho.Metric.direction(&1, run.modes)}),
      names: Enum.sort(run.names),
      labels: labels(run),
      marks: Enum.reverse(run.marks)
    }
  end

  # Of each metric with a validation: its best epoch, in words.
  defp labels(run) do
    for {"validation_" <> metric = name, best} <- run.best,
        best != nil,
        into: %{},
        do: {metric, best_label(metric, best, run.given[name] || run.epoch, run.modes)}
  end

  @doc "The best epoch of a validation curve, and how long ago it was."
  def best_label(metric, best, epoch, modes) do
    stale = (epoch || 0) - (best.epoch || 0)
    at = "epoch #{best.epoch} (#{brief(best.value / 1)})"

    cond do
      not Tycho.Metric.known?(metric, modes) ->
        "highest: #{at} · lower is better? see modes:"

      stale > 0 ->
        "best: #{at} · #{stale} epoch#{if stale > 1, do: "s"} without improving"

      true ->
        "best: #{at}"
    end
  end

  # Four decimals, or as many as it takes: 0.00003 is not 0, nor 0.99997 a whole 1.
  defp brief(v) when v != 0 and abs(v) < 1.0e-3,
    do: v |> :erlang.float_to_binary([{:scientific, 2}]) |> String.replace("e-0", "e-")

  defp brief(v), do: brief(v, 4)

  defp brief(v, digits) do
    case Float.round(v, digits) do
      r when abs(r) == 1 and abs(v) < 1 and digits < 15 -> brief(v, digits + 1)
      r -> to_string(r)
    end
  end

  # A hyperparameter: 0.009000000000000001, the sum of a schedule or a search, as 0.009.
  defp value(v) when is_float(v), do: Tycho.Control.number(v)
  defp value(v) when is_binary(v), do: v
  defp value(v) when is_atom(v) and v not in [nil, true, false], do: Atom.to_string(v)
  defp value(v), do: inspect(v)

  # Six digits.
  ## What the widgets share

  @doc """
  The options of both: `:window`, `:smoothing` and `:by`, checked, with `defaults` for
  those not given. `who` names the function in the error.
  """
  def options!(opts, defaults, who) do
    opts = Keyword.merge(defaults, opts)
    %{window: window, smoothing: smoothing} = Map.new(Keyword.take(opts, [:window, :smoothing]))
    by = opts[:by]

    unless is_integer(window) and window > 0,
      do: raise(ArgumentError, "#{who}: window: is a positive integer, got: #{inspect(window)}")

    unless is_number(smoothing) and smoothing >= 0 and smoothing <= 0.99,
      do:
        raise(
          ArgumentError,
          "#{who}: smoothing: is a number from 0 (none) to 0.99, got: #{inspect(smoothing)}"
        )

    unless by in [nil, :step, :epoch, :time],
      do: raise(ArgumentError, "#{who}: by: is :step, :epoch or :time, got: #{inspect(by)}")

    %{window: window, smoothing: smoothing / 1, by: by && to_string(by)}
  end

  @doc "A name as the panels write it."
  def name(nil), do: "unnamed"
  def name(n) when is_binary(n), do: n
  def name(n) when is_atom(n), do: Atom.to_string(n)
  def name(n), do: inspect(n)

  @doc "The widget has new `lines`: the page hears of it shortly."
  def later(ctx, lines) do
    ctx = Kino.JS.Live.Context.assign(ctx, lines: lines)

    if ctx.assigns[:told_later] do
      ctx
    else
      Process.send_after(self(), :tell, @every)
      Kino.JS.Live.Context.assign(ctx, told_later: true)
    end
  end

  @doc "Tells the pages what is new, with what `more` gives of the state."
  def tell(ctx, more) do
    {new, lines} = new(ctx.assigns.lines)
    n = (ctx.assigns[:told] || 0) + 1
    new = Map.merge(new || %{gone: [], runs: [], points: []}, more)
    # Numbered: a page still opening gets each one twice (Tycho.Kino.Assets).
    Tycho.Kino.Assets.broadcast_event(ctx, "new", Map.put(new, :n, n))
    Kino.JS.Live.Context.assign(ctx, lines: lines, told: n, told_later: false)
  end

  @doc """
  What a page that opens gets, with what `more` gives of the state. The other pages are
  told first of what is new: what this one hears after it is only what it has not.
  """
  def connect(ctx, more) do
    ctx = if ctx.assigns[:told_later], do: before(ctx, more), else: ctx
    {ctx.assigns.lines |> all() |> Map.merge(more) |> Map.put(:n, ctx.assigns[:told] || 0), ctx}
  end

  # The message that was to tell it comes later, and tells of what came in between.
  defp before(ctx, more) do
    opening = ctx.assigns[:tycho_opening] || %{}
    others = Map.delete(opening, ctx.origin)

    ctx
    |> Kino.JS.Live.Context.assign(tycho_opening: others)
    |> tell(more)
    |> Kino.JS.Live.Context.assign(tycho_opening: opening, told_later: true)
  end
end
