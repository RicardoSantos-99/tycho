if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.Compare do
    @moduledoc """
    Compares trainings: the curves of every run overlaid, one color per run, and a
    summary table updated every epoch.

        Tycho.Kino.Compare.new(metrics: ["loss", "accuracy"])

        loop |> Tycho.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])

    When epoch events carry `validation_<metric>` (see the `:validation` option of
    `Tycho.Axon.attach/2`), the validation curve of each run is drawn dashed on the same
    chart, in the run's color, and the table gets its last and best values
    (`val <metric>` columns).

    A run is drawn at its steps. One that reports only at the end of its epochs (a
    `Tycho.Loop` that does not call `step/2`) is drawn at them, counted from 1, and the axis
    says so; so is, at the step of the epoch's end, a metric that the steps of a run do not have.

    Listens to **every** run (that is the point of the widget). Each one is identified by
    the `run:` given to `Tycho.Axon.attach/2`; the `hyperparams:` show up in the table
    and in the tooltip. Trained again under the same name, a run replaces what it had;
    two trainings at once under the same name (or none) get a line each, the second as
    `"a (2)"`.
    Each run keeps its color in every chart, in the order the runs came (the eight of the
    other panels, then the same eight lighter: sixteen), and a click on a run in the legend picks
    it out of the others. For runs already recorded, `Tycho.Kino.Runs` lists them to pick
    and compare.

    Options:
      * `:metrics`: which metrics to plot, one chart each (default `["loss", "accuracy"]`);
      * `:smoothing`: exponential moving average factor, from 0 (none) to 0.99 (default
        0.6), as in TensorBoard. The raw curve shows faintly behind the smoothed one;
      * `:window`: how many points to keep per chart (default 5000). Past it, the runs
        with more than their share keep every other point (their first and last always),
        until the chart holds half of it: the start of a long run is not lost, and a short
        one keeps all of its points;
      * `:runs`: only these runs (a list of names; default every run);
      * `:modes`: which way a metric is better when neither its name nor the runs
        (`modes:` of `Tycho.Axon.attach/2`) say: `modes: [regret: :min]`. Until one of
        them does, its column says **highest** rather than best;
      * `:id`: listener id (default `:tycho_compare`).
    """

    alias VegaLite, as: Vl

    # A color for each run, in the order the runs appear, kept whatever comes after: the
    # eight hues of the other panels (SERIES in ui.js), so that a run has the same color
    # here as there, then the same eight halfway to white.
    @palette ~w(#257de0 #f47230 #00b894 #f2a600 #ee7fac #008a17 #6a4ce2 #ec4647
                #92bef0 #fab898 #80dcca #f8d280 #f6bfd6 #80c48b #b4a6f0 #f6a2a3)

    def new(opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(metrics smoothing window runs id modes)a,
        "Tycho.Kino.Compare.new/1"
      )

      asked = Tycho.Metric.modes!(opts[:modes], "Tycho.Kino.Compare.new/1")
      id = Keyword.get(opts, :id, :tycho_compare)
      metrics = metrics!(Keyword.get(opts, :metrics, ["loss", "accuracy"]))
      alpha = smoothing!(Keyword.get(opts, :smoothing, 0.6))
      window = window!(Keyword.get(opts, :window, 5000))
      only = runs!(opts[:runs])

      frames = Map.new(metrics, &{&1, Kino.Frame.new(placeholder: false)})
      for m <- metrics, do: Kino.Frame.render(frames[m], chart(m, [], %{}, "step"))
      table = Kino.Frame.new(placeholder: false)

      {:ok, state} = Kino.start_child({Agent, fn -> %{} end})
      # The line each training process holds, to tell apart two at once under one name.
      {:ok, claims} = Kino.start_child({Agent, fn -> %{} end})

      # What each chart holds, to draw it again: when a run comes in (its color joins the
      # chart's), goes (trained again) or the points pass the window. Drawing from one
      # process keeps it in step with the charts when several runs train at once.
      {:ok, drawn} =
        Kino.start_child(
          {Agent,
           fn ->
             %{
               order: [],
               charts: Map.new(metrics, &{&1, %{runs: [], points: %{}, n: 0, vl: nil}})
             }
           end}
        )

      draw = fn points ->
        Agent.update(drawn, &draw(&1, points, frames, window))
      end

      show_table = fn entries ->
        {rows, columns} = {summary(entries, metrics), columns(entries, metrics)}
        # Markdown and not Kino.DataTable: replacing a JS widget every epoch (which may
        # last milliseconds) triggers a race in Livebook's channel and freezes the page.
        text = markdown(rows, columns) <> missing(entries, metrics)
        Kino.Frame.render(table, Kino.Markdown.new(text))
      end

      Tycho.listen(
        id,
        fn measurements, meta ->
          # The training's process (inside an Agent, self() is the Agent).
          me = self()
          asked_name = run_name(Map.get(meta, :run))
          hyper = Map.get(meta, :hyperparams, %{})
          modes = Map.merge(Tycho.Metric.of_event(meta), asked)
          meta = Map.put(meta, :modes, modes)

          case if(only == nil or MapSet.member?(only, asked_name), do: meta, else: :skip) do
            :skip ->
              :ok

            %{type: type} when type not in [:start, :step, :epoch, :done] ->
              :ok

            %{type: :done} ->
              Agent.update(claims, &release(&1, me, asked_name))

            %{type: :start} ->
              name = Agent.get_and_update(claims, &claim(&1, me, asked_name, true))
              known = Agent.get(state, &Map.has_key?(&1, name))

              if known and not Tycho.Kino.Follow.goes_on?(meta) do
                Agent.update(state, fn s ->
                  s = Map.delete(s, name)
                  show_table.(s)
                  s
                end)

                Agent.update(drawn, &without(&1, name, frames))
              end

            %{type: :step, step: step} ->
              name = Agent.get_and_update(claims, &claim(&1, me, asked_name, false))

              points =
                Agent.get_and_update(
                  state,
                  &record(&1, name, hyper, measurements, step, alpha, modes)
                )

              draw.(points)

            %{type: :epoch} ->
              name = Agent.get_and_update(claims, &claim(&1, me, asked_name, false))

              # The table is drawn where it is reckoned: two runs at once would otherwise
              # each draw theirs, and the one reckoned first could be drawn last.
              points =
                Agent.get_and_update(state, fn s ->
                  {points, s} = validation(s, name, hyper, measurements, meta, metrics)
                  s = Map.update!(s, name, &%{&1 | epochs: &1.epochs + 1})
                  show_table.(s)
                  {points, s}
                end)

              draw.(points)

            _ ->
              :ok
          end
        end,
        replaced: fn -> Tycho.Kino.Curves.replaced(table) end
      )

      Kino.Layout.grid(Enum.map(metrics, &frames[&1]) ++ [table])
    end

    defp metrics!(metrics) when is_list(metrics) and metrics != [] do
      Enum.map(metrics, fn
        m when is_atom(m) or is_binary(m) ->
          m = to_string(m)

          if String.starts_with?(m, "validation_") do
            base = String.replace_prefix(m, "validation_", "")

            raise ArgumentError,
                  "Tycho.Kino.Compare.new/1: metrics: give #{inspect(base)} for " <>
                    "#{inspect(m)}: the validation curve of a metric is drawn dashed on its chart"
          end

          m

        other ->
          metrics!({:bad, other})
      end)
    end

    defp metrics!(other) do
      other = with {:bad, m} <- other, do: m

      raise ArgumentError,
            "Tycho.Kino.Compare.new/1: metrics: is a list of metric names, got: #{inspect(other)}"
    end

    defp smoothing!(a) when is_number(a) and a >= 0 and a <= 0.99, do: a / 1

    defp smoothing!(other) do
      raise ArgumentError,
            "Tycho.Kino.Compare.new/1: smoothing: is a number from 0 (none) to 0.99, " <>
              "got: #{inspect(other)}"
    end

    defp window!(n) when is_integer(n) and n > 0, do: n

    defp window!(other) do
      raise ArgumentError,
            "Tycho.Kino.Compare.new/1: window: is a positive integer, got: #{inspect(other)}"
    end

    defp runs!(nil), do: nil

    defp runs!(runs) when is_list(runs) do
      if Enum.all?(runs, &(is_atom(&1) or is_binary(&1))),
        do: MapSet.new(runs, &to_string/1),
        else: runs!({:bad, runs})
    end

    defp runs!(other) do
      other = with {:bad, r} <- other, do: r

      raise ArgumentError,
            "Tycho.Kino.Compare.new/1: runs: is a list of run names, got: #{inspect(other)}"
    end

    @doc false
    # Adds the points to what the charts hold and draws them: pushed to the chart as it
    # is, or the chart drawn again when a run comes into it or it holds more than the
    # window (every run's points thinned, so that none loses its start).
    def draw(held, points, frames, window) do
      held =
        Enum.reduce(points, held, fn %{run: run}, held ->
          if run in held.order, do: held, else: %{held | order: held.order ++ [run]}
        end)

      points
      |> Enum.filter(&held.charts[&1.metric])
      |> Enum.group_by(& &1.metric, &Map.delete(&1, :metric))
      |> Enum.reduce(held, fn {m, ps}, held ->
        c = held.charts[m]
        new_runs = ps |> Enum.map(& &1.run) |> Enum.uniq() |> Enum.reject(&(&1 in c.runs))

        c = %{
          c
          | runs: c.runs ++ new_runs,
            points:
              Enum.reduce(ps, c.points, fn p, acc -> Map.update(acc, p.run, [p], &[p | &1]) end),
            n: c.n + length(ps)
        }

        c =
          cond do
            c.n > window -> redraw(thin(c, window), m, frames[m], held.order)
            new_runs != [] or c.vl == nil -> redraw(c, m, frames[m], held.order)
            true -> push(c, ps)
          end

        put_in(held.charts[m], c)
      end)
    end

    defp push(c, ps) do
      Kino.VegaLite.push_many(c.vl, ps)
      c
    end

    defp redraw(c, metric, frame, order) do
      colors = Map.new(Enum.with_index(order), fn {run, i} -> {run, color(i)} end)
      vl = chart(metric, c.runs, colors, axis(c))
      Kino.Frame.render(frame, vl)

      points =
        c.points
        |> Enum.flat_map(fn {_, ps} -> ps end)
        |> Enum.sort_by(&{&1.step, &1.split})

      Kino.VegaLite.push_many(vl, points)
      %{c | vl: vl}
    end

    # What the horizontal axis counts, by the points of each run.
    defp axis(c) do
      runs = Enum.filter(c.runs, &is_map_key(c.points, &1))

      case Enum.filter(runs, &Enum.any?(c.points[&1], fn p -> p[:by] == "epoch" end)) do
        [] -> "step"
        ^runs -> "epoch"
        some -> "step (epoch: #{Enum.join(some, ", ")})"
      end
    end

    defp color(i) when i < length(@palette), do: Enum.at(@palette, i)
    defp color(_), do: "#555555"

    @doc false
    # Until the chart holds half the window: the runs with more than their share keep
    # every other point (of training and of validation each, its first and last always), so that
    # the curves keep their shape at a coarser step, and short runs keep all of theirs.
    def thin(c, window), do: thin(c, window, div(window, 2 * max(map_size(c.points), 1)))

    defp thin(c, window, share) do
      points = Map.new(c.points, fn {run, ps} -> {run, halve(ps, share)} end)
      c = %{c | points: points, n: points |> Map.values() |> Enum.map(&length/1) |> Enum.sum()}

      if c.n > div(window, 2) and share > 2,
        do: thin(c, window, div(share, 2)),
        else: c
    end

    defp halve(ps, share) when length(ps) <= share, do: ps

    defp halve(ps, share) do
      kept =
        ps
        |> Enum.group_by(& &1.split)
        |> Enum.flat_map(fn {_, newest_first} ->
          Enum.uniq(Enum.take_every(newest_first, 2) ++ [List.last(newest_first)])
        end)
        |> Enum.sort_by(&(-&1.step))

      if length(kept) < length(ps), do: halve(kept, share), else: kept
    end

    defp without(held, name, frames) do
      charts =
        Map.new(held.charts, fn {m, c} ->
          if Map.has_key?(c.points, name) or name in c.runs do
            {_, points} = Map.pop(c.points, name)
            c = %{c | runs: List.delete(c.runs, name), points: points}
            c = %{c | n: points |> Map.values() |> Enum.map(&length/1) |> Enum.sum()}
            {m, redraw(c, m, frames[m], held.order)}
          else
            {m, c}
          end
        end)

      %{held | charts: charts}
    end

    @doc false
    # The line of a training: its name, or, while another process trains under that name,
    # the name and a number ("a (2)"), so that two trainings at once are not drawn as one.
    # A process holds its line until its run ends; a new start takes one afresh.
    def claim(claims, pid, name, start?) do
      claims =
        claims
        |> Map.filter(fn {{p, _}, _} -> p == pid or alive?(p) end)
        |> then(&if(start?, do: Map.delete(&1, {pid, name}), else: &1))

      case claims do
        %{{^pid, ^name} => line} ->
          {line, claims}

        _ ->
          taken = for {{p, _}, line} <- claims, p != pid, into: MapSet.new(), do: line

          line =
            if MapSet.member?(taken, name),
              do:
                Stream.iterate(2, &(&1 + 1))
                |> Stream.map(&"#{name} (#{&1})")
                |> Enum.find(&(not MapSet.member?(taken, &1))),
              else: name

          {line, Map.put(claims, {pid, name}, line)}
      end
    end

    @doc false
    def release(claims, pid, name), do: Map.delete(claims, {pid, name})

    # A process in another node is taken as alive: its run says when it ends.
    defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
    defp alive?(_), do: true

    defp entry(state, name, hyper, modes) do
      state
      |> Map.get(name, %{
        smooth: %{},
        last: %{},
        best: %{},
        epochs: 0,
        hyper: hyper,
        step: 0,
        # What it reports, drawn or not.
        names: MapSet.new(),
        # The table lists the runs in the order they came.
        seq: System.unique_integer([:monotonic])
      })
      |> Map.put(:modes, modes)
    end

    @doc false
    # The points of an epoch event (drawn at the run's current step, or at the epoch in a run
    # without steps) and the updated state: the validation of each metric, tracked as
    # "validation_<metric>", and the metrics of training that no step of the run gave.
    def validation(state, name, hyper, measurements, meta, metrics) do
      current = entry(state, name, hyper, Tycho.Metric.of_event(meta))
      measurements = Map.new(measurements, fn {k, v} -> {to_string(k), v} end)
      current = Map.update!(current, :names, &Enum.into(Map.keys(measurements), &1))

      at =
        case {Map.get(meta, :step) || current.step, Map.get(meta, :epoch)} do
          {0, epoch} when is_integer(epoch) -> %{step: epoch + 1, by: "epoch"}
          {step, _} -> %{step: step}
        end

      own = for m <- metrics, not is_map_key(current.smooth, m), do: {m, m, "train"}
      wanted = own ++ for m <- metrics, do: {m, "validation_" <> m, "validation"}

      {points, current} =
        Enum.flat_map_reduce(wanted, current, fn {m, key, split}, acc ->
          case Map.fetch(measurements, key) do
            :error ->
              {[], acc}

            # NaN or infinite: the last value, as the table says, and no point of the curve.
            {:ok, v} when not is_number(v) ->
              {[], %{acc | last: Map.put(acc.last, key, v)}}

            {:ok, v} ->
              acc = %{
                acc
                | last: Map.put(acc.last, key, v),
                  best: Map.update(acc.best, key, v, &better(key, &1, v, acc.modes))
              }

              {[
                 Map.merge(at, %{
                   metric: m,
                   run: name,
                   raw: v,
                   smooth: v,
                   split: split,
                   hyper: describe(hyper)
                 })
               ], acc}
          end
        end)

      {points, Map.put(state, name, current)}
    end

    @doc false
    def columns(state, metrics) do
      entries = Map.values(state)
      validated = entries |> Enum.flat_map(&Map.keys(&1.last)) |> MapSet.new()
      # "best", or "highest" when nothing says which way the metric is better.
      modes = Enum.reduce(entries, %{}, &Map.merge(&2, &1.modes))

      ["run", "hyperparams", "epochs"] ++
        Enum.flat_map(metrics, fn m ->
          val = "validation_" <> m

          word = Tycho.Metric.best_word(m, modes)

          ["#{m} (last)", "#{m} (#{word})"] ++
            if(val in validated, do: ["val #{m} (last)", "val #{m} (#{word})"], else: [])
        end)
    end

    # Updates the moving average, the last and the best value of each metric; returns the
    # points to draw.
    defp record(state, name, hyper, measurements, step, alpha, modes) do
      current = entry(state, name, hyper, modes)

      {points, current} =
        Enum.flat_map_reduce(measurements, current, fn {m, v}, acc ->
          m = to_string(m)
          acc = %{acc | last: Map.put(acc.last, m, v)}

          # NaN and infinity are the last value, as the table says, and no point of the curve.
          if is_number(v) do
            smooth = alpha * Map.get(acc.smooth, m, v) + (1 - alpha) * v

            acc = %{
              acc
              | smooth: Map.put(acc.smooth, m, smooth),
                best: Map.update(acc.best, m, v, &better(m, &1, v, acc.modes))
            }

            {[
               %{
                 metric: m,
                 run: name,
                 step: step,
                 raw: v,
                 smooth: smooth,
                 split: "train",
                 hyper: describe(hyper)
               }
             ], acc}
          else
            {[], acc}
          end
        end)

      names = Enum.into(measurements, current.names, fn {m, _} -> to_string(m) end)
      {points, Map.put(state, name, %{current | step: step, names: names})}
    end

    defp chart(metric, runs, colors, axis) do
      base =
        Vl.new()
        |> Vl.encode_field(:x, "step", type: :quantitative, title: axis)
        |> Vl.encode_field(:color, "run",
          type: :nominal,
          title: "run",
          # Each run its color, the same in every chart, whichever runs it has.
          scale: [domain: runs, range: Enum.map(runs, &colors[&1])],
          legend: [
            label_limit: 220,
            symbol_type: "stroke",
            symbol_stroke_width: 3,
            symbol_opacity: 1
          ]
        )
        |> Vl.encode(:opacity,
          condition: [param: "pick", value: 1],
          value: 0.15
        )

      Vl.new(width: 560, height: 200, title: metric)
      |> Vl.layers([
        base
        |> Vl.transform(filter: "datum.split == 'train'")
        |> Vl.mark(:line, stroke_width: 1)
        # A click on a run in the legend picks it out; another click, or a double click,
        # gives all of them back. On the first layer: only there does the legend take it.
        |> Vl.param("pick", select: [type: :point, fields: ["run"]], bind: "legend")
        |> Vl.encode(:opacity, condition: [param: "pick", value: 0.2], value: 0.05)
        |> Vl.encode_field(:y, "raw", type: :quantitative, title: nil, scale: [zero: false]),
        base
        |> Vl.mark(:line, stroke_width: 2)
        |> Vl.encode_field(:y, "smooth", type: :quantitative, title: metric, scale: [zero: false])
        |> Vl.encode_field(:stroke_dash, "split",
          type: :nominal,
          title: nil,
          scale: [domain: ["train", "validation"], range: [[1, 0], [6, 4]]],
          # The legend would list "validation" even when there is none: dashed is explained
          # in the moduledoc and in the table's "val" columns.
          legend: nil
        )
        |> Vl.encode_field(:detail, "split", type: :nominal),
        # Invisible, wide points just for the tooltip: the thin line is hard to hit.
        base
        |> Vl.mark(:point, size: 120, opacity: 0)
        |> Vl.encode(:opacity, value: 0)
        |> Vl.encode_field(:y, "smooth", type: :quantitative)
        |> Vl.encode(:tooltip, [
          [field: "run", type: :nominal, title: "run"],
          [field: "split", type: :nominal],
          [field: "step", type: :quantitative],
          [field: "smooth", type: :quantitative, title: "#{metric} (smoothed)", format: ".4f"],
          [field: "raw", type: :quantitative, title: metric, format: ".4f"],
          [field: "hyper", type: :nominal, title: "hyperparams"]
        ])
      ])
      |> Kino.VegaLite.new()
    end

    defp better(m, a, b, modes), do: if(Tycho.Metric.better?(m, b, a, modes), do: b, else: a)

    defp summary(state, metrics) do
      for {name, e} <- Enum.sort_by(state, fn {_, e} -> e.seq end) do
        base = %{"run" => name, "hyperparams" => describe(e.hyper), "epochs" => e.epochs}

        Enum.reduce(metrics, base, fn m, acc ->
          v = "validation_" <> m

          # Under both words: the columns pick the one that holds (columns/2).
          Enum.reduce(["best", "highest"], acc, fn word, acc ->
            acc
            |> Map.put("#{m} (#{word})", round4(e.best[m]))
            |> Map.put("val #{m} (#{word})", round4(e.best[v]))
          end)
          |> Map.put("#{m} (last)", round4(e.last[m]))
          |> Map.put("val #{m} (last)", round4(e.last[v]))
        end)
      end
    end

    defp markdown(rows, columns) do
      header = "| " <> Enum.join(columns, " | ") <> " |"
      separator = "|" <> String.duplicate(" --- |", length(columns))

      body =
        for r <- rows do
          "| " <> Enum.map_join(columns, " | ", &cell(r[&1])) <> " |"
        end

      Enum.join(["**Runs**", "", header, separator | body], "\n")
    end

    # Every chart empty, with runs that report: their names, to pick from. (One empty is
    # common: a regression has no accuracy.)
    defp missing(entries, metrics) do
      names = entries |> Map.values() |> Enum.flat_map(& &1.names) |> Enum.uniq() |> Enum.sort()
      base = names |> Enum.map(&String.replace_prefix(&1, "validation_", "")) |> Enum.uniq()

      if base == [] or Enum.any?(metrics, &(&1 in base)) do
        ""
      else
        "\n\nNo run reports #{Enum.join(metrics, " or ")}. To draw what they report: " <>
          "`metrics: #{inspect(base, limit: :infinity)}`."
      end
    end

    defp cell(nil), do: "-"
    defp cell(:nan), do: "NaN"
    defp cell(:infinity), do: "∞"
    defp cell(:neg_infinity), do: "-∞"
    defp cell(""), do: "-"
    defp cell(v) when is_binary(v), do: String.replace(v, "|", "\\|")
    defp cell(v), do: to_string(v)

    defp round4(v) when is_float(v), do: Float.round(v, 4)
    defp round4(v), do: v

    defp run_name(nil), do: "unnamed"
    defp run_name(n) when is_binary(n), do: n
    defp run_name(n), do: inspect(n)

    defp describe(h) when map_size(h) == 0, do: ""

    defp describe(h),
      do: Enum.map_join(Enum.sort(h), ", ", fn {k, v} -> "#{k}: #{value(v)}" end)

    # 0.009000000000000001, the sum of a schedule or a search, as 0.009: six digits.
    defp value(v) when is_float(v) do
      v
      |> :erlang.float_to_binary([{:scientific, 5}])
      |> String.to_float()
      |> :erlang.float_to_binary([:short])
    end

    defp value(v), do: inspect(v)
  end
end
