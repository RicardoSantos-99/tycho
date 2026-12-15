if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.Curves do
    @moduledoc """
    Live metric curves.

        Tycho.Kino.Curves.new()

      * **by step**: every metric of the step events (loss, accuracy...), each on its own
        row with its own scale, so that a learning rate of 0.001 does not flatten against
        a loss of 2;
      * **train vs validation**: when epoch events carry `validation_<metric>` (see the
        `:validation` option of `Tycho.Axon.attach/2`), one chart per metric with both
        curves by epoch. A dashed rule marks the epoch with the best validation value; the
        label says how many epochs it has not improved, the usual sign of overfitting when
        the training curve keeps improving.

    Epochs count from 1, as `Tycho.Terminal` and `Tycho.Kino.Progress` write them.

    It follows one training at a time. One that starts (its `:start` event) clears what
    was drawn before it, unless it goes on from an epoch (resumed from a checkpoint). One
    that starts while another trains is left out, and a line under the charts says so:
    `run:` picks which to follow, and `Tycho.Kino.Compare` shows several side by side.

    Options: `:window` (points kept in the step chart, default 2000), `:run`, `:id`
    (default `:tycho_curves`) and `:modes`: which way a metric is better when neither its
    name nor the run (`modes:` of `Tycho.Axon.attach/2`) says: `modes: [regret: :min]`.
    Until one of them does, the rule marks the **highest** value, and its label says so.
    """

    alias VegaLite, as: Vl

    @doc "Creates the widget and registers its listener."

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(window run id modes)a, "Tycho.Kino.Curves.new/1")
      modes = Tycho.Metric.modes!(opts[:modes], "Tycho.Kino.Curves.new/1")
      id = Keyword.get(opts, :id, :tycho_curves)
      window = Keyword.get(opts, :window, 2_000)

      chart = step_chart() |> Kino.VegaLite.new()
      frame = Kino.Frame.new(placeholder: false)
      notes = Kino.Frame.new(placeholder: false)

      # What it follows and draws. Events come from the trainings' own processes, several
      # at once: they go through it one at a time.
      {:ok, state} =
        Kino.start_child({Agent, fn -> %{run: nil, active: false, charts: %{}, left: []} end})

      Tycho.listen(
        id,
        fn measurements, meta ->
          Agent.update(state, fn s ->
            event(s, measurements, meta, %{
              chart: chart,
              frame: frame,
              notes: notes,
              window: window,
              modes: modes
            })
          end)
        end,
        Keyword.take(opts, [:run]) ++ [replaced: fn -> replaced(notes) end]
      )

      Kino.Layout.grid([chart, frame, notes])
    end

    @doc false
    # Whether a training starts from where another stopped (a resumed state).
    def goes_on?(meta), do: is_integer(meta[:epoch]) and meta[:epoch] > 0

    defp event(s, measurements, meta, w) do
      run = Map.get(meta, :run)
      type = Map.get(meta, :type)

      cond do
        # Another training is followed while it trains: this one is left out, once said.
        s.active and run != s.run ->
          left_out(s, run, w.notes)

        type == :start ->
          # The same training going on from an epoch keeps the curves until there.
          s = if goes_on?(meta) and run == s.run, do: s, else: clear(s, w.chart)
          %{s | run: run, active: true}

        # Events of a training whose start was not seen (the widget came later).
        s.run == nil or run != s.run ->
          event(%{clear(s, w.chart) | run: run, active: true}, measurements, meta, w)

        type == :step and is_integer(meta[:step]) ->
          points =
            for {name, v} <- measurements,
                is_number(v),
                do: %{step: meta.step, metric: to_string(name), value: v}

          Kino.VegaLite.push_many(w.chart, points, window: w.window)
          s

        type == :epoch ->
          modes = Map.merge(Tycho.Metric.of_event(meta), w.modes)
          validation_curves(s, w.frame, measurements, Map.get(meta, :epoch), modes)

        type == :done ->
          %{s | active: false}

        true ->
          s
      end
    end

    defp left_out(s, run, notes) do
      if run in s.left do
        s
      else
        text =
          "**#{name(run)}** started while **#{name(s.run)}** trains, and is not drawn " <>
            "here: this widget follows one training (`run:` picks which); " <>
            "`Tycho.Kino.Compare` shows several side by side."

        Kino.Frame.append(notes, Kino.Markdown.new(text))
        %{s | left: [run | s.left]}
      end
    catch
      :exit, _ -> s
    end

    defp name(nil), do: "a run without a name"
    defp name(run), do: to_string(run) |> String.replace(~r/[*_`]/, "")

    defp clear(s, chart) do
      Kino.VegaLite.clear(chart)

      for {_, c} <- s.charts,
          dataset <- ["curves", "best"],
          do: Kino.VegaLite.clear(c.chart, dataset: dataset)

      charts =
        Map.new(s.charts, fn {base, c} -> {base, %{chart: c.chart, last: -1, best: nil}} end)

      %{s | charts: charts, left: []}
    end

    defp step_chart do
      # One row per metric, each with its own scale.
      Vl.new(title: "Metrics by step")
      |> Vl.facet(
        [
          row: [
            field: "metric",
            type: :nominal,
            title: nil,
            header: [
              label_angle: 0,
              label_align: :left,
              label_anchor: :start,
              label_orient: :top,
              label_font_size: 12
            ]
          ]
        ],
        Vl.new(width: 600, height: 140)
        |> Vl.mark(:line)
        |> Vl.encode_field(:x, "step", type: :quantitative, title: "step")
        |> Vl.encode_field(:y, "value", type: :quantitative, title: nil, scale: [zero: false])
        |> Vl.encode(:tooltip, [
          [field: "metric", type: :nominal],
          [field: "step", type: :quantitative],
          [field: "value", type: :quantitative, format: ".4~g"]
        ])
      )
      |> Vl.resolve(:scale, y: :independent)
      |> Vl.resolve(:axis, x: :independent)
    end

    @doc false
    # A chart of Kino.VegaLite shows no notice of ours: the frame under it does.
    def replaced(frame) do
      Kino.Frame.append(frame, Kino.Markdown.new("**" <> Tycho.Kino.Assets.replaced() <> "**"))
    catch
      # The frame of a cell evaluated again is gone.
      :exit, _ -> :ok
    end

    # Epochs are drawn counted from 1: the event's epoch 0 is "epoch 1".
    defp validation_curves(s, frame, measurements, epoch, modes) do
      pairs =
        for {name, v} <- measurements,
            "validation_" <> base <- [to_string(name)],
            is_number(v),
            do: {base, v, train_value(measurements, base)}

      Enum.reduce(Enum.sort(pairs), s, fn {base, val, train}, s ->
        {chart, epoch} =
          case s.charts[base] do
            nil ->
              c = epoch_chart(base)
              Kino.Frame.append(frame, c)
              {c, if(is_integer(epoch), do: epoch + 1, else: 1)}

            %{chart: c, last: last} ->
              {c, if(is_integer(epoch), do: epoch + 1, else: last + 1)}
          end

        points =
          [%{epoch: epoch, split: "validation", value: val}] ++
            if(train, do: [%{epoch: epoch, split: "train", value: train}], else: [])

        Kino.VegaLite.push_many(chart, points, dataset: "curves")

        b = s.charts[base][:best]

        best =
          if b == nil or Tycho.Metric.better?(base, val, b.value, modes),
            do: %{epoch: epoch, value: val},
            else: b

        label = best_label(base, best, epoch, modes)
        Kino.VegaLite.push(chart, Map.put(best, :label, label), dataset: "best", window: 1)
        put_in(s.charts[base], %{chart: chart, last: epoch, best: best})
      end)
    end

    @doc false
    def best_label(metric, best, epoch, modes) do
      stale = epoch - best.epoch
      at = "epoch #{best.epoch} (#{Float.round(best.value / 1, 4)})"

      cond do
        not Tycho.Metric.known?(metric, modes) ->
          "highest: #{at} · lower is better? see modes:"

        stale > 0 ->
          "best: #{at} · #{stale} epoch#{if stale > 1, do: "s"} without improving"

        true ->
          "best: #{at}"
      end
    end

    defp train_value(measurements, base) do
      Enum.find_value(measurements, fn {k, v} -> (to_string(k) == base and is_number(v)) && v end)
    end

    defp epoch_chart(metric) do
      x = [
        field: "epoch",
        type: :quantitative,
        title: "epoch",
        axis: [tick_min_step: 1, format: "d"],
        scale: [zero: false]
      ]

      # The label of the best epoch goes over the plot, at its right end, whatever the epoch:
      # next to the rule it would run into the legend when the best epoch is a late one.
      Vl.new(
        width: 600,
        height: 220,
        title: [text: "#{metric}: train vs validation", anchor: "start"]
      )
      |> Vl.layers([
        Vl.new()
        |> Vl.data(name: "curves")
        |> Vl.mark(:line, point: [size: 16])
        |> Vl.encode(:x, x)
        |> Vl.encode_field(:y, "value", type: :quantitative, title: metric, scale: [zero: false])
        |> Vl.encode_field(:color, "split",
          type: :nominal,
          title: nil,
          scale: [domain: ["train", "validation"], range: ["#4c78a8", "#f58518"]]
        )
        |> Vl.encode(:tooltip, [
          [field: "split", type: :nominal],
          [field: "epoch", type: :quantitative],
          [field: "value", type: :quantitative, title: metric, format: ".4f"]
        ]),
        Vl.new()
        |> Vl.data(name: "best")
        |> Vl.mark(:rule, stroke_dash: [4, 4], color: "#888")
        |> Vl.encode(:x, x),
        Vl.new()
        |> Vl.data(name: "best")
        |> Vl.mark(:text, align: :right, x: 600, y: -8, color: "#555")
        |> Vl.encode_field(:text, "label")
      ])
      |> Kino.VegaLite.new()
    end
  end
end
