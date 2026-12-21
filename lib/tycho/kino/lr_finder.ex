if Code.ensure_loaded?(Kino.VegaLite) do
  defmodule Tycho.Kino.LRFinder do
    @moduledoc """
    The chart of the learning-rate range test (`Tycho.LRFinder.run/3`), drawn while it
    runs: loss by learning rate on a log scale, raw (faint) and smoothed, with the
    suggestion marked at the end: in green, or in gray when the loss did not clearly fall,
    or was lowest at the end of the test (a rate that may diverge). Create it before
    running the finder. It follows one test at a time: another that runs at the same time
    is left out, and the chart says so.

        Tycho.Kino.LRFinder.new()

    Options: `:run`, `:id` (default `:tycho_lr_finder`).
    """

    alias VegaLite, as: Vl

    @beside "Another range test runs at the same time and is not shown here: this chart " <>
              "follows one at a time."

    @doc "Creates the widget and registers its listener."

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(run id)a, "Tycho.Kino.LRFinder.new/1")
      id = Keyword.get(opts, :id, :tycho_lr_finder)
      x = [field: "lr", type: :quantitative, title: "learning rate", scale: [type: :log]]

      label = fn align, dx, side ->
        Vl.new()
        |> Vl.data(name: "marks")
        |> Vl.transform(filter: "datum.side == '#{side}'")
        |> Vl.mark(:text, align: align, dx: dx, y: 10, font_weight: :bold)
        |> Vl.encode(:x, x)
        |> Vl.encode_field(:text, "label")
        |> Vl.encode_field(:color, "kind",
          type: :nominal,
          legend: nil,
          scale: [domain: ["suggestion", "unclear"], range: ["#16a34a", "#9ca3af"]]
        )
      end

      chart =
        Vl.new(width: 600, height: 280, title: "Learning-rate range test")
        |> Vl.layers([
          Vl.new()
          |> Vl.data(name: "points")
          |> Vl.mark(:line, opacity: 0.25, color: "#4c78a8")
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:y, "shown",
            type: :quantitative,
            title: "loss",
            scale: [zero: false]
          ),
          Vl.new()
          |> Vl.data(name: "points")
          |> Vl.mark(:line, stroke_width: 2.5, color: "#4c78a8")
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:y, "smooth", type: :quantitative)
          |> Vl.encode(:tooltip, [
            [field: "lr", type: :quantitative, title: "learning rate", format: ".2e"],
            [field: "smooth", type: :quantitative, title: "loss (smoothed)", format: ".4f"],
            [field: "loss", type: :quantitative, title: "loss", format: ".4f"]
          ]),
          Vl.new()
          |> Vl.data(name: "marks")
          |> Vl.mark(:rule, stroke_dash: [5, 4], stroke_width: 1.5)
          |> Vl.encode(:x, x)
          |> Vl.encode_field(:color, "kind",
            type: :nominal,
            title: nil,
            scale: [domain: ["suggestion", "unclear"], range: ["#16a34a", "#9ca3af"]]
          ),
          # The label beside its rule, on the side with room for it.
          label.(:left, 4, "right"),
          label.(:right, -4, "left"),
          # What the chart says of itself, at its bottom left, where the loss of the first
          # rates is seldom.
          Vl.new()
          |> Vl.data(name: "notes")
          |> Vl.mark(:text,
            align: :left,
            baseline: :top,
            x: 6,
            # Its three lines go down from here, and end above the axis.
            y: 232,
            line_break: "\n",
            font_weight: :bold,
            color: "#b45309"
          )
          |> Vl.encode_field(:text, "text")
        ])
        |> Kino.VegaLite.new()

      # The process of the test it shows, whether it still runs, and whether it said that
      # it leaves another out.
      {:ok, shown} =
        Kino.start_child({Agent, fn -> %{pid: nil, running: false, noted: false} end})

      Tycho.listen(
        id,
        fn
          _, %{type: :lr_range_start} ->
            me = self()

            case Agent.get_and_update(shown, &start(&1, me)) do
              :take ->
                Kino.VegaLite.clear(chart, dataset: "points")
                Kino.VegaLite.clear(chart, dataset: "marks")
                Kino.VegaLite.clear(chart, dataset: "notes")

              :note ->
                Kino.VegaLite.push(chart, %{text: wrap(@beside)}, dataset: "notes")

              :leave ->
                :ok
            end

          m, %{type: :lr_range} ->
            if Agent.get(shown, & &1.pid) == self(),
              do:
                Kino.VegaLite.push(chart, Map.take(m, ["lr", "loss", "smooth", "shown"]),
                  dataset: "points"
                )

          _, %{type: :lr_range_done, result: r} ->
            me = self()

            if Agent.get_and_update(shown, &{&1.pid == me, done(&1, me)}),
              do: Kino.VegaLite.push_many(chart, marks(r), dataset: "marks")

          _, _ ->
            :ok
        end,
        Keyword.take(opts, [:run]) ++
          [
            replaced: fn ->
              Kino.VegaLite.push(chart, %{text: wrap(Tycho.Kino.Assets.replaced())},
                dataset: "notes"
              )
            end
          ]
      )

      chart
    end

    # Lines of about 90 characters, for the width of the chart.
    # A test that starts while another one runs is left out (said once); otherwise it is
    # the one shown.
    defp start(%{running: true, pid: pid} = s, me) when pid != me do
      cond do
        not Process.alive?(pid) -> {:take, %{s | pid: me, noted: false}}
        s.noted -> {:leave, s}
        true -> {:note, %{s | noted: true}}
      end
    end

    defp start(s, me), do: {:take, %{s | pid: me, running: true, noted: false}}

    defp done(%{pid: me} = s, me), do: %{s | running: false}
    defp done(s, _me), do: s

    defp wrap(text) do
      text
      |> String.split(" ")
      |> Enum.chunk_while(
        "",
        fn word, line ->
          cond do
            line == "" -> {:cont, word}
            String.length(line) + 1 + String.length(word) > 90 -> {:cont, line, word}
            true -> {:cont, line <> " " <> word}
          end
        end,
        &{:cont, &1, ""}
      )
      |> Enum.join("\n")
    end

    @doc false
    def marks(%{suggestion: nil}), do: []

    def marks(%{suggestion: lr} = result) do
      {kind, label} =
        cond do
          result[:clear] == false -> {"unclear", "no clear fall: the suggestion is chance"}
          result[:lowest_at_end] -> {"unclear", "lowest at the end: #{fmt_lr(lr)} may diverge"}
          true -> {"suggestion", "suggested #{fmt_lr(lr)}"}
        end

      [%{lr: lr, kind: kind, label: label, side: side(lr, result[:points])}]
    end

    # Right of the rule, unless it is in the last third of the rates shown.
    defp side(lr, [_, _ | _] = points) do
      {low, high} = points |> Enum.map(&:math.log10(&1.lr)) |> Enum.min_max()
      if high > low and (:math.log10(lr) - low) / (high - low) > 2 / 3, do: "left", else: "right"
    end

    defp side(_, _), do: "right"

    defp fmt_lr(lr), do: :erlang.float_to_binary(lr / 1, [{:scientific, 1}])
  end
end
