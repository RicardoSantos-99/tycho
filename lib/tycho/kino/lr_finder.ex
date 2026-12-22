if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.LRFinder do
    @moduledoc """
    The chart of the learning-rate range test (`Tycho.LRFinder.run/3`), drawn while it
    runs: loss by learning rate on a log scale, raw (faint) and smoothed, with the
    suggestion marked at the end, on the curve it was read from (a moving average that does not
    lag, in place of the live one): in green, or in gray when the loss did not clearly fall,
    or was lowest at the end of the test (a rate that may diverge), with what to do about it.
    Create it before running the finder. It follows one test at a time: another that runs at
    the same time is left out, and the chart says so.

        Tycho.Kino.LRFinder.new()

    A test of a training in Python (`tycho.find_lr`, with `pid=`) is drawn by it too.

    Options: `:run`, `:id` (default `:tycho_lr_finder`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "lr_finder.js"

    @beside "Another range test runs at the same time and is not shown here: this chart " <>
              "follows one at a time."

    @types [:lr_range_start, :lr_range, :lr_range_done]

    @doc "Creates the widget and registers its listener."
    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(run id)a, "Tycho.Kino.LRFinder.new/1")
      widget = Kino.JS.Live.new(__MODULE__, nil)

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_lr_finder),
        fn
          measurements, %{type: type} = meta when type in @types ->
            Kino.JS.Live.cast(widget, {type, self(), measurements, meta})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(_, ctx) do
      # The process of the test it shows, and whether it still runs.
      {:ok, assign(ctx, pid: nil, running: false, range: nil, points: [], mark: nil, beside: nil)}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    # A test that starts while another one runs is left out (said once); otherwise it is the
    # one shown.
    @impl true
    def handle_cast({:lr_range_start, pid, _, meta}, ctx) do
      a = ctx.assigns

      if a.running and pid != a.pid and alive?(a.pid) do
        ctx = assign(ctx, beside: @beside)
        broadcast_event(ctx, "beside", @beside)
        {:noreply, ctx}
      else
        range = for v <- [meta[:min], meta[:max]], is_number(v) and v > 0, do: v
        range = if match?([_, _], range), do: range

        ctx =
          assign(ctx, pid: pid, running: true, range: range, points: [], mark: nil, beside: nil)

        broadcast_event(ctx, "start", view(ctx.assigns))
        {:noreply, ctx}
      end
    end

    def handle_cast({_type, pid, _, _}, %{assigns: %{pid: shown}} = ctx) when pid != shown,
      do: {:noreply, ctx}

    def handle_cast({:lr_range, _pid, m, _meta}, ctx) do
      point = for k <- ~w(lr loss smooth shown), do: number(m[k])

      if hd(point) do
        broadcast_event(ctx, "point", %{n: length(ctx.assigns.points), point: point})
        {:noreply, assign(ctx, points: [point | ctx.assigns.points])}
      else
        {:noreply, ctx}
      end
    end

    def handle_cast({:lr_range_done, _pid, _, meta}, ctx) do
      mark = mark(meta[:result] || %{})
      broadcast_event(ctx, "done", mark)
      {:noreply, assign(ctx, running: false, mark: mark)}
    end

    defp view(a) do
      %{
        points: Enum.reverse(a.points),
        range: a.range,
        mark: a.mark,
        running: a.running,
        beside: a.beside
      }
    end

    @doc false
    # What the result says, for the chart and the line above it.
    def mark(result) do
      suggestion = number(result[:suggestion])

      {kind, label, text} =
        cond do
          suggestion == nil ->
            {"none", nil, "The test has no suggestion: the loss was a number at too few rates."}

          result[:clear] == false ->
            {"unclear", "no clear fall",
             "The loss did not fall by more than the noise from batch to batch, so the suggestion " <>
               "(#{fmt(suggestion)}) is chance. More steps tell more, or a larger maximum rate; if " <>
               "the loss rose from the first rates, a smaller minimum."}

          result[:lowest_at_end] ->
            {"unclear", "#{fmt(suggestion)} may diverge",
             "The loss was at its lowest at the end of the test, which did not see where the rates " <>
               "are too big: a training at #{fmt(suggestion)} may diverge. Take a smaller one, or " <>
               "test up to a larger rate."}

          true ->
            {"suggestion", "suggested #{fmt(suggestion)}",
             "Suggested: #{fmt(suggestion)}, a tenth of the rate of the lowest loss."}
        end

      steepest = if kind == "suggestion", do: number(result[:steepest])
      text = if steepest, do: "#{text} It fell fastest at #{fmt(steepest)}.", else: text
      # The live curve lags: the lowest loss is not where it has its own.
      curve = for {lr, loss} <- Tycho.LRFinder.curve(result[:points] || []), do: [lr, loss]
      %{lr: suggestion, kind: kind, label: label, text: text, curve: curve}
    end

    defp number(v), do: if(is_number(v), do: v)
    defp fmt(lr), do: :erlang.float_to_binary(lr / 1, [{:scientific, 1}])

    # That of another node is taken as alive: it says when it ends.
    defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
    defp alive?(_), do: true
  end
end
