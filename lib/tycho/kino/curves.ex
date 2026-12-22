if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Curves do
    @moduledoc """
    Live metric curves: one chart per metric, training and validation together.

        Tycho.Kino.Curves.new()

      * **what is drawn**: every metric of the events (loss, accuracy...), each on its own
        chart and scale, so that a learning rate of 0.001 does not flatten against a loss
        of 2. The training curve has a point for each step event, or for each epoch when the
        metric comes only then (a `Tycho.Loop` that does not call `step/2`, a score of its
        own); when epoch events carry `validation_<metric>` (see the `:validation` option of
        `Tycho.Axon.attach/2`), the validation curve is over it;
      * **the best epoch**: a dashed rule marks the epoch with the best validation value; the
        label over the chart says how many epochs it has not improved, the usual sign of
        overfitting when the training curve keeps improving;
      * **what happened**: a learning rate changed while it trained, a breakpoint, a fork,
        and the alerts of `Tycho.Health` that the metrics alone tell (NaN, divergence,
        overfitting...) are marked where they last came, hollow once they passed.
        `Tycho.Kino.Health` says more of each, and sees the gradients and the weights too.

    The controls are over the charts: the axis (by **step**, by **epoch**, or by the
    **time** since the training started, pauses included), the **smoothing** of what is drawn
    by step (the raw curve shows faintly behind) and a **log scale**. Drag over a chart to
    zoom into those steps, in every chart; a double click shows all again.

    Epochs count from 1, as `Tycho.Terminal` and `Tycho.Kino.Progress` write them.

    It follows one training at a time. One that starts (its `:start` event) clears what
    was drawn before it, unless it goes on from an epoch (resumed from a checkpoint): then
    the epochs that come again take the place of those there were. One that starts while
    another trains is left out, and a line under the charts says so (until that other ends,
    or its process does: a training cut short keeps nobody out): `run:` picks which to
    follow, and `Tycho.Kino.Compare` shows several together.

    Options:
      * `:by`: the axis it opens with, `:step`, `:epoch` or `:time` (default: by step, or by
        epoch in a training that reports only at their end);
      * `:smoothing`: the smoothing it opens with, an exponential moving average as in
        TensorBoard, from 0 (none, the default) to 0.99;
      * `:window`: how many points to keep per chart (default 2000). Past it, the curves
        keep every other point, their first and last always, until the chart holds half of it;
      * `:run`: only follow the run with this name;
      * `:modes`: which way a metric is better when neither its name nor the run (`modes:` of
        `Tycho.Axon.attach/2`) says: `modes: [regret: :min]`. Until one of them does, the
        rule marks the **highest** value, and its label says so;
      * `:id`: listener id (default `:tycho_curves`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "curves.js"

    alias Tycho.Kino.{Follow, Lines}

    @doc "Creates the widget and registers its listener."
    def new(opts \\ []) do
      who = "Tycho.Kino.Curves.new/1"
      Tycho.Args.options!(opts, ~w(window smoothing by run id modes)a, who)
      modes = Tycho.Metric.modes!(opts[:modes], who)
      shown = Lines.options!(opts, [window: 2_000, smoothing: 0], who)
      id = Keyword.get(opts, :id, :tycho_curves)
      widget = Kino.JS.Live.new(__MODULE__, Map.put(shown, :modes, modes))

      Tycho.listen(
        id,
        fn measurements, meta ->
          if Map.get(meta, :type) in [:start, :step, :epoch, :change, :done] do
            event = {Lines.measured(measurements), Lines.meta(meta), Lines.time(meta), self()}
            Kino.JS.Live.cast(widget, {:event, event})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         lines: Lines.new(opts.window, opts.modes),
         follow: Follow.new(),
         left: nil,
         opts: Map.take(opts, [:smoothing, :by])
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {payload, ctx} = Lines.connect(ctx, notes(ctx))
      {:ok, Map.merge(payload, ctx.assigns.opts), ctx}
    end

    @impl true
    def handle_cast({:event, {measurements, meta, at, pid}}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow) <> " Tycho.Kino.Compare shows several together."
          {:noreply, ctx |> assign(follow: follow, left: left) |> Lines.later(ctx.assigns.lines)}

        {:clear, follow} ->
          ctx = assign(ctx, follow: follow, left: nil)
          lines = ctx.assigns.lines |> Lines.clear() |> observe(measurements, meta, at)
          {:noreply, Lines.later(ctx, lines)}

        {_, follow} ->
          lines = observe(ctx.assigns.lines, measurements, meta, at)
          {:noreply, ctx |> assign(follow: follow) |> Lines.later(lines)}
      end
    end

    @impl true
    def handle_info(:tell, ctx), do: {:noreply, Lines.tell(ctx, notes(ctx))}
    def handle_info(_message, ctx), do: {:noreply, ctx}

    defp observe(lines, measurements, meta, at) do
      name = Lines.name(meta[:run])

      case meta.type do
        :start -> Lines.start(lines, name, meta, at)
        :step -> Lines.step(lines, name, measurements, meta, at)
        :epoch -> Lines.epoch(lines, name, measurements, meta, at)
        :change -> Lines.change(lines, name, meta, at)
        :done -> Lines.done(lines, name, meta)
      end
    end

    # Which training it shows, when it followed others before (a recording replayed), and
    # the one it leaves out.
    defp notes(ctx) do
      %{notes: Enum.filter([Follow.shown(ctx.assigns.follow), ctx.assigns.left], & &1)}
    end
  end
end
