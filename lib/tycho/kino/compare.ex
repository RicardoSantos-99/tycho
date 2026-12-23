if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Compare do
    @moduledoc """
    Compares trainings: the curves of every run overlaid, one color per run, and a table of
    where each one is and how good it got.

        Tycho.Kino.Compare.new(metrics: ["loss", "accuracy"])

        loop |> Tycho.Axon.attach(run: "adam 0.01", hyperparams: [lr: 0.01])

    When epoch events carry `validation_<metric>` (see the `:validation` option of
    `Tycho.Axon.attach/2`), the validation curve of each run is drawn dashed on the same
    chart, in the run's color, a ring on its best epoch, and the table gets its last and best
    values (`val <metric>` columns).

    The last and the best of the table are of the epochs: of a metric reported by step too,
    what the epoch gave at its end. The loss of a step is that of a few rows, and the lowest of
    many steps is lower the smaller the batches are, whichever run learned more. A run in its
    first epoch shows, in gray, what its last step gave, which is not compared with the
    others. When no run gives the metric by epoch, the columns are the last and the
    **lowest step** (or highest), and none is in bold.

    The controls are over the charts: the axis (by **step**, by **epoch**, or by the
    **time** since each run started, pauses included), the **smoothing** of what is drawn by
    step (the raw curve shows faintly behind) and a **log scale**. By epoch is the fair one
    between runs whose batches differ in size, and by time between models that differ in cost.
    Drag over a chart to zoom, in every chart; a double click shows all again. A learning
    rate changed while a run trained, a fork, and the alerts of `Tycho.Health` that the
    metrics alone tell are marked over the charts, in the color of the run.

    The table has a column for each hyperparameter that differs between the runs, and says
    under it those that do not. A click on a column sorts by it, one on a run picks it out
    of the others in the charts, and its box takes it away. The best of each column is in
    bold, when something says which way the metric is better.

    A run that reports only at the end of its epochs (a `Tycho.Loop` that does not call
    `step/2`) has no steps to be drawn at: by step it is drawn at its epochs, counted from 1,
    and the axis says so. A metric that the steps of a run do not have is drawn at the step
    of the epoch's end.

    Listens to **every** run (that is the point of the widget). Each one is identified by
    the `run:` given to `Tycho.Axon.attach/2`. Trained again under the same name, a run
    replaces what it had; one that goes on from an epoch keeps what came before it; two
    trainings at once under the same name (or none) get a line each, the second as
    `"a (2)"`.
    Each run keeps its color in every chart, in the order the runs came (the eight of the
    other panels, then the same eight lighter: sixteen). For runs already recorded,
    `Tycho.Kino.Runs` lists them to pick and compare.

    Options:
      * `:metrics`: which metrics to plot, one chart each (default `["loss", "accuracy"]`);
      * `:by`: the axis it opens with, `:step`, `:epoch` or `:time` (default: by step, or by
        epoch when every run reports only at their end);
      * `:smoothing`: the smoothing it opens with, an exponential moving average as in
        TensorBoard, from 0 (none) to 0.99 (default 0.6);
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

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "compare.js"

    alias Tycho.Kino.Lines

    @who "Tycho.Kino.Compare.new/1"

    @doc "Creates the widget and registers its listener."
    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(metrics by smoothing window runs id modes)a, @who)
      modes = Tycho.Metric.modes!(opts[:modes], @who)
      id = Keyword.get(opts, :id, :tycho_compare)
      metrics = metrics!(Keyword.get(opts, :metrics, ["loss", "accuracy"]))
      shown = Lines.options!(opts, [window: 5_000, smoothing: 0.6], @who)
      only = runs!(opts[:runs])
      widget = Kino.JS.Live.new(__MODULE__, Map.merge(shown, %{modes: modes, metrics: metrics}))

      Tycho.listen(
        id,
        fn measurements, meta ->
          name = Lines.name(Map.get(meta, :run))

          if Map.get(meta, :type) in [:start, :step, :epoch, :change, :done] and
               (only == nil or MapSet.member?(only, name)) do
            event = {Lines.measured(measurements), Lines.meta(meta), Lines.time(meta), self()}
            Kino.JS.Live.cast(widget, {:event, name, event})
          end

          :ok
        end,
        Tycho.Kino.Assets.listening(widget, [])
      )

      widget
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         lines: Lines.new(opts.window, opts.modes, opts.metrics),
         # The line each training process holds, to tell apart two at once under one name.
         claims: %{},
         watched: MapSet.new(),
         opts: Map.take(opts, [:smoothing, :by, :metrics])
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {payload, ctx} = Lines.connect(ctx, %{})
      {:ok, Map.merge(payload, ctx.assigns.opts), ctx}
    end

    @impl true
    def handle_cast({:event, name, {measurements, meta, at, pid}}, ctx) do
      ctx = watch(ctx, pid)
      %{lines: lines, claims: claims} = ctx.assigns

      {claims, lines} =
        case meta.type do
          type when type in [:start, :step, :epoch] ->
            {line, claims} = claim(claims, pid, name, type == :start)

            {claims,
             case type do
               :start -> Lines.start(lines, line, meta, at)
               :step -> Lines.step(lines, line, measurements, meta, at)
               :epoch -> Lines.epoch(lines, line, measurements, meta, at)
             end}

          # These may come from another process: they claim no line.
          :change ->
            {claims, Lines.change(lines, Map.get(claims, {pid, name}, name), meta, at)}

          :done ->
            line = Map.get(claims, {pid, name}, name)
            {release(claims, pid, name), Lines.done(lines, line, meta)}
        end

      {:noreply, ctx |> assign(claims: claims) |> Lines.later(lines)}
    end

    @impl true
    def handle_info(:tell, ctx), do: {:noreply, Lines.tell(ctx, %{})}

    # A node out of reach may be training still.
    def handle_info({:DOWN, _, :process, pid, reason}, ctx) when reason != :noconnection do
      claims = Map.reject(ctx.assigns.claims, fn {{p, _}, _} -> p == pid end)
      {:noreply, assign(ctx, claims: claims, watched: MapSet.delete(ctx.assigns.watched, pid))}
    end

    def handle_info(_message, ctx), do: {:noreply, ctx}

    # A training cut short never says that it ended: its process does, after all it sent.
    defp watch(ctx, pid) do
      if MapSet.member?(ctx.assigns.watched, pid) do
        ctx
      else
        Process.monitor(pid)
        assign(ctx, watched: MapSet.put(ctx.assigns.watched, pid))
      end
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

    # The line of a training: its name, or, while another process trains under that name,
    # the name and a number ("a (2)"), so that two trainings at once are not drawn as one.
    # A process holds its line until its run ends; a new start takes one afresh.
    defp claim(claims, pid, name, start?) do
      claims = if start?, do: Map.delete(claims, {pid, name}), else: claims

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

    defp release(claims, pid, name), do: Map.delete(claims, {pid, name})
  end
end
