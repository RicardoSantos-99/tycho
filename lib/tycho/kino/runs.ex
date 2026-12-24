if Code.ensure_loaded?(Kino) do
  defmodule Tycho.Kino.Runs do
    @moduledoc """
    The runs recorded in a folder, as a table to sort and filter.

        Tycho.Kino.Runs.new("runs")

    * Pick runs with their checkboxes to overlay their curves (any metric, by epoch) and
      see where their hyperparameters differ.
    * Click a run for everything about it: status, duration, the model's size, the
      data's fingerprint, backend, versions, git commit, artifacts. Its note and tags can
      be edited there (saved to its file with `Tycho.Runs.annotate/2`).
    * **Open** a run to see it in the widgets its events allow, below the table: the
      curves always, the Diagnosis, Health, Histograms (with weights), GradientFlow (with gradients),
      Performance (with timing), Generations, the graph (with the model's topology). The
      run is replayed into them under the name `"<run> · <session>"`, so they do not mix
      with a training that is going on.
    * **Compare** opens the picked runs in `Tycho.Kino.Compare`.
    * **Refresh** lists the folder again (new runs, or the end of a running one).

    A run is `running` while its recorder is open here. A training that raised does not say so:
    when nothing was written for over a minute, the table says when it last was.

    `paths` and the filters are those of `Tycho.Runs.list/2`. Options: `:metric` (the
    metric drawn first; default the validation loss, or the loss), `:id`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "runs.js"

    alias Tycho.{Run, Runs}

    @filters ~w(status tag name hyperparams where)a

    def new(paths, opts \\ []) do
      Tycho.Args.options!(opts, @filters ++ [:metric, :id], "Tycho.Kino.Runs.new/2")
      {filters, opts} = Keyword.split(opts, @filters)
      # Fails here, in the cell, on a path that does not exist.
      Runs.list(paths, filters)
      frame = Kino.Frame.new(placeholder: false)

      table =
        Kino.JS.Live.new(__MODULE__, %{
          paths: paths,
          filters: filters,
          frame: frame,
          metric: opts[:metric] && to_string(opts[:metric]),
          id: Keyword.get(opts, :id, :tycho_runs)
        })

      Kino.Layout.grid([table, frame], columns: 1)
    end

    @impl true
    def init(opts, ctx) do
      {:ok, assign(ctx, opts: opts, runs: Runs.list(opts.paths, opts.filters))}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, payload(ctx), ctx}
    end

    defp payload(ctx) do
      %{
        runs: Enum.map(ctx.assigns.runs, &to_payload/1),
        metric: ctx.assigns.opts.metric,
        differences: differences(ctx.assigns.runs)
      }
    end

    @impl true
    def handle_event("refresh", _, ctx) do
      ctx = assign(ctx, runs: Runs.list(ctx.assigns.opts.paths, ctx.assigns.opts.filters))
      broadcast_event(ctx, "runs", payload(ctx))
      {:noreply, ctx}
    end

    def handle_event("annotate", %{"key" => key} = params, ctx) do
      case find(ctx, key) do
        nil ->
          {:noreply, ctx}

        run ->
          tags =
            params
            |> Map.get("tags", "")
            |> String.split(",", trim: true)
            |> Enum.map(&String.trim/1)
            |> Enum.reject(&(&1 == ""))

          note = params |> Map.get("note", "") |> String.trim()
          updated = Runs.annotate(run, note: if(note == "", do: nil, else: note), tags: tags)
          runs = Enum.map(ctx.assigns.runs, &if(&1.key == key, do: updated, else: &1))
          ctx = assign(ctx, runs: runs)
          broadcast_event(ctx, "runs", payload(ctx))
          {:noreply, ctx}
      end
    end

    def handle_event("open", %{"key" => key}, ctx) do
      if run = find(ctx, key), do: open(run, ctx.assigns.opts)
      {:noreply, ctx}
    end

    def handle_event("compare", %{"keys" => keys}, ctx) do
      runs = Enum.filter(ctx.assigns.runs, &(&1.key in keys))
      if runs != [], do: compare(runs, ctx.assigns.opts)
      {:noreply, ctx}
    end

    defp find(ctx, key), do: Enum.find(ctx.assigns.runs, &(&1.key == key))

    @doc false
    defdelegate analyses(run), to: Run

    @doc false
    def replay_name(%Run{name: name, session: session}),
      do: "#{name || "run"} · #{String.slice(to_string(session), 0, 6)}"

    defp open(run, opts) do
      as = replay_name(run)
      id = fn kind -> {opts.id, kind} end
      model = Tycho.Run.model(run)

      widgets =
        for kind <- analyses(run) do
          case kind do
            :curves -> Tycho.Kino.Curves.new(run: as, id: id.(:curves))
            :diagnosis -> Tycho.Kino.Diagnosis.new(run: as, id: id.(:diagnosis))
            :health -> Tycho.Kino.Health.new(run: as, id: id.(:health))
            :histograms -> Tycho.Kino.Histograms.new(model, run: as, id: id.(:histograms))
            :gradient_flow -> Tycho.Kino.GradientFlow.new(model, run: as, id: id.(:gradient_flow))
            :performance -> Tycho.Kino.Performance.new(run: as, id: id.(:performance))
            :samples -> Tycho.Kino.Samples.new(run: as, id: id.(:samples))
            :confusion -> Tycho.Kino.Confusion.new(run: as, id: id.(:confusion))
            :threshold -> Tycho.Kino.Threshold.new(run: as, id: id.(:threshold))
            :calibration -> Tycho.Kino.Calibration.new(run: as, id: id.(:calibration))
            :regression -> Tycho.Kino.Regression.new(run: as, id: id.(:regression))
            :labels -> Tycho.Kino.Labels.new(run: as, id: id.(:labels))
            :anomaly -> Tycho.Kino.Anomaly.new(run: as, id: id.(:anomaly))
            :slices -> Tycho.Kino.Slices.new(run: as, id: id.(:slices))
            :examples -> Tycho.Kino.Examples.new(run: as, id: id.(:examples))
            :generations -> Tycho.Kino.Generations.new(run: as, id: id.(:generations))
            :graph -> Tycho.Kino.Graph.new(model, run: as, id: id.(:graph))
          end
        end

      title = Kino.Markdown.new("### #{as}\n#{describe(run)}")
      Kino.Frame.render(opts.frame, Kino.Layout.grid([title | widgets], columns: 1))
      # The widgets are listening already: replay without blocking the table.
      Task.start(fn -> Runs.replay(run, as: as) end)
    end

    defp compare(runs, opts) do
      names = Enum.map(runs, &replay_name/1)

      # The training metrics the runs have (Compare draws the validation ones with them).
      metrics =
        runs
        |> Enum.flat_map(&Map.keys(&1.metrics))
        |> Enum.reject(&String.starts_with?(&1, "validation_"))
        |> Enum.uniq()
        |> Enum.sort_by(&{&1 != "loss", &1})
        |> Enum.take(3)

      widget =
        Tycho.Kino.Compare.new(
          id: {opts.id, :compare},
          runs: names,
          metrics: if(metrics == [], do: ["loss"], else: metrics)
        )

      Kino.Frame.render(
        opts.frame,
        Kino.Layout.grid([Kino.Markdown.new("### Compare"), widget], columns: 1)
      )

      Task.start(fn -> for run <- runs, do: Runs.replay(run, as: replay_name(run)) end)
    end

    defp describe(run) do
      [
        run.status && "**#{run.status}**",
        run.epochs && "#{run.epochs} epochs",
        run.started_at && Calendar.strftime(run.started_at, "%Y-%m-%d %H:%M"),
        run.path && "`#{Path.basename(run.path)}`"
      ]
      |> Enum.filter(& &1)
      |> Enum.join(" · ")
    end

    defp differences(runs) do
      runs |> Runs.differences() |> Map.keys()
    end

    # A training that raised in a cell that is still there says nothing: its recorder waits,
    # and it goes on as running. When it last wrote says how likely that is.
    defp to_payload(%{status: :running} = run),
      do: Map.put(Run.to_json(run), :written_at, written_at(run.path))

    defp to_payload(run), do: Run.to_json(run)

    defp written_at(path) do
      with {:ok, %{mtime: at}} <- File.stat(path, time: :posix),
           do: at |> DateTime.from_unix!() |> DateTime.to_iso8601(),
           else: (_ -> nil)
    end
  end
end
