if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Search do
    @moduledoc """
    A hyperparameter search, live: every trial of `Tycho.Search.run/3` as a point,
    in 3D, as parallel coordinates or as one slice per hyperparameter.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Search.new()

    Render it before running the search. Each trial appears when it starts (hollow),
    moves as its epochs come in and fills in when it ends, colored by its rank: the best
    trials dark blue, the worst pale. Pruned trials fade, the best one gets a ring. The
    good region of the space shows up as a cluster of dark points.

      * **3D**: one hyperparameter per axis, chosen from the selectors (the metric can be
        an axis too). Log ranges get a log axis, choices one position each.
      * **Parallel coordinates**: one vertical axis per hyperparameter and one line per
        trial, for more than three hyperparameters; the dark lines show which ranges
        the good trials share.
      * **Slices**: the metric against each hyperparameter, side by side.

    Clicking a trial shows its configuration and its curve. Under the chart: the trials,
    best first, and how much each hyperparameter seems to matter
    (`Tycho.Search.importance/3`).

    Options:
      * `:search`: only follow the search with this `:id`;
      * `:id`: listener id (default `:tycho_search`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "search.js"

    alias Tycho.Search

    @flush 150

    def new(opts \\ []) do
      Tycho.Args.options!(opts, ~w(search id)a, "Tycho.Kino.Search.new/1")
      id = Keyword.get(opts, :id, :tycho_search)
      only = Keyword.get(opts, :search)
      widget = Kino.JS.Live.new(__MODULE__, %{})

      Tycho.listen(
        id,
        fn measurements, meta ->
          case meta do
            %{type: type, search: search}
            when type in [:search_start, :trial_start, :trial_done, :search_done] ->
              if only == nil or only == search,
                do: Kino.JS.Live.cast(widget, {type, measurements, meta})

            %{type: :epoch, run: run} when is_binary(run) ->
              Kino.JS.Live.cast(widget, {:epoch, measurements, meta})

            _ ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, [])
      )

      widget
    end

    @impl true
    def init(_opts, ctx) do
      {:ok, assign(ctx, empty_state())}
    end

    defp empty_state do
      %{
        search: nil,
        space: [],
        spec: [],
        metric: nil,
        label: nil,
        mode: :min,
        total: 0,
        trials: %{},
        best: nil,
        importance: %{},
        beyond_chance: [],
        done: false,
        dirty: MapSet.new(),
        scheduled: false
      }
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, snapshot(ctx.assigns), ctx}
    end

    @impl true
    def handle_cast({:search_start, _m, meta}, ctx) do
      ctx =
        ctx
        |> assign(empty_state())
        |> assign(
          search: meta.search,
          space: meta.space,
          spec: Map.get(meta, :spec, []),
          metric: meta.metric,
          label: if(meta.metric == "auto", do: nil, else: meta.metric),
          mode: meta.mode,
          total: meta.trials
        )

      broadcast_event(ctx, "reset", snapshot(ctx.assigns))
      {:noreply, ctx}
    end

    def handle_cast({_, _m, %{search: search}}, %{assigns: %{search: other}} = ctx)
        when search != other do
      {:noreply, ctx}
    end

    def handle_cast({:trial_start, _m, meta}, ctx) do
      trial = %{
        trial: meta.trial,
        run: meta.run,
        config: meta.config,
        status: :running,
        value: nil,
        epochs: 0,
        measured: [],
        history: []
      }

      {:noreply, ctx |> put_trial(trial) |> schedule()}
    end

    def handle_cast({:trial_done, _m, meta}, ctx) do
      old = Map.get(ctx.assigns.trials, meta.run, %{measured: []})

      trial =
        meta
        |> Map.take([:trial, :run, :config, :value, :status, :epochs, :error, :diverged])
        |> Map.put(:measured, old.measured)
        |> Map.put(:history, history(old.measured, ctx.assigns))

      # The trials may have declared which way the metric is better.
      ctx = ctx |> put_trial(trial) |> assign(mode: Map.get(meta, :mode, ctx.assigns.mode))
      {importance, standing} = importance(ctx.assigns)

      ctx =
        assign(ctx, best: best_run(ctx.assigns), importance: importance, beyond_chance: standing)

      {:noreply, schedule(ctx)}
    end

    def handle_cast({:search_done, _m, meta}, ctx) do
      ctx =
        assign(ctx,
          done: true,
          best: meta.best,
          importance: meta.importance,
          beyond_chance: Map.get(meta, :beyond_chance, [])
        )

      {:noreply, schedule(ctx)}
    end

    def handle_cast({:epoch, measurements, meta}, ctx) do
      case Map.get(ctx.assigns.trials, meta.run) do
        %{status: :running} = trial ->
          measured = trial.measured ++ [Map.take(measurements, Search.keys(metric(ctx.assigns)))]

          # Under :auto, the validation loss once any epoch reported one: from then on the
          # running trials are drawn by it, from the epochs that have it.
          label =
            if ctx.assigns.metric == "auto" and ctx.assigns.label != "validation_loss",
              do: Search.metric_name(:auto, Map.has_key?(measurements, "validation_loss")),
              else: ctx.assigns.label

          ctx = assign(ctx, label: label)
          history = history(measured, ctx.assigns)

          trial = %{
            trial
            | measured: measured,
              history: history,
              epochs: length(measured),
              value: best_of(history, ctx.assigns.mode)
          }

          {:noreply, ctx |> put_trial(trial) |> schedule()}

        _ ->
          {:noreply, ctx}
      end
    end

    @impl true
    def handle_info(:flush, ctx) do
      changed =
        for run <- ctx.assigns.dirty, t = ctx.assigns.trials[run], t != nil, do: client_trial(t)

      broadcast_event(ctx, "update", %{
        trials: changed,
        best: ctx.assigns.best,
        importance: ctx.assigns.importance,
        beyond_chance: ctx.assigns.beyond_chance,
        label: ctx.assigns.label,
        mode: ctx.assigns.mode,
        done: ctx.assigns.done
      })

      {:noreply, assign(ctx, dirty: MapSet.new(), scheduled: false)}
    end

    defp put_trial(ctx, trial) do
      assign(ctx,
        trials: Map.put(ctx.assigns.trials, trial.run, trial),
        dirty: MapSet.put(ctx.assigns.dirty, trial.run)
      )
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp metric(%{metric: "auto"}), do: :auto
    defp metric(%{metric: metric}), do: metric

    defp history(measured, assigns) do
      name = assigns.label || Search.metric_name(metric(assigns), false)
      measured |> Search.entries(name) |> Search.history()
    end

    defp best_of(history, mode) do
      case Enum.filter(history, &is_number/1) do
        [] -> nil
        values -> if mode == :min, do: Enum.min(values), else: Enum.max(values)
      end
    end

    defp best_run(assigns) do
      done = assigns.trials |> Map.values() |> Enum.filter(&(&1.status != :running))

      case Search.best(done, assigns.mode) do
        nil -> nil
        trial -> trial.run
      end
    end

    defp importance(%{spec: []}), do: {%{}, []}

    defp importance(assigns) do
      trials = assigns.trials |> Map.values() |> Enum.filter(&(&1.status != :running))

      {Search.importance(trials, assigns.spec, assigns.mode),
       Search.beyond_chance(trials, assigns.spec, assigns.mode)}
    end

    defp snapshot(a) do
      %{
        space: a.space,
        metric: a.metric,
        label: a.label,
        mode: a.mode,
        total: a.total,
        trials: a.trials |> Map.values() |> Enum.sort_by(& &1.trial) |> Enum.map(&client_trial/1),
        best: a.best,
        importance: a.importance,
        beyond_chance: a.beyond_chance,
        done: a.done
      }
    end

    defp client_trial(t) do
      %{
        trial: t.trial,
        run: t.run,
        config: Map.new(t.config, fn {k, v} -> {to_string(k), Search.label(v)} end),
        status: Atom.to_string(t.status),
        value: t.value,
        epochs: t.epochs,
        history: Enum.map(t.history, &round_value/1),
        error: Map.get(t, :error)
      }
    end

    defp round_value(v) when is_float(v), do: Float.round(v, 5)
    defp round_value(v), do: v
  end
end
