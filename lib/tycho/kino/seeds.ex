if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Seeds do
    @moduledoc """
    A comparison over seeds (`Tycho.Seeds`), drawn: is the difference between two
    configurations real, or luck of the seed?

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Seeds.new()
        Tycho.Seeds.run(configs, fun, seeds: 20)

    Render it before running the comparison and it fills in as the runs finish; give it
    a result (of `Tycho.Seeds.run/3` or `Tycho.Seeds.from_runs/2`) to draw one
    already done: `Tycho.Kino.Seeds.new(result)`.

      * **The verdict**, in words, for each configuration against the baseline: who is
        better, in how many seeds and by how much (an interval), or that the difference
        is within the seeds' noise; the runs that diverged; the time each one takes.
      * **Curves**: each configuration's mean over the seeds with a band of one standard
        deviation, and every seed's curve, faint.
      * **Final values**: one dot per seed, the box from the first to the third
        quartile with the median, the mean with its confidence interval.
      * **Seed by seed**, when the seeds are shared: the gain of each seed, sorted, with
        the interval of the mean gain. A gain everywhere is a real difference; gains of
        both signs around zero are noise.
      * The table of each configuration (mean, standard deviation, interval, median,
        best and worst seed, time per run) and of each comparison (wins, losses, mean
        gain, sign test, share of pairs of runs won, time ratio).

    Clicking a seed (a dot, a bar) picks it out in every chart.

    Options:
      * `:seeds`: only follow the comparison with this `:id`;
      * `:id`: listener id (default `:tycho_seeds`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "seeds.js"

    alias Tycho.Seeds

    @flush 150

    def new(opts \\ [])

    def new(%{runs: runs, groups: groups} = result) do
      Kino.JS.Live.new(__MODULE__, %{
        state:
          Map.merge(empty_state(), %{
            configs: Enum.map(groups, & &1.name),
            seed_list: runs |> Enum.map(& &1.seed) |> Enum.uniq() |> Enum.sort(),
            total: length(runs),
            metric: result.metric,
            label: result.metric,
            mode: result.mode,
            value: result.value,
            baseline: result.baseline,
            confidence: result.confidence,
            resamples: Map.get(result, :resamples, 2000),
            runs: Map.new(runs, &{&1.run || "#{&1.config} seed #{&1.seed}", &1}),
            done: true
          })
      })
    end

    def new(opts) when is_list(opts) do
      Tycho.Args.options!(opts, ~w(seeds id)a, "Tycho.Kino.Seeds.new/1")
      id = Keyword.get(opts, :id, :tycho_seeds)
      only = Keyword.get(opts, :seeds)
      widget = Kino.JS.Live.new(__MODULE__, %{state: empty_state()})

      Tycho.listen(
        id,
        fn measurements, meta ->
          case meta do
            %{type: type, seeds: group}
            when type in [:seeds_start, :seed_start, :seed_done, :seeds_done] ->
              if only == nil or only == group,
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

    defp empty_state do
      %{
        group: nil,
        configs: [],
        seed_list: [],
        total: 0,
        metric: "auto",
        label: nil,
        mode: :min,
        value: :last,
        baseline: nil,
        confidence: 0.95,
        resamples: 2000,
        runs: %{},
        done: false,
        scheduled: false
      }
    end

    @impl true
    def init(%{state: state}, ctx), do: {:ok, assign(ctx, state)}

    @impl true
    def handle_connect(ctx), do: {:ok, payload(ctx.assigns), ctx}

    @impl true
    def handle_cast({:seeds_start, _m, meta}, ctx) do
      ctx =
        ctx
        |> assign(empty_state())
        |> assign(
          group: meta.seeds,
          configs: meta.configs,
          seed_list: meta.seed_list,
          total: meta.total,
          metric: meta.metric,
          label: if(meta.metric == "auto", do: nil, else: meta.metric),
          mode: meta.mode,
          value: meta.value,
          baseline: Map.get(meta, :baseline),
          confidence: Map.get(meta, :confidence, 0.95),
          resamples: Map.get(meta, :resamples, 2000)
        )

      broadcast_event(ctx, "update", payload(ctx.assigns))
      {:noreply, ctx}
    end

    def handle_cast({_, _m, %{seeds: group}}, %{assigns: %{group: other}} = ctx)
        when group != other do
      {:noreply, ctx}
    end

    def handle_cast({:seed_start, _m, meta}, ctx) do
      run = %{
        config: meta.config,
        seed: meta.seed,
        run: meta.run,
        status: :running,
        value: nil,
        epochs: 0,
        history: [],
        measured: [],
        seconds: nil
      }

      {:noreply, ctx |> put_run(run) |> schedule()}
    end

    def handle_cast({:seed_done, _m, meta}, ctx) do
      old = Map.get(ctx.assigns.runs, meta.run, %{measured: []})

      run =
        meta
        |> Map.take([:config, :seed, :run, :value, :status, :epochs, :seconds, :error, :metric])
        |> Map.put(:measured, old.measured)

      # The runs may have declared which way the metric is better.
      ctx = assign(ctx, mode: Map.get(meta, :mode, ctx.assigns.mode))
      {:noreply, ctx |> put_run(run) |> schedule()}
    end

    def handle_cast({:seeds_done, _m, _meta}, ctx) do
      {:noreply, ctx |> assign(done: true) |> schedule()}
    end

    def handle_cast({:epoch, measurements, meta}, ctx) do
      case Map.get(ctx.assigns.runs, meta.run) do
        %{status: :running} = run ->
          keys =
            if ctx.assigns.metric == "auto",
              do: ["validation_loss", "loss"],
              else: [ctx.assigns.metric]

          measured = run.measured ++ [Map.take(measurements, keys)]
          run = %{run | measured: measured, epochs: length(measured)}
          {:noreply, ctx |> put_run(run) |> schedule()}

        _ ->
          {:noreply, ctx}
      end
    end

    @impl true
    def handle_info(:flush, ctx) do
      broadcast_event(ctx, "update", payload(ctx.assigns))
      {:noreply, assign(ctx, scheduled: false)}
    end

    defp put_run(ctx, run), do: assign(ctx, runs: Map.put(ctx.assigns.runs, run.run, run))

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    # The statistics over the runs that finished; the curves over every run so far.
    defp payload(a) do
      metric = a.label || label(a)

      # One metric for every epoch: the validation loss if any run reported one (as
      # Tycho.Seeds takes it), never the training loss of the epochs without it.
      runs =
        a.runs
        |> Map.values()
        |> Enum.sort_by(&{&1.seed, index(a.configs, &1.config)})
        |> Enum.map(&history(&1, metric))

      finished = Enum.reject(runs, &(&1.status == :running))

      summary =
        if a.configs != [] do
          Seeds.summarize(finished,
            metric: metric,
            mode: a.mode,
            value: a.value,
            confidence: a.confidence,
            resamples: a.resamples,
            baseline: a.baseline,
            configs: a.configs
          )
        end

      by_config = Enum.group_by(runs, & &1.config)

      %{
        metric: metric,
        mode: a.mode,
        value: a.value,
        confidence: a.confidence,
        configs: a.configs,
        seeds: a.seed_list,
        total: a.total,
        done: a.done,
        baseline: summary && summary.baseline,
        scale: (summary && summary.scale) || 1,
        runs: Enum.map(runs, &client_run/1),
        groups:
          for g <- (summary && summary.groups) || [] do
            g
            |> Map.put(:ci, pair(g.ci))
            |> Map.put(:curve, Seeds.curve(Map.get(by_config, g.name, [])))
          end,
        comparisons:
          for c <- (summary && summary.comparisons) || [] do
            Map.put(c, :ci, pair(c.ci))
          end
      }
    end

    # A result drawn as it is has its histories; runs followed have what they measured.
    defp history(%{measured: measured} = r, metric),
      do: Map.put(r, :history, Enum.map(measured, &finite(&1[metric])))

    defp history(r, _metric), do: r

    defp label(%{metric: "auto", runs: runs}) do
      validation? = fn r ->
        Enum.any?(Map.get(r, :measured, []), &Map.has_key?(&1, "validation_loss"))
      end

      if Enum.any?(Map.values(runs), validation?), do: "validation_loss", else: "loss"
    end

    defp label(%{metric: metric}), do: metric

    defp finite(v) when is_number(v), do: v * 1.0
    defp finite(_), do: nil

    defp index(list, x), do: Enum.find_index(list, &(&1 == x)) || 0

    defp pair({lo, hi}), do: [lo, hi]
    defp pair(nil), do: nil

    defp client_run(r) do
      %{
        config: r.config,
        seed: r.seed,
        run: r.run,
        status: r.status,
        value: r.value,
        seconds: r.seconds,
        error: Map.get(r, :error),
        history: Enum.map(Map.get(r, :history, []), &round_value/1)
      }
    end

    defp round_value(v) when is_float(v), do: Float.round(v, 6)
    defp round_value(v), do: v
  end
end
