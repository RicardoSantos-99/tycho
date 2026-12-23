if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.WhatIf do
    @moduledoc """
    The experiments of `Tycho.WhatIf` on a fork, live: did the change help, or was it
    chance?

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        fork = Tycho.Fork.start(run: "base", build: build, data: train,
                                   attach: [model: model, loss: loss, validation: {x_val, y_val}])

        Tycho.Kino.WhatIf.new(fork,
          changes: [[learning_rate: 3.0e-4], [learning_rate: 3.0e-3]],
          model: model,
          examples: {x_val, y_val}
        )

    Pick a change, a horizon and a number of seeds, and **What if?** starts the
    experiment at the end of the current epoch of the base: the treatment branches with
    the change, the placebo branches without it. While they train, the chart shows the
    placebo as a gray band (how far chance alone takes the training from that point)
    and the treatment over it, with the training itself dashed; at the end, the verdict
    in words, the difference seed by seed with its interval, and, given a model and
    examples, the examples the change moved the same way in every pair of seeds, by
    class, against how many chance alone moves. Click one to pick it in
    the widgets linked to the same data (`Tycho.Selection`). **Continue with it**
    forks the base with the change, as `Tycho.Kino.Fork` shows.

    `new(run: "base")` follows instead the experiments that a training runs itself, from
    the events of their branches: a training in Python that calls `run.what_if` (see
    `guides/from_python.md`), or a recording replayed. The same view, without the
    examples (it keeps no weights). A training in Python given `train=` and `state=` in
    `run.start()` is asked from the widget too (`:changes`): it runs the branches at the
    end of its current epoch, while it waits, and **Continue with it** has the training
    itself go on with the change. Options `:run` (required), `:changes`, `:epochs`,
    `:seeds`, `:metric`, `:mode`, `:id`. A process of `Tycho.WhatIf.follow/1` can be given in
    place of a fork, too.

    Options:
      * `:changes`: the changes offered (keyword lists or maps); experiments asked from
        code (`Tycho.WhatIf.ask/3`) are shown too;
      * `:model` (an Axon model, or `fn params, x -> output end`), `:examples`
        (`{x, y}`), `:classes`: for the examples that changed;
      * `:metric`: the metric compared (default the validation loss, or the loss), and
        `:mode`: `:min` or `:max`, which way it is better (default what the run's
        `modes:` or the metric's name say);
      * `:epochs`, `:seeds`: the horizon and the pairs picked first (default 2 and 3);
      * `:link`: see `Tycho.Selection`.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "what_if.js"

    alias Tycho.WhatIf

    @poll 500

    def new(source, opts \\ [])

    def new(opts, []) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        ~w(run changes epochs seeds metric mode id)a,
        "Tycho.Kino.WhatIf.new/1"
      )

      run = opts[:run] || raise ArgumentError, "Tycho.Kino.WhatIf.new/1 needs run:"

      # Started by the widget's own process, and linked to it: gone with it.
      follow = [run: run, id: Keyword.get(opts, :id, {__MODULE__, to_string(run)})]
      followed({:follow, follow}, Keyword.drop(opts, [:run, :id]))
    end

    def new(source, opts) when is_pid(source) do
      if Tycho.WhatIf.Follower.follower?(source),
        do: followed(source, opts),
        else: forked(source, opts)
    end

    defp followed(follower, opts) do
      Tycho.Args.options!(
        opts,
        ~w(changes epochs seeds metric mode)a,
        "Tycho.Kino.WhatIf.new/2 (a followed run)"
      )

      changes = Enum.map(changes!(Keyword.get(opts, :changes, [])), &WhatIf.change!/1)

      Kino.JS.Live.new(__MODULE__, %{
        fork: follower,
        source: "events",
        changes: changes,
        labels: Enum.map(changes, &Tycho.WhatIf.Follower.label/1),
        model: nil,
        x: nil,
        y: nil,
        classes: nil,
        metric: opts[:metric] && to_string(opts[:metric]),
        mode: Tycho.Metric.mode!(opts[:mode], "Tycho.Kino.WhatIf.new/2"),
        epochs: epochs!(Keyword.get(opts, :epochs, 2)),
        seeds: seeds!(Keyword.get(opts, :seeds, 3)),
        link: nil
      })
    end

    defp epochs!(n) when is_integer(n) and n > 0, do: n

    defp epochs!(other),
      do: raise(ArgumentError, "epochs: must be a positive integer, got: #{inspect(other)}")

    defp seeds!(n) when is_integer(n) and n >= 2, do: n

    defp seeds!(other),
      do:
        raise(
          ArgumentError,
          "seeds: must be a number of pairs (2 or more), got: #{inspect(other)}"
        )

    defp forked(fork, opts) do
      Tycho.Args.options!(
        opts,
        ~w(changes model examples classes metric mode epochs seeds link)a,
        "Tycho.Kino.WhatIf.new/2"
      )

      changes = Enum.map(changes!(Keyword.get(opts, :changes, [])), &Tycho.Fork.variant!/1)

      for c <- changes,
          Map.drop(c, [:name, :seed]) == %{},
          do: raise(ArgumentError, "Tycho.Kino.WhatIf.new/2: changes: an empty change")

      Tycho.Fork.check!(fork, changes, "Tycho.Kino.WhatIf.new/2: changes:")

      epochs = epochs!(Keyword.get(opts, :epochs, 2))
      seeds = seeds!(Keyword.get(opts, :seeds, 3))

      {x, y} =
        case Keyword.get(opts, :examples) do
          nil -> {nil, nil}
          {x, y} -> {x, y}
          other -> raise ArgumentError, "examples: must be {x, y}, got: #{inspect(other)}"
        end

      if x != nil and opts[:model] == nil,
        do: raise(ArgumentError, "Tycho.Kino.WhatIf.new/2: examples: needs model:")

      Kino.JS.Live.new(__MODULE__, %{
        fork: fork,
        source: "fork",
        changes: changes,
        labels: Enum.map(changes, &Tycho.Fork.change_label/1),
        model: opts[:model],
        x: x,
        y: y,
        classes: opts[:classes] && Enum.map(opts[:classes], &to_string/1),
        metric: opts[:metric] && to_string(opts[:metric]),
        mode: Tycho.Metric.mode!(opts[:mode], "Tycho.Kino.WhatIf.new/2"),
        epochs: epochs,
        seeds: seeds,
        link: x && Tycho.Selection.link(x, Keyword.take(opts, [:link]))
      })
    end

    defp ask(fork, change, epochs, seeds),
      do: safely(fn -> WhatIf.ask(fork, change, epochs: epochs, seeds: seeds) end)

    defp continue(fork, id), do: safely(fn -> WhatIf.continue(fork, id) end)

    # A click that arrives after the fork process is gone, for a branch that has ended in
    # between, or for a training that has ended, does nothing.
    defp safely(fun) do
      fun.()
    rescue
      ArgumentError -> :ok
    catch
      :exit, _ -> :ok
    end

    @impl true
    def init(%{fork: {:follow, follow}} = opts, ctx) do
      follower = Tycho.WhatIf.follow(follow)
      Process.link(follower)
      init(%{opts | fork: follower}, ctx)
    end

    def init(opts, ctx) do
      Process.send_after(self(), :poll, @poll)
      state = %{last: nil, examples: %{}, computing: nil, results: %{}}
      {:ok, assign(ctx, Map.merge(opts, state))}
    end

    @impl true
    def handle_connect(ctx) do
      case ctx.assigns.last do
        %{alive: false} = last ->
          {:ok, last, ctx}

        _ ->
          {payload, results} = payload(ctx.assigns)
          {:ok, payload, assign(ctx, last: payload, results: results)}
      end
    end

    @impl true
    def handle_info(:poll, ctx) do
      ctx = maybe_examples(ctx)
      {payload, results} = payload(ctx.assigns)
      ctx = assign(ctx, results: results)

      # Once the fork process is gone, the widget keeps what it last showed.
      payload =
        if payload.alive, do: payload, else: %{(ctx.assigns.last || payload) | alive: false}

      if payload.alive, do: Process.send_after(self(), :poll, @poll)

      if payload != ctx.assigns.last do
        broadcast_event(ctx, "update", payload)
        {:noreply, assign(ctx, last: payload)}
      else
        {:noreply, ctx}
      end
    end

    def handle_info({:examples, id, result}, %{assigns: %{computing: {ref, id}}} = ctx) do
      Process.demonitor(ref, [:flush])
      examples = Map.put(ctx.assigns.examples, id, result)
      {:noreply, assign(ctx, examples: examples, computing: nil)}
    end

    def handle_info({:DOWN, ref, :process, _, _}, %{assigns: %{computing: {ref, id}}} = ctx) do
      examples = Map.put(ctx.assigns.examples, id, :failed)
      {:noreply, assign(ctx, examples: examples, computing: nil)}
    end

    def handle_info(_, ctx), do: {:noreply, ctx}

    @impl true
    def handle_event("ask", %{"change" => i, "epochs" => epochs, "seeds" => seeds}, ctx) do
      case Enum.at(ctx.assigns.changes, i) do
        nil ->
          :ok

        change ->
          ask(ctx.assigns.fork, change, epochs, seeds)
      end

      {:noreply, ctx}
    end

    def handle_event("continue", %{"id" => id}, ctx) do
      continue(ctx.assigns.fork, id)
      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    # The examples of an experiment that ended, computed once, away from the widget.
    defp maybe_examples(%{assigns: %{x: nil}} = ctx), do: ctx
    defp maybe_examples(%{assigns: %{computing: {_, _}}} = ctx), do: ctx

    defp maybe_examples(ctx) do
      a = ctx.assigns

      done =
        case safely_call(fn -> WhatIf.experiments(a.fork) end) do
          nil -> []
          es -> for e <- es, e.status == :done, not Map.has_key?(a.examples, e.id), do: e.id
        end

      case done do
        [] ->
          ctx

        [id | _] ->
          me = self()

          {_, ref} =
            spawn_monitor(fn ->
              ex = WhatIf.examples(a.fork, id, a.model, a.x, a.y, classes: a.classes, limit: 24)
              send(me, {:examples, id, ex})
            end)

          assign(ctx, computing: {ref, id})
      end
    end

    defp changes!(changes) when is_list(changes), do: changes

    defp changes!(other),
      do:
        raise(
          ArgumentError,
          "changes: must be a list of changes, as [[learning_rate: 3.0e-4]], got: #{inspect(other)}"
        )

    defp safely_call(fun) do
      fun.()
    catch
      :exit, _ -> nil
    end

    @doc false
    # The payload, and the results of the experiments that ended (they no longer change:
    # computed once).
    def payload(a) do
      fork = a.fork

      data =
        safely_call(fn ->
          {GenServer.call(fork, :branches), GenServer.call(fork, :experiments)}
        end)

      case data do
        nil ->
          payload = %{
            alive: false,
            source: a.source,
            askable: false,
            base: nil,
            experiments: [],
            changes: a.labels,
            defaults: defaults(a),
            examples: a.x != nil
          }

          {payload, a.results}

        {branches, experiments} ->
          base = hd(branches)
          # A training followed is asked from here only if it branches itself.
          askable = a.source == "fork" or Map.get(base, :branchable, false)

          results =
            for e <- experiments, into: %{} do
              key = result_key(e)
              r = a.results[key] || WhatIf.analyze(e, branches, metric: a.metric, mode: a.mode)
              {key, r}
            end

          payload = %{
            alive: true,
            source: a.source,
            askable: askable,
            base: %{name: base.name, status: to_string(base.status), epoch: base.epoch},
            changes: if(askable, do: a.labels, else: []),
            defaults: defaults(a),
            examples: a.x != nil,
            experiments:
              for e <- experiments do
                results[result_key(e)]
                |> encode(Map.get(a.examples, e.id), a.computing)
                # Whether the training went on with it changes after it ended.
                |> Map.put(:adopted, Map.get(e, :adopted, false))
              end
          }

          {payload, for({k, %{status: :done} = r} <- results, into: %{}, do: {k, r})}
      end
    end

    defp defaults(a), do: %{epochs: a.epochs, seeds: a.seeds}

    # An experiment asked of a training followed, by its ref: its number may change.
    defp result_key(%{asked: ref}) when is_binary(ref), do: ref
    defp result_key(e), do: e.id

    defp encode(r, examples, computing) do
      %{
        id: r.id,
        label: r.label,
        from: r.from,
        epoch: r.epoch,
        epochs: r.epochs,
        seeds: r.seeds,
        metric: r.metric,
        lower: r.lower_is_better,
        status: to_string(r.status),
        error: r.error,
        verdict: to_string(r.verdict),
        text: r.text,
        warnings: r.warnings,
        origin: r.origin,
        reached: r.reached,
        unreported: r.reported != [] and r.metric not in r.reported,
        n: r.n,
        diff: r.diff,
        interval: r.interval && Tuple.to_list(r.interval),
        wins: r.wins,
        spread: r.spread,
        curve: r.curve,
        pairs: pairs(r),
        examples: examples(examples, computing, r.id)
      }
    end

    # The value of each seed at the epoch compared, treatment and placebo.
    defp pairs(%{reached: nil}), do: []

    defp pairs(r) do
      case Enum.find(r.curve, &(&1.epoch == r.reached)) do
        nil ->
          []

        point ->
          by = Enum.group_by(point.seeds, fn [s, _, _] -> s end)

          for s <- r.seeds, vs = by[s], vs != nil do
            t = Enum.find_value(vs, fn [_, role, v] -> if role == :treatment, do: v end)
            p = Enum.find_value(vs, fn [_, role, v] -> if role == :placebo, do: v end)
            %{seed: s, treatment: t, placebo: p}
          end
      end
    end

    defp examples(:failed, _, _), do: %{state: "failed"}
    defp examples(nil, {_, id}, id), do: %{state: "computing"}
    defp examples(nil, _, _), do: nil

    defp examples(ex, _, _) do
      %{
        state: "done",
        kind: to_string(ex.kind),
        n: ex.n,
        improved: ex.improved,
        worsened: ex.worsened,
        expected: ex.expected,
        p: ex.p,
        swaps: ex.swaps,
        as_many: ex.as_many,
        rows: ex.rows,
        by_class: ex.by_class,
        text: ex.text
      }
    end
  end
end
