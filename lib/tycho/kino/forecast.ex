if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Forecast do
    @moduledoc """
    A model that predicts what comes next in a series, live: its error at each step ahead, its
    forecasts over the actual values, and whether it does better than an answer that needs no
    model (`Tycho.Forecast`).

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Forecast.new(model, x_val, y_val, times: times)

    Each row of `y_val` has the next values of the series (`{rows, steps}`, or `{rows}` for one
    step ahead), and the rows are in the order of time.

    * **In numbers**: the mean absolute error, the RMSE, the bias, and how much less error
      the model has than the best answer without one: the last value, the value of a season
      before (a day, a week: found by itself), or a forecast that you give (`:against`).
    * **What stands out**, in words: better or worse than that, at which steps ahead, inputs
      that have the answer, a model that repeats the last value, errors that lean to one side,
      drift with time or come back at the same hour (the findings of `Tycho.Forecast`). They are
      also reported to `Tycho.Diagnosis`.
    * **Error by step ahead**: of the model and of the answers without one. A click chooses the
      step of the next chart.
    * **Error by epoch**, with the answers without a model as lines to get below.
    * **Predicted and actual over time**, at the step ahead chosen. Dragging over a stretch
      zooms in, and a click chooses a forecast.
    * **One forecast**: the values known when it was made, what was predicted, what came and
      what the best answer without a model says.

    An epoch slider and ▶ replay the training. It needs the weights in the epoch events
    (the default of `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It
    follows one training at a time, and says which one it leaves out.

    Everything is measured on the rows followed (`:samples`, the last 4000 by default). The page
    draws the last ones, up to 10,000 values an epoch, and says how many.

    Options: `:past`, `:every`, `:season`, `:against`, `:times`, `:unit`, `:samples` and
    `:inverse`, as in `Tycho.Forecast`, and:
      * `:target`: a name for what is predicted (default `"target"`);
      * `:run`: only follow this run; `:id`: listener id (default `:tycho_forecast`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "forecast.js"

    alias Tycho.{Forecast, History}
    alias Tycho.Kino.{Follow, Relay}

    @flush 200
    # What the page has of each epoch, and of the past of the rows that it draws.
    @drawn 10_000
    @past 200_000

    @doc """
    The forecasts of `model` for the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        (Forecast.options() -- [:x]) ++ [:target, :run, :id],
        "Tycho.Kino.Forecast.new/4"
      )

      id = Keyword.get(opts, :id, :tycho_forecast)
      widget = Kino.JS.Live.new(__MODULE__, setup(model, x, y, opts))
      relay = Relay.start(widget)

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Relay.cast(relay, {:event, brief(meta), self(), nil})

            %{type: :epoch} ->
              message = {:event, brief(meta), self(), meta[:params]}
              Relay.cast(relay, message, {:epoch, meta[:run], self()})

            %{type: :done} ->
              Relay.cast(relay, {:event, brief(meta), self(), nil})
              Relay.finish(relay)

            _ ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @doc false
    def setup(model, x, y, opts) do
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Tycho.Predict.check_input!(model, x)
      setup = Forecast.setup!(x, y, opts)
      steps!(model, x, setup)

      %{
        client: client(setup, opts),
        run: Tycho.Predict.run(model, Enum.to_list(setup.first..(setup.first + setup.n - 1))),
        x: Nx.slice_along_axis(x, setup.first, setup.n, axis: 0),
        setup: setup,
        id: Keyword.get(opts, :id, :tycho_forecast)
      }
    end

    # What a function gives is not known before it runs.
    defp steps!(model, x, %{h: h}) do
      shape = Code.ensure_loaded?(Axon) && is_struct(model, Axon)
      shape = shape && Tycho.Predict.output_shape(model, x)

      if is_tuple(shape) and shape |> Tuple.delete_at(0) |> Tuple.product() != h,
        do:
          raise(
            ArgumentError,
            "y has #{h} step#{if h == 1, do: "", else: "s"} a row, and the model's output has " <>
              "shape #{inspect(put_elem(shape, 0, :rows))}"
          )
    end

    defp client(%{h: h, n: n} = setup, opts) do
      drawn = min(n, max(1, div(@drawn, h)))
      back = min(max(2 * h, setup.season || 0), max(1, div(@past, drawn)))
      tail = &Enum.drop(&1, n - drawn)

      past =
        for i <- (n - drawn)..(n - 1), do: for(k <- back..1//-1, do: setup.before.(i, k))

      %{
        n: n,
        drawn: drawn,
        steps: h,
        back: back,
        # The row of the data that the first one drawn is.
        first: setup.first + n - drawn,
        target: to_string(opts[:target] || "target"),
        unit: setup.unit,
        season: setup.season,
        along: setup |> Forecast.along() |> tail.(),
        clock: setup |> Forecast.clock() |> clock(tail),
        truth: setup.truth |> tail.() |> pack(h),
        past: pack(past, back),
        against:
          for a <- setup.against do
            %{name: a.name, mae: a.mae, by_step: a.by_step, rows: a.rows |> tail.() |> pack(h)}
          end,
        keep: History.budget(drawn * h)
      }
    end

    defp clock(nil, _tail), do: nil
    defp clock(clock, tail), do: Map.update!(clock, :at, tail)

    # Rows of `width` numbers, as 32-bit floats in base 64: what is not known is NaN.
    defp pack(rows, width) do
      for(
        row <- rows,
        v <- row || List.duplicate(nil, width),
        into: <<>>,
        do: if(is_number(v), do: <<v::float-32-little>>, else: <<0, 0, 192, 127>>)
      )
      |> Base.encode64()
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         client: opts.client,
         observe: opts.run,
         x: opts.x,
         setup: opts.setup,
         id: opts.id,
         run: nil,
         follow: Follow.new(),
         left: nil,
         ended: nil,
         seen: 0,
         last: nil,
         epochs: [],
         curve: [],
         pending: [],
         findings: [],
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       Map.merge(a.client, %{
         epochs: Enum.reverse(a.epochs),
         curve: Enum.reverse(a.curve),
         findings: a.findings,
         error: a.error,
         left: a.left,
         ended: a.ended
       }), ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, params}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", %{text: left})
          {:noreply, assign(ctx, follow: follow, left: left)}

        {:keep, follow} ->
          ctx = ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.seen == 0)
          {:noreply, take(ctx, meta, params)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})

          ctx =
            assign(ctx,
              follow: follow,
              left: nil,
              ended: nil,
              seen: 0,
              last: nil,
              epochs: [],
              curve: [],
              pending: [],
              findings: [],
              error: nil
            )

          {:noreply, take(ctx, meta, params)}
      end
    end

    # The run ended: what is not out yet goes now.
    def handle_cast({:finish, ref}, ctx) do
      ctx = flush(ctx)
      Relay.finished(ref)
      {:noreply, ctx}
    end

    defp take(ctx, %{type: :epoch} = meta, params) when params != nil do
      %{setup: setup, observe: observe, x: x, client: client} = ctx.assigns
      seen = params |> observe.(x) |> Forecast.observe(setup)
      drawn = seen.predictions |> Enum.drop(setup.n - client.drawn) |> pack(setup.h)

      epoch = %{
        # (One that is not numbered is the next.)
        epoch: meta[:epoch] || ctx.assigns.seen,
        metrics: Map.delete(seen.metrics, :bias_by_step),
        predictions: drawn
      }

      ctx =
        assign(ctx,
          seen: ctx.assigns.seen + 1,
          last: seen,
          epochs: History.push(ctx.assigns.epochs, epoch, client.keep),
          curve: [%{epoch: epoch.epoch, mae: seen.metrics.mae} | ctx.assigns.curve],
          pending: [epoch | ctx.assigns.pending],
          error: nil,
          run: meta[:run]
        )

      schedule(ctx)
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        assign(ctx, error: message)
    end

    defp take(ctx, _meta, _params), do: ctx

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    @impl true
    def handle_info(:flush, ctx), do: {:noreply, ctx |> flush() |> assign(scheduled: false)}
    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp flush(%{assigns: %{pending: []}} = ctx), do: ctx

    defp flush(ctx) do
      a = ctx.assigns
      findings = Forecast.findings(a.last, a.setup)
      Forecast.report(a.seen, hd(a.pending).epoch, fn -> findings end, a.run, a.id)

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        findings: findings,
        error: a.error
      })

      assign(ctx, pending: [], findings: findings)
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end
  end
end
