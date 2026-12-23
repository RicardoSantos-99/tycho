if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Regression do
    @moduledoc """
    A regression, live: how far the predictions are from the target, epoch by epoch
    (`Tycho.Regression`).

        Tycho.Kino.Regression.new(model, x_val, y_val, features: names, target: "price")

    * **Predicted × actual**: one dot per example, the diagonal where they would be
      equal. Dots above it are predicted too high.
    * **Residuals × prediction**: the error against the prediction, with its mean in
      bins. A curve or a funnel is structure the model missed.
    * **Residuals × a feature** (chosen from a list): the same against an input.
    * **Histogram of the residuals**, with a normal curve of the same spread: long tails
      and a shifted center show here.
    * **Metrics** at the epoch (R², RMSE, MAE, bias, largest error) and RMSE by epoch.
    * **R² by output**, when the model gives several numbers a row (the next 24 hours, say):
      the other charts are of one of them (`:output`, the first when it is not given), and this
      one tells how well each is predicted.
    * **What stands out**, in words: too much or too little on average, errors that follow
      the prediction or a feature, a few examples that hold most of the error (the findings
      of `Tycho.Regression`). They are also reported to `Tycho.Diagnosis`.
    * **Largest errors** and **errors that grew** across the epochs, as lists; clicking
      one shows its prediction over the epochs and its inputs, and picks it out in
      every chart.

    An epoch slider and ▶ replay the training. It needs the weights in the epoch events
    (the default of `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It
    follows one training at a time, and says which one it leaves out.

    Options: `:samples`, `:output`, `:inverse` (see `Tycho.Regression`), and:
      * `:features`: names for the input columns;
      * `:categories`: what the numbers of a column stand for, by its name
        (`%{"season" => ["winter", "spring"]}`): shown for each example. The errors
        are looked at by category, and the chart of the residuals leaves the column out;
      * `:text`: what each row of `x` says (a list with a string or a list of tokens per row,
        or a function of a row), shown for each example, with the number of words as the
        feature of the residual chart;
      * `:target`: a name for the target (default `"target"`);
      * `:link`: see `Tycho.Selection`: an example clicked here is picked in the
        other widgets on the same data, and one picked there is picked here;
      * `:run`: only follow this run; `:id`: listener id (default
        `:tycho_regression`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "regression.js"

    alias Tycho.{Regression, Text}
    alias Tycho.Kino.Follow

    @flush 200
    @max_features 24

    @doc """
    The widget without the model or the data: it draws the predictions that a training sends
    by itself, from Python (`run.predictions`) or with `Tycho.Predictions.emit/3`. Options:
    `:inverse`, `:features`, `:categories`, `:text`, `:target`, `:run` and `:id`, as in `new/4`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        ~w(inverse features categories text target run id)a,
        "Tycho.Kino.Regression.new/1"
      )

      Tycho.Kino.Sent.widget(__MODULE__, :regression, opts, :tycho_regression, true)
    end

    @doc """
    The predictions of `model` for the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(samples output inverse features categories text target link run id)a,
        "Tycho.Kino.Regression.new/4"
      )

      id = Keyword.get(opts, :id, :tycho_regression)
      widget = Kino.JS.Live.new(__MODULE__, setup(model, x, y, opts))
      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

            %{type: :epoch, params: params} ->
              message = {:event, brief(meta), self(), params}
              Tycho.Kino.Relay.cast(relay, message, {:epoch, meta[:run], self()})

            %{type: :done} ->
              Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})
              Tycho.Kino.Relay.finish(relay)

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
      id = Keyword.get(opts, :id, :tycho_regression)
      link = Tycho.Selection.link(Tycho.Args.tensor!(x, "x"), Keyword.take(opts, [:link]))
      {xs, setup} = Regression.prepare!(model, x, y, named(opts, Tycho.Args.tensor!(x, "x")))
      %{targets: targets, indices: indices} = setup
      n = x |> Tycho.Args.tensor!("x") |> Tycho.Args.rows_of_data(opts[:samples])
      text = Text.rows!(opts[:text], xs, indices, n, "Tycho.Kino.Regression.new/4")

      client = %{
        n: length(targets),
        indices: indices,
        targets: Enum.map(targets, &round_sig/1),
        target: to_string(Keyword.get(opts, :target, "target")),
        output: setup.several && Map.take(setup.several, [:index, :of]),
        features: if(text, do: ["words"], else: features(xs, opts[:features])),
        inputs: if(text, do: [Enum.map(text, &words/1)], else: inputs(xs, opts)),
        texts: Text.for_client(text),
        linked: link != nil
      }

      %{
        client: client,
        observe: Regression.observer(model, setup, opts, indices),
        x: xs,
        setup: setup,
        id: id,
        link: link
      }
    end

    defp words(entry), do: entry |> Text.words() |> Text.count()

    defp width(x), do: x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()

    # A name per column, as the widget shows them, when some are given.
    defp named(opts, x) do
      if names = opts[:features] do
        named = for i <- 0..(width(x) - 1)//1, do: Enum.at(names, i) || "x#{i + 1}"
        Keyword.put(opts, :features, named)
      else
        opts
      end
    end

    defp features(x, names) do
      for i <- 0..(min(width(x), @max_features) - 1)//1 do
        if names && Enum.at(names, i), do: to_string(Enum.at(names, i)), else: "x#{i + 1}"
      end
    end

    defp inputs(x, opts) do
      names = opts[:features] && Tycho.Args.features(opts[:features], x)
      categories = Tycho.Args.categories!(opts[:categories], names)
      n = Nx.axis_size(x, 0)
      k = min(width(x), @max_features)
      flat = x |> Nx.reshape({n, :auto}) |> Nx.as_type(:f32)

      for j <- 0..(k - 1)//1,
          do:
            flat[[.., j]]
            |> Nx.to_flat_list()
            |> Enum.map(&(categories |> Tycho.Args.category(j, &1) |> round_sig()))
    end

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         observe: opts.observe,
         x: opts.x,
         setup: opts.setup,
         id: opts.id,
         run: nil,
         follow: Follow.new(),
         left: nil,
         ended: nil,
         link: opts.link,
         observations: [],
         pending: [],
         analysis: nil,
         scheduled: false,
         error: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       Map.merge(a.client, %{
         epochs: a.observations |> Enum.reverse() |> Enum.map(&epoch/1),
         analysis: a.analysis,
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
          ctx =
            ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.observations == [])

          {:noreply, take(ctx, meta, params)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})

          ctx =
            assign(ctx,
              follow: follow,
              left: nil,
              ended: nil,
              observations: [],
              pending: [],
              analysis: nil,
              error: nil
            )

          {:noreply, take(ctx, meta, params)}
      end
    end

    # The run ended: what is not out yet goes now.
    def handle_cast({:finish, ref}, ctx) do
      ctx = flush(ctx)
      Tycho.Kino.Relay.finished(ref)
      {:noreply, ctx}
    end

    defp take(ctx, %{type: :epoch} = meta, params) when params != nil do
      {epoch, run} = {meta[:epoch], meta[:run]}
      obs = params |> ctx.assigns.observe.(ctx.assigns.x) |> Map.put(:epoch, epoch)

      ctx =
        assign(ctx,
          observations: [obs | ctx.assigns.observations],
          pending: [obs | ctx.assigns.pending],
          error: nil,
          run: run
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

    def handle_info({:tycho_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp flush(%{assigns: %{pending: []}} = ctx), do: ctx

    defp flush(ctx) do
      a = ctx.assigns
      observations = Enum.reverse(a.observations)
      analysis = analysis(observations, a.setup)
      Regression.report(observations, fn -> analysis.findings end, a.run, a.id)

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: a.pending |> Enum.reverse() |> Enum.map(&epoch/1),
        analysis: analysis,
        error: ctx.assigns.error
      })

      assign(ctx, pending: [], analysis: analysis)
    end

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp epoch(obs) do
      %{
        epoch: obs.epoch,
        predictions: Enum.map(obs.predictions, &round_sig/1),
        metrics: obs.metrics
      }
    end

    defp analysis(observations, %{targets: targets, indices: indices} = setup) do
      result = Regression.analyze(observations, targets, indices, setup: setup)
      position = indices |> Enum.with_index() |> Map.new()

      by_index = Map.new(result.examples, &{&1.index, &1})

      describe = fn index ->
        e = by_index[index]

        %{
          i: position[index],
          row: index,
          best_error: round_sig(e.best_error),
          best_epoch: e.best_epoch,
          growth: round_sig(e.growth)
        }
      end

      %{
        worst: Enum.map(result.worst, describe),
        growing: Enum.map(result.growing, describe),
        growing_count: result.growing_count,
        findings: result.findings
      }
    end

    defp round_sig(v) when is_float(v) and v != 0.0 do
      digits = 5 - (v |> abs() |> :math.log10() |> floor())
      if digits > 0, do: Float.round(v, min(digits, 15)), else: v |> round() |> Kernel.*(1.0)
    end

    defp round_sig(v), do: v
  end
end
