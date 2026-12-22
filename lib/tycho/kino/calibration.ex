if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Calibration do
    @moduledoc """
    Calibration, live: whether the classifier's confidence matches how often it is right,
    epoch by epoch (`Tycho.Calibration`).

        Tycho.Kino.Calibration.new(model, x_val, y_val, classes: ["cat", "dog"])

    * **Reliability diagram**: the predictions grouped by confidence; each bar is the
      share right in its group, the diagonal where it would equal the confidence. Red
      between a bar and the diagonal: overconfident there; blue: underconfident.
    * **Confidence of the predictions**: how many fall in each group, right and wrong.
      A calibrated model can still be useless if every prediction sits at 50%.
    * **Confidence and accuracy by epoch**: the space between the two lines is the gap.
    * **ECE and NLL by epoch**, with what temperature scaling would bring them to
      (dashed).
    * **Metrics** at the epoch, the **temperature** that would fix it, and the
      **findings** in words.

    A selector switches from the confidence of the predicted class ("top label") to the
    probability of one class (for a binary classifier, class 1 is the usual diagram).
    An epoch slider and ▶ replay the training. It needs the weights in the epoch events
    (the default of `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It
    follows one training at a time, and says which one it leaves out. Its findings go to
    `Tycho.Diagnosis` too.

    Options: `:samples`, `:bins` (see `Tycho.Calibration`), and:
      * `:classes`: class names;
      * `:class`: open on the probability of this class (an index) instead of the
        predicted class's confidence: `class: 1` for the usual diagram of a binary
        classifier;
      * `:run`: only follow this run; `:id`: listener id (default
        `:tycho_calibration`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "calibration.js"

    alias Tycho.Calibration
    alias Tycho.Kino.Follow

    @flush 200
    @max_classes 20

    @doc """
    The widget without the model or the data: it draws the predictions that a training sends
    by itself, from Python (`run.predictions`) or with `Tycho.Predictions.emit/3`. Options:
    `:bins`, `:classes`, `:class`, `:run` and `:id`, as in `new/4`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(opts, ~w(bins classes class run id)a, "Tycho.Kino.Calibration.new/1")
      Tycho.Kino.Sent.widget(__MODULE__, :classification, opts, :tycho_calibration, true)
    end

    @doc """
    The predictions of `model` for the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(samples bins classes class run id)a,
        "Tycho.Kino.Calibration.new/4"
      )

      id = Keyword.get(opts, :id, :tycho_calibration)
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
      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      {xs, labels, indices, few} =
        Calibration.prepare!(model, x, y, opts, "Tycho.Kino.Calibration")

      id = Keyword.get(opts, :id, :tycho_calibration)
      names = opts[:classes]
      class = opts[:class]

      %{
        client: %{
          n: length(labels),
          bins: Keyword.get(opts, :bins, 15),
          class: class,
          classes: if(names, do: Enum.map(names, &to_string/1))
        },
        predict: Tycho.Predict.read(model, indices),
        id: id,
        x: xs,
        labels: labels,
        few: few,
        opts: Keyword.take(opts, [:bins, :classes])
      }
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         client: opts.client,
         predict: opts.predict,
         id: opts.id,
         run: nil,
         follow: Follow.new(),
         left: nil,
         ended: nil,
         x: opts.x,
         labels: opts.labels,
         few: opts.few,
         opts: opts.opts,
         observations: [],
         epochs: [],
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
          ctx = ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.epochs == [])
          {:noreply, epoch(ctx, meta, params)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})

          ctx =
            assign(ctx,
              follow: follow,
              left: nil,
              ended: nil,
              observations: [],
              epochs: [],
              pending: [],
              findings: [],
              error: nil
            )

          {:noreply, epoch(ctx, meta, params)}
      end
    end

    # The run ended: what is not out yet goes now.
    def handle_cast({:finish, ref}, ctx) do
      ctx = flush(ctx)
      Tycho.Kino.Relay.finished(ref)
      {:noreply, ctx}
    end

    defp epoch(ctx, %{type: :epoch} = meta, params) when params != nil do
      {epoch, run} = {meta[:epoch], meta[:run]}
      a = ctx.assigns
      {probs, _order, score?} = a.predict.(params, a.x)
      probs = Nx.backend_copy(probs, Nx.BinaryBackend)

      obs =
        probs
        |> Calibration.observe(a.labels, a.opts)
        |> Map.merge(%{epoch: epoch, few: a.few, score?: score?})

      view = view(obs, probs, a)

      ctx =
        assign(ctx,
          observations: [Map.drop(obs, [:bins, :classes, :findings]) | a.observations],
          epochs: [view | a.epochs],
          pending: [view | a.pending],
          run: run,
          error: nil
        )

      schedule(ctx)
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        assign(ctx, error: message)
    end

    defp epoch(ctx, _meta, _params), do: ctx

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    @impl true
    def handle_info(:flush, ctx), do: {:noreply, ctx |> flush() |> assign(scheduled: false)}

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp flush(%{assigns: %{pending: []}} = ctx), do: ctx

    defp flush(ctx) do
      a = ctx.assigns
      findings = a.observations |> Enum.reverse() |> Calibration.analyze() |> Map.get(:findings)

      Tycho.Diagnosis.report(:calibration, findings,
        run: a.run,
        epoch: hd(a.observations).epoch,
        key: a.id
      )

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        findings: findings,
        error: ctx.assigns.error
      })

      assign(ctx, pending: [], findings: findings)
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    # What the browser draws of an epoch: the metrics, and the bins as
    # [count, right, mean confidence] (top label, then each class).
    defp view(obs, probs, a) do
      k = Nx.axis_size(probs, 1)

      by_class =
        if k <= @max_classes,
          do: probs |> Calibration.class_bins(a.labels, a.client.bins) |> Enum.map(&compact/1)

      %{
        epoch: obs.epoch,
        metrics: Map.take(obs, [:accuracy, :confidence, :gap, :ece, :mce, :nll, :brier]),
        temperature: obs.temperature,
        top: compact(obs.bins),
        by_class: by_class,
        class_ece: obs.classes
      }
    end

    defp compact(bins), do: Enum.map(bins, &[&1.count, &1.right, &1.confidence])
  end
end
