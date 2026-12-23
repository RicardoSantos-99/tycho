if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Labels do
    @moduledoc """
    A model that gives several labels to a row, live: how well it tells each of them, all in one
    table, and one looked at up close (`Tycho.Labels`).

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Labels.new(model, x_val, y_val, labels: genres)

    `y_val` has a column of 0 and 1 for each label, and the model an output for each.

    * **In numbers**: the mean average precision, the F1 of all the answers together and the mean
      of the labels, the share of the answers that are right with what it would be by always
      giving the more common one, and the rows with every label right.
    * **What stands out**, in words: labels that are never answered, or told no better than by
      chance, far fewer labels than there are, a model that ends in a softmax (the findings of
      `Tycho.Labels`). They are also reported to `Tycho.Diagnosis`.
    * **The table**: for each label, how many rows have it, how well they come first, how many are
      found, how many of the answers are right, and its average precision by epoch. A click on a
      column sorts by it, and one on a label chooses it.
    * **The label chosen**: what each threshold would find and how much of it would be right, with
      the threshold in use and the one with the best F1; its average precision by epoch; and the
      rows where the model is most surely wrong, with their labels and what was answered.

    An epoch slider and ▶ replay the training. It needs the weights in the epoch events
    (the default of `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It
    follows one training at a time, and says which one it leaves out.

    Without the model, `Tycho.Kino.Labels.new(run: "films")` draws the predictions that the
    training sends (`Tycho.Predictions`).

    A click on a row picks it in the other widgets built on the same `x` (`Tycho.Selection`).

    Options:
      * `:labels`: their names;
      * `:threshold`: from which probability on a label is answered (default 0.5), or a list
        with one for each, such as `Tycho.Labels.thresholds/3` gives;
      * `:text`: what each row says (a title, the text itself), as a list with one for each row
        of `x`, or a function of a row;
      * `:samples`: how many rows of `x` to use, evenly spaced (by default 5000, and fewer with
        more than 40 labels, but 500 at least);
      * `:link`: as in `Tycho.Selection`;
      * `:run`: only follow this run; `:id`: listener id (default `:tycho_labels`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "labels.js"

    alias Tycho.{History, Labels, Text}
    alias Tycho.Kino.{Follow, Relay}

    @who "Tycho.Kino.Labels.new/4"
    @flush 200
    @cells 200_000
    # Points of the curve of each label, and rows listed for it.
    @points 40
    @listed 6

    @doc """
    The widget without the model or the data: it draws the predictions that a training sends
    by itself, from Python (`run.predictions`), with `predictions: true` in
    `Tycho.Axon.attach/2`, or with `Tycho.Predictions.emit/3`. Options: `:labels`,
    `:threshold`, `:text`, `:link`, `:run` and `:id`, as in `new/4`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        ~w(labels threshold text link run id)a,
        "Tycho.Kino.Labels.new/1"
      )

      Tycho.Kino.Sent.widget(__MODULE__, :labels, opts, :tycho_labels, true)
    end

    @doc """
    The labels that `model` gives to the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(opts, ~w(labels threshold text samples link run id)a, @who)
      id = Keyword.get(opts, :id, :tycho_labels)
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
      # The names and the thresholds, before the rows are left out.
      %{k: k} = Labels.setup!(y, Keyword.take(opts, [:labels, :threshold]), @who)
      outputs!(model, x, k)
      n = Tycho.Args.rows_of_data(x, opts[:samples])
      samples = opts[:samples] || max(500, min(5000, div(@cells, k)))
      {[xs, ys], indices} = Tycho.Args.sample([x, y], samples)
      setup = Labels.setup!(ys, Keyword.take(opts, [:labels, :threshold]), @who)
      link = Tycho.Selection.link(x, Keyword.take(opts, [:link]))
      text = opts[:text] |> Text.rows!(xs, indices, n, @who) |> Text.for_client()

      %{
        client: %{
          n: setup.n,
          rows: n,
          names: setup.names,
          there: setup.there,
          thresholds: setup.thresholds,
          text: text != nil,
          linked: link != nil,
          keep: History.budget(k * 3 * @points)
        },
        run: Tycho.Predict.run(model, indices),
        x: xs,
        setup: setup,
        indices: List.to_tuple(indices),
        text: text && List.to_tuple(text),
        id: Keyword.get(opts, :id, :tycho_labels),
        link: link
      }
    end

    # What a function gives is not known before it runs.
    defp outputs!(model, x, k) do
      shape = Code.ensure_loaded?(Axon) && is_struct(model, Axon)
      shape = shape && Tycho.Predict.output_shape(model, x)

      if is_tuple(shape) and shape |> Tuple.delete_at(0) != {k},
        do:
          raise(
            ArgumentError,
            "#{@who}: y has #{k} label#{if k == 1, do: "", else: "s"}, and the model's output " <>
              "has shape #{inspect(put_elem(shape, 0, :rows))}"
          )
    end

    @fresh [
      left: nil,
      ended: nil,
      seen: 0,
      last: nil,
      epochs: [],
      pending: [],
      shown: nil,
      error: nil
    ]

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       ctx
       |> assign(opts)
       |> assign(@fresh)
       |> assign(observe: opts.run, run: nil, follow: Follow.new(), scheduled: false)}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       Map.merge(a.client, %{
         epochs: Enum.reverse(a.epochs),
         last: a.shown,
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
          {:noreply, ctx |> assign(@fresh) |> assign(follow: follow) |> take(meta, params)}
      end
    end

    # The run ended: what is not out yet goes now.
    def handle_cast({:finish, ref}, ctx) do
      ctx = flush(ctx)
      Relay.finished(ref)
      {:noreply, ctx}
    end

    defp take(ctx, %{type: :epoch} = meta, params) when params != nil do
      a = ctx.assigns
      {probs, _} = read = params |> a.observe.(a.x) |> Labels.read(a.setup, @who)
      seen = Labels.tell(read, a.setup)

      epoch = %{
        # (One that is not numbered is the next.)
        epoch: meta[:epoch] || a.seen,
        metrics: Map.drop(seen, [:labels, :n, :softmax, :scores]),
        labels: for(l <- seen.labels, do: [l.said, l.found, l.average_precision, l.auc]),
        points: for(l <- seen.labels, do: pack(l.points))
      }

      ctx
      |> assign(
        seen: a.seen + 1,
        last: {probs, seen},
        epochs: History.push(a.epochs, epoch, a.client.keep),
        pending: [epoch | a.pending],
        error: nil,
        run: meta[:run]
      )
      |> schedule()
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        assign(ctx, error: message)
    end

    defp take(ctx, _meta, _params), do: ctx

    # {threshold, found, alarms}, as 32-bit floats in base 64.
    defp pack(points) do
      for(
        p <- Tycho.Threshold.thin(points, @points),
        v <- [p.threshold, p.found, p.alarms],
        into: <<>>,
        do: <<v::float-32-little>>
      )
      |> Base.encode64()
    end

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
      {probs, seen} = a.last
      suggested = Labels.suggest(probs, a.setup)
      findings = Labels.found(seen, suggested, a.setup)
      Labels.report(a.seen, hd(a.pending).epoch, fn -> findings end, a.run, a.id)
      shown = %{findings: findings, best: suggested, wrong: wrong(probs, a)}

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        last: shown,
        error: a.error
      })

      assign(ctx, pending: [], shown: shown)
    end

    # The rows by their place in the data that was given.
    defp wrong(probs, %{setup: setup} = a) do
      count = max(2, min(@listed, div(2000, setup.k)))

      row = fn r ->
        %{
          row: elem(a.indices, r.i),
          p: r.p,
          labels: r.labels,
          said: r.said,
          text: a.text && elem(a.text, r.i) |> Text.clip(300)
        }
      end

      for %{missed: missed, alarms: alarms} <- Labels.wrong(probs, setup, count),
          do: %{missed: Enum.map(missed, row), alarms: Enum.map(alarms, row)}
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
  end
end
