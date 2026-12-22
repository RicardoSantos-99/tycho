if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Threshold do
    @moduledoc """
    From which probability on to answer yes, live: how many of a class each threshold finds
    and how many false alarms come with them (`Tycho.Threshold`).

        Tycho.Kino.Threshold.new(model, x_val, y_val,
          classes: ["normal", "fraud"],
          cost: {100, 5}
        )

    * **The chart**: for each threshold, the share of the class it finds and the share of its
      answers that are right. Drag the line, or click, to move the threshold; the dashed one
      is 0.5, the model as it is.
    * **Choose by**: hand, the cost of each mistake, the share found, the share right, or the
      share of the examples flagged. With the cost, the band is where the best threshold may
      be, as far as these examples tell.
    * **In words** what the threshold does, against the model as it is, and how much more than
      a false alarm a miss has to cost for it to be the right one; and the four counts.
    * **Average precision by epoch**: how well the model puts the class first, whatever the
      threshold. With a rare class the accuracy hardly moves, and this does.

    An epoch slider goes back in time. It needs the weights in the epoch events (the default of
    `Tycho.Axon.attach/2`). It follows one training at a time, and says which one it leaves out.

    It is for two classes, or for one class against all the others (`class:`).

    Options:
      * `:cost`, `:recall`, `:precision` or `:flagged`: what to choose the threshold by at
        first, as in `Tycho.Threshold.choose/3`; by hand without any;
      * `:class`: which class is the question, by its index or its name (with two classes, 1
        by default);
      * `:classes`: class names;
      * `:samples`: how many rows of `x` to use, evenly spaced. By default 2000, or more when
        the class is rare: as many as it takes to have 300 of it;
      * `:run`: only follow this run; `:id`: listener id (default `:tycho_threshold`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "threshold.js"

    alias Tycho.Kino.Follow
    alias Tycho.Threshold

    @who "Tycho.Kino.Threshold.new/4"
    @goals ~w(cost recall precision flagged)a
    @samples 2000
    @enough 300
    @points 250

    @doc """
    The widget without the model or the data: it draws the predictions that a training sends
    by itself, from Python (`run.predictions`) or with `Tycho.Predictions.emit/3`. Options: those
    of `new/4`, but `:samples` (how many rows are sent is said there: of a rare class, more of
    them).
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(opts, ~w(class classes run id)a ++ @goals, "Tycho.Kino.Threshold.new/1")
      goal!(opts)

      Tycho.Kino.Sent.widget(__MODULE__, :classification, opts, :tycho_threshold, false)
    end

    @doc """
    The predictions of `model` for the rows of `x`, with the weights of each epoch: see the
    moduledoc.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(opts, ~w(class classes samples run id)a ++ @goals, @who)

      widget = Kino.JS.Live.new(__MODULE__, setup(model, x, y, opts))
      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_threshold),
        fn _measurements, meta ->
          case meta do
            %{type: type} when type in [:start, :done] ->
              Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

            %{type: :epoch, params: params} ->
              message = {:event, brief(meta), self(), params}
              Tycho.Kino.Relay.cast(relay, message, {:epoch, meta[:run], self()})

            _ ->
              :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp goal!(opts) do
      case Keyword.take(opts, @goals) do
        [] -> nil
        given -> Threshold.goal!(given, @who)
      end
    end

    @doc false
    def setup(model, x, y, opts) do
      goal = goal!(opts)

      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Tycho.Predict.check_input!(model, x)
      Tycho.Predict.one_answer!(model, x, @who)
      labels = Tycho.Examples.labels!(y, "Tycho.Kino.Threshold")
      outputs = Tycho.Predict.outputs(model, x)
      Tycho.Predict.check_classes!(labels, outputs, "Tycho.Kino.Threshold")
      class = Threshold.class!(opts[:class], opts[:classes], classes(outputs, labels))
      hits = Enum.map(labels, &if(&1 == class, do: 1, else: 0))
      of = Enum.sum(hits)
      n = length(hits)
      name = Threshold.name(opts[:classes], class)

      if of in [0, n],
        do:
          raise(
            ArgumentError,
            "#{@who}: a threshold needs examples of the class and of the others: " <>
              "#{of} of the #{n} are of #{name}"
          )

      {[x, y], indices} =
        Tycho.Args.sample([x, y], Keyword.get(opts, :samples, enough(n, min(of, n - of))))

      labels = Tycho.Examples.labels!(y, "Tycho.Kino.Threshold")
      positives = Enum.count(labels, &(&1 == class))
      count = length(labels)
      max_history = Tycho.History.budget(count + 3 * @points)

      %{
        client: %{
          n: count,
          rows: Tycho.Args.rows_of_data(x, opts[:samples]) |> max(n),
          positives: positives,
          class: name,
          # What Tycho.Threshold.at/4 has to be told, when it is not class 1 of two.
          index: if({class, classes(outputs, labels)} != {1, 2}, do: class),
          others: others(opts[:classes], class, classes(outputs, labels)),
          goal: goal && [elem(goal, 0), values(elem(goal, 1))],
          max_history: max_history
        },
        goal: goal,
        predict: Tycho.Predict.read(model, indices),
        x: x,
        labels: labels,
        opts: [class: class, classes: opts[:classes]],
        max_history: max_history
      }
    end

    # One column is that of the second of two classes.
    defp classes(1, _labels), do: 2
    defp classes(nil, labels), do: max(Enum.max(labels) + 1, 2)
    defp classes(k, _labels), do: k

    defp others(names, class, 2), do: Threshold.name(names, 1 - class)
    defp others(_names, _class, _k), do: nil

    defp enough(n, rarest), do: min(n, max(@samples, ceil(@enough * n / rarest)))

    defp values({miss, alarm}), do: [miss, alarm]
    defp values(share), do: [share]

    @impl true
    def init(opts, ctx) do
      {:ok,
       ctx
       |> assign(opts)
       |> assign(history: [], key: 0, error: nil, follow: Follow.new(), left: nil, ended: nil)}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns
      epochs = a.history |> Enum.reverse() |> Enum.map(& &1.view)

      {:ok, Map.merge(a.client, %{epochs: epochs, error: a.error, left: a.left, ended: a.ended}),
       ctx}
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
          ctx = ctx |> assign(follow: follow) |> Follow.ended(meta, ctx.assigns.history == [])
          {:noreply, epoch(ctx, meta, params)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})
          ctx = assign(ctx, follow: follow, left: nil, history: [], error: nil, ended: nil)
          {:noreply, epoch(ctx, meta, params)}
      end
    end

    defp epoch(ctx, %{type: :epoch, epoch: epoch}, params) when params != nil do
      a = ctx.assigns
      {probs, order, score?} = a.predict.(params, a.x)
      rows = Threshold.rows!(probs, a.labels, [order: order] ++ a.opts)

      if rows.positives in [0, rows.n],
        do:
          raise(
            ArgumentError,
            "#{rows.positives} of the #{rows.n} examples used are of #{rows.class}: samples: takes more"
          )

      curve = Threshold.curve_of(rows)
      {weights, spread} = fit = Threshold.fit_of(rows)

      view = %{
        key: a.key,
        epoch: epoch,
        scores: if(score?, do: Tycho.Predict.score_says()),
        auc: curve.auc,
        average_precision: curve.average_precision,
        current: point(curve.current),
        points: curve.points |> Threshold.thin(@points) |> Enum.map(&point/1),
        curve: [Tuple.to_list(weights), Tuple.to_list(spread)],
        chosen: a.goal && chosen(Threshold.choose_from(rows, curve, a.goal, fit))
      }

      broadcast_event(ctx, "epoch", %{view: view})
      snap = %{view: view, key: a.key, rows: packed(rows)}

      ctx
      |> update(:history, &Tycho.History.push(&1, snap, a.max_history))
      |> assign(key: a.key + 1, error: nil)
    rescue
      e ->
        message = Exception.message(e)
        broadcast_event(ctx, "error", %{message: message})
        assign(ctx, error: message)
    end

    defp epoch(ctx, _meta, _params), do: ctx

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    @impl true
    def handle_event("choose", %{"key" => key, "goal" => name, "values" => values}, ctx) do
      snap = Enum.find(ctx.assigns.history, &(&1.key == key))

      if snap do
        answer =
          try do
            goal = goal!(name, values)
            rows = unpacked(snap.rows, ctx.assigns)
            %{chosen: chosen(Threshold.choose_from(rows, Threshold.curve_of(rows), goal))}
          rescue
            e in ArgumentError -> %{chosen: nil, message: Exception.message(e)}
          end

        answer = Map.merge(answer, %{key: key, goal: name, values: values})
        send_event(ctx, ctx.origin, "chosen", answer)
      end

      {:noreply, ctx}
    end

    defp goal!("cost", [miss, alarm]), do: Threshold.goal!([cost: {miss, alarm}], "the cost")

    defp goal!(name, [share]) do
      goal = Enum.find(@goals, &(Atom.to_string(&1) == name))
      Threshold.goal!([{goal, share}], "the choice")
    end

    # The probabilities of an epoch, four bytes each: what each is of does not change.
    defp packed(rows) do
      %{
        values: for(v <- rows.values, into: <<>>, do: <<v::float-32-native>>),
        answers: rows.answers && :erlang.list_to_binary(rows.answers)
      }
    end

    defp unpacked(%{values: values, answers: answers}, a) do
      Threshold.sized(%{
        values: for(<<v::float-32-native <- values>>, do: v),
        hits: Enum.map(a.labels, &if(&1 == a.opts[:class], do: 1, else: 0)),
        answers: answers && :erlang.binary_to_list(answers),
        class: a.client.class
      })
    end

    defp point(p), do: [p.threshold, p.found, p.alarms]

    defp chosen(nil), do: nil

    defp chosen(c) do
      %{
        point: point(c),
        by: c[:by],
        range: c[:threshold_range] && Tuple.to_list(c.threshold_range),
        cost: c[:cost],
        current_cost: c.current[:cost]
      }
    end
  end
end
