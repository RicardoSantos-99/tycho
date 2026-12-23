if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Anomaly do
    @moduledoc """
    A model that copies its input (an autoencoder), live: which rows it copies badly, from which
    error on a row is flagged, and what in a row does not fit (`Tycho.Anomaly`).

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Anomaly.new(model, x_val, features: names)
        Tycho.Kino.Anomaly.new(model, x_val, features: names, anomalies: fraud_val)

    The error of a row is the mean of the squared differences between its values and their
    copies. `x_val` has rows of columns, a series (`{rows, steps, features}`) or images.

    * **In numbers**: the error, how much of what varies is copied, and what the threshold does.
      With `anomalies:`, how well they come first, next to the distance of each row from the
      mean, which needs no model.
    * **What stands out**, in words: anomalies that do not come first, a distance from the mean
      that does as well, rows that make no sense copied as well as the real ones, an error that
      is of one column (the findings of `Tycho.Anomaly`). They are also reported to
      `Tycho.Diagnosis`.
    * **The errors**: how many rows have each, the normal ones and the anomalies apart. Drag the
      threshold, or move it with the arrow keys, to see what it would flag.
    * **By epoch**: how well the anomalies come first or, without `anomalies:`, the error.
    * **The columns**: which are copied and which are not, how much of the error is of each, and
      how much higher it is in the anomalies.
    * **The rows copied worst**, and the anomalies copied best. A click on one shows the values
      that do not fit, each with its copy; of a series, the feature over the steps; of an image,
      the picture, its copy and where they differ.

    An epoch slider and ▶ replay the training. It needs the weights in the epoch events (the
    default of `Tycho.Axon.attach/2`); a new run (`:start` event) starts over. It follows one
    training at a time, and says which one it leaves out.

    Without the model, `Tycho.Kino.Anomaly.new(run: "payments")` draws what the training sends of
    its copies (`Tycho.Predictions`).

    A click on a row picks it in the other widgets built on the same `x` (`Tycho.Selection`).

    Options:
      * `:anomalies`, `:features`, `:image`, `:threshold`, and `recall:`, `precision:`,
        `flagged:` or `cost: {miss, alarm}`: as in `Tycho.Anomaly.measure/3`;
      * `:samples`: how many rows of `x` to use, evenly spaced (by default 2000, and with
        `anomalies:` as many as it takes to have 300 of them, or all of the rows);
      * `:link`: as in `Tycho.Selection`;
      * `:run`: only follow this run; `:id`: listener id (default `:tycho_anomaly`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Sent
    use Tycho.Kino.Assets, "anomaly.js"

    alias Tycho.{Anomaly, History}
    alias Tycho.Kino.{Follow, Relay}

    @who "Tycho.Kino.Anomaly.new/3"
    @options ~w(anomalies features image threshold recall precision flagged cost)a
    @flush 200
    @samples 2000
    @enough 300
    # Of the chart of the errors, and of what each threshold does.
    @bins 48
    @points 160
    # Columns listed, and steps of a series drawn.
    @columns 100
    @steps 200

    @doc """
    The widget without the model or the data: it draws what a training sends of its copies, from
    Python (`run.copies`), with `predictions:` in `Tycho.Axon.attach/2`, or with
    `Tycho.Predictions.emit/3`. The training says which rows are anomalies. Options: `:features`,
    `:image`, `:threshold` or a goal, `:link`, `:run` and `:id`, as in `new/3`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        (@options -- [:anomalies]) ++ ~w(link run id)a,
        "Tycho.Kino.Anomaly.new/1"
      )

      Tycho.Kino.Sent.widget(__MODULE__, :copies, opts, :tycho_anomaly, true)
    end

    @doc """
    The rows of `x` copied by `model`, with the weights of each epoch: see the moduledoc.
    """
    def new(model, x, opts \\ []) do
      Tycho.Args.options!(opts, @options ++ ~w(samples link run id)a, @who)
      id = Keyword.get(opts, :id, :tycho_anomaly)
      widget = Kino.JS.Live.new(__MODULE__, setup(model, x, opts))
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
    def setup(model, x, opts) do
      x = Tycho.Args.tensor!(x, "x")
      Tycho.Predict.check_input!(model, x)
      copies!(model, x)
      given = Keyword.take(opts, @options)
      # What was given, before the rows are left out.
      %{n: n, there: there} = whole = Anomaly.setup!(x, given, @who)
      hits = whole.hits && Nx.tensor(whole.hits)
      samples = Keyword.get(opts, :samples, enough(n, there))
      {[xs, hits], indices} = Tycho.Args.sample([x, hits], samples)

      setup =
        if length(indices) == n,
          do: whole,
          else: Anomaly.setup!(xs, Keyword.replace(given, :anomalies, hits), @who)

      # (The shuffled rows are asked about only where a row has columns.)
      shuffled = if setup.kind == :columns and setup.k > 1, do: Anomaly.shuffle(xs)
      {of_rows, copy} = {Tycho.Predict.run(model, indices), Tycho.Predict.run(model)}

      tell = fn params ->
        copies = of_rows.(params, xs)
        {copies, Anomaly.observe(copies, shuffled && copy.(params, shuffled), setup, @who)}
      end

      set_up(setup, tell, indices, n, Tycho.Selection.link(x, Keyword.take(opts, [:link])), opts)
    end

    @doc false
    # What a training sent (Tycho.Kino.Sent).
    def setup(%Tycho.Predictions.Sent{}, sent, _y, opts) do
      setup = Anomaly.setup!(sent, Keyword.take(opts, @options), @who)
      # (The rows are not here for the other widgets to be known by.)
      link = Tycho.Selection.link(nil, link: Keyword.get(opts, :link, false))
      opts = Keyword.put(opts, :anomalies, sent.y)
      tell = fn sent -> {sent, Anomaly.observe(sent, nil, setup, @who)} end
      set_up(setup, tell, sent.index, sent.rows, link, opts)
    end

    defp set_up(setup, tell, indices, rows, link, opts) do
      %{
        client: %{
          n: setup.n,
          rows: rows,
          kind: setup.kind,
          k: setup.k,
          groups: setup.groups,
          there: setup.there,
          goal: goal(setup.goal, opts),
          by_mean: setup.by_mean && Map.take(setup.by_mean, [:auc, :average_precision]),
          picture: picture(setup.image),
          linked: link != nil,
          keep: History.budget(2 * @bins + 3 * @points)
        },
        tell: tell,
        setup: setup,
        indices: List.to_tuple(indices),
        id: Keyword.get(opts, :id, :tycho_anomaly),
        link: link
      }
    end

    # What a function gives is not known before it runs.
    defp copies!(model, x) do
      shape = Code.ensure_loaded?(Axon) && is_struct(model, Axon)
      shape = shape && Tycho.Predict.output_shape(model, x)
      values = &(&1 |> Tuple.delete_at(0) |> Tuple.product())

      if is_tuple(shape) and values.(shape) != values.(Nx.shape(x)),
        do:
          raise(
            ArgumentError,
            "#{@who}: the model copies its input, an autoencoder: x has shape " <>
              "#{inspect(put_elem(Nx.shape(x), 0, :rows))}, and the model's output " <>
              "#{inspect(put_elem(shape, 0, :rows))}. For a model that gives one score a row, " <>
              "see Tycho.Kino.Threshold"
          )
    end

    defp enough(n, nil), do: min(n, @samples)
    defp enough(n, there), do: min(n, max(@samples, ceil(@enough * n / there)))

    # How the threshold was chosen, in words.
    defp goal({:threshold, _}, _opts), do: "as given"
    defp goal({:recall, v}, _opts), do: "to find #{percent(v)} of the anomalies"
    defp goal({:precision, v}, _opts), do: "for #{percent(v)} of the flagged to be anomalies"

    defp goal({:cost, {miss, alarm}}, _opts),
      do: "for the lowest cost: #{miss} a missed one, #{alarm} a false alarm"

    defp goal({:flagged, v}, opts) do
      if opts[:flagged] == nil and opts[:anomalies] != nil,
        do: "to flag as many rows as there are anomalies",
        else: "to flag #{percent(v)} of the rows"
    end

    defp percent(v),
      do: "#{Float.round(v * 100.0, 2) |> to_string() |> String.replace(~r/\.0$/, "")}%"

    defp picture(nil), do: nil
    defp picture({h, w, c, _order}), do: %{w: w, h: h, c: c}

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
       |> assign(run: nil, follow: Follow.new(), scheduled: false)}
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
      {copies, seen} = a.tell.(params)

      epoch = %{
        # (One that is not numbered is the next.)
        epoch: meta[:epoch] || a.seen,
        metrics: metrics(seen),
        bins: bins(seen.errors, a.setup.hits),
        points: points(seen.groups)
      }

      ctx
      |> assign(
        seen: a.seen + 1,
        last: {copies, seen},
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

    defp metrics(seen) do
      seen
      |> Map.take(~w(error copied threshold flagged found alarms auc average_precision)a)
      |> Map.put(:auc_range, seen.auc_range && Tuple.to_list(seen.auc_range))
    end

    # How many rows have each error, on a scale of powers: the normal ones, and the anomalies.
    defp bins(nil, _hits), do: nil

    defp bins(errors, hits) do
      highest = Enum.max(errors)
      # (Nothing is told apart far below the highest one: a perfect copy has no logarithm.)
      floor = max(highest * 1.0e-9, 1.0e-30)
      low = errors |> Enum.filter(&(&1 > floor)) |> Enum.min(fn -> floor end) |> :math.log10()
      high = max(:math.log10(max(highest, floor)), low + 0.1)
      width = (high - low) / @bins

      counts =
        [errors, hits || List.duplicate(0, length(errors))]
        |> Enum.zip()
        |> Enum.frequencies_by(fn {error, hit} ->
          at = floor((:math.log10(max(error, floor)) - low) / width)
          {hit, at |> max(0) |> min(@bins - 1)}
        end)

      of = fn hit -> for b <- 0..(@bins - 1), do: Map.get(counts, {hit, b}, 0) end
      %{low: low, high: high, normal: of.(0), odd: hits && of.(1)}
    end

    # `{threshold, found, alarms}`, as 32-bit floats in base 64. Those that flag few rows are
    # the ones that matter: evenly by the logarithm of how many, with those that find one more.
    defp points([]), do: ""

    defp points(groups) do
      steps = Anomaly.steps(groups)
      last = length(steps) - 1

      few = for i <- 0..79, do: round(:math.pow(last + 1, i / 79)) - 1

      finds =
        steps
        |> Enum.zip(tl(steps))
        |> Enum.with_index(1)
        |> Enum.flat_map(fn {{{_, f, _}, {_, more, _}}, i} -> if more > f, do: [i], else: [] end)

      finds = Enum.map(Tycho.Args.evenly(length(finds), @points - 80), &Enum.at(finds, &1))
      kept = MapSet.new([0 | few] ++ finds)

      for({{at, f, a}, i} <- Enum.with_index(steps), MapSet.member?(kept, i), do: {at, f, a})
      |> Enum.flat_map(fn {at, f, a} -> [Anomaly.between(at), f, a] end)
      |> Enum.into(<<>>, &<<&1::float-32-little>>)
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
      {copies, seen} = a.last
      findings = Anomaly.found(seen, a.setup)
      Anomaly.report(a.seen, hd(a.pending).epoch, fn -> findings end, a.run, a.id)

      shown = %{
        findings: findings,
        columns: columns(seen.columns),
        rows: rows(copies, seen, a)
      }

      # (An epoch may have failed since: its message stays.)
      broadcast_event(ctx, "update", %{
        epochs: Enum.reverse(a.pending),
        last: shown,
        error: a.error
      })

      assign(ctx, pending: [], shown: shown)
    end

    # Those with most of the error, when there are too many.
    defp columns(columns) do
      columns
      |> Enum.sort_by(&(-(&1.share || 0)))
      |> Enum.take(@columns)
      |> Enum.map(&Map.take(&1, [:name, :share, :copied, :times]))
    end

    defp rows(_copies, %{errors: nil}, _a), do: nil

    defp rows(copies, seen, %{setup: setup} = a) do
      count = Anomaly.listed(setup.k)
      worst = Anomaly.worst(seen, count)
      best = Anomaly.best_copied(seen, setup, count)
      taken = Enum.uniq_by(worst ++ best, &elem(&1, 0))
      flat = Anomaly.flat!(copies, setup.x, @who)
      close = Anomaly.up_close(taken, flat, seen, setup)
      at = Map.new(Enum.with_index(taken), fn {{i, _, _}, place} -> {i, place} end)
      places = fn rows -> Enum.map(rows, &at[elem(&1, 0)]) end

      %{
        # By their place in the data that was given.
        rows: Enum.map(close, &%{&1 | row: elem(a.indices, &1.row)}),
        worst: places.(worst),
        best: places.(best),
        drawn: drawn(Enum.map(taken, &elem(&1, 0)), flat, setup)
      }
    end

    # The rows that are pictures, their copies and where they differ, each on the scale of the
    # rows; and those that are series, the feature copied worst over the steps.
    defp drawn([], _flat, _setup), do: nil

    defp drawn(rows, flat, %{kind: :image} = setup) do
      {x, copies} = Anomaly.pick(rows, flat, setup)
      number = &(&1 |> Nx.to_number())
      range = {number.(Nx.reduce_min(x)), number.(Nx.reduce_max(x))}
      {h, w, c, order} = setup.image
      away = x |> Nx.subtract(copies) |> Nx.abs()
      # One picture of a color image, whichever channel is off.
      by = if order == :first, do: {{:auto, c, h * w}, 1}, else: {{:auto, h * w, c}, 2}
      away = away |> Nx.reshape(elem(by, 0)) |> Nx.reduce_max(axes: [elem(by, 1)])
      top = max(number.(Nx.reduce_max(away)), 1.0e-9)

      %{
        x: Tycho.Image.encode(x, setup.image, range),
        copies: Tycho.Image.encode(copies, setup.image, range),
        away: Tycho.Image.encode(away, {h, w, 1, :last}, {0.0, top})
      }
    end

    defp drawn(rows, flat, %{kind: :steps, k: k, groups: groups} = setup) do
      steps = div(k, groups)
      at = Tycho.Args.evenly(steps, @steps)
      {x, copies} = Anomaly.pick(rows, flat, setup)

      [x, copies]
      |> Enum.map(&(&1 |> Nx.reshape({:auto, steps, groups}) |> Nx.to_list()))
      |> Enum.zip_with(fn [x, copies] ->
        off = Enum.zip_with(x, copies, fn a, b -> Enum.zip_with(a, b, &((&1 - &2) ** 2)) end)
        sums = Enum.zip_with(off, &Enum.sum/1)
        all = Enum.sum(sums)

        # The features copied worst, with how much of the error of the row is of it.
        parts =
          sums
          |> Enum.with_index()
          |> Enum.sort(:desc)
          |> Enum.take(3)
          |> Enum.map(fn {sum, c} ->
            %{column: c, name: Enum.at(setup.names, c), share: if(all > 0, do: sum / all)}
          end)

        %{column: c, name: name} = hd(parts)

        of = fn values ->
          column = values |> Enum.map(&Enum.at(&1, c)) |> List.to_tuple()
          for i <- at, do: elem(column, i)
        end

        %{name: name, parts: parts, x: of.(x), copies: of.(copies)}
      end)
      |> then(&%{steps: at, of: &1})
    end

    defp drawn(_rows, _flat, _setup), do: nil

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
