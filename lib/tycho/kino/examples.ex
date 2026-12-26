if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Examples do
    @moduledoc """
    The training examples the network finds hard, live: every example of a sample is
    followed epoch by epoch and sorted into a category (suspect labels, never
    learned, forgotten, unstable, easy, learned). See `Tycho.Examples` for what is
    measured.

        Tycho.Kino.Examples.new(model, x, y, classes: ["arm 1", "arm 2", "arm 3"])

    * **Data map**: each example at its mean confidence in its label (up) and how much
      that confidence varied over the epochs (right), as in Swayamdipta et al. (2020).
      Easy examples gather at the top left, ambiguous ones to the right, and the hard
      ones at the bottom left: wrong labels that the network has not learned by heart are
      among them.
    * **Tabs**: one per category, with the examples listed most suspicious first and the
      probability of each one's label epoch by epoch.
    * Clicking an example shows its curve, the class predicted at each epoch and its
      input values, or the input itself when the examples are images.

    It needs the weights in the epoch events (the default of `Tycho.Axon.attach/2`).
    A new run (`:start` event) starts over. It follows one training at a time, and says
    which one it leaves out: give it `run:` to pick one when several train at once.

    `new/1`, without a model, follows the `:examples` events instead: the predictions
    are computed by the training itself, in another framework (the Python package's
    `Run.examples`) or in a loop that calls `Tycho.Examples.emit/3`. The examples and
    their labels come with the events; there are no inputs to show. Of a classifier that sends
    its predictions instead (`Run.predictions`, `Tycho.Predictions`), the examples are up to
    1000 of those rows, shown with the inputs and the names that were sent.

    Options:
      * `:samples`: how many rows of `x` are followed (default 1000), evenly spaced;
      * `:classes`: names for the classes, by index;
      * `:features`: names for the input columns (shown for the selected
        example), and `:categories`, what the numbers of a column stand for, by its name
        (`%{"color" => ["red", "blue"]}`);
      * `:text`: what each row of `x` says (a list with a string or a list of tokens per row,
        or a function of a row): the examples are listed by it, instead of by the ids of the
        words;
      * `:image`: draw the examples as pictures: guessed when `x` is `{n, h, w}` or
        `{n, h, w, c}` (or channels first), `{h, w}` for flat rows, `false` for none (see
        `Tycho.Image`);
      * `:confident`, `:easy`: see `Tycho.Examples.analyze/4`;
      * `:link`: see `Tycho.Selection`: clicking an example picks it in the other
        widgets on the same data, and an example picked in them opens here;
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_examples`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "examples.js"

    alias Tycho.{Examples, Text}
    alias Tycho.Kino.{Follow, Relay}

    @flush 200
    # What each analysis goes over is every epoch there was, so in a long training the next
    # one waits longer, for the widget to keep up: this many times what the last one took.
    @rest 5
    @longest 10_000
    # The epochs a page that opens is sent, at most (a curve has no room for more).
    @epochs_sent 500
    @shown_features 8

    @doc """
    The examples of the `:examples` events (see `Tycho.Examples.emit/3`), or else of the
    `:predictions` of a classifier, with no
    model. Options: `:classes`, `:text` (a list: the rows of the events are looked up in it),
    `:confident`, `:easy`, `:run`, `:id`.
    """
    def new(opts) when is_list(opts) do
      Tycho.Args.options!(
        opts,
        ~w(classes text confident easy run id)a,
        "Tycho.Kino.Examples.new/1"
      )

      Examples.options!(Keyword.take(opts, [:confident, :easy]), "Tycho.Kino.Examples.new/1")
      Tycho.Args.names!(opts[:classes], "classes")

      client = %{
        n: 0,
        indices: [],
        labels: [],
        classes: [],
        inputs: [],
        features: [],
        images: nil,
        texts: nil,
        linked: false,
        evaluated: false
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          predict: nil,
          x: nil,
          labels: [],
          indices: [],
          link: nil,
          names: opts[:classes],
          text: text_of_events(opts[:text]),
          scale: Relay.scale(),
          analysis: Keyword.take(opts, [:confident, :easy])
        })

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_examples),
        fn _measurements, meta ->
          case meta do
            %{type: type} when type in [:start, :epoch, :done] -> follow(widget, meta, nil)
            %{type: type} when type in [:examples, :predictions] -> follow(widget, meta, meta)
            _ -> :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    @doc """
    The examples of `x` and `y` (a sample of them), predicted by `model` with the
    weights of each epoch. See the moduledoc for the options.
    """
    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(samples classes features categories text image confident easy link run id)a,
        "Tycho.Kino.Examples.new/4"
      )

      Examples.options!(Keyword.take(opts, [:confident, :easy]), "Tycho.Kino.Examples.new/4")
      Tycho.Args.names!(opts[:classes], "classes")

      id = Keyword.get(opts, :id, :tycho_examples)
      Tycho.Predict.check_input!(model, x)
      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Tycho.Predict.one_answer!(model, x, "Tycho.Kino.Examples")
      link = Tycho.Selection.link(x, Keyword.take(opts, [:link]))
      n = Nx.axis_size(x, 0)
      {x, y, indices} = Examples.sample(x, y, Keyword.get(opts, :samples, 1000))
      labels = Examples.labels!(y, "Tycho.Kino.Examples")
      outputs = Tycho.Predict.outputs(model, x)
      Tycho.Predict.check_classes!(labels, outputs, "Tycho.Kino.Examples")
      text = Text.rows!(opts[:text], x, indices, n, "Tycho.Kino.Examples.new/4")

      client = %{
        n: length(labels),
        indices: indices,
        labels: labels,
        classes: classes(labels, Keyword.get(opts, :classes)),
        inputs: x |> inputs() |> Tycho.Args.with_categories(opts, x),
        features: features(x, opts[:features]),
        images: Tycho.Image.of_rows(x, opts[:image]),
        texts: Text.for_client(text),
        linked: link != nil,
        evaluated: false
      }

      scale = Relay.scale()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          scale: scale,
          predict: Tycho.Predict.build(model, indices, labels),
          x: x,
          labels: labels,
          indices: indices,
          link: link,
          analysis: Keyword.take(opts, [:confident, :easy])
        })

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: type} when type in [:start, :done] -> follow(widget, meta, nil)
            %{type: :epoch} -> follow(widget, Relay.load(scale, meta))
            _ -> :ok
          end
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    # What a training that gave nothing to show did not send.
    defp unsent(nil), do: "no examples, nor the predictions of a classifier"
    defp unsent(_predict), do: nil

    defp follow(widget, meta), do: follow(widget, meta, meta[:params])

    # What the widget needs to know which training an event is of, and what it carries.
    defp follow(widget, meta, data) do
      brief = Map.take(meta, [:type, :run, :epoch, :left_out])
      Kino.JS.Live.cast(widget, {:event, brief, self(), data})
    end

    # The events say which rows of the data they are about, and not how many it has.
    defp text_of_events(nil), do: nil

    defp text_of_events(text) when is_list(text) do
      n = length(text)

      text
      |> Text.rows!(nil, Enum.to_list(0..(n - 1)//1), n, "Tycho.Kino.Examples.new/1")
      |> List.to_tuple()
    end

    defp text_of_events(_),
      do:
        raise(
          ArgumentError,
          "Tycho.Kino.Examples.new/1: text: must be a list here: the events bring no x"
        )

    defp texts(nil, _indices), do: nil

    defp texts(text, indices),
      do:
        indices
        |> Enum.map(&if(&1 < tuple_size(text), do: elem(text, &1), else: ""))
        |> Text.for_client()

    defp classes(labels, names) do
      top = Enum.max([1 | labels])

      for i <- 0..top do
        name = if names && Enum.at(names, i), do: Enum.at(names, i), else: i
        %{id: i, name: to_string(name)}
      end
    end

    defp inputs(x) do
      n = Nx.axis_size(x, 0)
      flat = Nx.reshape(x, {n, :auto})
      width = min(Nx.axis_size(flat, 1), @shown_features)

      flat[[.., 0..(width - 1)]]
      |> Nx.to_list()
      |> Enum.map(fn row -> Enum.map(row, &round3/1) end)
    end

    defp features(x, names) do
      width = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product() |> min(@shown_features)

      for i <- 0..(width - 1) do
        if names && Enum.at(names, i), do: to_string(Enum.at(names, i)), else: "x#{i + 1}"
      end
    end

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         predict: opts.predict,
         x: opts.x,
         labels: opts.labels,
         indices: opts.indices,
         link: opts.link,
         names: Map.get(opts, :names),
         text: Map.get(opts, :text),
         options: opts.analysis,
         # Whether the examples followed are those of :examples events, which go before those
         # of the predictions.
         own: false,
         about: %{},
         observations: [],
         pending: [],
         stats: nil,
         scheduled: false,
         took: 0,
         scale: opts.scale,
         # How many epochs came without their weights, as there was no time for all.
         skipped: 0,
         error: nil,
         # The epochs left out since the last one that was not.
         broken: [],
         follow: Follow.new(),
         left: nil,
         ended: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      # What it shows is of every epoch there was, also of those not sent yet.
      ctx = if ctx.assigns.scheduled, do: flush(ctx), else: ctx
      columns = ctx.assigns.observations |> Enum.reverse() |> spread() |> Enum.map(&column/1)

      {:ok,
       Map.merge(ctx.assigns.client, %{
         columns: columns,
         stats: ctx.assigns.stats,
         error: ctx.assigns.error,
         left: ctx.assigns.left,
         ended: ctx.assigns.ended
       }), ctx}
    end

    @impl true
    def handle_cast(
          {:event, %{type: :predictions, run: run}, _, _},
          %{assigns: %{own: true}} = ctx
        )
        when run == ctx.assigns.follow.run,
        do: {:noreply, ctx}

    def handle_cast({:event, %{type: :epoch} = meta, pid, params}, ctx) when params != nil do
      done = handle(ctx, meta, pid, params)
      Relay.unload(ctx.assigns.scale, %{params: params})
      done
    end

    def handle_cast({:event, meta, pid, data}, ctx), do: handle(ctx, meta, pid, data)

    defp handle(ctx, meta, pid, data) do
      # What examples were seen in an epoch is that epoch, for which training it is.
      seen = if meta.type in [:examples, :predictions], do: %{meta | type: :epoch}, else: meta

      case Follow.event(ctx.assigns.follow, seen, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          left = Follow.left_out(name, follow)
          broadcast_event(ctx, "left", %{text: left})
          {:noreply, assign(ctx, follow: follow, left: left)}

        {:keep, follow} ->
          ctx =
            ctx
            |> assign(follow: follow)
            |> Follow.ended(meta, ctx.assigns.observations == [], unsent(ctx.assigns.predict))

          {:noreply, take(ctx, meta, data)}

        # Another training, or the same one going on from an epoch: it starts over.
        {_clear_or_goes_on, follow} ->
          broadcast_event(ctx, "reset", %{})

          ctx =
            assign(ctx,
              follow: follow,
              left: nil,
              ended: nil,
              own: false,
              observations: [],
              pending: [],
              stats: nil,
              broken: [],
              skipped: 0,
              error: nil
            )

          {:noreply, take(ctx, meta, data)}
      end
    end

    defp take(ctx, %{type: :examples}, meta) do
      case Examples.from_event(meta) do
        nil ->
          ctx

        {labels, indices, obs} ->
          ctx |> given(labels, indices, %{}) |> assign(own: true) |> add(obs)
      end
    end

    defp take(ctx, %{type: :predictions}, meta) do
      case Examples.from_predictions(meta) do
        nil -> ctx
        {labels, indices, obs, about} -> ctx |> given(labels, indices, about) |> add(obs)
      end
    end

    defp take(ctx, %{type: :epoch} = meta, params) when params != nil do
      obs =
        params
        |> ctx.assigns.predict.(ctx.assigns.x)
        |> Examples.observe(ctx.assigns.labels)
        |> Map.put(:epoch, Map.get(meta, :epoch))

      add(ctx, obs)
    rescue
      e -> fail(ctx, Exception.message(e))
    end

    defp take(%{assigns: %{predict: predict}} = ctx, %{left_out: true}, _) when predict != nil do
      skipped = ctx.assigns.skipped + 1
      ctx |> assign(skipped: skipped) |> fail(too_fast(skipped))
    end

    defp take(ctx, _meta, _data), do: ctx

    defp too_fast(0), do: nil

    defp too_fast(n),
      do:
        "The epochs come faster than these examples are predicted, and #{n} of them " <>
          "#{if n == 1, do: "was", else: "were"} left out: an example forgotten in one of them " <>
          "is not counted. With fewer (samples:), they all fit."

    # Other examples than the ones followed so far: it starts over with these.
    defp given(%{assigns: %{labels: labels, indices: indices}} = ctx, labels, indices, about)
         when not is_map_key(about, :inputs) or
                (:erlang.map_get(:inputs, about) == nil and
                   :erlang.map_get(:texts, about) == nil),
         do: ctx

    defp given(ctx, labels, indices, about) do
      a = ctx.assigns
      # The same ones, and what they are came later than the first of the epochs, or than the
      # names of their classes: those stay.
      same = a.labels == labels and a.indices == indices

      about =
        if same, do: Map.merge(a.about, about, fn _, old, new -> new || old end), else: about

      observations = if same, do: a.observations, else: []
      x = about[:inputs]
      images = x && Tycho.Image.of_rows(x, nil)
      table = if x != nil and images == nil and Nx.rank(x) == 2, do: x
      texts = if a.text, do: texts(a.text, indices), else: Text.for_client(about[:texts])

      client = %{
        a.client
        | n: length(labels),
          evaluated: about != %{},
          labels: labels,
          indices: indices,
          texts: texts,
          images: images,
          inputs:
            if(table, do: table |> inputs() |> Tycho.Args.with_categories(about, table), else: []),
          features: if(table, do: features(table, about[:features]), else: []),
          classes: classes(labels, a.names || about[:classes])
      }

      broadcast_event(ctx, "examples", client)

      assign(ctx,
        client: client,
        about: about,
        labels: labels,
        indices: indices,
        observations: observations,
        # The page starts over: it is sent all of them again.
        pending: observations,
        stats: nil
      )
    end

    @impl true
    def handle_info(:flush, %{assigns: %{scheduled: false}} = ctx), do: {:noreply, ctx}
    def handle_info(:flush, ctx), do: {:noreply, flush(ctx)}

    def handle_info({:tycho_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    # Evenly spread, the first and the last always there.
    defp spread(observations) do
      last = length(observations) - 1

      if last < @epochs_sent do
        observations
      else
        at = MapSet.new(0..(@epochs_sent - 1), &round(&1 * last / (@epochs_sent - 1)))
        for {obs, i} <- Enum.with_index(observations), i in at, do: obs
      end
    end

    defp flush(ctx) do
      started = System.monotonic_time(:millisecond)
      a = ctx.assigns
      result = Examples.analyze(Enum.reverse(a.observations), a.labels, a.indices, a.options)
      stats = client_stats(result)

      broadcast_event(ctx, "update", %{
        columns: a.pending |> Enum.reverse() |> spread() |> Enum.map(&column/1),
        stats: stats,
        # (An epoch may have been left out since: its message stays.)
        error: a.error
      })

      took = System.monotonic_time(:millisecond) - started
      assign(ctx, pending: [], stats: stats, scheduled: false, took: took)
    end

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    defp add(ctx, obs) do
      if Examples.broken?(obs) do
        ctx = assign(ctx, broken: [obs.epoch | ctx.assigns.broken])
        fail(ctx, left_out(Enum.reverse(ctx.assigns.broken)))
      else
        ctx
        |> assign(
          observations: [obs | ctx.assigns.observations],
          pending: [obs | ctx.assigns.pending],
          broken: [],
          error: too_fast(ctx.assigns.skipped)
        )
        |> schedule()
      end
    end

    # (Counted from 1, as everything a person reads.)
    defp left_out([epoch]),
      do:
        "Epoch #{number(epoch)} is left out: its predictions are not numbers (NaN). Did the training diverge?"

    defp left_out([first | _] = epochs),
      do:
        "Epochs #{number(first)} to #{number(List.last(epochs))} are left out: their predictions are not numbers (NaN). Did the training diverge?"

    defp number(epoch), do: (epoch || 0) + 1

    defp fail(ctx, message) do
      broadcast_event(ctx, "error", %{message: message})
      assign(ctx, error: message)
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      wait = (@rest * ctx.assigns.took) |> max(@flush) |> min(@longest)
      Process.send_after(self(), :flush, wait)
      assign(ctx, scheduled: true)
    end

    defp column(obs),
      do: %{epoch: obs.epoch, p: Enum.map(obs.p, &round3/1), predicted: obs.predicted}

    # Column by column, which is much smaller than a map per example.
    defp client_stats(%{examples: examples, counts: counts, epochs: epochs} = result) do
      pick = fn key, f -> Enum.map(examples, &f.(Map.fetch!(&1, key))) end
      id = & &1

      %{
        epochs: length(epochs),
        unlearned: result.unlearned,
        counts: Map.new(counts, fn {k, v} -> {Atom.to_string(k), v} end),
        category: pick.(:category, &Atom.to_string/1),
        aum: pick.(:aum, &round3/1),
        forgets: pick.(:forgets, id),
        learned_at: pick.(:learned_at, id),
        first_right: pick.(:first_right, id),
        right: pick.(:right, id),
        predicted: pick.(:predicted, id),
        confidence: pick.(:confidence, &round3/1),
        mean: pick.(:mean, &round3/1),
        variability: pick.(:variability, &round3/1)
      }
    end

    defp round3(v) when is_float(v), do: Float.round(v, 3)
    defp round3(v), do: v
  end
end
