if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Confusion do
    @moduledoc """
    Confusion matrix every epoch, with precision, recall and F1 per class.

        Tycho.Kino.Confusion.new(model, x, y, classes: ["jump", "duck", "keep going"])

      * rows: the actual class; columns: what the network predicted. Green on the diagonal
        (hits), red off it (errors); the intensity is the fraction of the row;
      * click a cell to see its examples, with the inputs and the probabilities; for
        errors, the most confident come first (they are the most interesting);
      * the epoch slider goes back in time, over the epochs of one training (`:run` picks
        which, when several train at once).

    Works with any Axon model whose output is one probability (binary) or one score per
    class: dense, convolutional, with dropout or normalization, or with a prediction function
    in its place (`Tycho.Kino` says when and how). Predictions are computed
    with Nx at the end of each epoch, outside the training process, over `x`. To measure
    generalization, pass a validation set instead of the training data.

    `y` can be the class index (`{n}` or `{n, 1}`) or one-hot (`{n, classes}`). A class that
    no row of `x` has shows no recall (its row of the matrix is blank), and one that is never
    predicted no precision. Rows for which the model gives NaN are left out, and counted.

    With two classes the answer is the one above 0.5. To see the matrix at another threshold,
    see `Tycho.Threshold.move/2`; to choose one, `Tycho.Kino.Threshold`.

    Options:
      * `:classes`: class names, one per class (both, for a model with one output);
      * `:features`: input names, one per input (or per feature, of a series), for the
        example list (only the first 12 inputs are shown);
      * `:text`: what each row of `x` says (a list with a string or a list of tokens per row,
        or a function of a row), shown for each example instead of its inputs;
      * `:image`: show the examples of a cell as pictures: guessed when `x` is images,
        `{h, w}` for flat rows, `false` for none (see `Tycho.Image`);
      * `:samples`: how many rows of `x` to use (default 2000, evenly
        spaced, so data sorted by class keeps every class; `:all` for all of them). The
        widget says when it is a part;
      * `:link`: see `Tycho.Selection`: clicking an example picks it in the other
        widgets on the same data, and an example picked in them is highlighted here;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_confusion`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "confusion.js"

    alias Tycho.Kino.Follow

    @shown_inputs 12
    # Past this many classes an example goes to the page with its highest probabilities, and
    # not with all of them (confusion.js draws small cells past as many).
    @many 12

    def new(model, x, y, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(classes features text image samples link run id)a,
        "Tycho.Kino.Confusion.new/4"
      )

      model =
        if is_map(model) and not is_struct(model), do: Tycho.Topology.from(model), else: model

      x = Tycho.Args.tensor!(x, "x")
      y = Tycho.Args.tensor!(y, "y")
      Tycho.Args.same_rows!(x, y)
      Tycho.Predict.check_input!(model, x)
      id = Keyword.get(opts, :id, :tycho_confusion)
      link = Tycho.Selection.link(x, opts)
      samples = Keyword.get(opts, :samples, 2000)
      n = Nx.axis_size(x, 0)
      {[x, y], indices} = Tycho.Args.sample([x, y], samples)
      text = Tycho.Text.rows!(opts[:text], x, indices, n, "Tycho.Kino.Confusion.new/4")
      count = length(indices)
      labels = Tycho.Examples.labels!(y, "Tycho.Kino.Confusion")
      outputs = Tycho.Predict.outputs(model, x)
      Tycho.Predict.check_classes!(labels, outputs, "Tycho.Kino.Confusion")
      classes = names(opts[:classes])
      check_names!(classes, outputs)
      check_columns!(y, outputs)
      flat = Nx.reshape(x, {count, :auto})
      n_inputs = Nx.axis_size(flat, 1)

      shown =
        flat
        |> Nx.slice_along_axis(0, min(n_inputs, @shown_inputs), axis: 1)
        |> Nx.to_list()

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: %{
            classes: classes,
            inputs: features(opts[:features], x, n_inputs),
            indices: indices,
            rows: n,
            samples: shown,
            n_inputs: n_inputs,
            images: Tycho.Image.option(x, opts[:image]),
            labels: labels,
            texts: Tycho.Text.for_client(text),
            linked: link != nil
          },
          predict: Tycho.Predict.build(model, indices),
          x: x,
          link: link
        })

      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch] ->
            # A key per run: those of one do not take the place of another's.
            key = if type == :epoch, do: {:epoch, Map.get(meta, :run)}
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), meta[:params]}, key)

          _measurements, %{type: :done} = meta ->
            Tycho.Kino.Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    defp names(nil), do: nil
    defp names(names), do: names |> Tycho.Args.names!("classes") |> Enum.map(&to_string/1)

    defp count([_]), do: "1 name"
    defp count(names), do: "#{length(names)} names"

    # Without one per class, a name would be read as that of another.
    defp check_names!(names, k) when names == nil or k == nil, do: :ok

    defp check_names!(names, 1) when length(names) != 2,
      do:
        raise(
          ArgumentError,
          "classes: has #{count(names)}, and a model with one output says one of two " <>
            "classes: give both, the one of 0 first"
        )

    defp check_names!(names, k) do
      if length(names) != max(k, 2),
        do: raise(ArgumentError, "classes: has #{count(names)}, the model #{k} classes")
    end

    defp check_columns!(y, k) do
      columns = div(Nx.size(y), Nx.axis_size(y, 0))

      if k != nil and columns > 1 and columns != max(k, 2),
        do:
          raise(
            ArgumentError,
            "Tycho.Kino.Confusion: y has a column for each of #{columns} classes, the model " <>
              "#{max(k, 2)} classes"
          )
    end

    defp features(nil, _x, _n), do: []

    defp features(names, x, n) do
      names = names |> Tycho.Args.names!("features") |> Tycho.Args.features(x)

      if length(names) != n,
        do: raise(ArgumentError, "features: has #{count(names)}, x #{n} inputs per row")

      names |> Enum.take(@shown_inputs) |> Enum.map(&to_string/1)
    end

    # The prediction of each row, `nil` for one the model gives NaN for, with its
    # probabilities: all of them, or of many classes the three highest and that of the label,
    # as `[class, probability]`.
    @doc false
    def snapshot(epoch, probs, labels) do
      k = Nx.axis_size(probs, 1)
      nan = probs |> Nx.is_nan() |> Nx.any(axes: [1]) |> Nx.to_flat_list()
      best = probs |> Nx.argmax(axis: 1) |> Nx.to_flat_list()
      rows = Nx.to_list(probs)
      keep = fn value, nan -> if nan == 0, do: value end
      shown = if k > @many, do: &highest/2, else: fn row, _ -> Enum.map(row, &round3/1) end

      %{
        epoch: epoch,
        k: k,
        pred: Enum.zip_with(best, nan, keep),
        probs:
          Enum.zip_with([rows, labels, nan], fn [row, label, nan] ->
            if nan == 0, do: shown.(row, label)
          end)
      }
    end

    defp highest(row, label) do
      {_, top} =
        Enum.reduce(row, {0, []}, fn p, {i, top} ->
          cond do
            length(top) < 3 -> {i + 1, Enum.sort_by([{p, i} | top], &order/1)}
            p > elem(List.last(top), 0) -> {i + 1, insert(top, {p, i})}
            true -> {i + 1, top}
          end
        end)

      top =
        if List.keymember?(top, label, 1), do: top, else: top ++ [{Enum.at(row, label), label}]

      for {p, i} <- top, do: [i, round3(p)]
    end

    defp insert(top, one), do: [one | top] |> Enum.sort_by(&order/1) |> Enum.take(3)
    defp order({p, i}), do: {-p, i}
    defp round3(p), do: Float.round(p, 3)

    @impl true
    def init(%{client: client, predict: predict, x: x, link: link}, ctx) do
      Tycho.Selection.subscribe(link)

      {:ok,
       assign(ctx,
         client: client,
         predict: predict,
         x: x,
         link: link,
         follow: Follow.new(),
         history: [],
         nothing: nil,
         error: nil,
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      payload =
        Map.merge(notes(ctx), %{
          opts: ctx.assigns.client,
          history: Enum.reverse(ctx.assigns.history)
        })

      {:ok, payload, ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, params}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          ctx = assign(ctx, follow: follow)
          {:noreply, note(ctx, left: Follow.left_out(name, follow))}

        {:clear, follow} ->
          ctx |> assign(follow: follow, left: nil) |> reset(nil) |> show(meta, params)

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          ctx |> assign(follow: follow) |> reset(meta.epoch) |> show(meta, params)

        {:keep, follow} ->
          ctx |> assign(follow: follow) |> show(meta, params)
      end
    end

    defp reset(ctx, before) do
      kept =
        for s <- ctx.assigns.history,
            before != nil and is_integer(s.epoch) and s.epoch < before,
            do: s

      ctx = assign(ctx, history: kept, nothing: nil, error: nil)
      broadcast_event(ctx, "reset", Map.put(notes(ctx), :before, before))
      ctx
    end

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :error, :left])

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    @nothing "This training sends no weights, so there is nothing to predict with: see params: " <>
               "of Tycho.Axon.attach/2 or of Tycho.Loop."

    defp show(ctx, %{type: type}, _params) when type != :epoch, do: {:noreply, ctx}
    defp show(ctx, _meta, nil), do: {:noreply, note(ctx, nothing: @nothing)}

    defp show(ctx, meta, params) do
      %{labels: labels, classes: classes} = ctx.assigns.client
      probs = ctx.assigns.predict.(params, ctx.assigns.x)
      k = Nx.axis_size(probs, 1)
      Tycho.Predict.check_classes!(labels, k, "Tycho.Kino.Confusion")
      check_names!(classes, k)
      snap = snapshot(meta[:epoch], probs, labels)
      # Of no row is there a prediction.
      if Enum.all?(snap.pred, &is_nil/1), do: Tycho.Args.finite!(probs, "the probabilities")
      max = length(labels) |> Kernel.*(numbers(k)) |> Tycho.History.budget(4_000_000, 3)
      snap = Map.put(snap, :max, max)
      broadcast_event(ctx, "snapshot", snap)
      ctx = update(ctx, :history, &Tycho.History.push(&1, snap, max))
      {:noreply, note(ctx, nothing: nil, error: nil)}
    rescue
      e ->
        epoch = (meta[:epoch] || 0) + 1

        {:noreply,
         note(ctx, error: "The weights of epoch #{epoch} gave no prediction: #{reason(e)}")}
    end

    # Of an example: its prediction and its probabilities.
    defp numbers(k), do: 1 + if(k > @many, do: 8, else: k)

    @weights "Are these the weights of the model given here?"

    # What was wrong and not where the arithmetic failed: where an error went up through the
    # layers, it comes last.
    defp reason(e) do
      message = Exception.message(e)

      case Regex.run(~r/\*\* \(\w+\) (.+)/, message) do
        [_, inner] ->
          "#{inner}. #{@weights}"

        nil ->
          if is_struct(e, FunctionClauseError) or message =~ ~r/^errors were found at/,
            do: "the model does not run with them. #{@weights}",
            else: message |> String.split("\n") |> hd()
      end
    end

    @impl true
    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    @impl true
    def handle_info({:tycho_select, row}, ctx) do
      broadcast_event(ctx, "select", %{row: row})
      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}
  end
end
