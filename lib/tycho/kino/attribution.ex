if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Attribution do
    @moduledoc """
    Which inputs pushed a prediction, for an example you pick, epoch by epoch. See
    `Tycho.Attribution` for the methods.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        Tycho.Kino.Attribution.new(model, x_test, y: y_test, classes: digits)

        # tabular inputs: name the columns
        Tycho.Kino.Attribution.new(model, x, y: y, features: ["age", "income", ...])

        # x holds the ids of words: say what each row says
        Tycho.Kino.Attribution.new(model, x, y: y, text: sentences)

    Pick an example and a method (integrated gradients by default). Images get a map
    over the picture, blue where the input pushed toward the class and red where it
    pushed away; other inputs get one bar per feature, largest first. The prediction is
    shown beside it; pick another class to see what would have pushed toward that one.
    The slider goes back through the epochs: early on the map is noise, then it settles
    on what the network learned to look at.

    A model that predicts a number has no classes: its prediction is explained, in the units it
    is trained on. One output without a sigmoid is read so, unless `:y` holds only 0 and 1 or
    `:classes` are given; `:task` says it otherwise. Of a model of several numbers (the next
    24 hours), `:output` picks the one explained, the first when it is not given: with their
    targets as `:y` it is known for one, and without them say `task: :regression`, or its
    outputs are taken for classes.

    When `x` holds ids looked up in an embedding there is no gradient: each one is taken out
    in turn (`:occlusion` in `Tycho.Attribution`), and with `:text` the words of the sentence
    are colored by what they brought, blue for the class and red against it. Over a word, the
    prediction without it.

    For integrated gradients the widget also checks *completeness*: the attributions add
    up to the change in the class score from the baseline (a black image, or the mean of
    each feature) to the example.

    It needs the weights in the epoch events (the default of `Tycho.Axon.attach/2`).
    A new run (`:start` event) starts over, and one that goes on from an epoch keeps the
    epochs before it. It follows one training at a time: another that trains meanwhile is
    left out (and said so), so give `:run` to pick one.

    Options:
      * `:examples`: how many rows of `x` can be picked (default 12, evenly spaced);
      * `:y`: their targets (one-hot or class indices, or numbers), to show the true one;
      * `:classes`: names for the classes, by index;
      * `:features`: names for the inputs, when they are not images;
      * `:text`: what each row of `x` says, when it holds ids: a list with a string or a list
        of tokens per row (or a function of a row). A string is cut at its spaces; when the
        tokenizer cuts it otherwise, give the tokens (those of a Bumblebee tokenizer come from
        `Tycho.Attention.tokens/2`);
      * `:image`: how to draw an example (see `Tycho.Image`; guessed by default,
        `false` for bars);
      * `:baseline`: where the path of integrated gradients starts, or what takes the place of
        an input taken out: `:zeros` (the default for images), `:mean`, the mean of the rows
        of `x` (the default for the others), a number, a tensor of one example's shape, or
        `:rows`: the input of each of 64 rows of `x` in turn, on average (only one at a time).
        For ids, the default is the id of the padding: the one that fills the short rows when
        `:text` tells which those are, or 0. Ids with a name each (`:features`), or up to three
        of them, such as a user and a movie, have no padding: the default is `:rows`;
      * `:steps`: points along the path for integrated gradients (default 32);
      * `:output`: `:logits` (default) or `:probabilities`, see
        `Tycho.Attribution.explainer/2`; for a number, the index of the output explained;
      * `:task`: `:classification` or `:regression`, when the guess is wrong (see above);
      * `:link`: see `Tycho.Selection`: an example picked in another widget on the
        same data (Embeddings, Confusion, Examples) is explained here, added to the
        examples if it was not one of them;
      * `:keep`: how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights, at least 3);
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_attribution`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "attribution.js"

    alias Tycho.{Attribution, History, Image, Predict, Text}
    alias Tycho.Kino.{Follow, Graph}

    @who "Tycho.Kino.Attribution"

    @methods %{
      "integrated" => :integrated,
      "gradient_x_input" => :gradient_x_input,
      "gradient" => :gradient,
      "occlusion" => :occlusion
    }
    @derived ~w(integrated gradient_x_input gradient)

    def new(model, x, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(examples y classes features text image baseline steps output task keep link run
           id)a,
        "Tycho.Kino.Attribution.new/3"
      )

      for key <- ~w(examples steps keep)a,
          Keyword.has_key?(opts, key),
          do: positive!(key, opts[key])

      id = Keyword.get(opts, :id, :tycho_attribution)
      x = Tycho.Args.tensor!(x, "x")
      y_all = opts[:y] && Tycho.Args.tensor!(opts[:y], "y:")
      Tycho.Args.same_rows!(x, y_all, {"x", "y:"})
      Predict.check_input!(model, x)
      if not is_integer(opts[:output]), do: Predict.one_answer!(model, x, @who)
      outputs = Predict.outputs(model, x)
      link = Tycho.Selection.link(x, Keyword.take(opts, [:link]))
      text = text(opts[:text], x)
      # Ids have no gradient. Of a function we cannot see what it does with them.
      ids? =
        Attribution.embeds?(model) or
          (is_function(model) and text != nil and Nx.Type.integer?(Nx.type(x)))

      pad = if ids?, do: padding(text, x)
      all = %{x: x, y: y_all, text: text, pad: pad}

      {[x, y], indices} = Tycho.Args.sample([x, y_all], Keyword.get(opts, :examples, 12))
      # What has names for its inputs is no picture.
      image = if opts[:features], do: opts[:image] || false, else: opts[:image]
      images = Image.option(x, image)

      layout =
        if images do
          Image.layout(x, if(image in [nil, true], do: nil, else: image))
        end

      width = x |> Nx.shape() |> Tuple.delete_at(0) |> Tuple.product()
      # A user and a movie have no padding.
      apart? = ids? and text == nil and (opts[:features] != nil or width < 4)

      usual =
        cond do
          apart? -> :rows
          pad -> pad
          images -> :zeros
          true -> :mean
        end

      baseline = Keyword.get(opts, :baseline, usual)
      task = task!(opts, model, all.x, y_all)
      output = if is_integer(opts[:output]), do: opts[:output], else: 0

      if task == :classification and y do
        labels = truth(y_all, task, output)
        Predict.check_classes!(labels, outputs, @who)
        Predict.check_columns!(y, outputs, @who)
      end

      classes = if task == :classification, do: Tycho.Args.class_names!(opts[:classes], outputs)

      explain =
        Attribution.explainer(model, opts |> Keyword.take([:output]) |> Keyword.put(:task, task))

      names = Tycho.Args.features(opts[:features], x)
      features = names && Enum.map(names, &to_string/1)

      if features && length(features) != width,
        do: raise(ArgumentError, "features: needs #{width} names, got #{length(features)}")

      methods =
        cond do
          ids? or baseline == :rows -> ["occlusion"]
          images -> @derived
          true -> @derived ++ ["occlusion"]
        end

      client = %{
        methods: methods,
        ids: ids?,
        output: to_string(opts[:output] || :logits),
        number: task == :regression,
        texts: all.text && Enum.map(indices, &said(all, &1)),
        indices: indices,
        labels: if(y, do: truth(y, task, output)),
        of: if(task == :regression, do: which(output, outputs, opts)),
        classes: classes,
        images: images,
        features: features,
        values: if(!images, do: x |> Nx.reshape({Nx.axis_size(x, 0), :auto}) |> Nx.to_list()),
        linked: link != nil,
        baseline:
          if(ids? and baseline != :rows,
            do: id_text(baseline, pad),
            else: baseline_text(baseline)
          )
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          explain: explain,
          options:
            opts |> Keyword.take([:steps]) |> Keyword.put(:baseline, from(baseline, all.x)),
          # Axon is optional: from_axon/1 is only there with it.
          map: if(is_struct(model, Axon), do: apply(Tycho.Architecture, :from_axon, [model])),
          layout: layout,
          x: x,
          keep: opts[:keep],
          link: link,
          all: all,
          task: task,
          output: output,
          image: image
        })

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch, :done] ->
            Kino.JS.Live.cast(widget, {:event, brief(meta), self(), meta[:params]})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp positive!(_key, n) when is_integer(n) and n > 0, do: n

    defp positive!(key, other),
      do: raise(ArgumentError, "#{key}: must be a positive integer, got: #{inspect(other)}")

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    defp task!(opts, model, x, y) do
      case Keyword.get(opts, :task, :auto) do
        :auto ->
          if is_integer(opts[:output]) or
               (opts[:classes] == nil and (Predict.number?(model, x, y) or numbers?(y))),
             do: :regression,
             else: :classification

        task when task in [:classification, :regression] ->
          task

        other ->
          raise ArgumentError,
                "task must be :auto, :classification or :regression, got: #{inspect(other)}"
      end
    end

    # Several numbers a row (0 and 1 alone would be several labels).
    defp numbers?(nil), do: false

    defp numbers?(y) do
      Tycho.Args.targets(y) == :columns and
        y |> Nx.multiply(Nx.subtract(y, 1)) |> Nx.not_equal(0) |> Nx.any() |> Nx.to_number() == 1
    end

    # Of how many, a function does not say.
    defp which(output, nil, opts), do: if(opts[:output], do: %{index: output, of: nil})
    defp which(output, outputs, _opts) when outputs > 1, do: %{index: output, of: outputs}
    defp which(_output, _one, _opts), do: nil

    defp truth(y, :classification, _output),
      do: Tycho.Examples.labels!(y, "Tycho.Kino.Attribution")

    # Of several numbers a row, the one that is explained.
    defp truth(y, :regression, output) do
      n = Nx.axis_size(y, 0)

      cond do
        Nx.size(y) == n -> Nx.to_flat_list(y)
        output < div(Nx.size(y), n) -> Nx.to_flat_list(Nx.reshape(y, {n, :auto})[[.., output]])
        true -> nil
      end
    end

    defp text(nil, _x), do: nil

    defp text(text, x) do
      n = Nx.axis_size(x, 0)
      rows = Enum.to_list(0..(n - 1)//1)
      text |> Text.rows!(x, rows, n, "Tycho.Kino.Attribution.new/3") |> List.to_tuple()
    end

    # Some rows are enough to see which id fills the short ones.
    defp padding(nil, _x), do: 0

    defp padding(text, x) do
      rows = Tycho.Args.evenly(tuple_size(text), 200)
      ids = for row <- rows, do: Nx.to_flat_list(x[row])
      rows |> Enum.map(&elem(text, &1)) |> Text.padding(ids)
    end

    # A row's sentence, the token behind each of its ids (nil when they do not match) and the
    # words that did not fit in the row.
    defp said(%{text: text, x: x, pad: pad}, row) do
      entry = elem(text, row)
      {tokens, left} = (pad && Text.align(entry, Nx.to_flat_list(x[row]), pad)) || {nil, []}
      %{sentence: entry |> Text.sentence() |> Text.clip(5000), tokens: tokens, left: left}
    end

    @rows 64

    defp from(:rows, x) do
      rows = x |> Nx.axis_size(0) |> Tycho.Args.evenly(@rows)
      x |> Nx.take(Nx.tensor(rows)) |> Nx.backend_copy(Nx.BinaryBackend)
    end

    # Of the numbers only: a row with a NaN in it does not take the mean away.
    defp from(:mean, x) do
      x = Nx.as_type(x, :f32)
      ok = x |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(x)) |> Nx.logical_not()
      count = Nx.sum(ok, axes: [0])

      if count |> Nx.equal(0) |> Nx.any() |> Nx.to_number() == 1,
        do: raise(ArgumentError, "baseline: an input of x is never a number, so it has no mean")

      ok
      |> Nx.select(x, 0.0)
      |> Nx.sum(axes: [0])
      |> Nx.divide(count)
      |> Nx.backend_copy(Nx.BinaryBackend)
    end

    defp from(n, _x) when is_number(n) or n == :zeros, do: n

    defp from(%Nx.Tensor{} = t, x) do
      one = x |> Nx.shape() |> Tuple.delete_at(0)
      shape = Nx.shape(t)

      unless shape == one or Tuple.delete_at(shape, 0) == one do
        raise ArgumentError,
              "baseline: has the shape #{inspect(shape)}, and an example #{inspect(one)}: " <>
                "give one of its shape, or rows of x"
      end

      t = Nx.backend_copy(t, Nx.BinaryBackend)

      if Nx.type(t) |> Nx.Type.float?() and
           t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.any() |> Nx.to_number() == 1,
         do: raise(ArgumentError, "baseline: is not all numbers (NaN or infinity)")

      t
    end

    defp from(other, _x) do
      raise ArgumentError,
            "baseline: must be :zeros, :mean, :rows, a number or a tensor, got: #{inspect(other)}"
    end

    defp id_text(:zeros, pad), do: id_text(0, pad)
    defp id_text(pad, pad), do: "#{pad}, the padding"
    defp id_text(id, _pad) when is_number(id), do: "the id #{id}"
    defp id_text(_, _pad), do: "the one given"

    defp baseline_text(:zeros), do: "all zeros"
    defp baseline_text(:mean), do: "the mean of the rows given"
    defp baseline_text(:rows), do: "the one of each of #{@rows} rows, on average"
    defp baseline_text(n) when is_number(n), do: "#{n} everywhere"
    defp baseline_text(_), do: "the one given"

    @impl true
    def init(opts, ctx) do
      Tycho.Selection.subscribe(opts.link)

      {:ok,
       assign(ctx,
         client: opts.client,
         explain: opts.explain,
         options: opts.options,
         layout: opts.layout,
         x: opts.x,
         keep: opts.keep,
         link: opts.link,
         all: opts.all,
         task: opts.task,
         output: opts.output,
         image: opts.image,
         map: opts.map,
         snapshots: [],
         key: 0,
         follow: Follow.new(),
         nothing: nil,
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok, ctx.assigns.client |> Map.merge(notes(ctx)) |> Map.put(:epochs, epochs(ctx)), ctx}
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
          ctx = ctx |> assign(follow: follow, left: nil) |> restart(nil)
          {:noreply, show(ctx, meta, params)}

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> restart(meta.epoch)}

        {:keep, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> show(meta, params)}
      end
    end

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :left])

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    defp restart(ctx, before) do
      kept =
        if before,
          do: Enum.filter(ctx.assigns.snapshots, &(&1.epoch == nil or &1.epoch < before)),
          else: []

      ctx = assign(ctx, snapshots: kept, nothing: nil)
      broadcast_event(ctx, "epochs", %{reset: true, epochs: epochs(ctx)})
      broadcast_event(ctx, "notes", notes(ctx))
      ctx
    end

    defp show(ctx, %{type: type}, _params) when type not in [:start, :epoch], do: ctx

    defp show(ctx, meta, params) do
      params = if params == %{}, do: nil, else: params

      cond do
        params == nil and meta.type == :start ->
          ctx

        params == nil ->
          note(ctx,
            nothing:
              "This training sends no weights, so there is nothing to explain: see params: of " <>
                "Tycho.Axon.attach/2 or of Tycho.Loop."
          )

        why =
            ctx.assigns.map &&
              Graph.nothing(%{map: ctx.assigns.map}, Tycho.Landscape.data(params)) ->
          note(ctx, nothing: why)

        true ->
          ctx |> note(nothing: nil) |> snapshot(meta, params)
      end
    end

    defp snapshot(ctx, meta, params) do
      # The :start event's weights are the untrained ones, before any epoch.
      snap = %{
        key: ctx.assigns.key,
        epoch: if(meta.type == :start, do: nil, else: meta[:epoch]),
        params: params
      }

      max = ctx.assigns.keep || History.budget(count(params), 4_000_000, 3)
      snaps = History.push(ctx.assigns.snapshots, snap, max)
      ctx = assign(ctx, snapshots: snaps, key: ctx.assigns.key + 1)
      broadcast_event(ctx, "epochs", %{reset: false, epochs: epochs(ctx)})
      ctx
    end

    @impl true
    def handle_event("explain", %{"example" => i, "key" => key} = request, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          unless is_integer(i) and i >= 0 and i < length(a.client.indices),
            do: raise(ArgumentError, "there is no example #{inspect(i)}")

          method = method(request["method"], a.client.methods)
          row = Enum.at(a.client.indices, i)
          opts = Keyword.merge(a.options, method: method, class: request["class"], row: row)
          result = a.explain.(snap.params, a.x[i..i], opts)

          # What a function gives is known only now.
          if a.task == :classification and a.client.labels,
            do: Predict.check_classes!(a.client.labels, length(result.probabilities), @who)

          send_event(ctx, ctx.origin, "explained", %{
            example: i,
            key: snap.key,
            method: Atom.to_string(method),
            class: result.class,
            values: values(result.attribution, a.layout),
            without: without(result.without),
            probabilities:
              result.probabilities && Enum.map(result.probabilities, &Float.round(&1, 4)),
            score: result.score,
            baseline_score: result.baseline_score,
            check: result.check
          })
        rescue
          e ->
            at = if snap.epoch == nil, do: "At the start", else: "At epoch #{snap.epoch + 1}"
            send_event(ctx, ctx.origin, "error", %{message: "#{at}, #{Exception.message(e)}"})
        end
      end

      {:noreply, ctx}
    end

    def handle_event("select", %{"row" => row}, ctx) do
      Tycho.Selection.publish(ctx.assigns.link, row)
      {:noreply, ctx}
    end

    # An example picked in a linked widget: explained here, added first if needed.
    @impl true
    def handle_info({:tycho_select, row}, ctx) do
      a = ctx.assigns
      n = Nx.axis_size(a.all.x, 0)

      cond do
        i = Enum.find_index(a.client.indices, &(&1 == row)) ->
          broadcast_event(ctx, "select", %{example: i, row: row})
          {:noreply, ctx}

        row >= 0 and row < n ->
          {ctx, added} = add(ctx, row)

          broadcast_event(ctx, "select", %{
            example: length(a.client.indices),
            row: row,
            added: added
          })

          {:noreply, ctx}

        true ->
          {:noreply, ctx}
      end
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp add(ctx, row) do
      a = ctx.assigns
      xr = a.all.x[row..row]

      label =
        if y = a.client.labels && a.all.y, do: y[row..row] |> truth(a.task, a.output) |> hd()

      image = if a.client.images, do: xr |> Image.option(a.image) |> Map.fetch!(:data) |> hd()
      values = if a.client.values, do: xr |> Nx.flatten() |> Nx.to_list()
      text = if a.client.texts, do: said(a.all, row)

      client =
        a.client
        |> Map.update!(:indices, &(&1 ++ [row]))
        |> Map.update!(:labels, &(&1 && &1 ++ [label]))
        |> Map.update!(:values, &(&1 && &1 ++ [values]))
        |> Map.update!(:texts, &(&1 && &1 ++ [text]))
        |> Map.update!(:images, &(&1 && %{&1 | data: &1.data ++ [image]}))

      x = Nx.concatenate([a.x, xr])

      {assign(ctx, client: client, x: x),
       %{label: label, image: image, values: values, text: text}}
    end

    defp method(asked, methods),
      do: @methods[if(asked in methods, do: asked, else: hd(methods))]

    # One value per pixel (channels summed) for images, per input otherwise.
    defp values(attribution, nil), do: attribution |> Nx.flatten() |> rounded()

    defp values(attribution, {h, w, c, order}) do
      t =
        case order do
          :first -> attribution |> Nx.reshape({c, h, w}) |> Nx.sum(axes: [0])
          :last -> attribution |> Nx.reshape({h, w, c}) |> Nx.sum(axes: [2])
        end

      t |> Nx.flatten() |> rounded()
    end

    defp without(nil), do: nil

    # nil where the model has no answer.
    defp without(p),
      do: p |> Nx.flatten() |> rounded() |> Enum.map(&if(is_float(&1), do: &1))

    defp rounded(t) do
      t
      |> Nx.backend_copy(Nx.BinaryBackend)
      |> Nx.to_list()
      |> Enum.map(fn v -> if is_float(v), do: Float.round(v, 6), else: v end)
    end

    defp epochs(ctx),
      do: ctx.assigns.snapshots |> Enum.reverse() |> Enum.map(&Map.take(&1, [:key, :epoch]))

    defp count(params) do
      params
      |> Predict.model_state()
      |> Map.get(:data)
      |> Tycho.Landscape.spec()
      |> Enum.map(fn {_, shape} -> Tuple.product(shape) end)
      |> Enum.sum()
    rescue
      _ -> 0
    end
  end
end
