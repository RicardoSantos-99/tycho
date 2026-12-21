if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Attention do
    @moduledoc """
    The attention weights of a transformer for one input: every head of every layer as a
    small map, and any of them large, with the tokens on its axes.

    > #### Experimental {: .warning}
    >
    > Its functions and options may still change in a 0.x version.

        # weights you already have, e.g. from Bumblebee
        inputs = Bumblebee.apply_tokenizer(tokenizer, ["the cat sat on the mat", "hello"])
        outputs = Axon.predict(model, params, inputs, global_layer_options: [output_attentions: true])
        Tycho.Kino.Attention.new(outputs, tokens: Tycho.Attention.tokens(tokenizer, inputs))

        # live, while training: a model whose output is the attention weights
        Tycho.Kino.Attention.new(attention_model, x_sample, tokens: token_lists)

    Rows of a map are the queries (the position that is looking), columns the keys (the
    positions it looks at); each row adds up to 1. The grid has one row per layer and
    one column per head, plus the mean of the heads and, for self-attention, the
    *rollout* through the layers (`Tycho.Attention.rollout/1`). Click a map to see
    it large, as a matrix or as lines from each token to the ones it attends to.

    ## Weights you already have

    `new(attentions, opts)` takes anything `Tycho.Attention.normalize/2` does: a
    Bumblebee output (asked for with `global_layer_options: [output_attentions: true]`),
    one tensor per layer, or one tensor `{layers, heads, q, k}`. When they have a batch
    axis, `tokens:` can be a list of token lists, one per row, to pick among them;
    `Tycho.Attention.tokens/2` makes them from Bumblebee inputs.

    ## While training

    `new(model, x, opts)` keeps the weights of every epoch (from the epoch events, like
    `Tycho.Kino.Attribution`) and runs `model` on a row of `x` when you look. It follows
    one training at a time: another that trains meanwhile is left out (and said so), one
    that goes on from an epoch keeps the epochs before it, and a new one starts over. `model`
    is an Axon model whose output is attention weights `{batch, heads, q, k}`, or a
    container of them (one per layer: build it with `Axon.container/1` from the layers
    of the model you train, so the parameter names match), or a Bumblebee model, whose
    output carries the attentions (the widget asks for them). It can also be a function
    `fn params, x_row -> attentions end`. `x` may be a tensor or a map of tensors (as
    Bumblebee's inputs are). An epoch slider goes back through training.

    Options:
      * `:tokens`: labels of the positions: a list (one input) or a list of lists (one
        per row of `x` or of the batch). Padding beyond the tokens is cut off: of the
        queries, and of the keys too when they are the same positions;
      * `:keys`: labels for the keys, when they differ from the queries
        (cross-attention): a list, or one per row like `:tokens`. Keys beyond them are
        cut off;
      * `:keep`: how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights, at least 3);
      * `:run`, `:id` (default `:tycho_attention`): as in the other widgets, for the live
        form.

    Rows of a map add up to 1 when they are the weights after the softmax and nothing
    is cut off: when they do not (scores before the softmax, or weight on padding that
    was cut off), the widget says how far they are. A model that gives NaN, or weights
    that are no longer numbers, is said in words.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "attention.js"

    alias Tycho.{Attention, History, Predict}
    alias Tycho.Kino.{Follow, Graph}

    @doc "See the moduledoc."
    def new(attentions, opts \\ [])

    def new(attentions, opts) when is_list(opts) do
      Tycho.Args.options!(opts, ~w(tokens keys keep run id)a, "Tycho.Kino.Attention.new/2")

      if is_struct(attentions, Axon) or is_function(attentions),
        do: raise(ArgumentError, "a model needs inputs: new(model, x, opts)")

      if Keyword.has_key?(opts, :keep), do: positive!(:keep, opts[:keep])

      tokens = tokens(opts[:tokens], "tokens")
      keys = tokens(opts[:keys], "keys")
      count = max(length(tokens || [nil]), length(keys || [nil]))

      # Normalize every example now: errors show up here, not in the browser.
      maps =
        for i <- 0..(count - 1) do
          attentions
          |> Attention.normalize(example: i)
          |> cut(tokens, keys, i)
          |> finite!("the attention weights#{if count > 1, do: " of example #{i}"}")
        end

      Kino.JS.Live.new(__MODULE__, %{
        client: client(tokens, keys, false),
        source: {:static, maps},
        keep: nil,
        map: nil
      })
    end

    def new(model, x, opts) do
      Tycho.Args.options!(opts, ~w(tokens keys keep run id)a, "Tycho.Kino.Attention.new/3")
      if Keyword.has_key?(opts, :keep), do: positive!(:keep, opts[:keep])
      tokens = tokens(opts[:tokens], "tokens")
      keys = tokens(opts[:keys], "keys")
      run = runner(model)
      rows = rows!(x)

      for {list, name} <- [{tokens, "tokens"}, {keys, "keys"}], list && length(list) > rows do
        raise ArgumentError,
              "#{name}: #{length(list)} lists, and x has #{rows} rows: give one per row of x"
      end

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client(tokens, keys, true),
          source: {:live, run, x, tokens, keys},
          keep: opts[:keep],
          # Axon is optional: from_axon/1 is only there with it.
          map: if(is_struct(model, Axon), do: apply(Tycho.Architecture, :from_axon, [model]))
        })

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_attention),
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch, :done] ->
            Kino.JS.Live.cast(
              widget,
              {:event, Map.take(meta, [:type, :run, :epoch]), self(), meta[:params]}
            )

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

    defp rows!(%Nx.Tensor{} = x) when tuple_size(x.shape) > 0, do: Nx.axis_size(x, 0)

    defp rows!(%{} = x) when not is_struct(x) and map_size(x) > 0,
      do: x |> Map.values() |> hd() |> rows!()

    defp rows!(other),
      do:
        raise(
          ArgumentError,
          "x: must be a tensor or a map of tensors (inputs), with a row per example, got: " <>
            inspect(other)
        )

    defp tokens(nil, _name), do: nil

    defp tokens([first | _] = lists, name) when is_list(first) do
      if Enum.all?(lists, &is_list/1),
        do: Enum.map(lists, &labels(&1, name)),
        else: tokens(:mixed, name)
    end

    defp tokens([_ | _] = list, name), do: [labels(list, name)]

    defp tokens(other, name) do
      raise ArgumentError,
            "#{name}: must be a list of labels, or a list of them per row, got: " <>
              inspect(other, limit: 5)
    end

    defp labels(list, name) do
      Enum.map(list, fn
        l when is_binary(l) or is_atom(l) or is_number(l) -> to_string(l)
        other -> raise ArgumentError, "#{name}: a label is #{inspect(other)}, not a text"
      end)
    end

    defp client(tokens, keys, live) do
      %{
        tokens: tokens,
        keys: keys,
        live: live,
        epochs: [],
        nothing: nil,
        left: nil
      }
    end

    # The padding goes: queries beyond the tokens, keys beyond theirs (the tokens, when
    # they are the same positions).
    defp cut(t, tokens, keys, i) do
      {_, _, q, k} = Nx.shape(t)
      tq = tokens && length(Enum.at(tokens, i) || hd(tokens))
      kq = if keys, do: length(Enum.at(keys, i) || hd(keys)), else: if(q == k, do: tq)

      if tq && tq > q,
        do: raise(ArgumentError, "tokens: #{tq} for #{q} positions#{at(tokens, i)}")

      if keys && kq > k,
        do: raise(ArgumentError, "keys: #{kq} for #{k} keys#{at(keys, i)}")

      t[[.., .., 0..((tq || q) - 1)//1, 0..((kq || k) - 1)//1]]
    end

    defp finite?(%Nx.Tensor{} = t) do
      Nx.Type.integer?(Nx.type(t)) or
        t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.any() |> Nx.to_number() == 0
    end

    defp finite?(%{} = map) when not is_struct(map),
      do: map |> Map.values() |> Enum.all?(&finite?/1)

    defp finite?(%{data: data}), do: finite?(data)
    defp finite?(_), do: true

    defp at([_], _i), do: ""
    defp at(_lists, i), do: " (example #{i})"

    defp finite!(t, what) do
      bad = t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.any() |> Nx.to_number()
      if bad == 1, do: raise(ArgumentError, "#{what} are not all numbers (NaN or infinity)")
      t
    end

    defp runner(fun) when is_function(fun, 2), do: fn params, x -> fun.(params, x) end

    if Code.ensure_loaded?(Axon) do
      defp runner(%{__struct__: Axon} = model) do
        # Bumblebee models only output their attention weights when asked; other models
        # ignore the option.
        {_init, predict} =
          Axon.build(model, mode: :inference, global_layer_options: [output_attentions: true])

        fn params, x -> predict.(Predict.model_state(params), x) end
      end
    end

    defp runner(other),
      do:
        raise(
          ArgumentError,
          "expected an Axon model or fn params, x -> attentions end, got: #{inspect(other)}"
        )

    @impl true
    def init(opts, ctx) do
      snapshots =
        case opts.source do
          {:static, _} -> [%{key: 0, epoch: nil, params: nil}]
          _ -> []
        end

      {:ok,
       assign(ctx,
         client: opts.client,
         source: opts.source,
         keep: opts.keep,
         map: opts.map,
         snapshots: snapshots,
         key: 1,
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
              "This training sends no weights, so there is no attention to show: see params: " <>
                "of Tycho.Axon.attach/2 or of Tycho.Loop."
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
    def handle_event("view", %{"example" => i, "key" => key}, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        try do
          unless is_integer(i) and i >= 0 and i < examples(a.client),
            do: raise(ArgumentError, "there is no example #{inspect(i)}")

          attentions = attentions(a.source, snap, i)

          send_event(
            ctx,
            ctx.origin,
            "maps",
            Map.merge(%{example: i, key: snap.key}, encode(attentions))
          )
        rescue
          e ->
            where = if snap.epoch, do: "At epoch #{snap.epoch + 1}", else: "At the start"
            message = Exception.message(e)
            message = if a.client.live, do: "#{where}: #{message}", else: message
            send_event(ctx, ctx.origin, "error", %{message: message})
        end
      end

      {:noreply, ctx}
    end

    defp examples(client), do: max(length(client.tokens || [nil]), length(client.keys || [nil]))

    defp attentions({:static, maps}, _snap, i), do: Enum.at(maps, i) || hd(maps)

    defp attentions({:live, run, x, tokens, keys}, snap, i) do
      snap.params
      |> run.(row(x, i))
      |> Attention.normalize(batch: true)
      |> cut(tokens, keys, i)
      |> answered!(snap.params)
    end

    # Where there are no numbers, the weights may be to blame.
    defp answered!(t, params) do
      finite!(t, "the attention weights")
    rescue
      e in ArgumentError ->
        if finite?(params),
          do: reraise(e, __STACKTRACE__),
          else:
            raise(
              ArgumentError,
              "the weights are not all numbers (NaN or infinity): the training diverged"
            )
    end

    defp row(%Nx.Tensor{} = x, i), do: x[i..i]
    defp row(%{} = inputs, i), do: Map.new(inputs, fn {k, t} -> {k, t[i..i]} end)

    # Every map scaled to its own maximum, as bytes; the maximum goes along, and how far
    # the rows are from adding up to 1.
    defp encode(t) do
      {layers, heads, q, k} = Nx.shape(t)
      t = Nx.backend_copy(t, Nx.BinaryBackend)
      means = Nx.mean(t, axes: [1])
      sums = Nx.sum(t, axes: [3])

      maps =
        for l <- 0..(layers - 1) do
          for h <- 0..(heads - 1), do: map(t[l][h])
        end

      %{
        layers: layers,
        heads: heads,
        q: q,
        k: k,
        maps: maps,
        means: for(l <- 0..(layers - 1), do: map(means[l])),
        rollout: if(q == k, do: map(Attention.rollout(t))),
        sums: [
          sums |> Nx.reduce_min() |> Nx.to_number(),
          sums |> Nx.reduce_max() |> Nx.to_number()
        ],
        negative: t |> Nx.reduce_min() |> Nx.to_number() < 0
      }
    end

    defp map(m) do
      max = m |> Nx.reduce_max() |> Nx.to_number()
      max = if is_number(max) and max > 0, do: max, else: 1.0

      bytes =
        m
        |> Nx.divide(max)
        |> Nx.multiply(255)
        |> Nx.round()
        |> Nx.clip(0, 255)
        |> Nx.as_type(:u8)
        |> Nx.to_binary()

      %{max: max, data: Base.encode64(bytes)}
    end

    defp epochs(ctx) do
      ctx.assigns.snapshots |> Enum.reverse() |> Enum.map(&Map.take(&1, [:key, :epoch]))
    end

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
