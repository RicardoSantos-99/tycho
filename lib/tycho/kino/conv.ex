if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Conv do
    @moduledoc """
    Inside a convolutional network, live: the filters of every convolution, epoch by
    epoch, and the feature maps they produce for an example you pick.

        Tycho.Kino.Conv.new(model, x_test, y: y_test, classes: ~w(0 1 2 3 4 5 6 7 8 9))

    * **Filters**: one small picture per filter (blue positive weights, red negative), a
      row per convolution. The slider goes back through the epochs; *change since
      start* shows what training added to the random initial filters, computed from the
      weights themselves. Click a filter to see it larger, with the size of its weights
      over the epochs.
    * **Feature maps**: pick an example among a few rows of `x`; each spatial layer
      shows one map per channel, dark blue where that channel's filter found its pattern,
      with the model's prediction for the example at that epoch. A clicked filter is
      outlined in the maps it produces.

    It needs the weights in the epoch events (the default of `Tycho.Axon.attach/2`), and
    reads kernels with channels last (Axon's default) or first (`channels: :first`). It
    follows one training at a time: another that trains meanwhile is left out (and said
    so), and one that goes on from an epoch keeps the epochs before it. Give it `run:` to
    pick which. See `Tycho.Conv` for the computation.

    Of a model with several inputs, `x` is the map Axon takes, `%{"photo" => photos, "age" =>
    ages}`: the picture of an example is that of the input the first convolution reads.

    Options:
      * `:examples`: how many rows of `x` can be picked (default 12, evenly spaced);
      * `:y`: their targets (one-hot or class indices), to show the true class;
      * `:classes`: names for the classes, by index;
      * `:image`: how to draw an example (see `Tycho.Image`; guessed by default);
      * `:max_filters`: filters shown per layer (default 64), `:max_channels`: input
        channels shown per filter (default 16), `:max_maps`: maps per layer (default 64);
      * `:keep`: how many epochs are kept for the slider (default: as many as fit in
        about 4 million weights, at least 3; older epochs are thinned, never dropped all);
      * `:run`: only follow this run;
      * `:id`: listener id (default `:tycho_conv`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "conv.js"

    alias Tycho.{Conv, History, Image, Inputs, Predict}
    alias Tycho.Kino.{Follow, Graph, Relay}

    @flush 200
    @who "Tycho.Kino.Conv"

    def new(model, x, opts \\ []) do
      Tycho.Args.options!(
        opts,
        ~w(examples y classes image max_filters max_channels max_maps keep run id)a,
        "Tycho.Kino.Conv.new/3"
      )

      for key <- ~w(examples max_filters max_channels max_maps keep)a,
          Keyword.has_key?(opts, key),
          do: positive!(key, opts[key])

      id = Keyword.get(opts, :id, :tycho_conv)
      x = Inputs.inputs!(x, model, "x")
      y = opts[:y] && Tycho.Args.tensor!(opts[:y], "y:")
      Tycho.Args.same_rows!(hd(Inputs.tensors(x)), y, {"x", "y:"})
      Predict.check_input!(model, x)
      maps = Conv.map_layers(model, x)
      convs = Conv.convolutions(model, x)

      if convs == [] do
        raise ArgumentError,
              if(Conv.filter_layers(model) == [],
                do: "the model has no convolution",
                else:
                  "#{@who} draws 2D convolutions (images), and those of this model are over " <>
                    "one or three dimensions"
              )
      end

      {x, [y], indices} = Inputs.sample(x, [y], Keyword.get(opts, :examples, 12))
      # An answer for each pixel is no prediction for the picture: the maps alone.
      positions? = Predict.positions?(model, x)
      if y, do: Predict.one_answer!(model, x, @who)
      outputs = if not positions?, do: Predict.outputs(model, x)
      labels = if y, do: Tycho.Examples.labels!(y, @who)

      if y do
        Predict.check_classes!(labels, outputs, @who)
        Predict.check_columns!(y, outputs, @who)
      end

      image = Keyword.get(opts, :image, true)
      # Of several inputs, the one that the first convolution reads.
      picture = Inputs.picture(x, image, Conv.reads(model, hd(convs).name))

      client = %{
        indices: indices,
        labels: labels,
        classes: Tycho.Args.class_names!(opts[:classes], outputs),
        images: picture && Image.option(picture, image),
        maps: Enum.map(maps, &Map.take(&1, [:name, :op, :h, :w, :channels, :source]))
      }

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          client: client,
          convs: convs,
          # Axon is optional: from_axon/1 is only there with it.
          map: apply(Tycho.Architecture, :from_axon, [model]),
          x: x,
          maps: Conv.maps(model, maps, max_channels: Keyword.get(opts, :max_maps, 64)),
          predict: if(not positions?, do: Predict.build(model)),
          filters: [
            max_out: Keyword.get(opts, :max_filters, 64),
            max_in: Keyword.get(opts, :max_channels, 16)
          ],
          keep: opts[:keep]
        })

      relay = Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch] ->
            # A key per run: those of one do not take the place of another's.
            key = if type == :epoch, do: {:epoch, Map.get(meta, :run), self()}
            Relay.cast(relay, {:event, brief(meta), self(), meta[:params]}, key)

          _measurements, %{type: :done} = meta ->
            Relay.cast(relay, {:event, brief(meta), self(), nil})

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

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         client: opts.client,
         convs: opts.convs,
         map: opts.map,
         x: opts.x,
         maps: opts.maps,
         predict: opts.predict,
         filter_opts: opts.filters,
         keep: opts.keep,
         snapshots: [],
         origin: nil,
         pending: [],
         key: 0,
         scheduled: false,
         follow: Follow.new(),
         nothing: nil,
         error: nil,
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      a = ctx.assigns

      {:ok,
       a.client
       |> Map.merge(notes(ctx))
       |> Map.put(:snapshots, a.snapshots |> Enum.reverse() |> Enum.map(&client_snapshot/1)), ctx}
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

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :error, :left])

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    defp restart(ctx, before) do
      kept =
        if before,
          do: Enum.filter(ctx.assigns.snapshots, &(&1.start or &1.epoch < before)),
          else: []

      ctx =
        assign(ctx,
          snapshots: kept,
          origin: if(kept != [], do: ctx.assigns.origin),
          pending: [],
          nothing: nil,
          error: nil
        )

      broadcast_event(ctx, "reset", Map.put(notes(ctx), :before, before))
      ctx
    end

    # The start is the network before any training: a snapshot of its own.
    defp show(ctx, %{type: type}, _params) when type not in [:start, :epoch], do: ctx

    defp show(ctx, meta, params) do
      params = if params == %{}, do: nil, else: params

      cond do
        params == nil and meta.type == :start ->
          ctx

        why = Graph.nothing(%{map: ctx.assigns.map}, params && Tycho.Landscape.data(params)) ->
          note(ctx, nothing: why)

        true ->
          ctx |> note(nothing: nil) |> snapshot(meta, params)
      end
    end

    defp snapshot(ctx, meta, params) do
      a = ctx.assigns
      start = meta.type == :start
      data = Predict.model_state(params).data
      origin = a.origin || Map.new(a.convs, &{&1.name, data[&1.name]["kernel"]})

      filters =
        for c <- a.convs do
          kernel = Tycho.Args.finite!(data[c.name]["kernel"], "the weights of #{c.name}")

          try do
            Conv.filters(
              kernel,
              a.filter_opts ++
                [layout: c.layout, groups: groups(c, kernel), since: origin[c.name]]
            )
          rescue
            e in ArgumentError ->
              reraise ArgumentError, "#{c.name}: #{Exception.message(e)}", __STACKTRACE__
          end
          |> Map.merge(%{name: c.name, input: c.input})
        end

      snap = %{key: a.key, epoch: meta[:epoch], start: start, filters: filters, params: params}
      max = a.keep || History.budget(count(data), 4_000_000, 3)

      ctx
      |> assign(
        key: a.key + 1,
        origin: origin,
        snapshots: History.push(a.snapshots, snap, max),
        pending: [snap | a.pending]
      )
      |> note(error: nil)
      |> schedule()
    rescue
      e ->
        at = if meta.type == :start, do: "At the start", else: "At epoch #{meta[:epoch] + 1}"
        note(ctx, error: "#{at}, #{Exception.message(e)}")
    end

    # Into how many groups a convolution splits its input channels.
    defp groups(%{in_channels: cin, layout: layout}, kernel) do
      k_in = elem(Nx.shape(kernel), if(layout == :first, do: 1, else: 2))
      if k_in > 0 and rem(cin, k_in) == 0, do: div(cin, k_in), else: 1
    end

    defp count(data) do
      data
      |> Map.values()
      |> Enum.flat_map(&Map.values/1)
      |> Enum.filter(&is_struct(&1, Nx.Tensor))
      |> Enum.map(&Nx.size/1)
      |> Enum.sum()
    end

    @impl true
    def handle_info(:flush, ctx) do
      a = ctx.assigns

      broadcast_event(ctx, "snapshots", %{
        added: a.pending |> Enum.reverse() |> Enum.map(&client_snapshot/1),
        kept: a.snapshots |> Enum.map(& &1.key) |> Enum.reverse()
      })

      {:noreply, assign(ctx, pending: [], scheduled: false)}
    end

    @impl true
    def handle_event("maps", %{"example" => i, "key" => key}, ctx) do
      a = ctx.assigns
      snap = Enum.find(a.snapshots, &(&1.key == key)) || List.first(a.snapshots)

      if snap do
        send_event(ctx, ctx.origin, "maps", maps(a, snap, i))
      end

      {:noreply, ctx}
    end

    # The maps of an example at a snapshot, and the prediction; what cannot be computed is
    # said in its place.
    defp maps(a, snap, i) do
      example = Inputs.slice(a.x, i, 1)
      at = if snap.start, do: "At the start", else: "At epoch #{snap.epoch + 1}"
      answer = %{example: i, key: snap.key, layers: [], probs: nil, note: nil}

      if Tycho.Args.whole(Inputs.tensors(example)) == [] do
        row = Enum.at(a.client.indices, i)
        %{answer | note: "Row #{row} of x has a NaN or an infinite: it has no maps."}
      else
        answer =
          try do
            %{answer | layers: a.maps.(snap.params, example)}
          rescue
            e -> %{answer | note: "#{at}, #{Exception.message(e)}"}
          end

        try do
          %{answer | probs: a.predict && probs(a.predict, snap.params, example)}
        rescue
          e -> %{answer | note: answer.note || "#{at}, #{Exception.message(e)}"}
        end
      end
    end

    defp probs(predict, params, example) do
      params
      |> predict.(example)
      |> Tycho.Args.finite!("the probabilities")
      |> Nx.to_flat_list()
      |> Enum.map(&Float.round(&1, 4))
    end

    defp schedule(%{assigns: %{scheduled: true}} = ctx), do: ctx

    defp schedule(ctx) do
      Process.send_after(self(), :flush, @flush)
      assign(ctx, scheduled: true)
    end

    defp client_snapshot(snap), do: Map.take(snap, [:key, :epoch, :start, :filters])
  end
end
