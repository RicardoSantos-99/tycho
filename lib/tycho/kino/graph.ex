if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Graph do
    @moduledoc """
    The network, drawn two ways and updated every epoch.

        Tycho.Kino.Graph.new(model, inputs: x, labels: y)

      * **Neurons**: for a chain of dense layers (an MLP), every unit of every layer and
        the connections between them. Small layers are circles; wide ones become grids of
        cells, and an input shaped like an image (`{nil, 28, 28, 1}` flattened by the
        model, or `:image`) is drawn as the image, which you can draw on. Pick a sample
        (or the next mistake) and the widget runs the network on it, with the weights of
        the epoch shown: color = activation, blue above zero and red below; the
        connections drawn are the strongest signals (`weight × input`). Hover a unit to
        see its strongest connections and, right after an image, the pattern its weights
        look for; click it to keep it highlighted.
      * **Map**: for any Axon model (convolutions, residual connections, attention,
        several inputs): one block per layer, with what it outputs and the parameters it
        holds, an activation or a dropout folded into the layer before it. Layers named
        with dots (`encoder.blocks.0.attention.query`, as in Bumblebee) are grouped into
        boxes; the outer levels start open while the map stays readable (about two dozen
        blocks), the deeper ones closed: click a group to open or close it, or find a
        layer by name. During training each layer is colored
        by how much it moved (the size of the last update relative to its weights),
        its gradient norm or its weight norm; click a layer for its numbers over the
        epochs and the histogram of its weights.

    The epoch slider goes back to any epoch already seen; ▶ replays them.

    Options:
      * `:view`: `:neurons` or `:map` to start with (default: neurons when the model is
        a chain of dense layers, map otherwise);
      * `:features`, `:classes`: names of the input and output units, for example
        `features: ["obstacle distance", "speed"], classes: ["jump", "duck"]`. The output chosen by the network is highlighted: the largest one or, with
        a sigmoid, every one above 0.5;
      * `:inputs`: an `{n, ...}` tensor of inputs to pick from (up to 1000 rows). Rows
        with more than one axis (`{n, 28, 28}`, `{n, 28, 28, 1}`) are images;
      * `:labels`: the right answers for those inputs (class indices with several
        outputs), to find mistakes and show the answer next to the output;
      * `:image`: `{height, width}` or `{height, width, channels}`: draw a flat input as
        an image;
      * `:activations`: how to show the activation above each layer: `:plot` (default, a
        small plot of the function), `:name` (a label with its name), `:both` or `false`;
      * `:thickness`: maximum edge width, in px (default `3`);
      * `:edges`: where edges end: at the node's `:center` (default) or at its `:border`;
      * `:shape`: neuron shape: `:circle` (default) or `:square`;
      * `:heatmaps`: `true` paints each neuron with a heatmap: for every point of the
        input plane, how much that neuron activates (needs the model). Looks best with
        `shape: :square`. A dot marks the current input;
      * `:axes`: which two inputs make the map's plane (default `{0, 1}`); the others
        stay fixed at the sliders' values;
      * `:resolution`: map pixels per side (default 24, from 8 to 64);
      * `:range`: `{min, max}` of the input sliders when there are no samples (default `{-1, 1}`);
      * `:layers`: explicit layer order, when there is no model;
      * `:run`: only listen to the training attached with this same `run:`;
      * `:id`: listener id (default `:tycho_graph`).

    Without a model, dense layers come from the events themselves, in natural name order
    (`dense_2` before `dense_10`), and only the weights are shown. The neuron view needs
    every weight of the network at every epoch: past #{1_500_000} weights only the map is
    drawn.
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "graph.js"

    @max_samples 1000
    @max_weights 1_500_000

    def new(model_or_opts \\ [], opts \\ [])

    def new(opts, []) when is_list(opts), do: new(nil, opts)

    def new(model, opts) do
      Tycho.Args.options!(
        opts,
        ~w(view features classes inputs labels image activations thickness edges shape heatmaps axes resolution range layers run id)a,
        "Tycho.Kino.Graph.new/2"
      )

      id = Keyword.get(opts, :id, :tycho_graph)
      {topology, map} = describe(model)
      topology = topology && with_image(topology, opts[:image], opts[:inputs])
      weights = topology && weights(topology)
      neurons? = model == nil or (topology != nil and weights <= @max_weights)

      view =
        case Keyword.get(opts, :view) do
          nil ->
            if(neurons?, do: "neurons", else: "map")

          :neurons when neurons? ->
            "neurons"

          :neurons ->
            raise ArgumentError,
                  ":view :neurons needs a chain of dense layers of at most #{@max_weights} weights"

          :map when map != nil ->
            "map"

          :map ->
            raise ArgumentError, ":view :map needs the model (an Axon model or a topology)"

          other ->
            raise ArgumentError, ":view must be :neurons or :map, got: #{inspect(other)}"
        end

      order =
        if topology,
          do: Enum.map(topology.layers, & &1.name),
          else: Keyword.get(opts, :layers)

      widget =
        Kino.JS.Live.new(__MODULE__, %{
          view: view,
          neurons: neurons?,
          map: map,
          inputs: Keyword.get(opts, :features, []),
          outputs: Keyword.get(opts, :classes, []),
          topology: topology,
          samples: samples(opts[:inputs]),
          labels: labels(opts[:labels]),
          range: Tuple.to_list(Keyword.get(opts, :range, {-1.0, 1.0})),
          activations: activations(Keyword.get(opts, :activations, :plot)),
          thickness: Keyword.get(opts, :thickness, 3),
          edges: edges(Keyword.get(opts, :edges, :center)),
          shape: shape(Keyword.get(opts, :shape, :circle)),
          heatmaps: Keyword.get(opts, :heatmaps, false) == true,
          axes: axes(Keyword.get(opts, :axes, {0, 1}), topology),
          resolution: Keyword.get(opts, :resolution, 24)
        })

      # The weights go through a relay, and become lists in the widget: a widget behind a
      # fast training skips epochs instead of slowing it down.
      relay = Tycho.Kino.Relay.start(widget)

      Tycho.listen(
        id,
        fn
          _measurements, %{type: :start} ->
            Tycho.Kino.Relay.cast(relay, :start)

          _measurements, %{type: :epoch, params: params} = meta ->
            message =
              {:snapshot, Map.get(meta, :epoch), neurons? && order, params, meta[:gradients]}

            Tycho.Kino.Relay.cast(relay, message, :epoch)

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    # {topology | nil, map | nil} from what new/2 was given.
    defp describe(nil), do: {nil, nil}

    defp describe(%{topology: t, architecture: a}),
      do: {t, a || (t && Tycho.Architecture.from_topology(t))}

    defp describe(%{nodes: [_ | _]} = map), do: {nil, map}

    defp describe(%{input: _, layers: _} = topology) do
      topology = Tycho.Topology.from(topology)
      {topology, Tycho.Architecture.from_topology(topology)}
    end

    defp describe(model) do
      if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
        topology =
          case Tycho.Topology.try_from(model) do
            {:ok, t} -> t
            :error -> nil
          end

        {topology, apply(Tycho.Architecture, :from_axon, [model])}
      else
        raise ArgumentError, "expected an Axon model or a topology, got: #{inspect(model)}"
      end
    end

    defp weights(%{input: %{units: n}, layers: layers}) do
      {_, total} =
        Enum.reduce(layers, {n, 0}, fn l, {prev, acc} -> {l.units, acc + (prev + 1) * l.units} end)

      total
    end

    # The input drawn as an image: from :image, from the topology (an input flattened by the
    # model) or from samples with more than one axis per row.
    defp with_image(topology, image, samples) do
      image =
        case {image, samples} do
          {{h, w}, _} ->
            [h, w, 1]

          {{h, w, c}, _} ->
            [h, w, c]

          {nil, %Nx.Tensor{shape: {_, h, w}}} ->
            [h, w, 1]

          {nil, %Nx.Tensor{shape: {_, h, w, c}}} when c in [1, 3] ->
            [h, w, c]

          {nil, _} ->
            topology.input[:image]

          {other, _} ->
            raise ArgumentError,
                  ":image must be {height, width} or {height, width, channels}, got: #{inspect(other)}"
        end

      cond do
        image == nil ->
          topology

        Enum.product(image) == topology.input.units ->
          put_in(topology, [:input, :image], image)

        true ->
          raise ArgumentError,
                "an image of #{Enum.join(image, "×")} has #{Enum.product(image)} values, the network has #{topology.input.units} inputs"
      end
    end

    defp activations(true), do: "plot"
    defp activations(f) when f in [false, nil], do: false
    defp activations(f) when f in [:plot, :name, :both], do: Atom.to_string(f)

    defp activations(f),
      do:
        raise(
          ArgumentError,
          ":activations must be :plot, :name, :both or false, got: #{inspect(f)}"
        )

    defp edges(e) when e in [:center, :border], do: Atom.to_string(e)

    defp edges(e),
      do: raise(ArgumentError, ":edges must be :center or :border, got: #{inspect(e)}")

    defp axes({a, b}, topology)
         when is_integer(a) and is_integer(b) and a != b and a >= 0 and b >= 0 do
      n = topology && topology.input.units

      if n && max(a, b) >= n do
        raise ArgumentError, ":axes #{inspect({a, b})} out of the network's #{n} inputs"
      end

      [a, b]
    end

    defp axes(e, _),
      do:
        raise(
          ArgumentError,
          ":axes must be {i, j} with two different input indices, got: #{inspect(e)}"
        )

    defp shape(s) when s in [:circle, :square], do: Atom.to_string(s)

    defp shape(s),
      do: raise(ArgumentError, ":shape must be :circle or :square, got: #{inspect(s)}")

    defp samples(nil), do: nil

    defp samples(%Nx.Tensor{} = t) do
      n = min(Nx.axis_size(t, 0), @max_samples)

      t
      |> Nx.slice_along_axis(0, n)
      |> Nx.reshape({n, :auto})
      |> Nx.as_type(:f32)
      |> Nx.to_list()
      |> Enum.map(fn row -> Enum.map(row, &round4/1) end)
    end

    defp labels(nil), do: nil

    defp labels(%Nx.Tensor{} = t),
      do:
        t
        |> Nx.flatten()
        |> Nx.slice_along_axis(0, min(Nx.size(t), @max_samples))
        |> Nx.to_list()

    @doc false
    def layers(params, order \\ nil) do
      dense =
        for {name, %{"kernel" => %Nx.Tensor{shape: {_, _}} = k} = p} <- params do
          bias =
            with %Nx.Tensor{} = b <- p["bias"], do: b |> Nx.to_flat_list() |> Enum.map(&round4/1)

          %{
            name: to_string(name),
            kernel: k |> Nx.to_list() |> Enum.map(fn r -> Enum.map(r, &round4/1) end),
            bias: bias
          }
        end

      case order do
        nil ->
          Enum.sort_by(dense, &Tycho.Topology.natural_order(&1.name))

        names ->
          by_name = Map.new(dense, &{&1.name, &1})
          for n <- names, l = by_name[to_string(n)], do: l
      end
    end

    # Weights travel as JSON: five significant digits are plenty to draw them and halve
    # the size of a snapshot.
    defp round4(x) when is_float(x),
      do: x |> :erlang.float_to_binary([{:scientific, 4}]) |> :erlang.binary_to_float()

    defp round4(x), do: x

    @impl true
    def init(opts, ctx),
      do:
        {:ok, assign(ctx, opts: opts, history: [], stats: [], previous: nil, previous_epoch: nil)}

    @impl true
    def handle_connect(ctx) do
      {:ok,
       %{
         opts: ctx.assigns.opts,
         history: Enum.reverse(ctx.assigns.history),
         stats: Enum.reverse(ctx.assigns.stats)
       }, ctx}
    end

    @impl true
    def handle_cast(:start, ctx) do
      broadcast_event(ctx, "reset", %{})
      {:noreply, assign(ctx, history: [], stats: [], previous: nil, previous_epoch: nil)}
    end

    def handle_cast({:snapshot, epoch, order, params, gradients}, ctx) do
      layers = if order == false, do: nil, else: layers(params, order)

      ctx =
        if layers do
          snap = %{epoch: epoch, layers: layers}
          broadcast_event(ctx, "snapshot", snap)
          max = Tycho.History.budget(numbers(layers))
          update(ctx, :history, &Tycho.History.push(&1, snap, max))
        else
          ctx
        end

      ctx =
        if ctx.assigns.opts.map do
          gap = Tycho.Kino.Relay.gap(epoch, ctx.assigns.previous_epoch)
          layers = stats(params, ctx.assigns.previous, gradients) |> per_epoch(gap)
          stats = %{epoch: epoch, layers: layers}
          broadcast_event(ctx, "stats", stats)
          assign(ctx, stats: [stats | ctx.assigns.stats], previous: params, previous_epoch: epoch)
        else
          ctx
        end

      {:noreply, ctx}
    end

    # When epochs were skipped, the change since the one before, per epoch.
    defp per_epoch(layers, 1), do: layers

    defp per_epoch(layers, gap) do
      Map.new(layers, fn
        {name, %{update: u} = s} when is_number(u) -> {name, %{s | update: u / gap}}
        other -> other
      end)
    end

    defp stats(params, previous, gradients) do
      Tycho.Architecture.layer_stats(params, previous, gradients)
    rescue
      _ -> %{}
    end

    defp numbers(layers),
      do: Enum.sum(for l <- layers, do: length(List.flatten(l.kernel)) + length(l.bias || []))
  end
end
