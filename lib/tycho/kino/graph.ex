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
        its gradient norm or its weight norm, gray for zero and red for NaN; click a layer
        for its numbers over the epochs and the histogram of its weights. The running averages of a batch
        normalization follow the data, not the gradient: they are left out of these numbers.

    The epoch slider goes back to the epochs already seen; ▶ replays them. Of a long
    training, or a large network, some are kept, spread over all of it.

    The widget follows one training at a time: another that trains meanwhile is left out, and
    the widget says so. Give each training its `run:` to pick which.

    Options:
      * `:view`: `:neurons` or `:map` to start with (default: neurons when the model is
        a chain of dense layers, map otherwise);
      * `:features`, `:classes`: names of the input and output units, for example
        `features: ["obstacle distance", "speed"], classes: ["jump", "duck"]`. A network
        with one output takes the name of that output, or those of both classes (`["no",
        "yes"]`). The output chosen by the network is highlighted: the largest one or, with
        a sigmoid, every one from 0.5 up (the largest one too when the labels give one class
        per row);
      * `:inputs`: an `{n, ...}` tensor of inputs to pick from (1000 rows at most, evenly
        spaced over all of them). Rows with more than one axis (`{n, 28, 28}`, `{n, 28, 28,
        1}`) are images;
      * `:labels`: the right answers for those inputs, to find mistakes and show the answer
        next to the output: class indices or one-hot rows, 0 and 1 with a single output, or a
        row of zeros and ones when each output is a label of its own. Without a sigmoid, a
        single output says 1 above zero. Other numbers are a target, shown next to the output:
        no answer is right or wrong;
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
      * `:layers`: the names of the layers in order, when there is no model;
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

    alias Tycho.Kino.Follow
    alias Tycho.Kino.Relay

    @max_samples 1000
    @max_weights 1_500_000

    # Of the snapshots of the weights: four million numbers, and of a network so large that
    # few fit in that, its first epoch, its last and one in between.
    @budget 4_000_000
    @least 3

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
      inputs = opts[:inputs] && Tycho.Args.tensor!(opts[:inputs], "inputs")
      labels = opts[:labels] && Tycho.Args.tensor!(opts[:labels], "labels")
      topology = topology && with_image(topology, opts[:image], inputs)
      weights = topology && weights(topology)
      none? = topology == nil and map == nil
      neurons? = none? or (topology != nil and weights <= @max_weights)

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

      order = order(topology, opts[:layers], none?)
      data = if topology, do: data(topology, inputs, labels), else: %{}

      widget =
        Kino.JS.Live.new(
          __MODULE__,
          Map.merge(data, %{
            view: view,
            neurons: neurons?,
            map: map,
            inputs: features(opts[:features], topology),
            outputs: classes(opts[:classes], topology),
            topology: topology,
            range: range(Keyword.get(opts, :range, {-1.0, 1.0})),
            activations: activations(Keyword.get(opts, :activations, :plot)),
            thickness: thickness(Keyword.get(opts, :thickness, 3)),
            edges: edges(Keyword.get(opts, :edges, :center)),
            shape: shape(Keyword.get(opts, :shape, :circle)),
            heatmaps: heatmaps(Keyword.get(opts, :heatmaps, false), topology),
            axes: axes(opts[:axes], topology),
            resolution: resolution(Keyword.get(opts, :resolution, 24)),
            unused: unused(opts, topology, neurons?)
          })
        )

      # The weights go through a relay, and become lists in the widget: a widget behind a
      # fast training skips epochs instead of slowing it down.
      relay = Relay.start(widget)
      order = neurons? && order

      Tycho.listen(
        id,
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch] ->
            weights = {order, Map.get(meta, :params), Map.get(meta, :gradients)}
            # A key per run: those of one do not take the place of another's.
            key = if type == :epoch, do: {:epoch, Map.get(meta, :run), self()}
            Relay.cast(relay, {:event, brief(meta), self(), weights}, key)

          _measurements, %{type: :done} = meta ->
            Relay.cast(relay, {:event, brief(meta), self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    # {topology | nil, map | nil} from what new/2 was given.
    defp describe(nil), do: {nil, nil}
    defp describe(%Tycho.Run{} = run), do: run |> Tycho.Run.model() |> describe()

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

    defp axes(nil, _topology), do: [0, 1]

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

    defp thickness(t) when is_number(t) and t > 0, do: t

    defp thickness(t),
      do: raise(ArgumentError, ":thickness must be a width in px, above zero, got: #{inspect(t)}")

    defp resolution(r) when is_integer(r) and r in 8..64, do: r

    defp resolution(r),
      do: raise(ArgumentError, ":resolution must be an integer from 8 to 64, got: #{inspect(r)}")

    defp range({a, b}) when is_number(a) and is_number(b) and a < b, do: [a, b]

    defp range(r),
      do: raise(ArgumentError, ":range must be {min, max}, two numbers, got: #{inspect(r)}")

    defp heatmaps(true, %{input: %{units: 1}}),
      do:
        raise(ArgumentError, ":heatmaps needs two inputs to make a plane, and the network has 1")

    defp heatmaps(h, _topology) when h in [true, false, nil], do: h == true

    defp heatmaps(h, _topology),
      do: raise(ArgumentError, ":heatmaps must be true or false, got: #{inspect(h)}")

    defp order(nil, nil, _none?), do: nil
    defp order(topology, nil, _none?), do: Enum.map(topology.layers, & &1.name)

    defp order(nil, [_ | _] = names, true) do
      if Enum.all?(names, &(is_binary(&1) or is_atom(&1))),
        do: names,
        else:
          raise(ArgumentError, ":layers must be the names of the layers, got: #{inspect(names)}")
    end

    defp order(_, names, true),
      do: raise(ArgumentError, ":layers must be the names of the layers, got: #{inspect(names)}")

    defp order(_, _, false),
      do: raise(ArgumentError, ":layers is for when there is no model: the one given has its own")

    defp features(nil, _topology), do: []

    defp features(names, topology) do
      names = Tycho.Args.names!(names, "features")
      n = topology && topology.input.units

      if n && length(names) != n,
        do: raise(ArgumentError, "features: has #{length(names)} names, the network #{n} inputs")

      Enum.map(names, &to_string/1)
    end

    defp classes(nil, _topology), do: []

    defp classes(names, topology) do
      names = names |> Tycho.Args.names!("classes") |> Enum.map(&to_string/1)
      n = topology && List.last(topology.layers).units

      # One output says one of two classes: its name, or the two.
      if (n && length(names) != n) and not (n == 1 and length(names) == 2),
        do: raise(ArgumentError, "classes: has #{length(names)} names, the network #{n} outputs")

      names
    end

    # What was given for the neurons, when there are none to draw: the widget says so.
    defp unused(opts, topology, neurons?) do
      if neurons? and topology != nil,
        do: [],
        else: for(k <- ~w(inputs labels image heatmaps)a, opts[k], do: k)
    end

    # The rows to pick from, those of a large set evenly spaced, so that sorted data shows
    # every part, and which ones they are.
    defp data(_topology, nil, nil), do: %{}

    defp data(_topology, nil, _labels),
      do: raise(ArgumentError, "labels: are the right answers for inputs:, which was not given")

    defp data(topology, inputs, labels) do
      n = topology.input.units
      rows = if Nx.rank(inputs) > 0, do: Nx.axis_size(inputs, 0), else: 1

      if Nx.rank(inputs) < 2 or div(Nx.size(inputs), rows) != n,
        do:
          raise(
            ArgumentError,
            "inputs: must have shape {rows, #{n}}, as the network has #{n} inputs, " <>
              "got: #{inspect(Nx.shape(inputs))}"
          )

      if labels, do: Tycho.Args.same_rows!(inputs, labels, {"inputs:", "labels:"})
      Tycho.Args.finite!(inputs, "inputs:")
      {[inputs, labels], idx} = Tycho.Args.sample([inputs, labels], @max_samples)
      {kind, answers} = answers(labels, topology)

      %{
        samples:
          inputs
          |> Nx.reshape({length(idx), :auto})
          |> Nx.as_type(:f32)
          |> Nx.to_list()
          |> Enum.map(fn row -> Enum.map(row, &round4/1) end),
        rows: idx,
        of: rows,
        labels: answers,
        answers: kind
      }
    end

    # What the labels are, and one per row: the class (`:class`), whether it is the one
    # (`:binary`, 0 or 1), the classes (`:classes`, a list of them) or numbers to come close
    # to (`:values`, a list of them).
    defp answers(nil, _topology), do: {nil, nil}

    defp answers(labels, topology) do
      units = List.last(topology.layers).units
      flat = Nx.reshape(labels, {Nx.axis_size(labels, 0), :auto})
      values = Nx.to_flat_list(flat)

      case {units, Tycho.Args.targets(labels)} do
        {1, :column} ->
          case Enum.uniq(values) -- [0, 1, 0.0, 1.0] do
            [] -> {:binary, Enum.map(values, &round/1)}
            [v] when v == -1 -> {:binary, Enum.map(values, &if(&1 > 0, do: 1, else: 0))}
            _ -> {:values, Enum.map(values, &[round4(&1)])}
          end

        {1, :classes} when elem(flat.shape, 1) == 2 ->
          {:binary, Tycho.Examples.labels!(labels, "labels:")}

        {_, kind} when kind != :columns ->
          classes = Tycho.Examples.labels!(labels, "labels:")

          if bad = Enum.find(classes, &(&1 >= units)),
            do:
              raise(
                ArgumentError,
                "labels: has class #{bad}, and the network has #{units} outputs, " <>
                  "for the classes 0 to #{units - 1}"
              )

          {:class, classes}

        _ ->
          width = elem(flat.shape, 1)

          if width != units,
            do:
              raise(
                ArgumentError,
                "labels: has #{width} columns, and the network has #{units} outputs"
              )

          if Enum.all?(values, &(&1 in [0, 1, 0.0, 1.0])) do
            {:classes,
             for row <- Nx.to_list(flat) do
               for {v, i} <- Enum.with_index(row), v == 1, do: i
             end}
          else
            {:values, for(row <- Nx.to_list(flat), do: Enum.map(row, &round4/1))}
          end
      end
    end

    @doc false
    def layers(params, order \\ nil) do
      params = Tycho.Landscape.data(params)
      params = if is_map(params) and not is_struct(params), do: params, else: %{}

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
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         opts: opts,
         history: [],
         stats: [],
         skip: Tycho.Architecture.states(opts.map),
         follow: Follow.new(),
         previous: nil,
         previous_epoch: nil,
         nothing: nil,
         error: nil,
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx) do
      {:ok,
       Map.merge(notes(ctx), %{
         opts: ctx.assigns.opts,
         history: Enum.reverse(ctx.assigns.history),
         stats: Enum.reverse(ctx.assigns.stats)
       }), ctx}
    end

    @impl true
    def handle_cast({:event, meta, pid, weights}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          ctx = assign(ctx, follow: follow, left: Follow.left_out(name, follow))
          broadcast_event(ctx, "notes", notes(ctx))
          {:noreply, ctx}

        {:clear, follow} ->
          ctx |> assign(follow: follow, left: nil) |> reset(nil) |> show(meta, weights)

        # The same one, from an epoch: what it had until there stays.
        {:goes_on, follow} ->
          ctx |> assign(follow: follow) |> reset(meta.epoch) |> show(meta, weights)

        {:keep, follow} ->
          ctx |> assign(follow: follow) |> show(meta, weights)
      end
    end

    # Starts over, keeping the epochs before `epoch`.
    defp reset(ctx, epoch) do
      before = fn list ->
        if epoch, do: Enum.filter(list, &(is_integer(&1.epoch) and &1.epoch < epoch)), else: []
      end

      ctx =
        assign(ctx,
          history: before.(ctx.assigns.history),
          stats: before.(ctx.assigns.stats),
          previous: nil,
          previous_epoch: nil,
          nothing: nil,
          error: nil
        )

      broadcast_event(ctx, "reset", Map.put(notes(ctx), :before, epoch))
      ctx
    end

    defp notes(ctx), do: Map.take(ctx.assigns, [:nothing, :error, :left])

    defp show(ctx, _meta, nil), do: {:noreply, ctx}

    # The weights it starts with: what those of its first epoch are compared with.
    defp show(ctx, %{type: :start}, {_, params, _}) do
      {:noreply, assign(ctx, previous: params && Tycho.Landscape.data(params))}
    end

    defp show(ctx, meta, {order, params, gradients}) do
      params = Tycho.Landscape.data(params)
      nothing = nothing(ctx.assigns.opts, params)

      ctx =
        if params == nil,
          do: ctx,
          else: ctx |> snapshot(meta, order, params) |> stats(meta, params, gradients)

      {:noreply, note(ctx, nothing: nothing, error: nil)}
    rescue
      e ->
        message = e |> Exception.message() |> String.split("\n") |> hd()
        epoch = (meta[:epoch] || 0) + 1
        {:noreply, note(ctx, error: "Epoch #{epoch} could not be drawn: #{message}")}
    end

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      if notes(next) != notes(ctx), do: broadcast_event(next, "notes", notes(next))
      next
    end

    defp snapshot(ctx, _meta, false, _params), do: ctx

    defp snapshot(ctx, meta, order, params) do
      case layers(params, order) do
        [] ->
          ctx

        layers ->
          snap = %{epoch: meta[:epoch], layers: layers}
          broadcast_event(ctx, "snapshot", snap)
          max = Tycho.History.budget(numbers(layers), @budget, @least)
          update(ctx, :history, &Tycho.History.push(&1, snap, max))
      end
    end

    defp stats(%{assigns: %{opts: %{map: nil}}} = ctx, _meta, _params, _gradients), do: ctx

    defp stats(ctx, meta, params, gradients) do
      a = ctx.assigns
      epoch = meta[:epoch]
      params = if is_map(params) and not is_struct(params), do: params, else: %{}

      layers =
        params
        |> Tycho.Architecture.layer_stats(a.previous, Tycho.Landscape.data(gradients), a.skip)
        |> per_epoch(Relay.gap(epoch, a.previous_epoch))

      if layers == %{} do
        ctx
      else
        stats = %{epoch: epoch, layers: layers}
        broadcast_event(ctx, "stats", stats)
        # A layer's numbers and histogram are about as many as 32 weights.
        max = Tycho.History.budget(32 * map_size(layers), @budget)

        assign(ctx,
          stats: Tycho.History.push(a.stats, stats, max),
          previous: params,
          previous_epoch: epoch
        )
      end
    end

    # When epochs were skipped, the change since the one before, per epoch.
    defp per_epoch(layers, 1), do: layers

    defp per_epoch(layers, gap) do
      Map.new(layers, fn
        {name, %{update: u} = s} when is_number(u) -> {name, %{s | update: u / gap}}
        other -> other
      end)
    end

    # Why there is nothing to draw, or not of this model; nil when there is.
    @doc false
    def nothing(_opts, nil) do
      "This training sends no weights, so there is nothing to draw of its epochs: see params: " <>
        "of Tycho.Axon.attach/2 or of Tycho.Loop."
    end

    def nothing(%{map: nil}, params) do
      if layers(params) == [],
        do:
          "No dense layer in the weights of this training, so there are no neurons to draw. " <>
            "Give the model, Tycho.Kino.Graph.new(model), to see its layers."
    end

    def nothing(%{map: %{nodes: nodes}}, params) do
      known = for %{layer: l} = n <- nodes, l, uniq: true, do: {l, n.params}
      sent = if is_map(params) and not is_struct(params), do: params, else: %{}

      different = for {layer, ps} <- known, reason = different(layer, ps, sent[layer]), do: reason

      case different do
        [] ->
          nil

        [first | _] ->
          "The weights of this training are not those of the model given here: #{first}" <>
            if(length(different) > 1, do: ", and #{length(different) - 1} more", else: "") <> "."
      end
    end

    defp different(layer, ps, %{} = sent) do
      tensors = Map.new(Tycho.Topology.tensors(sent))

      if tensors == %{} do
        "it has no layer #{layer}"
      else
        Enum.find_value(ps, fn p ->
          t = tensors[p.name]

          if t && Tuple.to_list(t.shape) != p.shape do
            "its #{layer} has a #{p.name} of #{Enum.join(Tuple.to_list(t.shape), "×")}, " <>
              "not #{Enum.join(p.shape, "×")}"
          end
        end)
      end
    end

    defp different(layer, _ps, _none), do: "it has no layer #{layer}"

    defp numbers(layers),
      do: Enum.sum(for l <- layers, do: length(List.flatten(l.kernel)) + length(l.bias || []))
  end
end
