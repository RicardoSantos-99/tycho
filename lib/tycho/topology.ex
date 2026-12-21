defmodule Tycho.Topology do
  @moduledoc """
  The shape of a chained dense network: input, layers, units and activations.

      Tycho.Topology.from_axon(model)
      Tycho.Topology.new(2, [{6, :tanh}, {1, :sigmoid}])
      #=> %{
      #     input: %{name: "input", units: 2},
      #     layers: [
      #       %{name: "dense_0", units: 6, activation: "tanh"},
      #       %{name: "dense_1", units: 1, activation: "sigmoid"}
      #     ]
      #   }

  Names follow Axon's rule (`dense_0`, `dense_1`...), so they match the names of the
  parameters emitted during training.

  An activation given options in Axon (`Axon.leaky_relu(x, alpha: 0.3)`) keeps them:
  `%{name: "dense_0", units: 6, activation: "leaky_relu", options: %{alpha: 0.3}}`.

  Widgets accept either an Axon model or this map; use `new/2` when the network does not
  come from Axon (a hand-written perceptron, a genetic algorithm).
  """

  @doc """
  Builds a topology without Axon: `inputs` is the number of inputs and `layers`, a list
  of `{units, activation}`. Option `:input_name` (default `"input"`).

      iex> Tycho.Topology.new(2, [{3, :relu}, {1, :sigmoid}])
      %{
        input: %{name: "input", units: 2},
        layers: [
          %{name: "dense_0", units: 3, activation: "relu"},
          %{name: "dense_1", units: 1, activation: "sigmoid"}
        ]
      }
  """
  def new(inputs, layers, opts \\ []) when is_integer(inputs) and inputs > 0 do
    if layers == [], do: raise(ArgumentError, "the network needs at least one layer")

    %{
      input: %{name: Keyword.get(opts, :input_name, "input"), units: inputs},
      layers:
        layers
        |> Enum.with_index()
        |> Enum.map(fn
          {{u, activation}, i} when is_integer(u) and u > 0 ->
            %{name: "dense_#{i}", units: u, activation: to_string(activation)}

          {other, _} ->
            raise ArgumentError, "a layer must be {units, activation}, got: #{inspect(other)}"
        end)
    }
  end

  @doc false
  # The activations of every layer for the inputs `x` (`{samples, inputs}`), with the
  # parameters `params` (`%{"dense_0" => %{"kernel" => t, "bias" => t}, ...}`): a list
  # with one `{samples, units}` tensor per layer, the last being the output.
  def forward(topology, params, x) do
    topology = from(topology)
    h = Nx.as_type(x, :f32)
    h = if Nx.rank(h) > 2, do: Nx.reshape(h, {Nx.axis_size(h, 0), :auto}), else: h

    topology.layers
    |> Enum.map_reduce(h, fn %{name: name, activation: activation} = layer, h ->
      %{"kernel" => k} = p = Map.fetch!(params, name)
      z = Tycho.Linalg.dot(h, k)
      z = if b = p["bias"], do: Nx.add(z, b), else: z
      a = activate(z, activation, layer[:options])
      {a, a}
    end)
    |> elem(0)
  end

  @doc false
  # `options` are those of the layer's activation (`%{alpha: 0.3}`), or nil.
  def activate(z, name, options \\ nil)
  def activate(z, "linear", _), do: z
  def activate(z, "tanh", _), do: Nx.tanh(z)
  def activate(z, "sigmoid", _), do: Nx.sigmoid(z)
  def activate(z, "relu", _), do: Nx.max(z, 0)

  def activate(z, "leaky_relu", options),
    do: Nx.select(Nx.greater(z, 0), z, Nx.multiply(z, (options || %{})[:alpha] || 0.01))

  def activate(z, "softmax", _) do
    e = Nx.exp(Nx.subtract(z, Nx.reduce_max(z, axes: [-1], keep_axes: true)))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  def activate(z, name, options) do
    if Code.ensure_loaded?(Axon.Activations) do
      args = if options, do: [z, Keyword.new(options)], else: [z]
      apply(Axon.Activations, String.to_existing_atom(name), args)
    else
      raise ArgumentError, "activation #{name} requires Axon to be installed"
    end
  end

  @doc false
  # Like `from/1`, but returns `{:ok, topology}` or `:error` for models that are not a
  # chain of dense layers (convolutions, several inputs...).
  def try_from(model) do
    {:ok, from(model)}
  rescue
    ArgumentError -> :error
  end

  @doc false
  # The names of the layers of `model`, the input side first, as `kernel_layers/2` takes them:
  # of an Axon model, a topology, or what a recording knows of its model (`Tycho.Run.model/1`,
  # `Tycho.Architecture`). `nil` when nothing is known.
  def order(nil), do: nil
  def order(%{architecture: %{} = map}), do: order(map)
  def order(%{topology: topology}), do: order(topology)
  def order(%{nodes: nodes}) when is_list(nodes), do: for(%{layer: l} <- nodes, l, do: l)
  def order(%{layers: layers}) when is_list(layers), do: Enum.map(layers, & &1.name)

  if Code.ensure_loaded?(Axon) do
    def order(%Axon{} = model), do: model |> named_nodes() |> Enum.map(& &1.name)
  end

  def order(other),
    do:
      raise(
        ArgumentError,
        "expected an Axon model or a Tycho.Topology, got: #{inspect(other, limit: 5)}"
      )

  @doc false
  # The layers of `params` that have a `"kernel"` (dense, convolution...), as
  # `[{name, %{"kernel" => t, ...}}]`, and the recurrent ones, all whose kernels (those of the
  # input and those of the state, one per gate) come as a single flat one. In the given `order`
  # of names or, without one, in natural order (`dense_2` before `dense_10`). Weights kept
  # another way (a tuple, a tensor by name) have no layers to tell apart: none.
  def kernel_layers(params, order \\ nil)

  def kernel_layers(%{__struct__: Axon.ModelState, data: data}, order),
    do: kernel_layers(data, order)

  def kernel_layers(params, _order) when not is_map(params) or is_struct(params), do: []

  def kernel_layers(params, order) do
    layers =
      for {name, %{} = p} when not is_struct(p) <- params,
          p = with_kernel(p),
          do: {to_string(name), p}

    case order do
      nil ->
        Enum.sort_by(layers, fn {name, _} -> natural_order(name) end)

      names ->
        by_name = Map.new(layers)
        known = for n <- names, p = by_name[to_string(n)], do: {to_string(n), p}
        rest = Enum.reject(layers, fn {n, _} -> n in Enum.map(names, &to_string/1) end)
        known ++ Enum.sort_by(rest, fn {name, _} -> natural_order(name) end)
    end
  end

  defp with_kernel(%{"kernel" => %Nx.Tensor{}} = p), do: p

  defp with_kernel(p) do
    case for {name, t} <- tensors(p), name =~ "kernel", do: Nx.flatten(t) do
      [] -> nil
      kernels -> Map.put(p, "kernel", Nx.concatenate(kernels))
    end
  end

  @doc false
  # The weights of a layer, `[{name, t}]` in the order of their names. A recurrent layer keeps
  # them by gate (`%{"input_kernel" => %{"wif" => t}}`): `"input_kernel.wif"`. The keys of
  # random numbers, which some layers keep as well, are no weights.
  def tensors(%{} = params, prefix \\ "") do
    params
    |> Enum.sort()
    |> Enum.flat_map(fn
      {name, %Nx.Tensor{} = t} ->
        if elem(Nx.type(t), 0) in [:f, :bf], do: [{prefix <> to_string(name), t}], else: []

      {name, %{} = inner} when not is_struct(inner) ->
        tensors(inner, "#{prefix}#{name}.")

      _ ->
        []
    end)
  end

  @doc false
  def natural_order(name) do
    Regex.split(~r/(\d+)/, to_string(name), include_captures: true, trim: true)
    |> Enum.map(fn s ->
      case Integer.parse(s) do
        {n, ""} -> {0, n}
        _ -> {1, s}
      end
    end)
  end

  @doc false
  # Accepts a ready topology or an Axon model.
  def from(%{input: %{units: _}, layers: [_ | _]} = topology), do: topology

  def from(model) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon) do
      apply(__MODULE__, :from_axon, [model])
    else
      not_a_model!(model)
    end
  end

  @doc false
  def not_a_model!(fun) when is_function(fun),
    do:
      raise(
        ArgumentError,
        "this looks inside the layers of the model, and a prediction function has none to " <>
          "show: give the Axon model or the topology"
      )

  def not_a_model!(model),
    do: raise(ArgumentError, "expected an Axon model or a topology, got: #{inspect(model)}")

  if Code.ensure_loaded?(Axon) do
    @activations ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear
                    log_sigmoid log_softmax mish relu relu6 selu sigmoid silu softmax softplus
                    softsign tanh)a

    @ignored ~w(dropout alpha_dropout feature_alpha_dropout)a

    def from_axon(%Axon{output: output, nodes: nodes}) do
      {names, _} = name_nodes(output, nodes, {%{}, %{}})
      [first | rest] = path(output, nodes, [])

      unless first.op_name == :input do
        raise ArgumentError, "the network must start with an Axon.input/2"
      end

      # An image input flattened right away ({nil, 28, 28, 1} |> flatten) is a chain too:
      # its units are the pixels, and the image's shape is kept to draw it.
      {input, rest} =
        case {first.opts[:shape], rest} do
          {{_, h, w}, [%{op_name: :flatten} | rest]} when is_integer(h) and is_integer(w) ->
            {%{name: names[first.id], units: h * w, image: [h, w, 1]}, rest}

          {{_, h, w, c}, [%{op_name: :flatten} | rest]}
          when is_integer(h) and is_integer(w) and is_integer(c) ->
            {%{name: names[first.id], units: h * w * c, image: [h, w, c]}, rest}

          _ ->
            {%{name: names[first.id], units: input_units(first)}, rest}
        end

      layers =
        rest
        |> Enum.reduce([], fn node, layers -> add(node, names[node.id], layers) end)
        |> Enum.reverse()

      if layers == [], do: raise(ArgumentError, "the network has no dense layer")

      %{input: input, layers: layers}
    end

    # A dense layer without a bias (`use_bias: false`) says so: it has no bias parameter.
    defp add(%{op_name: :dense, meta: %{units: u} = meta}, name, layers) do
      layer = %{name: name, units: u, activation: "linear"}
      [if(meta[:use_bias] == false, do: Map.put(layer, :bias, false), else: layer) | layers]
    end

    defp add(%{op_name: op}, _name, layers) when op in @ignored, do: layers

    defp add(%{op_name: op} = node, name, [%{activation: "linear"} = last | rest])
         when op in @activations,
         do: [last |> Map.put(:activation, Atom.to_string(op)) |> options(node, name) | rest]

    defp add(%{op_name: op}, name, _layers) when op in @activations,
      do: raise(ArgumentError, "activation #{name} must come right after a dense layer")

    defp add(%{op_name: op}, name, _layers),
      do: raise(ArgumentError, "layer #{name} (#{inspect(op)}) is not supported yet")

    # The outputs of a layer are the last axis of two: over the other one, a softmax mixes
    # the samples.
    defp options(layer, %{op_name: op, opts: opts}, name) when op in [:softmax, :log_softmax] do
      if List.wrap(Keyword.get(opts, :axis, -1)) in [[-1], [1]],
        do: layer,
        else:
          raise(
            ArgumentError,
            "activation #{name} over axis #{inspect(opts[:axis])} is not supported"
          )
    end

    defp options(layer, %{opts: opts}, _name) do
      case for({k, v} when is_number(v) <- opts, k in [:alpha, :beta, :gamma], do: {k, v}) do
        [] -> layer
        given -> Map.put(layer, :options, Map.new(given))
      end
    end

    defp input_units(%{opts: opts} = node) do
      case opts[:shape] do
        {_, n} when is_integer(n) ->
          n

        other ->
          raise ArgumentError,
                "input #{inspect(node.name.(:input, %{}))} needs shape {nil, n}, got: #{inspect(other)}"
      end
    end

    @doc false
    # Every node of an Axon model, in the order Axon visits them (parents first), with
    # the name Axon gives it: [%{id, name, op, parents}].
    def named_nodes(%Axon{output: output, nodes: nodes}) do
      {names, _} = name_nodes(output, nodes, {%{}, %{}})
      {order, _} = visit(output, nodes, {[], MapSet.new()})

      order
      |> Enum.reverse()
      |> Enum.map(fn id ->
        node = nodes[id]
        %{id: id, name: names[id], op: node.op_name, parents: node.parent, opts: node.opts}
      end)
    end

    def named_nodes(model), do: not_a_model!(model)

    @doc false
    # The outputs of many nodes of `model` at once: `outputs` is `[{key, id}]`, and the result
    # `{axon, collect}`, where `collect` turns what `axon` gives into `%{key => output}`.
    #
    # Axon numbers the unnamed layers (`dense_0`, `dense_1`...) in the order it finds them,
    # which from several outputs is another one: the names are settled before, so that each
    # layer keeps its own weights. A container takes less than 128 outputs: past that, it is
    # one of containers.
    def gather(%Axon{output: output, nodes: nodes}, outputs) do
      {names, _} = name_nodes(output, nodes, {%{}, %{}})

      nodes =
        Map.new(nodes, fn {id, node} ->
          case names do
            %{^id => name} -> {id, %{node | name: fn _op, _counts -> name end}}
            _ -> {id, node}
          end
        end)

      case Enum.chunk_every(outputs, 100) do
        [_, _ | _] = parts ->
          containers = for {part, i} <- Enum.with_index(parts), do: {i, container(part, nodes)}

          {Axon.container(Map.new(containers)),
           fn out -> out |> Map.values() |> Enum.reduce(%{}, &Map.merge/2) end}

        _ ->
          {container(outputs, nodes), & &1}
      end
    end

    defp container(outputs, nodes),
      do: Axon.container(Map.new(outputs, fn {k, id} -> {k, %Axon{output: id, nodes: nodes}} end))

    defp visit(id, nodes, {_order, seen} = acc) do
      if MapSet.member?(seen, id) do
        acc
      else
        {order, seen} = Enum.reduce(nodes[id].parent, acc, &visit(&1, nodes, &2))
        {[id | order], MapSet.put(seen, id)}
      end
    end

    # Same naming rule as Axon: visit the parents first and count by op_name. A block used
    # again keeps its name, as it does its weights.
    defp name_nodes(id, nodes, {names, _counts} = acc) do
      if Map.has_key?(names, id) do
        acc
      else
        node = nodes[id]
        {names, counts} = Enum.reduce(node.parent, acc, &name_nodes(&1, nodes, &2))
        block = node.op == :block && {:block, node.opts[:block_id]}

        case counts do
          %{^block => name} ->
            {Map.put(names, id, name), counts}

          _ ->
            name = node.name.(node.op_name, counts)
            counts = Map.update(counts, node.op_name, 1, &(&1 + 1))
            {Map.put(names, id, name), if(block, do: Map.put(counts, block, name), else: counts)}
        end
      end
    end

    defp path(id, nodes, acc) do
      node = nodes[id]

      case node.parent do
        [] ->
          [node | acc]

        [parent] ->
          path(parent, nodes, [node | acc])

        _ ->
          raise ArgumentError,
                "only chained networks are supported for now; #{inspect(node.op_name)} has several inputs"
      end
    end
  end
end
