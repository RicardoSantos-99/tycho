defmodule Tycho.Architecture do
  alias Tycho.Linalg

  @moduledoc """
  The map of a network: its layers, how they connect, the shape each one outputs and the
  parameters it holds. `Tycho.Kino.Graph` draws it for any Axon model, chained or not
  (convolutions, residual connections, attention, several inputs).

      Tycho.Architecture.from_axon(model)
      #=> %{
      #     nodes: [
      #       %{id: "1", name: "x", op: "input", ops: ["input"], parents: [], shape: [nil, 784], ...},
      #       %{id: "2", name: "dense_0", op: "dense", ops: ["dense", "relu"], parents: ["1"],
      #         shape: [nil, 128], params: [%{name: "kernel", shape: [784, 128], size: 100352}, ...],
      #         size: 100480, ...},
      #       ...
      #     ],
      #     size: 101770
      #   }

  A recurrent layer gives its sequence and its last state; when only one of them is used,
  the layer is that one, and the state it starts from is left out. An activation or a
  dropout right after a layer is folded into it (`ops` lists them), as a reader thinks of
  "a dense layer with relu". A layer used in several places is a node in each of them, all
  with the same `:layer`, and its parameters count once. A block (`Axon.block/2`) is one
  node, with the parameters of all it holds.

  Shapes come from tracing the model, without running it: `nil` stands for a size the
  inputs leave open (the batch, a sequence length). When the model cannot be traced from
  the shapes of its inputs (one has none, say), the nodes have no shape and no parameters,
  and `:unknown` says why.

  `layer_stats/4` summarizes each layer's parameters at an epoch, to color the map.
  """

  if Code.ensure_loaded?(Axon) do
    @fold ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear log_sigmoid
             log_softmax mish relu relu6 selu sigmoid silu softmax softplus softsign tanh
             dropout alpha_dropout feature_alpha_dropout spatial_dropout)a
    @recurrent ~w(lstm gru conv_lstm)a

    @doc """
    The map of an Axon model: `%{nodes: [node], size: parameters}`, nodes in the order
    Axon runs them (parents first). Each node has `:id`, `:name`, `:op` (its main
    operation), `:ops` (with the ones folded into it), `:parents`, `:shape`, `:params`
    (`[%{name, shape, size}]`, with `state: true` in those the gradient does not move, such
    as the running averages of a batch normalization), `:size` and `:layer`, the name its
    parameters have in the model state.
    """
    def from_axon(%Axon{nodes: nodes} = model) do
      named = model |> Tycho.Topology.named_nodes() |> dissolve() |> without_starts()
      {shapes, params, states, unknown} = trace(model, named)
      children = children(named)

      # A node folds into its parent when it is an activation or a dropout, its parent is
      # a layer (not an input) and nothing else reads that parent.
      host =
        Enum.reduce(named, %{}, fn n, acc ->
          case n.parents do
            [p] when n.op in @fold ->
              parent = Enum.find(named, &(&1.id == p))

              if parent.op != :input and length(Map.get(children, p, [])) == 1,
                do: Map.put(acc, n.id, Map.get(acc, p, p)),
                else: acc

            # The sequence or the state of a recurrent layer, when it is all that is used.
            [p] when n.op == :elem ->
              parent = Enum.find(named, &(&1.id == p))

              if parent.op in @recurrent and length(Map.get(children, p, [])) == 1,
                do: Map.put(acc, n.id, p),
                else: acc

            _ ->
              acc
          end
        end)

      kept = Enum.reject(named, &Map.has_key?(host, &1.id))
      folded = Enum.group_by(Map.keys(host), &host[&1])
      by_id = Map.new(named, &{&1.id, &1})

      list =
        for n <- kept do
          extra = folded |> Map.get(n.id, []) |> Enum.sort() |> Enum.map(&by_id[&1])
          last = List.last(extra) || n
          node_params = if parameters?(nodes[n.id]), do: params[n.name]
          fixed = for path <- paths(states[n.name]), into: MapSet.new(), do: path

          ps =
            for {pname, t} <- Tycho.Topology.tensors(node_params || %{}) do
              p = %{name: pname, shape: Tuple.to_list(t.shape), size: Nx.size(t)}
              if pname in fixed, do: Map.put(p, :state, true), else: p
            end

          %{
            id: Integer.to_string(n.id),
            name: n.name,
            op: Atom.to_string(n.op),
            ops:
              for(%{op: op} <- [n | extra], op != :elem or n.op == :elem, do: Atom.to_string(op)),
            parents: Enum.map(n.parents, &Integer.to_string(Map.get(host, &1, &1))),
            shape: shapes[last.id],
            params: ps,
            size: Enum.sum(Enum.map(ps, & &1.size)),
            layer: if(ps != [] or (unknown && parameters?(nodes[n.id])), do: n.name)
          }
        end

      map = %{nodes: list, size: total(list)}
      if unknown, do: Map.put(map, :unknown, unknown), else: map
    end

    # A layer used twice has its parameters once.
    defp total(nodes),
      do: nodes |> Enum.uniq_by(&(&1.layer || &1.id)) |> Enum.map(& &1.size) |> Enum.sum()

    # The state a recurrent layer starts from (zeros, or drawn from a key) and its other
    # constants are part of it.
    defp without_starts(named) do
      children = children(named)
      ops = Map.new(named, &{&1.id, &1.op})

      starts =
        for n <- named,
            n.op in [:recurrent_state, :constant],
            readers = Map.get(children, n.id, []),
            readers != [] and Enum.all?(readers, &(ops[&1] in @recurrent)),
            into: MapSet.new(),
            do: n.id

      for n <- named,
          n.id not in starts,
          do: %{n | parents: Enum.reject(n.parents, &(&1 in starts))}
    end

    defp children(named) do
      Enum.reduce(named, %{}, fn n, acc ->
        Enum.reduce(n.parents, acc, &Map.update(&2, &1, [n.id], fn c -> [n.id | c] end))
      end)
    end

    # Axon gathers the inputs of an add or a concatenate in a container node: the map
    # draws the edges straight from those inputs.
    defp dissolve(named) do
      children = children(named)

      gone =
        for n <- named,
            n.op == :container,
            length(Map.get(children, n.id, [])) == 1,
            into: %{},
            do: {n.id, n.parents}

      resolve = fn resolve, id ->
        case gone do
          %{^id => parents} -> Enum.flat_map(parents, &resolve.(resolve, &1))
          _ -> [id]
        end
      end

      for n <- named,
          not Map.has_key?(gone, n.id),
          do: %{n | parents: Enum.flat_map(n.parents, &resolve.(resolve, &1))}
    end

    # A block has no parameters of its own: those of the layers in it come under its name.
    defp parameters?(%{op: op}) when op in [:block, :deferred], do: true
    defp parameters?(%{parameters: [_ | _]}), do: true
    defp parameters?(_), do: false

    # `["mean", "var"]`, or with a block's layers in between: `["batch_norm_0.mean", ...]`.
    defp paths(names) when is_list(names), do: Enum.map(names, &to_string/1)
    defp paths(%{} = m), do: for({k, v} <- m, p <- paths(v), do: "#{k}.#{p}")
    defp paths(_), do: []

    # Shapes of every node and of the parameters, from one trace of the whole model
    # (Axon's shape compiler: nothing runs). Inputs' open sizes (nil) are traced as 1 and
    # as 3: a size that changes between the two stays open.
    defp trace(%Axon{nodes: nodes} = model, named) do
      inputs = for %{id: id, name: name, op: :input} <- named, do: {name, nodes[id].opts[:shape]}

      case for({name, shape} <- inputs, not shape?(shape), do: name) do
        _ when inputs == [] ->
          {%{}, %{}, %{}, "the model has no input"}

        [] ->
          with {:ok, a, params, states} <- trace(model, named, inputs, 1),
               {:ok, b, _, _} <- trace(model, named, inputs, 3) do
            shapes = Map.new(a, fn {id, s} -> {id, open(s, Map.get(b, id))} end)
            {shapes, params, states, nil}
          else
            {:error, message} -> {%{}, %{}, %{}, "the model could not be traced: #{message}"}
          end

        [name | _] ->
          {%{}, %{}, %{},
           "the input #{inspect(name)} has no shape: give it one, as in " <>
             "Axon.input(#{inspect(name)}, shape: {nil, 4})"}
      end
    end

    defp trace(model, named, inputs, fill) do
      {gathered, collect} = Tycho.Topology.gather(model, Enum.map(named, &{&1.id, &1.id}))

      Enum.reduce_while([{:f, 32}, {:s, 64}], nil, fn type, failed ->
        try do
          templates = Map.new(inputs, fn {name, shape} -> {name, template(shape, fill, type)} end)
          {init, predict} = Axon.build(gathered, raise_on_none: false)
          me = self()
          ref = make_ref()

          fun = fn inputs ->
            state = init.(inputs, Axon.ModelState.empty())
            # Which parameters the gradient leaves alone: names, that a trace does not return.
            send(me, {ref, state.state})
            {state.data, predict.(state, inputs)}
          end

          {params, outputs} = Nx.Defn.jit(fun, compiler: Axon.Defn).(templates)
          states = receive do: ({^ref, states} -> states), after: (0 -> %{})
          {:halt, {:ok, outputs |> collect.() |> Map.new(&shape_of/1), params, states || %{}}}
        rescue
          e ->
            # What the numbers as they usually come say is clearer than what the integers do.
            {:cont, failed || {:error, e |> Exception.message() |> first_line()}}
        end
      end)
    end

    defp shape_of({id, out}), do: {id, dims(out)}

    # Axon's message starts with the layer it was at, and the reason comes after.
    defp first_line(message) do
      message
      |> String.split("\n", trim: true)
      |> Enum.map(&String.trim/1)
      |> Enum.reject(&(&1 == ""))
      |> Enum.take(2)
      |> Enum.join(" ")
      |> String.slice(0, 300)
    end

    # An input may be several tensors: a tuple or a map of shapes.
    defp shape?({}), do: true
    defp shape?(s) when is_tuple(s), do: dims?(s) or s |> Tuple.to_list() |> Enum.all?(&shape?/1)
    defp shape?(%{} = m) when not is_struct(m), do: m |> Map.values() |> Enum.all?(&shape?/1)
    defp shape?(_), do: false

    defp dims?(s), do: s |> Tuple.to_list() |> Enum.all?(&(&1 == nil or is_integer(&1)))

    defp template(s, fill, type) when is_tuple(s) do
      if dims?(s),
        do:
          s |> Tuple.to_list() |> Enum.map(&(&1 || fill)) |> List.to_tuple() |> Nx.template(type),
        else: s |> Tuple.to_list() |> Enum.map(&template(&1, fill, type)) |> List.to_tuple()
    end

    defp template(%{} = m, fill, type),
      do: Map.new(m, fn {k, v} -> {k, template(v, fill, type)} end)

    defp dims(%Nx.Tensor{shape: s}), do: Tuple.to_list(s)
    defp dims(%Axon.None{}), do: nil
    defp dims(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&dims/1)

    defp dims(%{} = m) when not is_struct(m),
      do: Map.new(m, fn {k, v} -> {to_string(k), dims(v)} end)

    defp dims(_), do: nil

    defp open(a, b) when is_list(a) and is_list(b) and length(a) == length(b) do
      if Enum.all?(a, &is_integer/1),
        do: Enum.zip_with(a, b, fn x, y -> if x == y, do: x, else: nil end),
        else: Enum.zip_with(a, b, &open/2)
    end

    defp open(%{} = a, %{} = b), do: Map.new(a, fn {k, v} -> {k, open(v, b[k])} end)
    defp open(a, _), do: a
  end

  @doc """
  The map of a chain of dense layers (`Tycho.Topology`), for networks built without
  Axon.

      iex> map = Tycho.Architecture.from_topology(Tycho.Topology.new(2, [{3, :relu}, {1, :sigmoid}]))
      iex> Enum.map(map.nodes, &{&1.name, &1.ops, &1.shape, &1.size})
      [{"input", ["input"], [nil, 2], 0}, {"dense_0", ["dense", "relu"], [nil, 3], 9}, {"dense_1", ["dense", "sigmoid"], [nil, 1], 4}]
      iex> map.size
      13
  """
  def from_topology(%{input: input, layers: layers}) do
    first = %{
      id: "0",
      name: input.name,
      op: "input",
      ops: ["input"],
      parents: [],
      shape: [nil | Map.get(input, :image) || [input.units]],
      params: [],
      size: 0,
      layer: nil
    }

    {nodes, _} =
      layers
      |> Enum.with_index(1)
      |> Enum.map_reduce(input.units, fn {l, i}, fan_in ->
        ps =
          [
            %{name: "bias", shape: [l.units], size: l.units},
            %{name: "kernel", shape: [fan_in, l.units], size: fan_in * l.units}
          ]
          |> Enum.reject(&(&1.name == "bias" and l[:bias] == false))

        node = %{
          id: Integer.to_string(i),
          name: l.name,
          op: "dense",
          ops: if(l.activation in ["linear", nil], do: ["dense"], else: ["dense", l.activation]),
          parents: [Integer.to_string(i - 1)],
          shape: [nil, l.units],
          params: ps,
          size: Enum.sum(Enum.map(ps, & &1.size)),
          layer: l.name
        }

        {node, l.units}
      end)

    nodes = [first | nodes]
    %{nodes: nodes, size: Enum.sum(Enum.map(nodes, & &1.size))}
  end

  @bins 24
  @sample 50_000

  @doc """
  Statistics of each layer's parameters, from the model state's `params`
  (`%{"dense_0" => %{"kernel" => t, "bias" => t}}`): for each layer, the norm of all its
  parameters (`:norm`), the mean and standard deviation of its weights (`:mean`, `:std`: of
  the kernel, or its largest tensor), a histogram of them (`:hist`, `%{lo, hi, counts}`), how
  many they are (`:size`) and, when given, the size of the last update relative to the
  weights now (`:update`, `‖Δw‖ / ‖w‖`; `previous`: the parameters at the epoch before) and
  the norm of the gradients (`:grad`; `gradients`, same layout as `params`). What NaN or
  infinite weights leave without a value is `nil`, and `:broken` says how many they are.

  `skip` is what not to count, `%{layer => [tensor]}`: the running averages of a batch
  normalization (`%{"batch_norm_0" => ["mean", "var"]}`, see `states/1`) are no weights,
  and move with the data.

  Of layers with more than #{@sample} weights the histogram counts a sample, from all over
  them; the rest uses every weight.
  """
  def layer_stats(params, previous \\ nil, gradients \\ nil, skip \\ %{}) do
    for {layer, %{} = ps} <- params,
        not is_struct(ps),
        name = to_string(layer),
        tensors = weights(ps, skip[name]),
        tensors != [],
        into: %{} do
      {_, main} = Enum.max_by(tensors, fn {k, t} -> {k == "kernel", Nx.size(t)} end)
      m = Linalg.moments(main)
      norm = norm(for {_, t} <- tensors, do: Linalg.norm(t))

      stats = %{
        norm: norm,
        mean: m && m.mean,
        std: m && m.std,
        hist: m && %{lo: m.min, hi: m.max, counts: histogram(main, m.min, m.max)},
        size: Enum.sum(for {_, t} <- tensors, do: Nx.size(t))
      }

      stats = if norm, do: stats, else: Map.put(stats, :broken, broken(tensors))

      changes =
        with %{} = before <- at(previous, layer) do
          before = before |> weights(skip[name]) |> Map.new()

          for {k, t} <- tensors, b = before[k], b.shape == t.shape, do: Linalg.distance(t, b)
        end

      stats =
        if changes in [nil, []], do: stats, else: update(stats, norm(changes), norm)

      case at(gradients, layer) do
        %{} = gs ->
          norms = for {_, g} <- weights(gs, skip[name]), do: Linalg.norm(g)
          if norms == [], do: {name, stats}, else: {name, Map.put(stats, :grad, norm(norms))}

        _ ->
          {name, stats}
      end
    end
  end

  @doc """
  The parameters of a map that the gradient does not move, as `layer_stats/4` takes them:
  `%{"batch_norm_0" => ["mean", "var"]}`.
  """
  def states(%{nodes: nodes}) do
    for %{layer: layer, params: ps} when layer != nil <- nodes,
        names = for(%{state: true, name: name} <- ps, do: name),
        names != [],
        into: %{},
        do: {layer, names}
  end

  def states(_), do: %{}

  defp at(%{} = params, layer) when not is_struct(params), do: params[layer]
  defp at(_, _), do: nil

  defp weights(params, skip),
    do: for({k, t} <- Tycho.Topology.tensors(params), k not in (skip || []), do: {k, t})

  defp update(stats, change, norm) when change == nil or norm == nil,
    do: Map.put(stats, :update, nil)

  defp update(stats, change, norm) when norm > 0, do: Map.put(stats, :update, change / norm)
  defp update(stats, change, _) when change == 0, do: Map.put(stats, :update, 0.0)
  # All its weights became zero: there is nothing to be relative to.
  defp update(stats, _, _), do: stats

  # Of a layer, from those of its tensors; nil when one of them is not a number.
  defp norm(norms) do
    if Enum.all?(norms, &is_number/1),
      do: norms |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt()
  end

  defp broken(tensors) do
    Enum.sum(
      for {_, t} <- tensors do
        t |> Nx.is_nan() |> Nx.logical_or(Nx.is_infinity(t)) |> Nx.sum() |> Nx.to_number()
      end
    )
  end

  defp histogram(main, lo, hi) do
    flat = main |> Nx.flatten() |> Tycho.Activations.spread(@sample) |> Nx.as_type(:f64)

    if hi > lo do
      # In two steps: the width of an interval far from zero may be all rounding.
      i =
        flat
        |> Nx.subtract(lo)
        |> Nx.divide(hi - lo)
        |> Nx.multiply(@bins)
        |> Nx.floor()
        |> Nx.as_type(:s32)
        |> Nx.clip(0, @bins - 1)
        |> Nx.to_flat_list()
        |> Enum.frequencies()

      for b <- 0..(@bins - 1), do: Map.get(i, b, 0)
    else
      [Nx.size(flat) | List.duplicate(0, @bins - 1)]
    end
  end
end
