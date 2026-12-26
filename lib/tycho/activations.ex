defmodule Tycho.Activations do
  @moduledoc false
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [Axon, {Tycho.Topology, :named_nodes, 1}, {Tycho.Topology, :gather, 2}]}

  # What the units of the layers of a network output over a set of rows: which are dead
  # (a ReLU that is zero on every row), which are saturated (a tanh or a sigmoid at its
  # extremes on 95% of them), the range and a sample of the values. In batches, as a count
  # of dead units is only as good as the rows it looked at: on more of them, fewer are.

  alias Tycho.{Embeddings, Inputs, Predict, Topology}

  @batch 1024
  # Of the outputs of all the layers at once: 128 MB in f32.
  @most 32_000_000
  # And of all the rows, at every epoch: about 0.2 s for a small network on a CPU.
  @enough 100_000_000
  @norms ~w(batch_norm layer_norm group_norm instance_norm rms_norm)a
  @sample 1024
  @zero 1.0e-6

  @doc """
  One map per layer: `%{activation, units, rows, broken, dead, saturated, lo, hi, sample}`,
  `dead` and `saturated` the indices of those units, `broken` the first output that is no
  number (`:nan`, `:infinity`), or `nil`.
  """
  def summarize(topology, params, x) do
    params = if Inputs.rows(x) > @batch, do: elsewhere(params), else: params
    summarize(topology.layers, &Topology.forward(topology, params, &1), x, @batch)
  end

  # The weights come in plain Elixir, whose products take 15 s where those of EXLA take 0.4 (on
  # 200,000 rows): of more than a batch, on the backend in use. That of the weights leads.
  defp elsewhere(params) do
    case Nx.default_backend() do
      {Nx.BinaryBackend, _} -> params
      backend -> copied(params, backend)
    end
  end

  defp copied(%Nx.Tensor{} = t, backend), do: Nx.backend_copy(t, backend)

  defp copied(%{} = map, backend) when not is_struct(map),
    do: Map.new(map, fn {k, v} -> {k, copied(v, backend)} end)

  defp copied(other, _backend), do: other

  defp summarize(layers, forward, x, size) do
    rows = Inputs.rows(x)
    starts = Enum.to_list(0..(rows - 1)//size)
    values = max(1, div(@sample, length(starts)))

    starts
    |> Enum.map(fn start ->
      x
      |> batch(start, rows, size)
      |> forward.()
      |> Enum.zip_with(layers, &measure(&1, &2.activation, values))
    end)
    |> Enum.zip_with(fn parts -> parts |> Enum.reduce(&merge(&2, &1)) |> finish(rows) end)
    |> Enum.zip_with(layers, &Map.put(&1, :activation, &2.activation))
  end

  defp batch(x, 0, rows, size) when rows <= size, do: x
  defp batch(x, start, rows, size), do: Inputs.slice(x, start, min(size, rows - start))

  @doc """
  The same for any Axon model, of its layers with a kernel (dense, convolution, embedding...)
  that give one tensor: `{[%{name, activation, values}], fn params, x -> summary end}`, with
  `nil` for the function when there are none. An activation right after a layer, or after its
  normalization, is part of it, and its output what is measured (`activation` is `nil` without
  one). The units of a convolution are its channels, and a layer applied to each position of a
  row (each word) counts every position. `x` gives the shapes, and `values` is how many
  numbers a row has there. `only`: the layers with one of these activations.
  """
  def graph(model, x, only \\ nil) do
    nodes = Topology.named_nodes(model)
    followed = followed(nodes)

    found =
      for n <- nodes,
          kernel?(model.nodes[n.id]),
          {after_it, activation} = named(followed[n.id]),
          only == nil or activation in only do
        %{
          name: n.name,
          activation: activation,
          first: Keyword.get(n.opts || [], :channels) == :first,
          gives: (after_it || n).id
        }
      end

    {gathered, collect} = gather(model, found)

    shapes =
      if found == [],
        do: %{},
        else: gathered |> Axon.get_output_shape(Predict.template(x)) |> collect.()

    layers =
      for %{gives: id} = l <- found,
          is_struct(shapes[id], Nx.Tensor),
          do: Map.put(l, :values, Nx.size(shapes[id]))

    {layers, if(layers != [], do: measuring(model, layers))}
  end

  defp named(nil), do: {nil, nil}
  defp named(node), do: {node, to_string(node.op)}

  # The activation after each layer, straight or through normalizations: `%{id => node}`.
  defp followed(nodes) do
    activated = Embeddings.activated(nodes)

    # (Parents first: from the last to the first, what follows a normalization is known.)
    nodes
    |> Enum.reverse()
    |> Enum.filter(&(&1.op in @norms))
    |> Enum.reduce(activated, fn norm, followed ->
      with %{} = after_it <- followed[norm.id],
           [parent | _] = norm.parents,
           1 <- Enum.count(nodes, &(parent in &1.parents)),
           do: Map.put_new(followed, parent, after_it),
           else: (_ -> followed)
    end)
  end

  defp measuring(model, layers) do
    {gathered, collect} = gather(model, layers)
    {_init, predict} = Axon.build(gathered, mode: :inference)
    size = @most |> div(a_row(layers)) |> max(1) |> min(@batch)

    fn params, x ->
      state = Predict.model_state(params)

      forward = fn x ->
        out = Tycho.Busy.run(fn -> predict.(state, x) end) |> collect.()
        Enum.map(layers, &by_unit(out[&1.gives], &1.first))
      end

      summarize(layers, forward, x, size)
    end
  end

  defp a_row(layers), do: layers |> Enum.map(& &1.values) |> Enum.sum()

  @doc """
  How many of `rows` to look at at every epoch: all of them, unless the layers of a large
  network would give too much. Never less than 100.
  """
  def enough(layers, rows), do: min(rows, max(100, div(@enough, a_row(layers))))

  defp gather(model, layers),
    do: Topology.gather(model, layers |> Enum.map(&{&1.gives, &1.gives}) |> Enum.uniq())

  defp kernel?(%{parameters: parameters}) when is_list(parameters),
    do: Enum.any?(parameters, &match?(%{name: "kernel"}, &1))

  defp kernel?(_), do: false

  # `{rows, units}`: a unit is what a layer has of each position.
  defp by_unit(t, first?) do
    t = if first? and Nx.rank(t) > 2, do: channels_last(t), else: t
    if Nx.rank(t) == 1, do: Nx.new_axis(t, 1), else: flat(t)
  end

  defp flat(t), do: Nx.reshape(t, {:auto, Nx.axis_size(t, Nx.rank(t) - 1)})

  defp channels_last(t),
    do: Nx.transpose(t, axes: [0 | Enum.to_list(2..(Nx.rank(t) - 1))] ++ [1])

  defp measure(a, activation, values) do
    %{
      fixed: fixed_range(activation),
      lo: a |> Nx.reduce_min() |> Nx.to_number(),
      hi: a |> Nx.reduce_max() |> Nx.to_number(),
      peak: if(activation in ["relu", "relu6"], do: Nx.reduce_max(a, axes: [0])),
      extreme: with(%Nx.Tensor{} = mask <- extreme(activation, a), do: Nx.sum(mask, axes: [0])),
      units: Nx.axis_size(a, 1),
      seen: Nx.axis_size(a, 0),
      sample: a |> Nx.flatten() |> sample(values)
    }
  end

  defp merge(a, b) do
    %{
      a
      | lo: least(a.lo, b.lo),
        hi: most(a.hi, b.hi),
        peak: a.peak && Nx.max(a.peak, b.peak),
        extreme: a.extreme && Nx.add(a.extreme, b.extreme),
        seen: a.seen + b.seen,
        sample: a.sample ++ b.sample
    }
  end

  # NaN and infinities come as atoms, which compare as larger than any number.
  defp least(a, b), do: if(is_number(a) and is_number(b), do: min(a, b), else: odd(a, b))
  defp most(a, b), do: if(is_number(a) and is_number(b), do: max(a, b), else: odd(a, b))
  defp odd(a, b), do: if(is_number(a), do: b, else: a)

  defp finish(part, rows) do
    {lo, hi} =
      cond do
        part.fixed -> part.fixed
        part.lo >= 0 -> {0.0, max(part.hi, @zero)}
        true -> {part.lo, part.hi}
      end

    %{
      sample: part.sample,
      lo: lo,
      hi: hi,
      units: part.units,
      rows: rows,
      # NaN or infinite outputs: the units at zero or at the extremes are then not counted.
      broken: Enum.find([part.lo, part.hi], &(not is_number(&1))),
      dead: if(part.peak, do: part.peak |> Nx.less_equal(@zero) |> indices(), else: []),
      saturated:
        if(part.extreme,
          do: part.extreme |> Nx.greater_equal(0.95 * part.seen) |> indices(),
          else: []
        )
    }
  end

  defp fixed_range(act) when act in ["sigmoid", "hard_sigmoid", "softmax"], do: {0.0, 1.0}
  defp fixed_range(act) when act in ["tanh", "softsign", "hard_tanh"], do: {-1.0, 1.0}
  defp fixed_range(_), do: nil

  defp extreme(act, a) when act in ["tanh", "softsign", "hard_tanh"],
    do: Nx.greater(Nx.abs(a), 0.97)

  defp extreme(act, a) when act in ["sigmoid", "hard_sigmoid"],
    do: Nx.logical_or(Nx.less(a, 0.03), Nx.greater(a, 0.97))

  defp extreme(_, _), do: nil

  defp indices(mask) do
    for {1, i} <- mask |> Nx.to_list() |> Enum.with_index(), do: i
  end

  @doc "Up to `max` values of a flat tensor, spread over it, to five significant digits."
  def sample(flat, max \\ @sample) do
    flat |> spread(max) |> Nx.as_type(:f64) |> Nx.to_list() |> Enum.map(&significant/1)
  end

  @doc "The same, as a tensor, not rounded."
  def spread(flat, max) do
    n = Nx.size(flat)
    if n <= max, do: flat, else: Nx.take(flat, Nx.tensor(positions(n, max)))
  end

  @golden 0.6180339887498949

  @doc """
  Up to `max` positions of `n`, always the same ones: one in each of `max` equal
  stretches, at an offset that goes around the stretch by the golden ratio. At a fixed step
  they would fall on the same units of a layer: every 8th of the values of 16 units comes
  from two of them.
  """
  def positions(n, max) when n <= max, do: Enum.to_list(0..(n - 1)//1)

  def positions(n, max) do
    width = n / max

    0..(max - 1)
    |> Enum.map(fn i ->
      turn = i * @golden
      min(n - 1, trunc((i + turn - trunc(turn)) * width))
    end)
    |> Enum.dedup()
  end

  # Not to a fixed number of decimals: the gradients of a layer may all be below 1.0e-5.
  defp significant(v) when is_float(v) and v != 0.0 do
    digits = 4 - floor(:math.log10(abs(v)))
    if digits in 0..15, do: Float.round(v, digits), else: v
  end

  defp significant(v), do: v
end
