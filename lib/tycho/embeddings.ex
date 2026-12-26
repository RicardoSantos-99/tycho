defmodule Tycho.Embeddings do
  # Axon is optional: these calls are only made with an Axon model.
  @compile {:no_warn_undefined,
            [
              Axon,
              Polaris.Optimizers,
              {Tycho.Topology, :named_nodes, 1},
              {Tycho.Topology, :gather, 2},
              {Tycho.Topology, :from_axon, 1}
            ]}

  @moduledoc """
  What each layer does with the data: the activations of a layer for a sample of inputs,
  projected to 2D or 3D with PCA, epoch by epoch. At the start the classes are mixed in
  every layer; as the network learns, the layers pull them apart, the later ones more.

      fun = Tycho.Embeddings.activations(model, ["tanh_0", "tanh_1"])
      acts = fun.(params, x)                         # %{"tanh_0" => {n, units}, ...}
      frame = Tycho.Embeddings.frame(acts, Tycho.Embeddings.labels(y))

  `Tycho.Kino.Embeddings` does this on every epoch and draws it; this module is the
  computation.

  Each frame is a PCA of that epoch's activations, turned to match the previous frame
  (orthogonal Procrustes) so the points move smoothly instead of flipping, and scaled to
  a fixed size: what changes is the shape of the cloud, not its scale. With each frame
  comes the share of the layer's variance carried by the components shown and how well
  a straight cut separates the classes in that layer (`linear/2`).
  """

  alias Tycho.{Inputs, Linalg, PCA, Predict, Topology}
  require Inputs

  # Layers that give the same values as their input at inference time.
  @same ~w(dropout alpha_dropout feature_alpha_dropout)a
  @activations ~w(celu elu exp gelu hard_sigmoid hard_silu hard_tanh leaky_relu linear
                  log_sigmoid log_softmax mish relu relu6 selu sigmoid silu softmax softplus
                  softsign tanh)a

  @doc """
  The layers worth projecting, in order: `[%{name, units, dims, op, output}]`, the input
  first (named `"input"`); `dims` is the shape of one example's output (`[units]` for a
  dense layer, `[h, w, channels]` for a convolution). Left out: layers with a single unit, dropout (the same as its input when
  predicting) and a layer whose only use is an activation right after it (the activation
  is shown instead). `x` gives the input shape. Of a model with several inputs it is the map
  Axon takes, and each input is a layer, `"user (input)"` for that named `"user"`.
  """
  def layers(model, x) do
    inputs =
      for {name, t} <- inputs(x),
          do: %{name: name, units: units(t), dims: dims(t), op: :input, output: false}

    Enum.filter(inputs ++ hidden(model, x), &(&1.units >= 2))
  end

  # A layer may have the name of an input.
  defp inputs(x) when Inputs.several(x), do: for({name, t} <- x, do: {"#{name} (input)", t})
  defp inputs(x), do: [{"input", x}]

  defp hidden(%{input: _, layers: layers}, _x) do
    last = length(layers) - 1

    for {%{name: name, units: units, activation: activation}, i} <- Enum.with_index(layers),
        do: %{
          name: name,
          units: units,
          dims: [units],
          op: String.to_atom(activation),
          output: i == last
        }
  end

  defp hidden(model, x) do
    nodes = Topology.named_nodes(model)

    followed = activated(nodes)

    candidates =
      Enum.reject(nodes, fn n ->
        # A container only gathers the inputs of the layer after it, as Axon.add does.
        # The state a recurrent layer starts from says nothing of the example.
        n.op in [:input, :container, :recurrent_state] or n.op in @same or
          is_map_key(followed, n.id)
      end)

    {gathered, collect} = gather(model, candidates)
    shapes = gathered |> Axon.get_output_shape(Predict.template(x)) |> collect.()

    # A layer of one's own may give several tensors at once.
    for n <- candidates,
        is_struct(shapes[n.name], Nx.Tensor),
        Nx.rank(shapes[n.name]) >= 1,
        do: %{
          name: n.name,
          units: units(shapes[n.name]),
          dims: dims(shapes[n.name]),
          op: n.op,
          output: n.id == model.output
        }
  end

  @doc false
  # Of the nodes whose only use is an activation right after them, that one: `%{id => node}`.
  def activated(nodes) do
    nodes
    |> Enum.flat_map(fn n -> for id <- Enum.uniq(n.parents), do: {id, n} end)
    |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
    |> Enum.flat_map(fn
      {id, [%{op: op} = n]} when op in @activations -> [{id, n}]
      _ -> []
    end)
    |> Map.new()
  end

  defp units(%Nx.Tensor{} = t), do: units(Nx.shape(t))
  defp units(shape), do: shape |> Tuple.delete_at(0) |> Tuple.product()

  defp dims(%Nx.Tensor{} = t), do: dims(Nx.shape(t))
  defp dims(shape), do: shape |> Tuple.delete_at(0) |> Tuple.to_list()

  defp gather(model, nodes), do: Topology.gather(model, Enum.map(nodes, &{&1.name, &1.id}))

  @doc """
  `fn params, x -> %{layer => activations} end` for the given layer names (as in
  `layers/2`); each tensor is `{samples, units}`.
  """
  def activations(%{input: _, layers: layers} = topology, names) do
    fn params, x ->
      outputs = topology |> Topology.forward(params, x) |> Enum.zip(layers)
      by_name = Map.new(outputs, fn {t, %{name: name}} -> {name, t} end)
      by_name |> Map.put("input", x) |> Map.take(names) |> Map.new(fn {k, t} -> {k, flat(t)} end)
    end
  end

  def activations(model, names) do
    outputs = outputs(model, names)
    fn params, x -> params |> outputs.(x) |> Map.new(fn {k, t} -> {k, flat(t)} end) end
  end

  @doc false
  def outputs(model, names) do
    nodes =
      model |> Topology.named_nodes() |> Enum.filter(&(&1.op != :input and &1.name in names))

    inner =
      if nodes != [] do
        {gathered, collect} = gather(model, nodes)
        {_init, predict} = Axon.build(gathered, mode: :inference)
        fn params, x -> Tycho.Busy.run(fn -> predict.(params, x) end) |> collect.() end
      end

    fn params, x ->
      outputs = if inner, do: inner.(Predict.model_state(params), x), else: %{}
      x |> inputs() |> Map.new() |> Map.take(names) |> Map.merge(outputs)
    end
  end

  defp flat(t), do: t |> Nx.as_type(:f32) |> Nx.reshape({Nx.axis_size(t, 0), :auto})

  @doc """
  How points are colored: `{:classes, [index]}` for one-hot or integer labels (up to 20
  distinct, or any number with `classes?`: someone who names the classes says that there
  are classes), `{:values, [number]}` otherwise. Of several values per row (several labels, or
  numbers), the first: give `y[[.., 2]]` for another. A picture or a mask per row is refused.
  """
  def labels(y, classes? \\ false)

  def labels(%Nx.Tensor{} = y, classes?) do
    flat = Nx.reshape(y, {Nx.axis_size(y, 0), :auto})

    case Tycho.Args.targets(y) do
      :column -> column_labels(flat, classes?)
      :classes -> {:classes, flat |> Nx.argmax(axis: 1) |> Nx.to_list()}
      :columns -> {:values, numbers(Nx.to_list(first!(y)))}
    end
  end

  defp first!(y) do
    if Tycho.Args.positions?(Nx.shape(y)),
      do:
        raise(
          ArgumentError,
          "the points are colored by one value per row, and y has shape " <>
            "#{inspect(Nx.shape(y))}: an answer for each position of a row. Give a label per " <>
            "row: the class that most of a mask has, say, or how much of it is not background"
        )

    Nx.reshape(y, {Nx.axis_size(y, 0), :auto})[[.., 0]]
  end

  defp column_labels(y, classes?) do
    values = y |> Nx.flatten() |> Nx.to_list()

    if Enum.all?(values, &(is_number(&1) and &1 == round(&1))) and
         (classes? or length(Enum.uniq(values)) <= 20),
       do: {:classes, Enum.map(values, &round/1)},
       else: {:values, numbers(values)}
  end

  defp numbers(values), do: Enum.map(values, &if(is_number(&1), do: &1 * 1.0, else: &1))

  @doc """
  One frame: for each layer, the 2D and 3D projections (`p2`, `p3`, aligned with the
  same layer in `previous`), the share of variance they carry (`explained2`,
  `explained3`) and `linear` (see `linear/2`).
  """
  def frame(activations, labels, previous \\ %{}) do
    Map.new(activations, fn {name, acts} ->
      {scores, explained} = PCA.fit(acts, 3)
      before = Map.get(previous || %{}, name, %{})
      p2 = scores[[.., 0..1]] |> PCA.normalize() |> PCA.align(before[:p2])
      p3 = scores |> PCA.normalize() |> PCA.align(before[:p3])

      {name,
       %{
         p2: p2,
         p3: p3,
         explained2: Enum.sum(Enum.take(explained, 2)),
         explained3: Enum.sum(explained),
         linear: linear(acts, labels)
       }}
    end)
  end

  @doc """
  How well a straight cut separates the classes in this layer: the accuracy of a linear
  classifier (ridge least squares on the standardized activations) on rows it has not
  seen. For continuous targets, the R² of a linear fit. This is what a layer is for: the
  input of a spiral is not linearly separable, the last hidden layer must be, since the
  output layer is linear on top of it.

  Each row is judged by the classifier fitted on all the others (leave one out, which least
  squares gives from a single fit). Judged on the rows it was fitted on, it would find
  classes in pure noise: with 500 rows of 128 units and 10 classes drawn at random, 62%
  right, where chance, and this function, give 10%. A layer that says nothing gets the
  share of the most common class. Rows that are nearly copies of each other (frames of a
  video) still help one another.

  Least squares is quick, and not the best cut there is. It says a rare class less often than
  it should (25 rows of 500 that one threshold sets apart perfectly may read 96%), of classes
  in order along one direction it misses the middle one, and it is held back where two units
  say nearly the same and the answer is in their difference. So a high number says that the
  classes are separable, and a low one does not say that they are not.

  Layers wider than #{128} units are first reduced by a fixed random projection (a very
  sparse one, Li et al., 2006): what is in one unit of thousands may be lost in it.
  """
  def linear(acts, {:classes, classes}) do
    ids = classes |> Enum.uniq() |> Enum.sort()
    index = ids |> Enum.with_index() |> Map.new()

    targets =
      Nx.equal(
        Nx.new_axis(Nx.tensor(Enum.map(classes, &index[&1])), 1),
        Nx.iota({1, length(ids)})
      )

    predicted = acts |> left_out(Nx.as_type(targets, :f32)) |> Nx.argmax(axis: 1)
    predicted |> Nx.equal(Nx.tensor(Enum.map(classes, &index[&1]))) |> Nx.mean() |> Nx.to_number()
  end

  def linear(acts, {:values, values}) do
    y = values |> Nx.tensor(type: :f32) |> Nx.new_axis(1)
    predicted = left_out(acts, y)
    total = y |> Nx.subtract(Nx.mean(y)) |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
    residual = y |> Nx.subtract(predicted) |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
    if total > 0, do: max(1 - residual / total, 0.0), else: 0.0
  end

  @wide 128

  # What a ridge fit says of each row when fitted without it. The fit to the centered
  # targets is H·y, H = A·(AᵀA + λ)⁻¹·Aᵀ, and without row i it says (ŷᵢ - hᵢᵢ·yᵢ) / (1 - hᵢᵢ).
  # The mean of the targets is kept from all the rows: left out too, each class would be a
  # little rarer for its own rows, and a layer that says nothing would get all of them
  # wrong instead of the share of a class.
  defp left_out(acts, targets) do
    n = Nx.axis_size(acts, 0)
    a = acts |> Nx.as_type(:f32) |> then(Nx.Defn.jit(&standardize/1)) |> narrow()
    mean = Nx.mean(targets, axes: [0], keep_axes: true)
    y = Nx.subtract(targets, mean)

    penalty = Nx.multiply(1.0e-3 * n + 1.0e-6, Nx.eye(Nx.axis_size(a, 1)))
    l = a |> Linalg.tdot(a) |> Nx.add(penalty) |> Nx.to_list() |> cholesky()
    weights = a |> Linalg.tdot(y) |> Nx.transpose() |> Nx.to_list() |> Enum.map(&solve(l, &1))
    fit = Linalg.dot(a, weights |> Nx.tensor(type: :f32) |> Nx.transpose())

    h = leverage(a, l)
    fit |> Nx.subtract(Nx.multiply(h, y)) |> Nx.divide(Nx.subtract(1, h)) |> Nx.add(mean)
  end

  # hᵢᵢ = |L⁻¹·aᵢ|², below 1 with any penalty.
  defp leverage(a, l) do
    {n, d} = Nx.shape(a)

    # On EXLA one product with L⁻¹ takes less than going through the rows. With few rows h is
    # close to 1, and what is left of it needs more digits than f32 has.
    if n > d and not Linalg.binary?(a) do
      # Column i of L⁻¹ is zero above its row i: the rows before it are left out.
      inverse =
        for i <- 0..(d - 1) do
          column = l |> Enum.drop(i) |> forward([1.0 | List.duplicate(0.0, d - 1 - i)])
          List.duplicate(0.0, i) ++ Enum.reverse(column)
        end

      a
      |> Linalg.dot(Nx.tensor(inverse, type: :f32))
      |> Linalg.square()
      |> Nx.sum(axes: [1], keep_axes: true)
      |> Nx.min(1 - 1.0e-6)
    else
      h =
        for row <- Nx.to_list(a) do
          z = forward(l, row)
          [min(dot(z, z, 0.0), 1 - 1.0e-6)]
        end

      Nx.tensor(h, type: :f32)
    end
  end

  defp standardize(a) do
    centered = Nx.subtract(a, Nx.mean(a, axes: [0]))
    # Each unit over its largest first: the squares of very small values would be zero. One
    # whose values are all the same is left at zero, with no more than f32 leaves of them.
    top = centered |> Nx.abs() |> Nx.reduce_max(axes: [0])
    level = a |> Nx.abs() |> Nx.reduce_max(axes: [0]) |> Nx.multiply(3.0e-7)
    spread = Nx.subtract(Nx.reduce_max(a, axes: [0]), Nx.reduce_min(a, axes: [0]))
    moves = Nx.greater(spread, level)
    unit = centered |> Nx.multiply(moves) |> Nx.divide(Nx.select(moves, top, 1.0))
    sd = unit |> Linalg.square() |> Nx.mean(axes: [0]) |> Nx.sqrt()
    Nx.divide(unit, Nx.select(moves, sd, 1.0))
  end

  defp narrow(a) do
    d = Nx.axis_size(a, 1)
    if d <= @wide, do: a, else: project(a, projection(d))
  end

  # A very sparse random projection (Li, Hastie and Church, 2006): each of the @wide
  # outputs sums about √d inputs with random signs. It keeps distances like a dense
  # Gaussian projection, at a √d-th of the cost on the binary backend. Fixed for a given
  # width (so frames compare), built once and kept.
  defp projection(d) do
    key = {__MODULE__, :projection, d}

    case :persistent_term.get(key, nil) do
      nil ->
        s = :math.sqrt(d)
        scale = :math.sqrt(s / d)
        state = :rand.seed_s(:exsss, {11, d, 2006})
        {columns, _} = Enum.map_reduce(1..@wide, state, &picked(&1, &2, d, s, scale))

        dense =
          columns
          |> Enum.map(&row(&1, d))
          |> IO.iodata_to_binary()
          |> Nx.from_binary(:f32, backend: Nx.BinaryBackend)
          |> Nx.reshape({@wide, d})

        projection = %{columns: columns, dense: dense}
        :persistent_term.put(key, projection)
        projection

      projection ->
        projection
    end
  end

  # The inputs that one output sums, one in √d of them: from each to the next, a step drawn at
  # once, so that of a layer of a hundred thousand units only those few are gone through.
  defp picked(_output, state, d, s, scale), do: picked(-1, state, d, s, scale, [])

  defp picked(i, state, d, s, scale, acc) do
    {u, state} = :rand.uniform_s(state)
    {sign, state} = :rand.uniform_s(state)
    i = i + 1 + trunc(:math.log(max(u, 1.0e-300)) / :math.log(1 - 1 / s))

    if i < d,
      do: picked(i, state, d, s, scale, [{i, if(sign < 0.5, do: scale, else: -scale)} | acc]),
      else: {Enum.reverse(acc), state}
  end

  defp row(column, d) do
    {parts, next} =
      Enum.map_reduce(column, 0, fn {i, w}, next ->
        {[<<0::size((i - next) * 32)>>, <<w::float-native-32>>], i + 1}
      end)

    [parts, <<0::size((d - next) * 32)>>]
  end

  defp project(a, %{columns: columns, dense: dense}) do
    project(a, columns, dense, Linalg.binary?(a))
  rescue
    # Non-finite values come out of Nx.to_list/1 as atoms.
    ArithmeticError -> dense(a, dense)
  end

  defp dense(a, dense),
    do: Nx.Defn.jit(&across/2).(a, Nx.backend_copy(dense, Nx.default_backend()))

  defp across(a, dense), do: Nx.dot(a, [1], dense, [1])

  defp project(a, columns, dense, binary?) do
    if binary? do
      a
      |> Nx.to_list()
      |> Enum.map(fn row ->
        row = List.to_tuple(row)

        for col <- columns,
            do: Enum.reduce(col, 0.0, fn {i, w}, acc -> acc + w * elem(row, i) end)
      end)
      |> Nx.tensor(type: :f32)
    else
      dense(a, dense)
    end
  end

  # Small linear systems on plain lists: they are no wider than the probe. G = L·Lᵀ, each
  # row of L as {its diagonal, the rest from the nearest column to the first}.
  defp cholesky(g) do
    Enum.reduce(g, [], fn row, done ->
      {before, [diagonal | _]} = Enum.split(row, length(done))

      rest =
        Enum.zip_reduce(before, done, [], fn g, {d, lj}, acc ->
          [(g - dot(acc, lj, 0.0)) / d | acc]
        end)

      done ++ [{:math.sqrt(max(diagonal - dot(rest, rest, 0.0), 1.0e-12)), rest}]
    end)
  end

  # x in L·Lᵀ·x = b.
  defp solve(l, b) do
    {x, []} =
      l
      |> Enum.reverse()
      |> Enum.reduce({[], forward(l, b)}, fn {d, row}, {x, [z | rest]} ->
        xi = z / d
        {[xi | x], Enum.zip_with(rest, row, fn z, l -> z - xi * l end)}
      end)

    x
  end

  # z in L·z = b, from its last element to the first.
  defp forward(l, b),
    do: Enum.zip_reduce(l, b, [], fn {d, row}, b, z -> [(b - dot(row, z, 0.0)) / d | z] end)

  defp dot([x | xs], [y | ys], sum), do: dot(xs, ys, sum + x * y)
  defp dot(_, _, sum), do: sum
end
