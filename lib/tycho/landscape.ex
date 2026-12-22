defmodule Tycho.Landscape do
  @moduledoc """
  The loss landscape around a training, and the path the optimizer took on it.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  A network has thousands of weights, so its loss is a surface in thousands of
  dimensions. To look at it, take a plane through the weight space, the weights
  `origin + a·d₁ + b·d₂`, evaluate the loss over a grid of `(a, b)` and project each
  epoch's weights onto the plane (Li et al., "Visualizing the Loss Landscape of Neural
  Nets", 2018).

      result =
        Tycho.Landscape.compute(%{"adam" => adam_epochs, "sgd" => sgd_epochs},
          model: model,
          data: {x, y},
          loss: :binary_cross_entropy
        )

      result.loss         # rows over b, columns over a
      result.runs         # [%{run: "adam", points: [%{epoch, a, b, loss}]}, ...]

  `Tycho.Kino.Landscape` collects the epochs from training events and draws all of
  this in 2D and 3D; this module is the computation, usable on its own.

  ## Which plane

    * `plane: :pca` (default): the two directions along which the weights moved the
      most during training (PCA of every epoch of every run). The path is drawn
      faithfully, and `explained` says how much of the movement the plane captures. The
      origin is the last epoch of the `:center` run.
    * `plane: :random`: two random directions around the origin, scaled filter by filter
      to the size of the weights (the "filter normalization" of Li et al.), so the
      surface can be compared between networks: a narrow valley is a sharp minimum, a
      wide one a flat minimum. Paths barely show on it: random directions are almost
      orthogonal to the training. Biases and other vectors are kept fixed, so weights with
      no tensor of two or more axes have no random plane.

  ## Trajectories

  A list of epochs for a single run, or a map (or keyword list) `run => epochs`. Each
  epoch is a parameter map (as in the `:params` of epoch events, or an
  `Axon.ModelState`) or `%{epoch: n, params: params}`, in training order. Runs must
  share the same architecture; the others are left out and listed in `skipped`. So are the
  epochs whose weights broke (NaN, infinite, or too large to measure a distance with), in
  `broken`.

  ## Options

    * `:model`, `:data` (`{x, y}`) and `:loss` (an `Axon.Losses` name or a
      `(y, predicted) -> scalar` function): what to evaluate; or `:evaluate`, a
      `params -> number` function, for anything else;
    * `:samples`: rows of `:data` used (default 512), evenly spaced: each grid point is
      one forward pass over them;
    * `:resolution`: grid points per side (default 31, so 961 evaluations);
    * `:plane`: `:pca` (default) or `:random`;
    * `:center`: run whose last epoch is the origin (default: the first run);
    * `:margin`: `:pca` only: how far the grid goes beyond the paths, as a fraction of
      their extent (default 0.3);
    * `:span`: `:random` only: the grid goes from `-span` to `span` (default 1.0, the
      size of the weights themselves);
    * `:seed`: for the random directions (default 0);
    * `:on_progress`: `fn done, total -> ... end`, called after each row of the grid.

  Options that make no sense (a resolution under 2, a negative margin, a loss Axon does
  not have) raise before any work.

  A cross entropy (`:binary_cross_entropy`, `:categorical_cross_entropy`) after the
  sigmoid or softmax that ends the model is computed from the scores before it, as Axon
  does in training: from the probabilities, Axon clips them, and the loss of a confident
  mistake would be capped (at about 16 for the binary one).

  A PCA plane needs at least 3 epochs that moved: with fewer, the plane is random
  (`plane` in the result says which). If the weights moved along a straight line, the
  second direction is a random one across it.

  ## Result

  `%{plane, a, b, loss, explained, origin, runs, skipped, broken}`: `a` and `b` are the grid
  coordinates, `loss` a list of rows (one per `b`, one value per `a`; `nil` where the
  loss is not finite), `explained` the fraction of the movement along each PCA direction
  (`nil` for random planes), `origin` `%{run, epoch}`, and every point of `runs` has the
  epoch's coordinates and its real loss (the weights are seldom exactly on the plane, so
  it may differ from the surface under it). `broken` has the `%{run, epoch}` left out.
  """

  @samples 512

  defmodule Plane do
    @moduledoc false
    # origin: params map; vector: flat origin; directions: {P, 2}; solve: {2, 2} inverse of
    # DᵀD (coordinates by least squares, since random directions are not orthonormal).
    defstruct [:kind, :spec, :origin, :vector, :directions, :solve, :explained, :center]
  end

  @doc "Computes the landscape (see the moduledoc)."
  def compute(trajectories, opts) do
    check!(opts)
    evaluate = evaluator(opts)
    {runs, broken} = trajectories |> normalize() |> whole()
    {runs, skipped} = compatible(runs, opts)
    plane = plane(runs, opts)

    paths =
      Enum.map(runs, fn {run, epochs} ->
        points =
          Enum.map(epochs, fn %{epoch: epoch, params: params} ->
            {a, b} = project(plane, params)
            %{epoch: epoch, a: a, b: b, loss: finite(evaluate.(params))}
          end)

        %{run: run, points: points}
      end)

    {as, bs} = grid(plane, paths, opts)
    rows = surface(plane, evaluate, as, bs, Keyword.get(opts, :on_progress))

    %{
      plane: plane.kind,
      a: as,
      b: bs,
      loss: rows,
      explained: plane.explained,
      origin: plane.center,
      runs: paths,
      skipped: skipped,
      broken: broken
    }
    |> Map.put(:__plane__, plane)
  end

  @doc false
  # The options that make no sense, refused before any work.
  def check!(opts) do
    check(opts, :resolution, &(is_integer(&1) and &1 >= 2), "an integer of 2 or more")
    check(opts, :margin, &(is_number(&1) and &1 >= 0), "a number of 0 or more")
    check(opts, :span, &(is_number(&1) and &1 > 0), "a number above 0")
    check(opts, :seed, &is_integer/1, "an integer")
    check(opts, :plane, &(&1 in [:pca, :random]), ":pca or :random")
    check(opts, :on_progress, &is_function(&1, 2), "a function of 2 arguments, done and total")

    check(
      opts,
      :evaluate,
      &is_function(&1, 1),
      "a function of the weights, fn params -> loss end"
    )

    check(
      opts,
      :loss,
      &((is_atom(&1) and Code.ensure_loaded?(Axon.Losses) and
           function_exported?(Axon.Losses, &1, 3)) or is_function(&1, 2)),
      "the name of a function of Axon.Losses or fn y, predicted -> loss end"
    )

    :ok
  end

  defp check(opts, key, ok?, what) do
    case Keyword.fetch(opts, key) do
      {:ok, value} ->
        unless ok?.(value),
          do: raise(ArgumentError, "#{key}: must be #{what}, got: #{inspect(value)}")

      :error ->
        :ok
    end
  end

  @doc false
  def evaluator(opts) do
    case Keyword.fetch(opts, :evaluate) do
      {:ok, fun} when is_function(fun, 1) ->
        fn params -> fun.(params) |> number() end

      :error ->
        model = opts[:model] || raise ArgumentError, "needs :model (or :evaluate)"
        {x, y} = opts[:data] || raise ArgumentError, "needs :data, a {x, y} tuple"
        Tycho.Args.same_rows!(x, y)
        name = opts[:loss] || raise(ArgumentError, "needs :loss")
        {[x, y], rows} = Tycho.Args.sample([x, y], Keyword.get(opts, :samples, @samples))
        {model, loss} = loss_function(model, name)
        predict = Tycho.Predict.run(model, rows)

        fn params ->
          Tycho.Busy.run(fn -> loss.(y, scores(predict, params, x)) |> number() end)
        end
    end
  end

  # Weights without a layer of the model: Axon names the layer under EXLA, and without it
  # raises a KeyError that prints every weight.
  defp scores(predict, params, x) do
    predict.(params, x)
  rescue
    e in KeyError ->
      raise ArgumentError,
            "the weights have no #{inspect(e.key)}, a layer of the model: every layer's " <>
              "weights are needed"
  end

  # A cross entropy after the sigmoid or softmax that ends the model is taken from the
  # scores before it, as Axon does in training: from the probabilities, outside `defn`,
  # Axon clips them, and the loss of a confident mistake was capped (at about 16 for the
  # binary one) where training measures it whole.
  @from_logits %{binary_cross_entropy: :sigmoid, categorical_cross_entropy: :softmax}

  defp loss_function(model, name) when is_atom(name) do
    case before(model, @from_logits[name]) do
      nil ->
        {model, fn y, p -> apply(Axon.Losses, name, [y, p, [reduction: :mean]]) end}

      scores ->
        {scores,
         fn y, z -> apply(Axon.Losses, name, [y, z, [reduction: :mean, from_logits: true]]) end}
    end
  end

  defp loss_function(model, fun) when is_function(fun, 2), do: {model, fun}

  # The model without its last activation, when that activation is `op`.
  defp before(%{__struct__: Axon, output: id, nodes: nodes} = model, op) when op != nil do
    case nodes[id] do
      %{op_name: ^op, parent: [parent]} -> %{model | output: parent}
      _ -> nil
    end
  end

  defp before(_model, _op), do: nil

  defp number(%Nx.Tensor{} = t), do: t |> Nx.mean() |> Nx.to_number()
  defp number(n) when is_number(n) or n in [:nan, :infinity, :neg_infinity], do: n

  defp number(other) do
    raise ArgumentError,
          "the loss must be a number or a tensor, got: #{inspect(other, limit: 5)}"
  end

  defp finite(n) when is_float(n) or is_integer(n), do: n * 1.0
  defp finite(_), do: nil

  ## Trajectories

  @doc false
  # [{run, [%{epoch, params}]}], keeping the order of the runs.
  def normalize(trajectories) when is_map(trajectories) and not is_struct(trajectories),
    do: trajectories |> Enum.sort_by(&run_key/1) |> normalize_runs()

  def normalize([{_, list} | _] = trajectories) when is_list(list),
    do: normalize_runs(trajectories)

  def normalize(epochs) when is_list(epochs), do: normalize_runs([{nil, epochs}])

  defp run_key({run, _}), do: to_string(run)

  defp normalize_runs(runs) do
    for {run, epochs} <- runs do
      epochs =
        epochs
        |> Enum.with_index()
        |> Enum.map(fn
          {%{params: params} = e, i} -> %{epoch: Map.get(e, :epoch, i), params: data(params)}
          {params, i} -> %{epoch: i, params: data(params)}
        end)

      {run, epochs}
    end
    |> Enum.reject(fn {_, epochs} -> epochs == [] end)
  end

  @doc false
  def data(%{__struct__: Axon.ModelState, data: data}), do: data
  def data(params), do: params

  # Without the epochs that have no place on a plane.
  defp whole(runs) do
    {kept, broken} =
      Enum.map_reduce(runs, [], fn {run, epochs}, broken ->
        {ok, no} = Enum.split_with(epochs, &whole?(&1.params))
        {{run, ok}, broken ++ Enum.map(no, &%{run: run, epoch: &1.epoch})}
      end)

    kept = Enum.reject(kept, fn {_, epochs} -> epochs == [] end)

    if kept == [] and broken != [],
      do:
        raise(
          ArgumentError,
          "the weights are not all numbers (NaN or infinite) in any epoch: did the training diverge?"
        )

    {kept, broken}
  end

  @doc false
  # Finite weights whose squares still fit in an f32.
  def whole?(params) do
    params
    |> data()
    |> leaves([])
    |> Enum.all?(fn {_, t} ->
      norm = Tycho.Linalg.norm(t)
      is_number(norm) and norm < 1.0e18
    end)
  end

  # Runs with the same parameters as the first one (the :center run when given).
  defp compatible([], _), do: raise(ArgumentError, "no trajectory to draw")

  defp compatible(runs, opts) do
    runs =
      case Keyword.fetch(opts, :center) do
        {:ok, center} ->
          {first, rest} = Enum.split_with(runs, fn {run, _} -> run == center end)
          if first == [], do: raise(ArgumentError, "no run named #{inspect(center)}")
          first ++ rest

        :error ->
          runs
      end

    [{_, [%{params: reference} | _]} | _] = runs
    spec = spec(reference)

    if spec == [],
      do: raise(ArgumentError, "the weights have no floating-point tensor to move along")

    {ok, skipped} =
      Enum.split_with(runs, fn {_, epochs} -> Enum.all?(epochs, &(spec(&1.params) == spec)) end)

    {ok, Enum.map(skipped, &elem(&1, 0))}
  end

  ## Flat vectors

  @doc false
  # The floating-point tensors of a parameter map, in a fixed order: [{path, shape}].
  def spec(params), do: params |> leaves([]) |> Enum.map(fn {path, t} -> {path, Nx.shape(t)} end)

  defp leaves(%Nx.Tensor{} = t, path) do
    if Nx.Type.float?(Nx.type(t)), do: [{Enum.reverse(path), t}], else: []
  end

  defp leaves(%{} = map, path) when not is_struct(map) do
    map |> Enum.sort_by(&elem(&1, 0)) |> Enum.flat_map(fn {k, v} -> leaves(v, [k | path]) end)
  end

  defp leaves(_, _), do: []

  @doc false
  def flatten(params, spec) do
    spec
    |> Enum.map(fn {path, _} -> params |> get_in(path) |> Nx.as_type(:f32) |> Nx.flatten() end)
    |> Nx.concatenate()
  end

  @doc false
  # Back to a parameter map, taking whatever is not in the spec from `template`.
  def unflatten(vector, spec, template) do
    {params, _} =
      Enum.reduce(spec, {template, 0}, fn {path, shape}, {acc, offset} ->
        size = Tuple.product(shape)
        t = vector |> Nx.slice([offset], [size]) |> Nx.reshape(shape)
        type = acc |> get_in(path) |> Nx.type()
        {put_in(acc, path, Nx.as_type(t, type)), offset + size}
      end)

    params
  end

  ## The plane

  @doc false
  def plane(runs, opts) do
    [{center_run, center_epochs} | _] = runs
    %{epoch: center_epoch, params: origin} = List.last(center_epochs)
    spec = spec(origin)
    vector = flatten(origin, spec)

    {kind, directions, explained} =
      case Keyword.get(opts, :plane, :pca) do
        :pca ->
          snapshots = for {_, epochs} <- runs, %{params: p} <- epochs, do: p
          pca(snapshots, spec, origin, opts)

        :random ->
          {:random, random(origin, spec, Keyword.get(opts, :seed, 0)), nil}

        other ->
          raise ArgumentError, "plane must be :pca or :random, got: #{inspect(other)}"
      end

    %Plane{
      kind: kind,
      spec: spec,
      origin: origin,
      vector: vector,
      directions: directions,
      solve: inverse2(Nx.dot(Nx.transpose(directions), directions)),
      explained: explained,
      center: %{run: center_run, epoch: center_epoch}
    }
  end

  @max_pca 200

  # The two main directions of the movement: PCA of every snapshot, through the Gram
  # matrix (snapshots × snapshots) since there are far fewer snapshots than weights.
  defp pca(snapshots, spec, origin, opts) do
    snapshots = evenly(snapshots, @max_pca)
    m = snapshots |> Enum.map(&flatten(&1, spec)) |> Nx.stack()
    centered = m |> Nx.subtract(Nx.mean(m, axes: [0])) |> scaled()
    gram = Nx.dot(centered, Nx.transpose(centered))
    total = gram |> Nx.take_diagonal() |> Nx.sum() |> Nx.to_number()

    if Nx.axis_size(m, 0) < 3 or total <= 0 do
      # Too few epochs to find two directions: fall back to random ones.
      {:random, random(origin, spec, Keyword.get(opts, :seed, 0)), nil}
    else
      {v1, l1} = power(gram, nil)
      {v2, l2} = power(gram, {v1, l1})
      d1 = unit(Nx.dot(Nx.transpose(centered), v1))

      d2 =
        if l2 > 1.0e-6 * total do
          unit(orthogonal(Nx.dot(Nx.transpose(centered), v2), d1))
        else
          # The weights moved along a line: no second direction in the movement, so a
          # random one across it (else the plane, and every coordinate on it, collapses).
          {r, _} =
            Nx.Random.normal(Nx.Random.key(Keyword.get(opts, :seed, 0)),
              shape: Nx.shape(d1),
              type: :f32
            )

          unit(orthogonal(r, d1))
        end

      {:pca, Nx.stack([d1, d2], axis: 1), [l1 / total, max(l2, 0.0) / total]}
    end
  end

  # The squares of the weights of a training that diverged do not fit in a float. By a power
  # of 2, which changes no digit.
  defp scaled(t) do
    case t |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number() do
      max when is_number(max) and max > 0 -> Nx.divide(t, 2.0 ** round(:math.log2(max)))
      _ -> t
    end
  end

  defp evenly(list, max) do
    n = length(list)

    if n <= max,
      do: list,
      else: for(i <- 0..(max - 1), do: Enum.at(list, round(i * (n - 1) / (max - 1))))
  end

  # The top eigenvector of a symmetric matrix by power iteration; with `{v, l}`, the next
  # one (deflating the first).
  defp power(g, previous) do
    g =
      case previous do
        nil -> g
        {v, l} -> Nx.subtract(g, Nx.multiply(l, Nx.outer(v, v)))
      end

    n = Nx.axis_size(g, 0)
    start = Nx.iota({n}, type: :f32) |> Nx.add(1) |> Nx.sin() |> Nx.add(1.5) |> unit()

    v =
      Enum.reduce_while(1..500, start, fn _, v ->
        next = unit(Nx.dot(g, v))

        if Nx.to_number(Nx.sum(Nx.abs(Nx.subtract(next, v)))) < 1.0e-6,
          do: {:halt, next},
          else: {:cont, next}
      end)

    {v, v |> Nx.dot(Nx.dot(g, v)) |> Nx.to_number()}
  end

  defp unit(v) do
    norm = v |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt()
    Nx.divide(v, Nx.max(norm, 1.0e-12))
  end

  defp orthogonal(v, d), do: Nx.subtract(v, Nx.multiply(Nx.dot(v, d), d))

  defp random(origin, spec, seed) do
    {columns, _} =
      Enum.map_reduce([1, 2], Nx.Random.key(seed), fn _, key -> direction(origin, spec, key) end)

    if Enum.all?(spec, fn {_, shape} -> tuple_size(shape) < 2 end) do
      raise ArgumentError,
            "random directions move the tensors of two or more axes, filter by filter, " <>
              "and these weights have none: use plane: :pca"
    end

    Nx.stack(columns, axis: 1)
  end

  @doc false
  # A filter-normalized random direction, flat: for each tensor with two or more axes,
  # every slice along the last axis (an output neuron or filter) gets the norm of the
  # same slice of the weights. Vectors (biases, normalization) stay fixed. `{d, key}`.
  def direction(origin, spec, key) do
    {parts, key} =
      Enum.map_reduce(spec, key, fn {path, shape}, key ->
        w = origin |> get_in(path) |> Nx.as_type(:f32)

        if tuple_size(shape) < 2 do
          {Nx.broadcast(0.0, shape) |> Nx.flatten(), key}
        else
          {r, key} = Nx.Random.normal(key, shape: shape, type: :f32)
          axes = Enum.to_list(0..(tuple_size(shape) - 2))
          norm = fn t -> t |> Nx.pow(2) |> Nx.sum(axes: axes, keep_axes: true) |> Nx.sqrt() end
          {r |> Nx.multiply(Nx.divide(norm.(w), Nx.add(norm.(r), 1.0e-10))) |> Nx.flatten(), key}
        end
      end)

    {Nx.concatenate(parts), key}
  end

  defp inverse2(m) do
    [[a, b], [c, d]] = Nx.to_list(m)
    det = a * d - b * c
    det = if abs(det) < 1.0e-20, do: 1.0e-20, else: det
    Nx.tensor([[d / det, -b / det], [-c / det, a / det]])
  end

  @doc """
  The `{a, b}` coordinates of a parameter map on the plane of a result (`result` from
  `compute/2`): the closest point of the plane.
  """
  def project(%{__plane__: plane}, params), do: project(plane, params)

  def project(%Plane{} = plane, params) do
    v = params |> data() |> flatten(plane.spec) |> Nx.subtract(plane.vector)
    [a, b] = plane.solve |> Nx.dot(Nx.dot(Nx.transpose(plane.directions), v)) |> Nx.to_list()
    {a, b}
  end

  @doc false
  def at(%Plane{} = plane, a, b) do
    plane.directions
    |> Nx.dot(Nx.tensor([a, b], type: :f32))
    |> Nx.add(plane.vector)
    |> unflatten(plane.spec, plane.origin)
  end

  ## The grid

  defp grid(%Plane{kind: :random}, _paths, opts) do
    span = Keyword.get(opts, :span, 1.0)
    n = Keyword.get(opts, :resolution, 31)
    {linspace(-span, span, n), linspace(-span, span, n)}
  end

  defp grid(%Plane{}, paths, opts) do
    n = Keyword.get(opts, :resolution, 31)
    margin = Keyword.get(opts, :margin, 0.3)
    points = for %{points: ps} <- paths, p <- ps, do: p
    as = Enum.min_max([0.0 | Enum.map(points, & &1.a)])
    bs = Enum.min_max([0.0 | Enum.map(points, & &1.b)])
    # A side never narrower than a fifth of the other: a path along a line still has a
    # surface around it.
    least = max(elem(as, 1) - elem(as, 0), elem(bs, 1) - elem(bs, 0)) / 5
    least = if least > 1.0e-9, do: least, else: 1.0
    {range(as, least, margin, n), range(bs, least, margin, n)}
  end

  defp range({lo, hi}, least, margin, n) do
    extent = max(hi - lo, least)
    middle = (lo + hi) / 2
    linspace(middle - extent * (0.5 + margin), middle + extent * (0.5 + margin), n)
  end

  defp linspace(lo, hi, n), do: for(i <- 0..(n - 1), do: lo + (hi - lo) * i / (n - 1))

  @doc false
  def surface(%Plane{} = plane, evaluate, as, bs, on_progress \\ nil) do
    total = length(bs)

    bs
    |> Enum.with_index(1)
    |> Enum.map(fn {b, i} ->
      row = Enum.map(as, fn a -> plane |> at(a, b) |> evaluate.() |> finite() end)
      if on_progress, do: on_progress.(i, total)
      row
    end)
  end
end
