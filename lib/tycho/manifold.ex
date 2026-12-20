defmodule Tycho.Manifold do
  @moduledoc """
  Neighbor embeddings of a layer's activations in 2D: t-SNE (van der Maaten and Hinton,
  2008) and UMAP (McInnes, Healy and Melville, 2018), written for the few hundred points
  `Tycho.Kino.Embeddings` projects, in plain Elixir, with no dependency.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  PCA keeps the large distances: how far apart the classes are. t-SNE and UMAP keep the
  neighborhoods: which points sit next to which. Clusters that PCA flattens into each
  other show up, but the distances between clusters and their sizes mean little.

      layout = Tycho.Manifold.tsne(acts)                  # {n, 2}
      layout = Tycho.Manifold.umap(acts, init: previous)  # starts from a layout

  Both take `init:`, a previous layout of the same points: training changes the layer a
  little each epoch, so starting from the last epoch's layout takes fewer iterations and
  keeps the points where they were, which is what makes an animation readable.

  UMAP here builds the graph of the published algorithm (15 neighbors, the point itself
  among them, a smooth distance to each, a fuzzy union) and minimizes the same
  cross-entropy, with the same forces, but it starts from the two principal components and
  not from a spectral layout, and it moves every point at once each epoch (attraction along
  all its edges, repulsion from five random points, over the weight of its edges) instead of
  one sampled edge at a time. It keeps the neighborhoods as well; the layouts are alike, not
  identical.

  The cost grows with the square of the number of points: about 6 s for a t-SNE of 500
  points from scratch and 1.5 s from a previous layout, 1.6 s and 0.5 s for UMAP.
  """

  alias Tycho.{Linalg, PCA}

  @doc """
  The t-SNE layout of the rows of `x`, `{n, 2}`. Options: `:perplexity` (default 30, or
  a third of the points when there are fewer than 91), `:iterations` (default 750 from
  scratch, 100 from `:init`), `:init` (a `{n, 2}` layout).
  """
  def tsne(x, opts \\ []) do
    Tycho.Args.options!(opts, ~w(perplexity iterations init)a, "Tycho.Manifold.tsne/2")
    check!(opts, :perplexity, &(is_number(&1) and &1 >= 1), "a number from 1")
    check!(opts, :iterations, &(is_integer(&1) and &1 > 0), "a number of iterations")
    d2 = distances(x)
    n = length(d2)
    perplexity = min(Keyword.get(opts, :perplexity, 30), max((n - 1) / 3, 1))
    p = affinities(d2, perplexity)

    {start, warm?} = start(x, opts, 1.0e-4)
    iterations = Keyword.get(opts, :iterations, if(warm?, do: 100, else: 750))
    exaggerated = if warm?, do: 0, else: min(250, div(iterations, 3))
    rate = max(n / 12, 50.0)

    points = Enum.map(start, fn {a, b} -> {a, b, 0.0, 0.0, 1.0, 1.0} end)

    1..iterations
    |> Enum.reduce(points, fn it, points ->
      {exaggeration, momentum} = if it <= exaggerated, do: {12.0, 0.5}, else: {1.0, 0.8}
      tsne_step(points, p, exaggeration, momentum, rate)
    end)
    |> Enum.map(fn {a, b, _, _, _, _} -> [a, b] end)
    |> Nx.tensor(type: :f32)
  end

  defp tsne_step(points, p, exaggeration, momentum, rate) do
    ys = Enum.map(points, fn {a, b, _, _, _, _} -> {a, b} end)
    table = List.to_tuple(ys)

    # For each point: the attraction Σⱼ pᵢⱼ wᵢⱼ (yᵢ − yⱼ) over its neighbors, and the
    # repulsion Σⱼ wᵢⱼ² (yᵢ − yⱼ) and Σⱼ wᵢⱼ over every point, with
    # wᵢⱼ = 1 / (1 + ‖yᵢ − yⱼ‖²). Every pair is the costly part: split over the schedulers.
    forces =
      ys
      |> Enum.zip(p)
      |> parallel(fn {{a, b}, row} ->
        {fa, fb} = attract(row, table, a, b, 0.0, 0.0)
        {ra, rb, z} = repel(ys, a, b, 0.0, 0.0, 0.0)
        {fa, fb, ra, rb, z}
      end)

    z = forces |> Enum.map(&elem(&1, 4)) |> Enum.sum() |> Kernel.-(length(ys)) |> max(1.0e-12)

    points
    |> Enum.zip_with(forces, fn {a, b, ua, ub, ga, gb}, {fa, fb, ra, rb, _} ->
      da = 4 * (exaggeration * fa - ra / z)
      db = 4 * (exaggeration * fb - rb / z)
      ga = gain(ga, da, ua)
      gb = gain(gb, db, ub)
      ua = momentum * ua - rate * ga * da
      ub = momentum * ub - rate * gb * db
      {a + ua, b + ub, ua, ub, ga, gb}
    end)
    |> center()
  end

  # Enum.map/2 over chunks in parallel. The workers start with a large heap: with the
  # default one they spend most of their time collecting the floats they make.
  defp parallel(list, fun) do
    size = max(div(length(list), 2 * System.schedulers_online()) + 1, 16)

    list
    |> Enum.chunk_every(size)
    |> Enum.map(fn chunk ->
      :erlang.spawn_opt(fn -> exit({:done, Enum.map(chunk, fun)}) end, [
        :monitor,
        {:min_heap_size, 100_000}
      ])
    end)
    |> Enum.flat_map(fn {_pid, ref} ->
      receive do
        {:DOWN, ^ref, :process, _, {:done, result}} -> result
        {:DOWN, ^ref, :process, _, reason} -> exit(reason)
      end
    end)
  end

  defp repel([{c, d} | rest], a, b, fa, fb, z) do
    da = a - c
    db = b - d
    w = 1 / (1 + da * da + db * db)
    repel(rest, a, b, fa + w * w * da, fb + w * w * db, z + w)
  end

  defp repel([], _a, _b, fa, fb, z), do: {fa, fb, z}

  defp attract([{j, pij} | rest], table, a, b, fa, fb) do
    {c, d} = elem(table, j)
    da = a - c
    db = b - d
    w = pij / (1 + da * da + db * db)
    attract(rest, table, a, b, fa + w * da, fb + w * db)
  end

  defp attract([], _table, _a, _b, fa, fb), do: {fa, fb}

  defp gain(g, grad, update) do
    g = if grad > 0 != update > 0, do: g + 0.2, else: g * 0.8
    max(g, 0.01)
  end

  defp center(points) do
    n = length(points)

    {sa, sb} =
      Enum.reduce(points, {0.0, 0.0}, fn p, {sa, sb} -> {sa + elem(p, 0), sb + elem(p, 1)} end)

    {ma, mb} = {sa / n, sb / n}

    Enum.map(points, fn p -> p |> put_elem(0, elem(p, 0) - ma) |> put_elem(1, elem(p, 1) - mb) end)
  end

  # Symmetric affinities pᵢⱼ over the 3·perplexity nearest neighbors of each point (as
  # Barnes-Hut t-SNE does): `[[{j, pᵢⱼ}]]`, summing to 1.
  defp affinities(d2, perplexity) do
    k = min(round(3 * perplexity), length(d2) - 1)
    target = :math.log(perplexity)

    conditional =
      d2
      |> scaled()
      |> Enum.with_index()
      |> Enum.map(fn {row, i} ->
        neighbors = nearest(row, i, k)
        distances = Enum.map(neighbors, &elem(&1, 1))
        weights = entropy_search(distances, target)
        Enum.zip_with(neighbors, weights, fn {j, _}, w -> {j, w} end)
      end)

    n = length(d2)

    joint =
      conditional
      |> Enum.with_index()
      |> Enum.reduce(%{}, fn {row, i}, acc ->
        Enum.reduce(row, acc, fn {j, w}, acc ->
          key = if i < j, do: {i, j}, else: {j, i}
          Map.update(acc, key, w, &(&1 + w))
        end)
      end)

    rows =
      Enum.reduce(joint, Map.new(0..(n - 1), &{&1, []}), fn {{i, j}, w}, acc ->
        p = w / (2 * n)
        acc |> Map.update!(i, &[{j, p} | &1]) |> Map.update!(j, &[{i, p} | &1])
      end)

    Enum.map(0..(n - 1), &rows[&1])
  end

  # Weights exp(−β·d²) normalized to sum 1, with β found by bisection so that their
  # entropy is log(perplexity).
  defp entropy_search(distances, target) do
    min = Enum.min(distances, fn -> 0.0 end)
    shifted = Enum.map(distances, &(&1 - min))
    search(shifted, target, 1.0, 0.0, :infinity, 0)
  end

  defp search(d, target, beta, lo, hi, round) do
    ws = Enum.map(d, &:math.exp(-beta * &1))
    sum = max(Enum.sum(ws), 1.0e-12)
    h = :math.log(sum) + beta * (d |> Enum.zip_with(ws, &(&1 * &2)) |> Enum.sum()) / sum

    cond do
      round >= 64 or abs(h - target) < 1.0e-5 ->
        Enum.map(ws, &(&1 / sum))

      h > target ->
        search(
          d,
          target,
          if(hi == :infinity, do: beta * 2, else: (beta + hi) / 2),
          beta,
          hi,
          round + 1
        )

      true ->
        search(d, target, (beta + lo) / 2, lo, beta, round + 1)
    end
  end

  @doc """
  The UMAP layout of the rows of `x`, `{n, 2}`. Options: `:neighbors` (default 15),
  `:min_dist` (default 0.1), `:epochs` (default 500 from scratch, 100 from `:init`),
  `:init` (a `{n, 2}` layout), `:seed`.
  """
  def umap(x, opts \\ []) do
    Tycho.Args.options!(opts, ~w(neighbors min_dist epochs init seed)a, "Tycho.Manifold.umap/2")
    check!(opts, :neighbors, &(is_integer(&1) and &1 >= 2), "a number of points from 2")
    check!(opts, :min_dist, &(is_number(&1) and &1 >= 0 and &1 <= 1), "a number from 0 to 1")
    check!(opts, :epochs, &(is_integer(&1) and &1 > 0), "a number of epochs")
    check!(opts, :seed, &is_integer/1, "an integer")
    d2 = distances(x)
    n = length(d2)
    k = min(Keyword.get(opts, :neighbors, 15), n)
    {a, b} = curve(Keyword.get(opts, :min_dist, 0.1))
    graph = fuzzy_graph(d2, k)
    {start, warm?} = start(x, opts, 10.0)
    epochs = Keyword.get(opts, :epochs, if(warm?, do: 100, else: 500))
    seed = Keyword.get(opts, :seed, 42)
    rand = :rand.seed_s(:exsss, {seed, n, 2018})
    degree = Enum.map(graph, fn row -> row |> Enum.map(&elem(&1, 1)) |> Enum.sum() end)

    {layout, _} =
      Enum.reduce(0..(epochs - 1), {start, rand}, fn e, {ys, rand} ->
        # From a previous layout, a smaller step: only adjust it.
        alpha = if(warm?, do: 0.25, else: 1.0) * (1.0 - e / epochs)
        umap_epoch(ys, graph, degree, a, b, alpha, rand)
      end)

    layout |> Enum.map(&Tuple.to_list/1) |> Nx.tensor(type: :f32)
  end

  @negatives 5

  defp umap_epoch(ys, graph, degree, a, b, alpha, rand) do
    table = List.to_tuple(ys)
    n = tuple_size(table)

    {moved, rand} =
      [ys, graph, degree]
      |> Enum.zip()
      |> Enum.map_reduce(rand, fn {{y1, y2}, row, deg}, rand ->
        {f1, f2} =
          Enum.reduce(row, {0.0, 0.0}, fn {j, w}, {f1, f2} ->
            {z1, z2} = elem(table, j)
            d1 = y1 - z1
            d2 = y2 - z2
            dist = d1 * d1 + d2 * d2

            coef =
              if dist > 0,
                do: -2 * a * b * :math.pow(dist, b - 1) / (1 + a * :math.pow(dist, b)),
                else: 0.0

            # Twice: UMAP moves both ends of an edge, and every edge is in both rows.
            {f1 + 2 * w * clip(coef * d1), f2 + 2 * w * clip(coef * d2)}
          end)

        # Repulsion from random points, as many as UMAP would draw for this point's edges.
        {f1, f2, rand} =
          Enum.reduce(1..@negatives, {f1, f2, rand}, fn _, {f1, f2, rand} ->
            {k, rand} = :rand.uniform_s(n, rand)
            {z1, z2} = elem(table, k - 1)
            d1 = y1 - z1
            d2 = y2 - z2
            dist = d1 * d1 + d2 * d2

            if dist > 0 do
              coef = 2 * b / ((0.001 + dist) * (1 + a * :math.pow(dist, b)))
              {f1 + deg * clip(coef * d1), f2 + deg * clip(coef * d2), rand}
            else
              {f1, f2, rand}
            end
          end)

        # All the edges of a point pull it at once: added up, they would throw it past where
        # they pull it to, back and forth, so the step is over their weight.
        step = alpha / max(deg, 1.0)
        {{y1 + step * f1, y2 + step * f2}, rand}
      end)

    {moved, rand}
  end

  defp clip(v) when v > 4.0, do: 4.0
  defp clip(v) when v < -4.0, do: -4.0
  defp clip(v), do: v

  # a and b of the curve 1 / (1 + a·d^2b) that best fits a step at min_dist (spread 1),
  # by least squares: on a grid, and then on finer ones around the best.
  @doc false
  def curve(min_dist) do
    xs = for i <- 1..300, do: i * 3.0 / 300
    ys = Enum.map(xs, fn x -> if x < min_dist, do: 1.0, else: :math.exp(-(x - min_dist)) end)

    error = fn a, b ->
      xs
      |> Enum.zip_with(ys, fn x, y -> :math.pow(1 / (1 + a * :math.pow(x, 2 * b)) - y, 2) end)
      |> Enum.sum()
    end

    Enum.reduce(0..5, {0.5, 1.2}, fn round, {a, b} ->
      width = :math.pow(0.4, round)

      candidates =
        for i <- -6..6,
            j <- -6..6,
            do: {a * :math.exp(width * i / 2.5), max(b + width * j / 6, 0.05)}

      Enum.min_by(candidates, fn {a, b} -> error.(a, b) end)
    end)
  end

  # UMAP's fuzzy graph: for each point, its k nearest neighbors (it is one of them) weighted
  # exp(−(d − ρ) / σ), ρ the distance to the nearest one that is not a copy of it and σ such
  # that the weights of the others sum to log2(k), not below a thousandth of their mean
  # distance; then the fuzzy union w = a + b − a·b of the two directions.
  @doc false
  def fuzzy_graph(d2, k) do
    target = :math.log2(k)

    near =
      for {row, i} <- d2 |> scaled() |> Enum.with_index(),
          do: {i, row |> nearest(i, k - 1) |> Enum.map(fn {j, d} -> {j, :math.sqrt(d)} end)}

    far = for {_, row} <- near, {_, d} <- row, do: d
    mean = Enum.sum(far) / max(k * length(near), 1)

    directed =
      near
      |> Enum.flat_map(fn {i, neighbors} ->
        distances = Enum.map(neighbors, &elem(&1, 1))
        rho = distances |> Enum.filter(&(&1 > 0)) |> Enum.min(fn -> 0.0 end)
        least = 1.0e-3 * if(rho > 0, do: Enum.sum(distances) / k, else: mean)

        sigma =
          distances
          |> Enum.map(&max(&1 - rho, 0.0))
          |> sigma(target, 1.0, 0.0, :infinity, 0)
          |> max(least)
          |> max(1.0e-12)

        Enum.map(neighbors, fn {j, d} -> {{i, j}, :math.exp(-max(d - rho, 0.0) / sigma)} end)
      end)
      |> Map.new()

    n = length(d2)

    rows =
      Enum.reduce(directed, Map.new(0..(n - 1), &{&1, %{}}), fn {{i, j}, w}, acc ->
        back = Map.get(directed, {j, i}, 0.0)
        union = w + back - w * back
        acc |> Map.update!(i, &Map.put(&1, j, union)) |> Map.update!(j, &Map.put(&1, i, union))
      end)

    Enum.map(0..(n - 1), &Map.to_list(rows[&1]))
  end

  defp sigma(d, target, s, lo, hi, round) do
    sum = d |> Enum.map(&:math.exp(-&1 / s)) |> Enum.sum()

    cond do
      round >= 64 or abs(sum - target) < 1.0e-5 ->
        s

      sum > target ->
        sigma(d, target, (s + lo) / 2, lo, s, round + 1)

      true ->
        sigma(d, target, if(hi == :infinity, do: s * 2, else: (s + hi) / 2), s, hi, round + 1)
    end
  end

  # Over their mean: neither layout depends on the scale, and the searches above start near
  # where they end.
  defp scaled(d2) do
    mean = (d2 |> Enum.map(&Enum.sum/1) |> Enum.sum()) / length(d2) ** 2
    if mean > 0, do: Enum.map(d2, fn row -> Enum.map(row, &(&1 / mean)) end), else: d2
  end

  defp check!(opts, key, valid?, what) do
    value = opts[key]

    if value != nil and not valid?.(value),
      do: raise(ArgumentError, "#{key}: must be #{what}, got: #{inspect(value)}")
  end

  defp nearest(row, i, k) do
    row
    |> Enum.with_index()
    |> Enum.reject(fn {_, j} -> j == i end)
    |> Enum.sort_by(&elem(&1, 0))
    |> Enum.take(k)
    |> Enum.map(fn {d, j} -> {j, d} end)
  end

  # The starting layout: `init` as it is, or the first two principal components scaled
  # to `scale` (t-SNE starts tiny, UMAP spread out).
  defp start(x, opts, scale) do
    case opts[:init] do
      %Nx.Tensor{} = init ->
        n = Nx.axis_size(x, 0)

        unless Nx.shape(init) == {n, 2},
          do:
            raise(
              ArgumentError,
              "init: must be a layout of the same points, {#{n}, 2}, got: " <>
                inspect(Nx.shape(init))
            )

        {init |> Nx.to_list() |> Enum.map(fn [a, b | _] -> {a, b} end), true}

      nil ->
        {scores, _} = PCA.fit(x, 2)
        rms = scores |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.mean() |> Nx.sqrt() |> Nx.to_number()
        factor = if rms > 0, do: scale / rms, else: 0.0
        {scores |> Nx.to_list() |> Enum.map(fn [a, b] -> {a * factor, b * factor} end), false}
    end
  end

  @doc false
  def distances(x) do
    x = x |> Nx.as_type(:f64) |> then(&Nx.reshape(&1, {Nx.axis_size(&1, 0), :auto}))
    Tycho.Args.finite!(x, "the values")

    # About their mean and in f64: the distance between neighbors is what is left of the
    # squares of where they are, and in f32, of points far from zero or of groups far from
    # each other, nothing was.
    gram = x |> Nx.subtract(Nx.mean(x, axes: [0])) |> Linalg.gram()
    norms = gram |> Enum.with_index() |> Enum.map(fn {row, i} -> Enum.at(row, i) end)

    Enum.zip_with(gram, norms, fn row, ni ->
      Enum.zip_with(row, norms, fn g, nj -> max(ni + nj - 2 * g, 0.0) end)
    end)
  end
end
