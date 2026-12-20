defmodule Tycho.PCA do
  @moduledoc false
  # Principal components of a {samples, features} matrix, by randomized subspace iteration
  # (Halko, Martinsson and Tropp, 2011): a few products with the data instead of a full
  # eigendecomposition, which is what keeps it fast on the CPU without EXLA. Only the top
  # few components are ever needed here.

  alias Tycho.Linalg

  @iterations 6
  @oversample 4
  # With no more columns than this all of them are kept, and the components are exact.
  @exact 16

  @doc """
  The scores of each sample on the top `k` components, `{samples, k}` (columns of zeros
  when the data has fewer than `k` dimensions), and the fraction of the variance each
  component carries.
  """
  def fit(x, k) do
    x = x |> Nx.as_type(:f32) |> then(&Nx.reshape(&1, {Nx.axis_size(&1, 0), :auto}))
    Tycho.Args.finite!(x, "the values")
    {n, d} = Nx.shape(x)
    centered = Nx.subtract(x, Nx.mean(x, axes: [0]))
    total = centered |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()

    unless is_number(total),
      do: raise(ArgumentError, "the values are too large to measure: did the training diverge?")

    rank = Enum.min([k, d, max(n - 1, 1)])
    spread = centered |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    top = x |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

    moves =
      Nx.reduce_max(x, axes: [0])
      |> Nx.subtract(Nx.reduce_min(x, axes: [0]))
      |> Nx.reduce_max()
      |> Nx.to_number()

    # What f32 leaves of values that are all the same is not a spread.
    {scores, explained} =
      if spread == 0 or moves <= 3.0e-7 * top do
        {Nx.broadcast(0.0, {n, rank}), List.duplicate(0.0, rank)}
      else
        centered = Nx.divide(centered, spread)
        total = centered |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
        {scores, explained} = components(centered, rank, total)
        {Nx.multiply(scores, spread), explained}
      end

    {pad(scores, k), pad_list(explained, k)}
  end

  defp components(centered, rank, total) do
    if Linalg.binary?(centered) do
      try do
        components_lists(centered, rank, total)
      rescue
        # Non-finite values come out of Nx.to_list/1 as atoms.
        ArithmeticError -> components_nx(centered, rank, total)
      end
    else
      components_nx(centered, rank, total)
    end
  end

  defp width(rank, n, d),
    do: if(d <= @exact, do: min(d, n), else: Enum.min([rank + @oversample, d, n]))

  # The same algorithm on lists of floats: on the binary backend each product with the
  # data would otherwise walk its binary again. Matrices are lists of columns.
  defp components_lists(centered, rank, total) do
    {n, d} = Nx.shape(centered)
    q = width(rank, n, d)
    rows = Nx.to_list(centered)
    cols = centered |> Nx.transpose() |> Nx.to_list()
    {omega, _} = Nx.Random.normal(Nx.Random.key(17), shape: {q, d}, type: :f32)

    # X·Z for Z given by columns of length d; Xᵀ·Q for Q given by columns of length n.
    times = fn zs -> Enum.map(zs, fn z -> Enum.map(rows, &inner(&1, z)) end) end
    times_t = fn qs -> Enum.map(qs, fn q -> Enum.map(cols, &inner(&1, q)) end) end

    basis =
      Enum.reduce(1..@iterations, gram_schmidt(times.(Nx.to_list(omega))), fn _, basis ->
        basis |> times_t.() |> gram_schmidt() |> times.() |> gram_schmidt()
      end)

    # B = Qᵀ·X, one row per basis vector; B·Bᵀ is small.
    b = times_t.(basis)
    bbt = for u <- b, do: for(v <- b, do: inner(u, v))
    {values, vectors} = eigh(bbt)

    {values, vectors} =
      values
      |> Enum.zip(vectors)
      |> Enum.sort_by(&elem(&1, 0), :desc)
      |> Enum.take(rank)
      |> Enum.unzip()

    # Score column k = Σⱼ Qⱼ · W[j][k] · √λₖ.
    scores =
      for {w, value} <- Enum.zip(vectors, values) do
        s = :math.sqrt(max(value, 0.0))

        basis
        |> Enum.zip(w)
        |> Enum.reduce(List.duplicate(0.0, n), fn {qj, wj}, acc -> axpy(wj * s, qj, acc) end)
      end

    scores = scores |> Nx.tensor(type: :f32) |> Nx.transpose()
    {scores, Enum.map(values, &(max(&1, 0.0) / total))}
  end

  defp gram_schmidt(columns) do
    Enum.reduce(columns, [], fn v, done ->
      v = Enum.reduce(done ++ done, v, fn u, v -> axpy(-inner(u, v), u, v) end)
      norm = :math.sqrt(inner(v, v))
      if norm > 1.0e-10, do: done ++ [Enum.map(v, &(&1 / norm))], else: done
    end)
  end

  defp components_nx(centered, rank, total) do
    {n, d} = Nx.shape(centered)
    q = width(rank, n, d)
    {omega, _} = Nx.Random.normal(Nx.Random.key(17), shape: {d, q}, type: :f32)

    basis =
      Enum.reduce(1..@iterations, orthonormal(Linalg.dot(centered, omega)), fn _, basis ->
        z = orthonormal(Linalg.tdot(centered, basis))
        orthonormal(Linalg.dot(centered, z))
      end)

    # X ≈ Q·B with B = Qᵀ·X small (q × d). With B·Bᵀ = W·Λ·Wᵀ, the scores on the top
    # components are Q·W·√Λ, and Λ are the variances along them.
    b = Linalg.tdot(basis, centered)
    {values, vectors} = b |> Linalg.dot(Nx.transpose(b)) |> Nx.to_list() |> eigh()

    {values, vectors} =
      values
      |> Enum.zip(vectors)
      |> Enum.sort_by(&elem(&1, 0), :desc)
      |> Enum.take(rank)
      |> Enum.unzip()

    w = vectors |> Nx.tensor(type: :f32) |> Nx.transpose()
    sqrt = values |> Enum.map(&:math.sqrt(max(&1, 0.0))) |> Nx.tensor(type: :f32)
    scores = basis |> Linalg.dot(w) |> Nx.multiply(sqrt)
    {scores, Enum.map(values, &(max(&1, 0.0) / total))}
  end

  # Gram-Schmidt on the columns (twice, for stability). Nx.LinAlg.qr is far slower on
  # the binary backend; here there are only a handful of columns.
  defp orthonormal(m) do
    columns = for j <- 0..(Nx.axis_size(m, 1) - 1), do: m[[.., j]]

    columns
    |> Enum.reduce([], fn v, done ->
      v =
        Enum.reduce(done ++ done, v, fn u, v -> Nx.subtract(v, Nx.multiply(Nx.dot(u, v), u)) end)

      norm = v |> Nx.pow(2) |> Nx.sum() |> Nx.sqrt() |> Nx.to_number()
      if norm > 1.0e-10, do: done ++ [Nx.divide(v, norm)], else: done
    end)
    |> case do
      [] -> m
      done -> Nx.stack(done, axis: 1)
    end
  end

  defp inner(u, v), do: inner(u, v, 0.0)
  defp inner([a | as], [b | bs], acc), do: inner(as, bs, acc + a * b)
  defp inner([], [], acc), do: acc
  defp axpy(a, x, y), do: Enum.zip_with(x, y, fn xi, yi -> a * xi + yi end)

  @doc false
  # Eigenvalues and eigenvectors of a small symmetric matrix (a list of rows), by the
  # cyclic Jacobi method: {[value], [vector]}.
  def eigh(a) do
    n = length(a)
    a = a |> Enum.map(&List.to_tuple/1) |> List.to_tuple()

    v =
      for(
        i <- 0..(n - 1),
        do: List.to_tuple(for(j <- 0..(n - 1), do: if(i == j, do: 1.0, else: 0.0)))
      )
      |> List.to_tuple()

    {a, v} = sweep(a, v, n, 0)
    values = for i <- 0..(n - 1), do: get(a, i, i)
    vectors = for j <- 0..(n - 1), do: for(i <- 0..(n - 1), do: get(v, i, j))
    {values, vectors}
  end

  defp sweep(a, v, _n, 50), do: {a, v}

  defp sweep(a, v, n, round) do
    off = for(i <- 0..(n - 1), j <- 0..(n - 1), i != j, do: get(a, i, j) ** 2) |> Enum.sum()

    if off < 1.0e-18 or n < 2 do
      {a, v}
    else
      {a, v} =
        for(p <- 0..(n - 2), q <- (p + 1)..(n - 1), do: {p, q})
        |> Enum.reduce({a, v}, fn {p, q}, {a, v} -> rotate(a, v, n, p, q) end)

      sweep(a, v, n, round + 1)
    end
  end

  defp rotate(a, v, n, p, q) do
    apq = get(a, p, q)

    if abs(apq) < 1.0e-30 do
      {a, v}
    else
      theta = (get(a, q, q) - get(a, p, p)) / (2 * apq)
      t = if(theta >= 0, do: 1, else: -1) / (abs(theta) + :math.sqrt(theta * theta + 1))
      c = 1 / :math.sqrt(t * t + 1)
      s = t * c

      # A' = Jᵀ A J and V' = V J, with J the rotation in the (p, q) plane.
      a =
        Enum.reduce(0..(n - 1), a, fn k, a ->
          akp = get(a, k, p)
          akq = get(a, k, q)
          a |> put(k, p, c * akp - s * akq) |> put(k, q, s * akp + c * akq)
        end)

      a =
        Enum.reduce(0..(n - 1), a, fn k, a ->
          apk = get(a, p, k)
          aqk = get(a, q, k)
          a |> put(p, k, c * apk - s * aqk) |> put(q, k, s * apk + c * aqk)
        end)

      v =
        Enum.reduce(0..(n - 1), v, fn k, v ->
          vkp = get(v, k, p)
          vkq = get(v, k, q)
          v |> put(k, p, c * vkp - s * vkq) |> put(k, q, s * vkp + c * vkq)
        end)

      {a, v}
    end
  end

  defp get(m, i, j), do: m |> elem(i) |> elem(j)
  defp put(m, i, j, x), do: put_elem(m, i, put_elem(elem(m, i), j, x))

  defp pad(scores, k) do
    {n, have} = Nx.shape(scores)

    if have >= k,
      do: scores,
      else: Nx.concatenate([scores, Nx.broadcast(0.0, {n, k - have})], axis: 1)
  end

  defp pad_list(list, k), do: list ++ List.duplicate(0.0, max(k - length(list), 0))

  @doc """
  Turns `scores` to best match `previous` (orthogonal Procrustes: a rotation, possibly
  with a reflection), so consecutive frames do not flip or spin. Both `{samples, k}`.
  """
  def align(scores, nil), do: scores

  def align(scores, previous) do
    m = Nx.dot(Nx.transpose(scores), previous)
    {u, _s, vt} = Nx.LinAlg.svd(m)
    Nx.dot(scores, Nx.dot(u, vt))
  end

  @doc "Scales the points so their root mean square distance to the center is 1."
  def normalize(scores) do
    rms = scores |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.mean() |> Nx.sqrt() |> Nx.to_number()
    if rms > 1.0e-12, do: Nx.divide(scores, rms), else: scores
  end
end
