defmodule Tycho.Linalg do
  @moduledoc false
  # Matrix products for the analyses (PCA, linear probe). On Nx.BinaryBackend, Nx.dot
  # walks binaries element by element; plain Erlang lists of floats are 6 to 15 times
  # faster for the sizes used here (hundreds of rows, up to a few thousand columns). On
  # any other backend (EXLA, Torchx) Nx.dot is used as it is.

  @doc "`a · b` for two matrices, `{n, k} · {k, m}`, as f32."
  def dot(%Nx.Tensor{} = a, %Nx.Tensor{} = b) do
    if binary?(a) and binary?(b) and Nx.rank(a) == 2 and Nx.rank(b) == 2 do
      rows = a |> Nx.as_type(:f32) |> Nx.to_list()
      cols = b |> Nx.as_type(:f32) |> Nx.transpose() |> Nx.to_list()

      try do
        rows |> multiply(cols) |> Nx.tensor(type: :f32)
      rescue
        # NaN and infinities come out of Nx.to_list/1 as atoms: let Nx handle them.
        ArithmeticError -> Nx.dot(Nx.as_type(a, :f32), Nx.as_type(b, :f32))
      end
    else
      Nx.dot(Nx.as_type(a, :f32), Nx.as_type(b, :f32))
    end
  end

  @doc "`aᵀ · b`."
  def tdot(a, b), do: dot(Nx.transpose(a), b)

  @doc "The products of every two rows of `a`, as lists of floats, with the precision of `a`."
  def gram(%Nx.Tensor{} = a) do
    if binary?(a) do
      rows = Nx.to_list(a)
      multiply(rows, rows)
    else
      a |> Nx.dot(Nx.transpose(a)) |> Nx.to_list()
    end
  end

  # On EXLA a power computed by itself takes ten times what a product does.
  @doc "The square of each value."
  def square(%Nx.Tensor{} = t), do: Nx.multiply(t, t)

  @doc "`‖t‖`, the Euclidean norm of all the values, as a float."
  def norm(%Nx.Tensor{} = t), do: distance(t, nil)

  # From this many values on, taking them to the backend in use (EXLA) and computing there is
  # quicker: 16 ms and not a second for 16 million, on a CPU.
  @many 100_000

  @doc "`‖a − b‖` (`‖a‖` when `b` is nil), as a float."
  def distance(%Nx.Tensor{} = a, b) do
    if binary?(a) and (b == nil or binary?(b)) do
      (Nx.size(a) >= @many && elsewhere(a, b)) || listed(a, b)
    else
      nx_distance(a, b)
    end
  end

  @doc false
  # A tensor of many numbers in plain Elixir, where a calculation takes a second for each ten
  # million, on the backend in use when that is another.
  def fast(%Nx.Tensor{data: %Nx.BinaryBackend{}} = t) do
    with true <- Nx.size(t) >= @many,
         {module, _} = backend when module != Nx.BinaryBackend <- Nx.default_backend() do
      Nx.backend_copy(t, backend)
    else
      _ -> t
    end
  end

  def fast(t), do: t

  # On the backend in use, or nil: there is only the binary one, or it has no f64.
  defp elsewhere(a, b) do
    case Nx.default_backend() do
      {Nx.BinaryBackend, _} ->
        nil

      backend ->
        there = &(&1 && Nx.backend_copy(&1, backend))

        nx_distance(there.(a), there.(b))
    end
  rescue
    _ -> nil
  end

  defp listed(a, b) do
    a = float(a)
    b = b && float(b)

    try do
      a |> Nx.to_binary() |> squares(b && Nx.to_binary(b), elem(a.type, 1), 0.0) |> :math.sqrt()
    rescue
      # NaN and infinities do not match a float in a binary pattern: let Nx handle them.
      FunctionClauseError -> nx_distance(a, b)
    end
  end

  @doc "The least, the greatest, the mean and the deviation of all the values, or nil with a NaN."
  def moments(%Nx.Tensor{} = t) do
    case floats(t) do
      [first | _] = values ->
        n = length(values)

        # About the first value, not about zero: small spreads far from zero keep their digits.
        {lo, hi, sum, squares} =
          Enum.reduce(values, {first, first, 0.0, 0.0}, fn x, {lo, hi, sum, squares} ->
            d = x - first
            {min(lo, x), max(hi, x), sum + d, squares + d * d}
          end)

        mean = sum / n
        std = :math.sqrt(max(squares / n - mean * mean, 0.0))
        %{min: lo, max: hi, mean: first + mean, std: std}

      _ ->
        unless binary?(t), do: t |> Nx.backend_copy(Nx.BinaryBackend) |> moments()
    end
  end

  @doc """
  The values of a tensor on the binary backend as a flat list of floats, or nil when
  it holds NaN or infinities (or lives on another backend).
  """
  def floats(%Nx.Tensor{} = t) do
    if binary?(t) do
      t = float(t)
      n = Nx.size(t)
      bin = Nx.to_binary(t)

      # NaN and infinities do not match the pattern and are skipped: the count tells.
      values =
        case t.type do
          {:f, 32} -> for <<x::float-native-32 <- bin>>, do: x
          {:f, 64} -> for <<x::float-native-64 <- bin>>, do: x
        end

      if length(values) == n, do: values
    end
  end

  defp nx_distance(a, b) do
    d = if b, do: Nx.subtract(Nx.as_type(a, :f64), Nx.as_type(b, :f64)), else: Nx.as_type(a, :f64)
    d |> square() |> Nx.sum() |> Nx.sqrt() |> Nx.to_number()
  end

  defp float(%Nx.Tensor{type: {:f, s}} = t) when s in [32, 64], do: t
  defp float(t), do: Nx.as_type(t, :f32)

  # Sums of squares straight from the binaries: about ten times faster than Nx on the
  # binary backend, which builds a tensor for every step.
  defp squares(<<x::float-native-32, a::binary>>, nil, 32, acc),
    do: squares(a, nil, 32, acc + x * x)

  defp squares(<<x::float-native-64, a::binary>>, nil, 64, acc),
    do: squares(a, nil, 64, acc + x * x)

  defp squares(<<>>, _, _, acc), do: acc

  defp squares(<<x::float-native-32, a::binary>>, <<y::float-native-32, b::binary>>, 32, acc),
    do: squares(a, b, 32, acc + (x - y) * (x - y))

  defp squares(<<x::float-native-64, a::binary>>, <<y::float-native-64, b::binary>>, 64, acc),
    do: squares(a, b, 64, acc + (x - y) * (x - y))

  @doc false
  def binary?(%Nx.Tensor{data: %Nx.BinaryBackend{}}), do: true
  def binary?(_), do: false

  defp multiply(rows, cols), do: Enum.map(rows, fn r -> Enum.map(cols, &inner(r, &1, 0.0)) end)

  defp inner([x | xs], [y | ys], acc), do: inner(xs, ys, acc + x * y)
  defp inner([], [], acc), do: acc
end
