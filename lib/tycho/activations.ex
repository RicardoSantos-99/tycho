defmodule Tycho.Activations do
  @moduledoc false
  # What the units of a chain of dense layers output over a set of rows: which are dead
  # (a ReLU that is zero on every row), which are saturated (a tanh or a sigmoid at its
  # extremes on 95% of them), the range and a sample of the values. In batches, as a count
  # of dead units is only as good as the rows it looked at: on more of them, fewer are.

  @batch 1024
  @sample 1024
  @zero 1.0e-6

  @doc """
  One map per layer: `%{activation, units, rows, broken, dead, saturated, lo, hi, sample}`,
  `dead` and `saturated` the indices of those units, `broken` the first output that is no
  number (`:nan`, `:infinity`), or `nil`.
  """
  def summarize(topology, params, x) do
    rows = Nx.axis_size(x, 0)
    starts = Enum.to_list(0..(rows - 1)//@batch)
    values = max(1, div(@sample, length(starts)))

    starts
    |> Enum.map(fn start ->
      topology
      |> Tycho.Topology.forward(params, batch(x, start, rows))
      |> Enum.zip_with(topology.layers, &measure(&1, &2.activation, values))
    end)
    |> Enum.zip_with(fn parts -> parts |> Enum.reduce(&merge(&2, &1)) |> finish(rows) end)
    |> Enum.zip_with(topology.layers, &Map.put(&1, :activation, &2.activation))
  end

  defp batch(x, 0, rows) when rows <= @batch, do: x
  defp batch(x, start, rows), do: Nx.slice_along_axis(x, start, min(@batch, rows - start))

  defp measure(a, activation, values) do
    %{
      fixed: fixed_range(activation),
      lo: a |> Nx.reduce_min() |> Nx.to_number(),
      hi: a |> Nx.reduce_max() |> Nx.to_number(),
      peak: if(activation in ["relu", "relu6"], do: Nx.reduce_max(a, axes: [0])),
      extreme: with(%Nx.Tensor{} = mask <- extreme(activation, a), do: Nx.sum(mask, axes: [0])),
      units: Nx.axis_size(a, 1),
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
          do: part.extreme |> Nx.greater_equal(0.95 * rows) |> indices(),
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
