defmodule Tycho.Alike do
  @moduledoc false
  # Rows that go together (the positions of a game, the visits of a patient), seen from their
  # order alone, when nobody said it: the means of blocks of neighboring rows vary more than
  # those of independent rows would, by as much as the variance of the mean is short. Blocks of
  # 2, 4, 8... rows, as long as there are ten of them; the most telling is kept when it is sure
  # (z of 4, the spread of a variance with the tails of the values) and large (the margin 1.2
  # times too narrow). The groups given with `by:` are taken out first: rows sorted by class are
  # not rows that go together. A correlation of next rows only saw the shortest blocks: with
  # forty rows to a game it missed most of them.

  # `values`: a number per row; `groupings`: `of` is a tuple with the group of each. Gives
  # `%{size: rows of the block, ratio: how many times the variance of the mean is short, z: _}`
  # or nil.
  def blocks(values, groupings) do
    n = length(values)
    d = apart(values, groupings)
    top = d |> Enum.map(&abs/1) |> Enum.max(fn -> 0.0 end)
    d = if top > 0, do: d |> Enum.map(&(&1 / top)) |> List.to_tuple(), else: List.to_tuple(d)
    mu = Enum.sum(Tuple.to_list(d)) / n
    var = Enum.sum(for x <- Tuple.to_list(d), do: (x - mu) ** 2) / n

    if n >= 20 and var > 0 do
      excess = Enum.sum(for x <- Tuple.to_list(d), do: (x - mu) ** 4) / n / var ** 2 - 3

      Stream.iterate(2, &(&1 * 2))
      |> Stream.take_while(&(div(n, &1) >= 10))
      |> Enum.map(&of_size(d, &1, var, excess))
      |> Enum.filter(fn %{ratio: r, z: z} -> z >= 4 and r >= 1.44 end)
      |> Enum.max_by(& &1.z, fn -> nil end)
    end
  end

  defp of_size(d, size, var, excess) do
    k = div(tuple_size(d), size)

    means =
      for j <- 0..(k - 1) do
        Enum.sum(for i <- (j * size)..(j * size + size - 1), do: elem(d, i)) / size
      end

    mean = Enum.sum(means) / k
    ratio = size * Enum.sum(for m <- means, do: (m - mean) ** 2) / (k - 1) / var
    spread = :math.sqrt(2 / (k - 1) + max(0.0, excess) / (size * k))
    %{size: size, ratio: ratio, z: (ratio - 1) / spread}
  end

  # Each difference less the mean of the rows that share its groups.
  defp apart(values, []), do: values

  defp apart(values, groupings) do
    keys = for i <- 0..(length(values) - 1), do: Enum.map(groupings, &elem(&1.of, i))

    means =
      Enum.zip(keys, values)
      |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))
      |> Map.new(fn {k, v} -> {k, Enum.sum(v) / length(v)} end)

    Enum.zip_with(keys, values, &(&2 - means[&1]))
  end
end
