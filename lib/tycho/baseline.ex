defmodule Tycho.Baseline do
  @moduledoc false

  # How often always saying the most common class is right, for labels that are classes:
  # 0 and 1 in one column, an index per row, or one-hot rows. Nil for any other. Of an
  # answer for each position (the pixels of a mask), how often it is right on the positions,
  # `rows` being how many there are. The words of a text, each by its index, have the shape
  # of a row of labels: `answers`, the shape of what the model gives, tells them.
  def of(y, answers \\ nil)

  def of(%Nx.Tensor{shape: shape} = y, answers) do
    cond do
      Tycho.Args.positions?(shape) -> position_baseline(y)
      each_position?(shape, answers) -> index_baseline(y)
      true -> row_baseline(y)
    end
  end

  def of(_, _), do: nil

  defp each_position?({_, n}, {_, n, k}), do: n > 1 and k > 1
  defp each_position?({_, n, 1}, {_, n, k}), do: n > 1 and k > 1
  defp each_position?(_, _), do: false

  defp index_baseline(y) do
    counts = shares(y)
    if counts, do: %{rows: Nx.size(y), accuracy: Enum.max(counts), positions: true}
  end

  defp position_baseline(y) do
    k = Nx.axis_size(y, -1)
    rows = Nx.reshape(y, {:auto, k})

    # Told from some of the rows: a validation set of masks is millions of numbers.
    some = Nx.slice_along_axis(rows, 0, min(Nx.axis_size(rows, 0), 4096))

    hot? =
      k > 1 and all?(Nx.equal(some, Nx.floor(some))) and
        all?(Nx.greater_equal(some, 0)) and one_hot?(some)

    counts =
      if hot?,
        do: rows |> Nx.as_type(:f32) |> Nx.mean(axes: [0]) |> Nx.to_flat_list(),
        else: shares(y)

    total = if hot?, do: Nx.axis_size(rows, 0), else: Nx.size(y)
    if counts, do: %{rows: total, accuracy: Enum.max(counts), positions: true}
  end

  @most_classes 1000

  # The share of each class; nil when they are no classes.
  defp shares(y) do
    n = Nx.axis_size(y, 0)
    size = max(1, div(2_000_000, div(Nx.size(y), n)))

    counts =
      Enum.reduce_while(0..(n - 1)//size, %{}, fn i, counts ->
        counts =
          y
          |> Nx.slice_along_axis(i, min(size, n - i))
          |> Nx.to_flat_list()
          |> Enum.frequencies()
          |> Map.merge(counts, &sum/3)

        whole? = Enum.all?(counts, fn {c, _} -> is_number(c) and c >= 0 and c == trunc(c) end)
        if whole? and map_size(counts) <= @most_classes, do: {:cont, counts}, else: {:halt, nil}
      end)

    counts && Enum.map(counts, fn {_, times} -> times / Nx.size(y) end)
  end

  defp sum(_key, a, b), do: a + b

  defp row_baseline(y) do
    n = Nx.axis_size(y, 0)
    whole? = fn -> all?(Nx.equal(y, Nx.floor(y))) and all?(Nx.greater_equal(y, 0)) end

    most =
      case Nx.shape(y) do
        {_} -> if whole?.(), do: commonest(y)
        {_, 1} -> if whole?.(), do: commonest(Nx.reshape(y, {n}))
        {_, _} -> if whole?.() and one_hot?(y), do: y |> Nx.sum(axes: [0]) |> Nx.reduce_max()
        _ -> nil
      end

    most = if is_struct(most, Nx.Tensor), do: Nx.to_number(most), else: most
    if most && n > 0, do: %{rows: n, accuracy: most / n}
  end

  defp one_hot?(y),
    do: all?(Nx.less_equal(y, 1)) and all?(Nx.equal(Nx.sum(y, axes: [1]), 1))

  defp all?(t), do: t |> Nx.all() |> Nx.to_number() == 1

  defp commonest(y),
    do: y |> Nx.to_flat_list() |> Enum.frequencies() |> Map.values() |> Enum.max()
end
