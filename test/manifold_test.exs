defmodule Tycho.ManifoldTest do
  use ExUnit.Case, async: true
  alias Tycho.Manifold

  # Six clusters in 20 dimensions whose centers are close on the largest directions.
  defp clusters do
    key = Nx.Random.key(3)
    {centers, key} = Nx.Random.normal(key, 0.0, 1.0, shape: {6, 20})
    {noise, _} = Nx.Random.normal(key, 0.0, 0.4, shape: {120, 20})
    labels = for i <- 0..119, do: rem(i, 6)
    {Nx.add(Nx.take(centers, Nx.tensor(labels)), noise), labels}
  end

  # The share of each point's 5 nearest neighbors that have its label.
  defp agreement(layout, labels) do
    labels = List.to_tuple(labels)

    layout
    |> Manifold.distances()
    |> Enum.with_index()
    |> Enum.map(fn {row, i} ->
      row
      |> Enum.with_index()
      |> Enum.reject(&(elem(&1, 1) == i))
      |> Enum.sort()
      |> Enum.take(5)
      |> Enum.count(fn {_, j} -> elem(labels, j) == elem(labels, i) end)
    end)
    |> Enum.sum()
    |> Kernel./(5 * tuple_size(labels))
  end

  test "distances are the squared Euclidean ones" do
    x = Nx.tensor([[0.0, 0.0], [3.0, 4.0], [1.0, 0.0]])
    expected = [[0.0, 25.0, 1.0], [25.0, 0.0, 20.0], [1.0, 20.0, 0.0]]
    assert_close(Manifold.distances(x), expected, 1.0e-12)
  end

  defp assert_close(got, expected, delta) do
    for {a, b} <- Enum.zip(List.flatten(got), List.flatten(expected)),
        do: assert_in_delta(a, b, delta)
  end

  test "neighbors far from zero, and in groups far from each other" do
    {noise, _} = Nx.Random.normal(Nx.Random.key(5), 0.0, 1.0, shape: {60, 3}, type: :f64)
    near = Manifold.distances(noise)

    order = fn d ->
      for row <- d, do: row |> Enum.with_index() |> Enum.sort() |> Enum.map(&elem(&1, 1))
    end

    # f32 has the steps of 1/8192 at 2000: the order of the first few is the same.
    years = noise |> Nx.multiply(0.25) |> Nx.add(2000) |> Nx.as_type(:f32)

    same =
      Enum.zip_with(
        order.(near),
        order.(Manifold.distances(years)),
        &(Enum.take(&1, 5) == Enum.take(&2, 5))
      )

    assert Enum.count(same, & &1) > 55

    # Two groups 2000 apart, each with its own neighbors.
    side = Nx.multiply(Nx.remainder(Nx.iota({60, 1}), 2), 2000)
    d = noise |> Nx.multiply(0.25) |> Nx.add(side) |> Nx.as_type(:f32) |> Manifold.distances()

    for {row, i} <- Enum.with_index(d), {value, j} <- Enum.with_index(row), rem(i - j, 2) == 0 do
      assert_in_delta value, 0.0625 * (near |> Enum.at(i) |> Enum.at(j)), 0.005
    end
  end

  test "the curve of UMAP, as least squares fits it" do
    for {min_dist, a, b} <- [
          {0.0, 1.9328, 0.7905},
          {0.1, 1.5769, 0.8951},
          {0.5, 0.5830, 1.3342},
          {0.99, 0.1193, 1.9164}
        ] do
      {got_a, got_b} = Manifold.curve(min_dist)
      assert_in_delta got_a, a, 0.01
      assert_in_delta got_b, b, 0.01
    end
  end

  test "the graph of UMAP: a point is the first of its neighbors, copies have the weight 1" do
    # On a line: 0, 1, 3 and a copy of the 0. With three neighbors, itself and two more.
    d2 = for a <- [0.0, 1.0, 3.0, 0.0], do: for(b <- [0.0, 1.0, 3.0, 0.0], do: (a - b) ** 2)
    [zero, one, three, copy] = d2 |> Manifold.fuzzy_graph(3) |> Enum.map(&Map.new/1)
    assert_in_delta zero[3], 1.0, 1.0e-6
    assert_in_delta zero[1], 1.0, 1.0e-6
    assert_in_delta one[0], zero[1], 1.0e-12
    assert_in_delta one[2], 1.0, 1.0e-6
    # log2(3) less the 1 of its nearest, for one of the two at the same distance.
    assert_in_delta three[0] || three[3], :math.log2(3) - 1, 1.0e-3
    assert_in_delta copy[0], 1.0, 1.0e-6
  end

  test "UMAP settles: of many neighbors, the layout keeps those of the data" do
    {x, _} = Nx.Random.normal(Nx.Random.key(8), shape: {150, 8})

    close = fn d ->
      for {row, i} <- Enum.with_index(d),
          do:
            row
            |> Enum.with_index()
            |> Enum.reject(&(elem(&1, 1) == i))
            |> Enum.sort()
            |> Enum.take(10)
            |> Enum.map(&elem(&1, 1))
    end

    kept =
      Enum.zip_with(
        close.(Manifold.distances(x)),
        close.(Manifold.distances(Manifold.umap(x))),
        &length(&1 -- (&1 -- &2))
      )

    # 3.6 to 3.9 of the 10; with the edges added up, 2.4.
    assert Enum.sum(kept) / 150 > 3.0
  end

  test "options that are not of these, or make no sense" do
    x = Nx.iota({6, 2}, type: :f32)
    assert_raise ArgumentError, ~r/neighbors/, fn -> Manifold.tsne(x, neighbors: 5) end

    assert_raise ArgumentError, ~r/perplexity: must be a number from 1/, fn ->
      Manifold.tsne(x, perplexity: 0)
    end

    assert_raise ArgumentError, ~r/min_dist: must be a number from 0 to 1/, fn ->
      Manifold.umap(x, min_dist: 3)
    end

    assert_raise ArgumentError, ~r/init: must be a layout of the same points, \{6, 2\}/, fn ->
      Manifold.umap(x, init: Nx.iota({5, 2}))
    end
  end

  test "t-SNE and UMAP keep the clusters as neighbors" do
    {x, labels} = clusters()

    for method <- [:tsne, :umap] do
      layout = apply(Manifold, method, [x])
      assert Nx.shape(layout) == {120, 2}
      assert agreement(layout, labels) > 0.95, "#{method}"
    end
  end

  test "starting from a layout keeps the points close to it" do
    {x, labels} = clusters()

    layout = Manifold.tsne(x)
    again = Manifold.tsne(x, init: layout)
    moved = Nx.subtract(again, layout) |> Nx.abs() |> Nx.mean() |> Nx.to_number()
    assert moved < 0.05 * spread(layout)

    # UMAP keeps optimizing from the layout, so points move within their clusters (by
    # 10 to 20% of the spread, a little more or less from one platform's floats to
    # another's). What must stay is where each cluster is: far closer to the layout it
    # started from than a layout made from scratch is.
    layout = Manifold.umap(x)
    again = Manifold.umap(x, init: layout)
    fresh = Manifold.umap(x, seed: 142)
    warm = centroid_shift(again, layout, labels)
    assert warm < 0.6 * spread(layout)
    assert warm < 0.5 * centroid_shift(fresh, layout, labels)
  end

  # Mean distance from each point to the center of the layout.
  defp spread(layout),
    do:
      layout |> Nx.subtract(Nx.mean(layout, axes: [0])) |> Nx.abs() |> Nx.mean() |> Nx.to_number()

  # How far each label's center moved between two layouts, on average.
  defp centroid_shift(a, b, labels) do
    onehot = Nx.equal(Nx.new_axis(Nx.tensor(labels), 1), Nx.iota({1, 6}))

    center =
      &(Nx.dot(Nx.transpose(onehot), &1)
        |> Nx.divide(Nx.sum(onehot, axes: [0]) |> Nx.new_axis(1)))

    Nx.subtract(center.(a), center.(b))
    |> Nx.pow(2)
    |> Nx.sum(axes: [1])
    |> Nx.sqrt()
    |> Nx.mean()
    |> Nx.to_number()
  end

  test "a handful of points and duplicates do not break it" do
    five = Nx.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [5.0, 5.0]])

    for method <- [:tsne, :umap],
        x <- [five, five[0..0], five[1..2], Nx.broadcast(1.0, {20, 3})] do
      layout = apply(Manifold, method, [x])
      assert layout |> Nx.is_nan() |> Nx.any() |> Nx.to_number() == 0
    end
  end
end
