defmodule Tycho.PCATest do
  use ExUnit.Case, async: true

  alias Tycho.PCA

  test "finds the variance of each component, like an exact decomposition" do
    {x, _} = Nx.Random.normal(Nx.Random.key(5), shape: {300, 6})
    x = Nx.multiply(x, Nx.tensor([5.0, 3.0, 1.0, 0.5, 0.2, 0.1]))
    {scores, explained} = PCA.fit(x, 3)

    centered = Nx.subtract(x, Nx.mean(x, axes: [0]))
    total = centered |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
    {values, _} = centered |> Nx.transpose() |> Nx.dot(centered) |> Nx.to_list() |> PCA.eigh()
    exact = values |> Enum.sort(:desc) |> Enum.take(3) |> Enum.map(&(&1 / total))

    assert Nx.shape(scores) == {300, 3}
    for {a, b} <- Enum.zip(explained, exact), do: assert_in_delta(a, b, 1.0e-3)
  end

  test "on tensors as on lists, with more columns than samples and with fewer" do
    for {n, d} <- [{40, 90}, {90, 40}] do
      {x, _} = Nx.Random.normal(Nx.Random.key(8), shape: {n, d})
      x = Nx.multiply(x, Nx.tensor(for j <- 0..(d - 1), do: 5.0 * 0.6 ** j))
      centered = Nx.subtract(x, Nx.mean(x, axes: [0]))
      total = centered |> Nx.pow(2) |> Nx.sum() |> Nx.to_number()
      {values, _} = centered |> Nx.dot(Nx.transpose(centered)) |> Nx.to_list() |> PCA.eigh()
      exact = values |> Enum.sort(:desc) |> Enum.take(3) |> Enum.map(&(&1 / total))

      for lists? <- [true, false] do
        {scores, explained} = PCA.fit(x, 3, lists?: lists?)
        for {a, b} <- Enum.zip(explained, exact), do: assert_in_delta(a, b, 1.0e-4)

        # The variance along each one is what it says it carries, and they are at right angles.
        gram = scores |> Nx.transpose() |> Nx.dot(scores) |> Nx.divide(total) |> Nx.to_list()

        for {row, i} <- Enum.with_index(gram), {v, j} <- Enum.with_index(row) do
          assert_in_delta v, if(i == j, do: Enum.at(exact, i), else: 0.0), 1.0e-4
        end
      end
    end
  end

  test "pads when the data has fewer dimensions than asked" do
    x = Nx.tensor([[1.0, 2.0], [2.0, 4.1], [3.0, 5.9], [4.0, 8.0]])
    {scores, explained} = PCA.fit(x, 3)
    assert Nx.shape(scores) == {4, 3}
    assert Enum.at(explained, 2) == 0.0
    assert_in_delta Enum.sum(explained), 1.0, 1.0e-4
    assert Nx.to_list(scores[[.., 2]]) == [0.0, 0.0, 0.0, 0.0]
  end

  test "constant data gives zeros, not an error" do
    {scores, explained} = PCA.fit(Nx.broadcast(1.0, {5, 4}), 2)
    assert Nx.to_number(Nx.sum(Nx.abs(scores))) == 0.0
    assert explained == [0.0, 0.0]
  end

  test "very small values have components too, and what f32 leaves of a constant has not" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {20, 12})
    {scores, explained} = PCA.fit(x, 2)
    {small, of_small} = PCA.fit(Nx.multiply(x, 1.0e-12), 2)
    for {a, b} <- Enum.zip(explained, of_small), do: assert_in_delta(a, b, 1.0e-5)
    again = Nx.abs(Nx.multiply(small, 1.0e12))
    assert scores |> Nx.abs() |> Nx.all_close(again, atol: 1.0e-3) |> Nx.to_number() == 1
    {_, of_constant} = PCA.fit(Nx.add(0.1, Nx.multiply(x, 1.0e-9)), 2)
    assert of_constant == [0.0, 0.0]
  end

  test "values whose squares do not fit: said in words" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {20, 4})
    assert {_, [share | _]} = PCA.fit(Nx.multiply(x, 1.0e15), 2)
    assert_in_delta share, hd(elem(PCA.fit(x, 2), 1)), 1.0e-3

    for huge <- [1.0e19, 1.0e30],
        do:
          assert_raise(ArgumentError, ~r/too large to measure: did the training diverge/, fn ->
            PCA.fit(Nx.multiply(x, huge), 2)
          end)
  end

  test "align undoes a rotation and a reflection" do
    {a, _} = Nx.Random.normal(Nx.Random.key(1), shape: {50, 2})
    angle = 0.7
    rot = Nx.tensor([[:math.cos(angle), -:math.sin(angle)], [:math.sin(angle), :math.cos(angle)]])
    flipped = a |> Nx.dot(rot) |> Nx.multiply(Nx.tensor([1.0, -1.0]))
    aligned = PCA.align(flipped, a)
    assert Nx.to_number(Nx.all_close(aligned, a, atol: 1.0e-4)) == 1
  end

  test "Jacobi eigenvalues of a small symmetric matrix" do
    {values, vectors} = PCA.eigh([[2.0, 1.0], [1.0, 2.0]])
    assert values |> Enum.sort() |> Enum.map(&Float.round(&1, 6)) == [1.0, 3.0]
    [v1, _] = vectors
    assert_in_delta abs(Enum.at(v1, 0)), :math.sqrt(0.5), 1.0e-6
  end
end

defmodule Tycho.EmbeddingsTest do
  use ExUnit.Case, async: true

  alias Tycho.Embeddings

  defp model do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(6, activation: :tanh)
    |> Axon.dropout(rate: 0.2)
    |> Axon.dense(4)
    |> Axon.relu()
    |> Axon.dense(3, activation: :softmax)
  end

  defp state(model) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
  end

  test "lists the layers worth projecting, with Axon's names" do
    x = Nx.iota({10, 2}, type: :f32)
    layers = Embeddings.layers(model(), x)

    # dense_0 feeds only tanh_0, dropout repeats tanh_0, dense_1 feeds only relu_0.
    assert Enum.map(layers, &{&1.name, &1.units}) ==
             [{"input", 2}, {"tanh_0", 6}, {"relu_0", 4}, {"softmax_0", 3}]

    assert Enum.map(layers, & &1.output) == [false, false, false, true]
  end

  test "a residual network, and one with parameters and layers of its own" do
    input = Axon.input("x", shape: {nil, 2})
    a = Axon.dense(input, 6, activation: :tanh)
    b = Axon.dense(a, 6)
    residual = a |> Axon.add(b) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({10, 2}, type: :f32) |> Nx.divide(10)
    layers = Embeddings.layers(residual, x)

    assert Enum.map(layers, &{&1.name, &1.units}) ==
             [{"input", 2}, {"tanh_0", 6}, {"dense_1", 6}, {"add_0", 6}, {"softmax_0", 3}]

    acts = Embeddings.activations(residual, Enum.map(layers, & &1.name)).(state(residual), x)
    assert Nx.shape(acts["add_0"]) == {10, 6}

    # Positions that are learned, and a layer that gives two tensors: that one has no
    # output to project.
    both =
      Axon.layer(fn e, p, _ -> Nx.add(e, p) end, [a, Axon.param("shift", {6})], name: "shifted")
      |> then(&Axon.layer(fn t, _ -> {t, Nx.negate(t)} end, [&1], name: "two"))
      |> then(&Axon.layer(fn {t, u}, _ -> Nx.concatenate([t, u], axis: 1) end, [&1], name: "one"))

    assert both |> Axon.dense(2) |> Embeddings.layers(x) |> Enum.map(& &1.name) ==
             ["input", "tanh_0", "shifted", "one", "dense_1"]
  end

  test "labels: named classes are classes, however many" do
    y = Nx.remainder(Nx.iota({100}), 50)
    assert {:values, _} = Embeddings.labels(y)
    assert {:classes, classes} = Embeddings.labels(y, true)
    assert Enum.max(classes) == 49
    assert {:values, _} = Embeddings.labels(Nx.divide(y, 3), true)
  end

  test "single-unit layers are left out" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(5, activation: :relu) |> Axon.dense(1)
    names = model |> Embeddings.layers(Nx.iota({4, 3}, type: :f32)) |> Enum.map(& &1.name)
    assert names == ["input", "relu_0"]
  end

  test "activations of inner layers, including a subset" do
    model = model()
    x = Nx.iota({7, 2}, type: :f32) |> Nx.divide(10)
    acts = Embeddings.activations(model, ["input", "tanh_0", "relu_0"]).(state(model), x)

    assert Map.new(acts, fn {k, t} -> {k, Nx.shape(t)} end) ==
             %{"input" => {7, 2}, "tanh_0" => {7, 6}, "relu_0" => {7, 4}}

    assert Nx.to_number(Nx.reduce_min(acts["relu_0"])) >= 0
    # Only one layer: the rest of the model's parameters are simply not used.
    only = Embeddings.activations(model, ["tanh_0"]).(state(model).data, x)
    assert Map.keys(only) == ["tanh_0"]
  end

  test "works with a topology" do
    topology = Tycho.Topology.new(2, [{3, "tanh"}, {2, "softmax"}])

    params = %{
      "dense_0" => %{
        "kernel" => Nx.iota({2, 3}, type: :f32) |> Nx.divide(10),
        "bias" => Nx.broadcast(0.0, {3})
      },
      "dense_1" => %{
        "kernel" => Nx.iota({3, 2}, type: :f32) |> Nx.divide(10),
        "bias" => Nx.broadcast(0.0, {2})
      }
    }

    layers = Embeddings.layers(topology, Nx.iota({4, 2}, type: :f32))
    assert Enum.map(layers, & &1.name) == ["input" | Enum.map(topology.layers, & &1.name)]

    acts =
      Embeddings.activations(topology, Enum.map(layers, & &1.name)).(
        params,
        Nx.iota({4, 2}, type: :f32)
      )

    assert Nx.shape(acts[hd(topology.layers).name]) == {4, 3}
  end

  test "labels: classes from one-hot or integers, values otherwise" do
    assert Embeddings.labels(Nx.tensor([[0, 1], [1, 0]])) == {:classes, [1, 0]}
    assert Embeddings.labels(Nx.tensor([[1.0], [0.0], [1.0]])) == {:classes, [1, 0, 1]}
    assert {:values, [0.5, 1.25]} = Embeddings.labels(Nx.tensor([0.5, 1.25]))
  end

  test "linear: a straight cut separates some layers and not others" do
    # XOR: no line separates it in the input; adding x1·x2 as a feature does.
    x = Nx.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]) |> Nx.tile([10, 1])
    labels = {:classes, List.flatten(List.duplicate([0, 1, 1, 0], 10))}
    lifted = Nx.concatenate([x, Nx.new_axis(Nx.multiply(x[[.., 0]], x[[.., 1]]), 1)], axis: 1)

    assert Embeddings.linear(x, labels) <= 0.75
    assert Embeddings.linear(lifted, labels) == 1.0

    # Continuous targets: the R² of a linear fit.
    values = x |> Nx.sum(axes: [1]) |> Nx.to_list()
    assert_in_delta Embeddings.linear(x, {:values, values}), 1.0, 1.0e-3
  end

  test "linear: noise separates nothing, and each row is judged without it" do
    for {k, units} <- [{2, 60}, {5, 60}, {5, 200}] do
      {noise, key} = Nx.Random.normal(Nx.Random.key(4), shape: {300, units})
      {classes, _} = Nx.Random.randint(key, 0, k, shape: {300})
      accuracy = Embeddings.linear(noise, {:classes, Nx.to_flat_list(classes)})
      # On the rows of the fit: 72%, 54% and 78%.
      assert_in_delta accuracy, 1 / k, 0.08
    end

    {x, key} = Nx.Random.normal(Nx.Random.key(5), shape: {300, 60})
    {y, _} = Nx.Random.normal(key, shape: {300})
    assert Embeddings.linear(x, {:values, Nx.to_flat_list(y)}) == 0.0

    # The same as fitting again without each row.
    {a, key} = Nx.Random.normal(Nx.Random.key(6), shape: {30, 4}, type: :f64)
    {classes, _} = Nx.Random.randint(key, 0, 3, shape: {30})
    classes = Nx.to_flat_list(classes)
    a = Nx.divide(Nx.subtract(a, Nx.mean(a, axes: [0])), Nx.standard_deviation(a, axes: [0]))
    y = Nx.equal(Nx.new_axis(Nx.tensor(classes), 1), Nx.iota({1, 3})) |> Nx.as_type(:f64)
    share = Nx.mean(y, axes: [0])

    right =
      for {class, i} <- Enum.with_index(classes) do
        others = Nx.tensor(Enum.to_list(0..29) -- [i])
        at = Nx.take(a, others)
        gram = Nx.add(Nx.dot(Nx.transpose(at), at), Nx.multiply(1.0e-3 * 30, Nx.eye(4)))
        rhs = Nx.dot(Nx.transpose(at), Nx.subtract(Nx.take(y, others), share))
        said = a[i] |> Nx.dot(Nx.LinAlg.solve(gram, rhs)) |> Nx.add(share) |> Nx.argmax()
        Nx.to_number(said) == class
      end

    expected = Enum.count(right, & &1) / 30
    assert_in_delta Embeddings.linear(a, {:classes, classes}), expected, 1.0e-6
  end

  test "linear: a layer that says nothing gets the share of the most common class" do
    dead = Nx.broadcast(0.0, {100, 8})
    half = {:classes, Enum.map(0..99, &rem(&1, 2))}
    fifth = {:classes, Enum.map(0..99, &if(rem(&1, 5) == 0, do: 1, else: 0))}
    assert_in_delta Embeddings.linear(dead, half), 0.5, 1.0e-6
    assert_in_delta Embeddings.linear(dead, fifth), 0.8, 1.0e-6
    assert Embeddings.linear(dead, {:values, Enum.map(0..99, &(&1 * 1.0))}) == 0.0
  end

  test "linear: very small values are as good as any, and a constant says nothing" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {80, 4})
    y = {:classes, x[[.., 1]] |> Nx.greater(0) |> Nx.to_flat_list()}
    assert Embeddings.linear(x, y) > 0.9
    assert Embeddings.linear(Nx.multiply(x, 1.0e-12), y) == Embeddings.linear(x, y)
    assert Embeddings.linear(Nx.multiply(x, 1.0e15), y) == Embeddings.linear(x, y)
  end

  test "linear: a layer of a hundred thousand units, in no time" do
    x = Nx.iota({4, 100_000}, type: :f32)
    {once, _} = :timer.tc(fn -> Nx.standard_deviation(x, axes: [0]) end)
    {us, _} = :timer.tc(fn -> Embeddings.linear(x, {:classes, [0, 0, 1, 1]}) end)
    # Against one pass over the same values, whatever the machine: it takes 4 times as long,
    # and took 117 before.
    assert us < 25 * once
  end

  test "linear works on layers wider than the samples" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {20, 300})
    labels = {:classes, List.flatten(List.duplicate([0, 1], 10))}
    accuracy = Embeddings.linear(x, labels)
    assert accuracy >= 0.0 and accuracy <= 1.0
  end

  test "frames are normalized and follow the previous one" do
    {a, _} = Nx.Random.normal(Nx.Random.key(3), shape: {40, 5})
    labels = {:classes, List.duplicate([0, 1], 20) |> List.flatten()}
    first = Embeddings.frame(%{"l" => a}, labels)
    # The same data, turned around: the next frame must land where the first one was.
    {q, _} = Nx.Random.normal(Nx.Random.key(4), shape: {5, 5})
    {u, _, vt} = Nx.LinAlg.svd(q)
    turned = Nx.dot(a, Nx.dot(u, vt))
    second = Embeddings.frame(%{"l" => turned}, labels, first)

    rms =
      first["l"].p2 |> Nx.pow(2) |> Nx.sum(axes: [1]) |> Nx.mean() |> Nx.sqrt() |> Nx.to_number()

    assert_in_delta rms, 1.0, 1.0e-4
    assert Nx.to_number(Nx.all_close(second["l"].p2, first["l"].p2, atol: 1.0e-2)) == 1
    assert Nx.to_number(Nx.all_close(second["l"].p3, first["l"].p3, atol: 1.0e-2)) == 1
    assert first["l"].explained2 <= first["l"].explained3
  end
end

defmodule Tycho.Kino.EmbeddingsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "projects every layer on start and on each epoch, and serves a layer's history" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {30, 2})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    widget =
      Tycho.Kino.Embeddings.new(model, x, y,
        samples: 20,
        classes: ["left", "right"],
        id: :embeddings_test
      )

    data = connect(widget)
    assert data.default == "tanh_0"
    assert Enum.map(data.layers, & &1.name) == ["input", "tanh_0"]
    assert data.n == 20
    assert data.classes == [%{id: 0, name: "left"}, %{id: 1, name: "right"}]

    Tycho.emit(%{}, %{type: :start, params: state.data})

    assert_broadcast_event(widget, "reset", %{before: nil}, 2000)
    assert_broadcast_event(widget, "frame", %{layers: %{"tanh_0" => %{epoch: nil}}}, 2000)

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})
    assert_broadcast_event(widget, "frame", %{layers: %{"input" => %{epoch: 0} = frame}}, 2000)
    assert length(frame.p2) == 40 and length(frame.p3) == 60

    push_event(widget, "history", %{"layer" => "input"})
    assert_receive {:event, "history", %{layer: "input", frames: [_, _]}, _}, 1000

    Tycho.stop(:embeddings_test)
  end
end

defmodule Tycho.Kino.EmbeddingsNeighborsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "t-SNE and UMAP frames follow the PCA ones, and a new run drops them" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(5, activation: :tanh) |> Axon.dense(2)
    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {40, 3})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:s64)

    widget =
      Tycho.Kino.Embeddings.new(model, x, y, projections: [:umap, :tsne], id: :emb_neighbors)

    data = connect(widget)
    assert data.methods == [:pca, :tsne, :umap]

    Tycho.emit(%{}, %{type: :start, params: state.data})
    assert_broadcast_event(widget, "frame", %{method: "pca"}, 2000)

    for method <- ["tsne", "umap"] do
      assert_broadcast_event(
        widget,
        "frame",
        %{method: ^method, layers: %{"tanh_0" => %{epoch: nil, p2: p2, linear: linear}}},
        30_000
      )

      assert length(p2) == 80 and is_number(linear)
    end

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})

    assert_broadcast_event(
      widget,
      "frame",
      %{method: "tsne", layers: %{"input" => %{epoch: 0}}},
      30_000
    )

    push_event(widget, "history", %{"layer" => "input", "method" => "tsne"})
    assert_receive {:event, "history", %{method: "tsne", frames: [_, _]}, _}, 1000

    assert_raise ArgumentError, ~r/unknown projections/, fn ->
      Tycho.Kino.Embeddings.new(model, x, y, projections: [:mds])
    end

    Tycho.stop(:emb_neighbors)
  end

  test "each layer's activations are its own, whatever order the branches were made in" do
    x = Axon.input("x", shape: {nil, 2})
    second = Axon.dense(x, 4, activation: :tanh)
    first = Axon.dense(x, 4, activation: :relu)
    model = Axon.concatenate(first, second) |> Axon.dense(1)
    {init, _} = Axon.build(model, seed: 1)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    rows = Nx.tensor([[0.5, -2.0], [3.0, 1.0], [-1.0, 0.25]])
    got = Tycho.Embeddings.outputs(model, ["dense_0", "dense_1", "dense_2"]).(state, rows)

    for {name, out} <- got do
      %{"kernel" => k, "bias" => b} = state.data[name]

      if name != "dense_2",
        do: assert(Nx.to_number(Nx.all_close(out, Nx.add(Nx.dot(rows, k), b))) == 1)
    end

    assert Nx.to_number(Nx.all_close(got["dense_2"], Axon.predict(model, state, rows))) == 1
  end

  test "the layers of a deep model" do
    input = Axon.input("x", shape: {nil, 2})
    model = Enum.reduce(1..140, input, fn _, x -> Axon.dense(x, 2) end)
    layers = Tycho.Embeddings.layers(model, Nx.iota({3, 2}, type: :f32))
    assert length(layers) == 141
  end
end

defmodule Tycho.Kino.EmbeddingsStatesTest do
  # The widget listens to any training, so to those of the other tests.
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  alias Tycho.Kino.Embeddings

  setup do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(4, activation: :tanh) |> Axon.dense(2)
    {x, _} = Nx.Random.normal(Nx.Random.key(4), shape: {30, 3})
    y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:s64)
    on_exit(fn -> Tycho.stop(:emb_states) end)
    %{model: model, x: x, y: y, params: params(model, x)}
  end

  defp params(model, x) do
    {init, _} = Axon.build(model, seed: 0)
    init.(x, Axon.ModelState.empty()).data
  end

  defp epoch(run, e, params),
    do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: params})

  defp new(c, opts \\ []),
    do:
      Embeddings.new(c.model, c.x, opts[:y] || c.y, [id: :emb_states] ++ Keyword.delete(opts, :y))

  # What a page that opens now gets, once the widget has handled what was sent to it.
  defp page(widget) do
    Process.sleep(300)
    idle(widget)
    connect(widget, nil, 30_000)
  end

  # It projects a layer at a time, and answers in between.
  defp idle(widget) do
    if :sys.get_state(widget.pid, 30_000).ctx.assigns.work do
      Process.sleep(5)
      idle(widget)
    end
  end

  defp epochs(page), do: Enum.map(page.frames, & &1.epoch)

  test "one training at a time, and one that goes on keeps the epochs before", c do
    widget = new(c)
    epoch("a", 0, c.params)
    page(widget)
    Task.await(Task.async(fn -> epoch("b", 0, c.params) end))
    epoch("a", 1, c.params)
    epoch("a", 2, c.params)
    got = page(widget)
    assert epochs(got) == [0, 1, 2]
    assert got.left =~ "b trains at the same time as a"

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 2, params: c.params})
    assert_broadcast_event(widget, "reset", %{before: 2}, 2000)
    epoch("a", 2, c.params)
    epoch("a", 3, c.params)
    assert epochs(page(widget)) == [0, 1, 2, 3]

    # Another, from its start: the network before any training is the first of it.
    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "b", params: c.params})
    epoch("b", 0, c.params)
    got = page(widget)
    assert epochs(got) == [nil, 0]
    assert got.left == nil
  end

  test "a page that opens between two layers has what is ready, and gets the rest", c do
    x = Nx.tile(c.x, [10, 1])
    deep = Enum.reduce(1..12, Axon.input("x", shape: {nil, 3}), &Axon.dense(&2, 40 + &1))
    params = params(deep, x)
    widget = Embeddings.new(deep, x, Nx.tile(c.y, [10]), id: :emb_states)
    names = for i <- 0..11, do: "dense_#{i}"
    epoch("r", 0, params)
    epoch("r", 1, params)
    Tycho.emit(%{}, %{type: :done, run: "r"})

    # The first one is there, and the last is not.
    first = connect(widget, nil, 10_000).default
    assert_broadcast_event(widget, "frame", %{layers: %{^first => %{epoch: 0}}}, 10_000)
    state = :sys.get_state(widget.pid, 30_000).ctx.assigns
    assert state.work.epoch == 0 and length(state.work.layers) > 3
    assert epochs(connect(widget, nil, 10_000)) == [0]

    idle(widget)
    assert epochs(page(widget)) == [0, 1]

    for name <- names do
      push_event(widget, "history", %{"layer" => name})
      assert_receive {:event, "history", %{layer: ^name, frames: frames}, _}, 1000
      assert Enum.map(frames, & &1.epoch) == [0, 1]
    end
  end

  test "another training, and the end of one, wait for the epoch being projected", c do
    widget = new(c)
    epoch("a", 0, c.params)
    assert epochs(page(widget)) == [0]
    relay = Tycho.Kino.Relay.start(widget, asks: true)
    ref = Process.monitor(widget.pid, alias: :reply_demonitor)

    # All in its mailbox at once.
    :sys.suspend(widget.pid)
    Kino.JS.Live.cast(widget, {:event, %{type: :epoch, run: "a", epoch: 1}, self(), c.params})
    Kino.JS.Live.cast(widget, {:finish, ref})
    :sys.resume(widget.pid)
    assert_receive {^ref, :finished}, 10_000
    assert :sys.get_state(widget.pid).ctx.assigns.work == nil
    assert List.last(epochs(connect(widget, nil, 10_000))) == 1
    assert Tycho.Kino.Relay.finish(relay) == :ok

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "b", params: c.params})
    epoch("b", 0, c.params)
    assert epochs(page(widget)) == [nil, 0]
  end

  test "no weights, and those of another model", c do
    widget = new(c)
    epoch("r", 0, nil)
    assert page(widget).nothing =~ "sends no weights"

    wide = Axon.input("x", shape: {nil, 3}) |> Axon.dense(5, activation: :tanh) |> Axon.dense(2)
    epoch("r", 1, params(wide, c.x))
    got = page(widget)
    assert got.nothing =~ "not those of the model given here: its dense_0 has a"
    assert got.frames == []

    epoch("r", 2, c.params)
    got = page(widget)
    assert {got.nothing, epochs(got)} == {nil, [2]}
  end

  test "a layer that is no longer numbers keeps its last epoch, and the others go on", c do
    widget = new(c)
    epoch("r", 0, c.params)
    nan = Nx.broadcast(Nx.tensor(:nan), {4, 2})
    epoch("r", 1, put_in(c.params, ["dense_1", "kernel"], nan))
    got = page(widget)
    assert got.error =~ "At epoch 2, the values of dense_1 are NaN"
    assert epochs(got) == [0, 1]
    push_event(widget, "history", %{"layer" => "dense_1"})
    assert_receive {:event, "history", %{layer: "dense_1", frames: [%{epoch: 0}]}, _}, 1000

    epoch("r", 2, c.params)
    assert page(widget).error == nil
  end

  test "rows with a NaN are left out, and the others keep their numbers", c do
    x = Nx.indexed_put(c.x, Nx.tensor([[3, 1], [7, 0]]), Nx.tensor([:nan, :infinity]))
    y = c.y |> Nx.as_type(:f32) |> Nx.indexed_put(Nx.tensor([[5]]), Nx.tensor([:nan]))
    widget = new(%{c | x: x}, y: y)
    epoch("r", 0, c.params)
    got = page(widget)
    assert {got.n, got.lost, got.rows} == {27, 3, 30}
    assert got.indices == Enum.to_list(0..29) -- [3, 5, 7]
    assert got.error == nil and length(hd(got.frames).p2) == 54

    assert_raise ArgumentError, ~r/every row has a NaN/, fn ->
      new(%{c | x: Nx.broadcast(Nx.tensor(:nan), {30, 3})})
    end
  end

  test "names that are not those of the labels", c do
    signs = Nx.subtract(Nx.multiply(c.y, 2), 1)
    got = connect(new(c, y: signs, classes: ["no", "yes"]))
    assert got.classes == [%{id: -1, name: "no"}, %{id: 1, name: "yes"}]

    three = Nx.remainder(Nx.iota({30}), 3)
    hot = Nx.equal(Nx.new_axis(three, 1), Nx.iota({1, 3}))

    for {y, names, message} <- [
          {three, ["a", "b"], ~r/has 2 names, and y has a class 2/},
          {hot, ["a", "b"], ~r/has 2 names, and y a column for each of 3 classes/},
          {Nx.subtract(three, 1), ["a", "b", "c"], ~r/by index, and y has a -1/},
          {c.x[[.., 0]], ["a", "b"], ~r/y has numbers that are not those of a class/},
          {three, "abc", ~r/classes/}
        ] do
      assert_raise ArgumentError, message, fn -> new(c, y: y, classes: names) end
    end
  end
end
