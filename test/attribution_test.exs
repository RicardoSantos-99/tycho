defmodule Tycho.AttributionTest do
  use ExUnit.Case, async: true
  alias Tycho.Attribution

  defp model do
    Axon.input("x", shape: {nil, 4})
    |> Axon.dense(8, activation: :tanh)
    |> Axon.dropout(rate: 0.3)
    |> Axon.dense(3, activation: :softmax)
  end

  defp state do
    {init, _} = Axon.build(model(), seed: 0)
    init.(Nx.template({1, 4}, :f32), Axon.ModelState.empty())
  end

  defp scores(state, x) do
    {_, predict} =
      Axon.build(
        Axon.input("x", shape: {nil, 4}) |> Axon.dense(8, activation: :tanh) |> Axon.dense(3),
        mode: :inference,
        seed: 0
      )

    predict.(state, x)
  end

  test "the gradient of the logit matches finite differences" do
    s = state()
    x = Nx.tensor([[0.5, -1.2, 0.3, 2.0]])
    r = Attribution.explainer(model()).(s, x, method: :gradient, class: 2)

    numeric =
      for i <- 0..3 do
        e = Nx.put_slice(Nx.broadcast(0.0, {1, 4}), [0, i], Nx.tensor([[1.0e-3]]))
        up = scores(s, Nx.add(x, e))[[0, 2]] |> Nx.to_number()
        down = scores(s, Nx.subtract(x, e))[[0, 2]] |> Nx.to_number()
        (up - down) / 2.0e-3
      end

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), numeric), do: assert_in_delta(a, b, 1.0e-3)
    assert r.class == 2 and r.check == nil
    assert_in_delta Enum.sum(r.probabilities), 1.0, 1.0e-5
  end

  test "integrated gradients add up to the change in the score, for Axon and a topology" do
    s = state()
    x = Nx.tensor([[0.5, -1.2, 0.3, 2.0]])
    r = Attribution.explainer(model()).(s, x, class: 1, steps: 64)
    assert r.method == :integrated
    assert_in_delta r.check, r.score - r.baseline_score, 1.0e-3

    topo = Tycho.Topology.new(4, [{8, :tanh}, {3, :softmax}])

    t =
      Attribution.explainer(topo).(Map.take(s.data, ["dense_0", "dense_1"]), x,
        class: 1,
        steps: 64
      )

    assert_in_delta t.check, r.check, 1.0e-4

    # The predicted class by default, and a baseline other than zeros.
    predicted = r.probabilities |> Enum.with_index() |> Enum.max_by(&elem(&1, 0)) |> elem(1)
    assert Attribution.explainer(model()).(s, x, baseline: 1.0).class == predicted
  end

  test "a single sigmoid output: class 0 is the opposite of class 1" do
    m = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    x = Nx.tensor([[0.3, -0.7]])
    explain = Attribution.explainer(m)
    one = explain.(s, x, class: 1, method: :gradient).attribution |> Nx.to_list()
    zero = explain.(s, x, class: 0, method: :gradient).attribution |> Nx.to_list()
    # The gradient of the logit of a dense layer is its kernel.
    assert_in_delta hd(one), s.data["dense_0"]["kernel"][[0, 0]] |> Nx.to_number(), 1.0e-6
    for {a, b} <- Enum.zip(one, zero), do: assert_in_delta(a, -b, 1.0e-6)
  end

  test "a convolutional model and images" do
    m =
      Axon.input("img", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {1, 6, 6, 1})
    r = Attribution.explainer(m).(s, x, steps: 16)
    assert Nx.shape(r.attribution) == {6, 6, 1}
    assert_in_delta r.check, r.score - r.baseline_score, 1.0e-2
  end

  test "a model that predicts a number: the prediction itself" do
    m = Axon.input("x", shape: {nil, 3}) |> Axon.dense(2)
    kernel = Nx.tensor([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    p = %{"dense_0" => %{"kernel" => kernel, "bias" => Nx.tensor([100.0, 0.0])}}
    x = Nx.tensor([[1.0, 2.0, -1.0]])

    r = Attribution.explainer(m, task: :regression).(p, x, [])
    assert r.class == nil and r.probabilities == nil
    assert_in_delta r.score, 102.0, 1.0e-3
    assert_in_delta r.baseline_score, 100.0, 1.0e-3

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [1, 4, -3]),
        do: assert_in_delta(a, b, 1.0e-3)

    r = Attribution.explainer(m, task: :regression, output: 1).(p, x, method: :occlusion)

    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [10, 40, -30]),
        do: assert_in_delta(a, b, 1.0e-3)

    for {a, b} <- Enum.zip(Nx.to_list(r.without), [10, -20, 50]),
        do: assert_in_delta(a, b, 1.0e-3)

    assert_raise ArgumentError, ~r/index of an output/, fn ->
      Attribution.explainer(m, task: :regression, output: :logits)
    end
  end

  defp recommender(last) do
    x = Axon.input("x", shape: {nil, 2})
    u = x |> Axon.nx(& &1[[.., 0]]) |> Axon.embedding(3, 1, name: "user")
    v = x |> Axon.nx(& &1[[.., 1]]) |> Axon.embedding(3, 1, name: "movie")
    Axon.add(u, v) |> Axon.dense(1, activation: last)
  end

  @stars %{
    "user" => %{"kernel" => Nx.tensor([[0.0], [1.0], [-1.0]])},
    "movie" => %{"kernel" => Nx.tensor([[0.0], [2.0], [4.0]])},
    "dense_0" => %{"kernel" => Nx.tensor([[1.0]]), "bias" => Nx.tensor([0.0])}
  }

  test "a user and a movie: without one of them is any of them" do
    rows = Nx.tensor(for u <- 0..2, m <- 0..2, do: [u, m])
    explain = Attribution.explainer(recommender(:linear), task: :regression)
    r = explain.(@stars, Nx.tensor([[2, 2]]), baseline: rows)
    # The average user adds 0 and the average movie 2.
    assert_in_delta r.score, 3.0, 1.0e-5
    assert_in_delta r.baseline_score, 2.0, 1.0e-5
    for {a, b} <- Enum.zip(Nx.to_list(r.attribution), [-1, 2]), do: assert_in_delta(a, b, 1.0e-5)
    for {a, b} <- Enum.zip(Nx.to_list(r.without), [4, 1]), do: assert_in_delta(a, b, 1.0e-5)

    # Of a class, the average is that of the probability.
    r =
      Attribution.explainer(recommender(:sigmoid)).(@stars, Nx.tensor([[2, 2]]),
        baseline: rows,
        class: 1
      )

    s = fn z -> 1 / (1 + :math.exp(-z)) end
    assert_in_delta Nx.to_number(r.without[0]), (s.(4) + s.(5) + s.(3)) / 3, 1.0e-5

    m = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/several rows are for method: :occlusion/, fn ->
      p = %{"dense_0" => %{"kernel" => Nx.tensor([[1.0], [1.0]]), "bias" => Nx.tensor([0.0])}}
      Attribution.explainer(m).(p, Nx.tensor([[1.0, 1.0]]), baseline: Nx.iota({4, 2}))
    end
  end
end

defmodule Tycho.Kino.AttributionTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "explains an example on request, at an epoch" do
    m =
      Axon.input("img", shape: {nil, 4, 4, 1})
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(m, seed: 0)
    s = init.(Nx.template({1, 4, 4, 1}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {20, 4, 4, 1})
    y = Nx.iota({20}) |> Nx.remainder(3)

    widget =
      Tycho.Kino.Attribution.new(m, x, y: y, classes: ~w(a b c), examples: 5, id: :attr_test)

    data = connect(widget)
    assert length(data.indices) == 5 and data.images.w == 4 and data.epochs == []

    Tycho.emit(%{}, %{type: :start, params: s.data})

    assert_broadcast_event(widget, "epochs", %{reset: true, epochs: []}, 2000)
    assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0, epoch: nil}]}, 2000)

    push_event(widget, "explain", %{
      "example" => 1,
      "key" => 0,
      "method" => "integrated",
      "class" => 2
    })

    assert_receive {:event, "explained",
                    %{class: 2, values: values, check: check, score: sc, baseline_score: b}, _},
                   5000

    assert length(values) == 16
    assert_in_delta check, sc - b, 1.0e-3

    push_event(widget, "explain", %{
      "example" => 0,
      "key" => 0,
      "method" => "gradient",
      "class" => nil
    })

    assert_receive {:event, "explained", %{method: "gradient", check: nil}, _}, 5000

    Tycho.stop(:attr_test)
  end

  test "tabular inputs with feature names" do
    m = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1, activation: :sigmoid)
    x = Nx.tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]])
    widget = Tycho.Kino.Attribution.new(m, x, features: ~w(a b c), id: :attr_tab)
    data = connect(widget)
    assert data.values == [[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]] and data.images == nil

    # A table starts from the mean of its rows: here the score is its sum.
    assert data.baseline == "the mean of the rows given"
    params = %{"dense_0" => %{"kernel" => Nx.broadcast(1.0, {3, 1}), "bias" => Nx.tensor([0.0])}}
    Tycho.emit(%{}, %{type: :start, params: params})
    assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)

    push_event(widget, "explain", %{
      "example" => 0,
      "key" => 0,
      "method" => "integrated",
      "class" => 1
    })

    assert_receive {:event, "explained", %{values: values, baseline_score: baseline}, _}, 5000
    assert_in_delta baseline, 3.5, 1.0e-5
    for {v, d} <- Enum.zip(values, [0.5, 0.5, 1.5]), do: assert_in_delta(v, d, 1.0e-4)

    assert_raise ArgumentError, ~r/needs 3 names/, fn ->
      Tycho.Kino.Attribution.new(m, x, features: ~w(a b), id: :attr_bad)
    end

    Tycho.stop(:attr_tab)
  end

  test "ratings of a user and a movie: a number, and no padding" do
    x = Nx.tensor(for u <- 0..2, m <- 0..2, do: [u, m])
    y = Nx.tensor(for(u <- 0..2, m <- 0..2, do: [1.0 + rem(u + m, 5)]))
    x_in = Axon.input("x", shape: {nil, 2})
    u = x_in |> Axon.nx(& &1[[.., 0]]) |> Axon.embedding(3, 1, name: "user")
    v = x_in |> Axon.nx(& &1[[.., 1]]) |> Axon.embedding(3, 1, name: "movie")
    m = Axon.add(u, v) |> Axon.dense(1)

    params = %{
      "user" => %{"kernel" => Nx.tensor([[0.0], [1.0], [-1.0]])},
      "movie" => %{"kernel" => Nx.tensor([[0.0], [2.0], [4.0]])},
      "dense_0" => %{"kernel" => Nx.tensor([[1.0]]), "bias" => Nx.tensor([0.0])}
    }

    widget = Tycho.Kino.Attribution.new(m, x, y: y, features: ["user", "movie"], id: :attr_ids)
    data = connect(widget)
    assert data.number and data.ids and data.methods == ["occlusion"]
    assert data.baseline =~ "64 rows, on average" and Enum.at(data.labels, 5) == 4.0

    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params})
    assert_broadcast_event(widget, "epochs", %{epochs: [%{key: 0}]}, 2000)
    push_event(widget, "explain", %{"example" => 8, "key" => 0, "method" => "x", "class" => nil})

    assert_receive {:event, "explained", %{values: [a, b], score: 3.0, probabilities: nil}, _},
                   5000

    assert_in_delta a, -1.0, 1.0e-4
    assert_in_delta b, 2.0, 1.0e-4
    Tycho.stop(:attr_ids)

    # 0 and 1, or names for them, are classes; a sigmoid too.
    linear = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1)
    x = Nx.iota({4, 3}, type: :f32)

    number? = fn model, opts ->
      widget = Tycho.Kino.Attribution.new(model, x, [id: :attr_kind] ++ opts)
      Tycho.stop(:attr_kind)
      connect(widget).number
    end

    assert number?.(linear, [])
    refute number?.(linear, y: Nx.tensor([0, 1, 1, 0]))
    refute number?.(linear, classes: ["no", "yes"])
    refute number?.(Axon.sigmoid(linear), [])
    refute number?.(linear, task: :classification)
  end
end

defmodule Tycho.AttributionChecksTest do
  use ExUnit.Case, async: true

  alias Tycho.Attribution

  setup do
    m = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    {init, _} = Axon.build(m, seed: 0)
    params = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty()).data
    %{explain: Attribution.explainer(m), params: params, x: Nx.tensor([[0.5, -1.0, 2.0]])}
  end

  test "a class the model does not have, and steps that are not a count", c do
    for class <- [3, -1, 1.5] do
      assert_raise ArgumentError, ~r/class: .*, but the model has 3 classes \(0 to 2\)/, fn ->
        c.explain.(c.params, c.x, class: class)
      end
    end

    for steps <- [0, -2, 2.5] do
      assert_raise ArgumentError, ~r/steps: must be a positive integer/, fn ->
        c.explain.(c.params, c.x, steps: steps)
      end
    end
  end

  test "a baseline of another shape, or that is not one", c do
    assert_raise ArgumentError, ~r/baseline: has the shape \{1, 2\}, and an example \{3\}/, fn ->
      c.explain.(c.params, c.x, baseline: Nx.tensor([1.0, 2.0]))
    end

    assert_raise ArgumentError, ~r/baseline: must be :zeros, a number/, fn ->
      c.explain.(c.params, c.x, baseline: :mean)
    end

    assert_raise ArgumentError, ~r/the baseline is not all numbers/, fn ->
      c.explain.(c.params, c.x, baseline: Nx.tensor([0.0, :nan, 0.0]))
    end
  end

  test "says whether the example or the weights are not numbers", c do
    for v <- [:nan, :infinity] do
      assert_raise ArgumentError, ~r/the example is not all numbers/, fn ->
        c.explain.(c.params, Nx.tensor([[0.5, v, 2.0]]), [])
      end
    end

    nan = put_in(c.params, ["dense_0", "kernel"], Nx.broadcast(:nan, {3, 3}))

    for method <- [:integrated, :gradient, :occlusion] do
      assert_raise ArgumentError, ~r/the weights are not all numbers .*diverged/, fn ->
        c.explain.(nan, c.x, method: method)
      end
    end

    # Finite, but so large that their sum along the path overflows.
    k = Nx.tensor([[3.0e37, 0, 0], [0, 0, 0], [0, 0, 0]])
    huge = put_in(c.params, ["dense_0", "kernel"], k)

    assert_raise ArgumentError, ~r/the scores overflow/, fn ->
      c.explain.(huge, c.x, class: 0)
    end
  end
end

defmodule Tycho.Kino.AttributionStatesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  alias Tycho.Kino.Attribution

  setup do
    model =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    {x, _} = Nx.Random.uniform(Nx.Random.key(9), shape: {12, 6, 6, 1})
    on_exit(fn -> Tycho.stop(:attr_states) end)
    %{model: model, x: x, params: params(model, {1, 6, 6, 1})}
  end

  defp params(model, shape) do
    {init, _} = Axon.build(model, seed: 0)
    init.(Nx.template(shape, :f32), Axon.ModelState.empty()).data
  end

  defp epoch(run, e, params),
    do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: e, params: params})

  defp new(c, opts \\ []),
    do:
      Attribution.new(
        c.model,
        Keyword.get(opts, :x, c.x),
        [id: :attr_states] ++ Keyword.delete(opts, :x)
      )

  defp page(widget) do
    Process.sleep(300)
    :sys.get_state(widget.pid, 30_000)
    connect(widget, nil, 30_000)
  end

  defp epochs(page), do: Enum.map(page.epochs, &(&1.epoch || :start))

  defp explain(widget, example, key, more \\ %{}) do
    request = Map.merge(%{"example" => example, "key" => key, "method" => "integrated"}, more)
    push_event(widget, "explain", request)

    receive do
      {:event, "explained", r, _} -> {:ok, r}
      {:event, "error", %{message: m}, _} -> {:error, m}
    after
      5000 -> flunk("no answer")
    end
  end

  test "one training at a time, and one that goes on keeps the epochs before", c do
    widget = new(c)
    epoch("a", 0, c.params)
    page(widget)
    Task.await(Task.async(fn -> epoch("b", 0, c.params) end))
    epoch("a", 1, c.params)
    got = page(widget)
    assert epochs(got) == [0, 1]
    assert got.left =~ "b trains at the same time as a"

    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 2, params: c.params})
    epoch("a", 2, c.params)
    assert epochs(page(widget)) == [0, 1, 2]

    # Another, from its start.
    Tycho.emit(%{}, %{type: :done, run: "a"})
    Tycho.emit(%{}, %{type: :start, run: "b", params: c.params})
    epoch("b", 0, c.params)
    got = page(widget)
    assert epochs(got) == [:start, 0]
    assert got.left == nil
  end

  test "no weights, and those of another model", c do
    widget = new(c)
    epoch("r", 0, nil)
    got = page(widget)
    assert got.epochs == [] and got.nothing =~ "sends no weights"

    wide =
      Axon.input("x", shape: {nil, 6, 6, 1})
      |> Axon.conv(4, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(3, activation: :softmax)

    Tycho.emit(%{}, %{type: :start, run: "w", params: params(wide, {1, 6, 6, 1})})
    got = page(widget)
    assert got.epochs == [] and got.nothing =~ "not those of the model given here"

    epoch("w", 0, c.params)
    got = page(widget)
    assert epochs(got) == [0] and got.nothing == nil
  end

  test "what cannot be explained says why, and at which epoch", c do
    x = Nx.put_slice(c.x, [0, 0, 0, 0], Nx.tensor([[[[:nan]]]]))
    widget = new(c, x: x)
    epoch("r", 0, c.params)

    nan =
      put_in(c.params, ["dense_0", "kernel"], Nx.multiply(c.params["dense_0"]["kernel"], :nan))

    epoch("r", 1, nan)
    page(widget)

    assert {:error, "At epoch 1, the example is not all numbers (NaN or infinity)"} =
             explain(widget, 0, 0)

    assert {:ok, %{example: 1}} = explain(widget, 1, 0)
    assert {:error, "At epoch 2, the weights are not all numbers" <> _} = explain(widget, 1, 1)

    assert {:error, "At epoch 1, class: 3, but the model has 3 classes (0 to 2)"} =
             explain(widget, 1, 0, %{"class" => 3})

    assert {:error, "At epoch 1, there is no example 12"} = explain(widget, 12, 0)
  end

  test "a function that looks up ids, and whose number is no class" do
    [user, film] = for n <- ["user", "film"], do: Axon.input(n, shape: {nil})
    model = Axon.add(Axon.embedding(user, 3, 1), Axon.embedding(film, 3, 1))
    f = fn p, x -> Axon.predict(model, p, %{"user" => x[[.., 0]], "film" => x[[.., 1]]}) end
    x = Nx.tensor(for u <- 0..2, m <- 0..2, do: [u, m])
    kernels = [Nx.tensor([[0.0], [1.0], [-1.0]]), Nx.tensor([[1.0], [2.0], [4.0]])]

    weights =
      for {k, i} <- Enum.with_index(kernels), into: %{}, do: {"embedding_#{i}", %{"kernel" => k}}

    asked = fn opts, more ->
      widget = Attribution.new(f, x, [examples: 9, id: :attr_states] ++ opts)
      epoch("r", 0, weights)
      page = page(widget)
      Tycho.stop(:attr_states)
      {page, explain(widget, 8, 0, more)}
    end

    assert {_, {:error, "At epoch 1, the function looks its rows up in an embedding" <> how}} =
             asked.([task: :regression], %{})

    assert how =~ "baseline: :rows in Tycho.Kino.Attribution"

    # (Of how many outputs it has, a function says nothing.)
    assert {%{of: nil, methods: ["occlusion"]}, {:ok, %{score: 3.0, values: [a, b]}}} =
             asked.([task: :regression, baseline: :rows], %{"method" => "occlusion"})

    assert_in_delta a, -1.0, 1.0e-4
    assert_in_delta b, 4 - 7 / 3, 1.0e-4

    ratings = Nx.tensor(for i <- 0..8, do: rem(i, 5) + 1)

    assert {_, {:error, wrong}} =
             asked.([y: ratings, baseline: :rows], %{"method" => "occlusion"})

    assert wrong =~ "a label is 5" and wrong =~ "task: :regression"
  end

  test "the mean of x leaves out what is not a number" do
    m = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)
    x = Nx.tensor([[1.0, 2.0], [:nan, 4.0], [3.0, 6.0]])
    widget = Attribution.new(m, x, examples: 3, id: :attr_states)
    epoch("r", 0, params(m, {1, 2}))
    page(widget)
    {:ok, r} = explain(widget, 0, 0)
    # From (2, 4) to (1, 2): every input moved, and the check holds.
    assert Enum.all?(r.values, &(&1 != 0.0))
    assert_in_delta r.check, r.score - r.baseline_score, 1.0e-4

    assert_raise ArgumentError, ~r/an input of x is never a number/, fn ->
      Attribution.new(m, Nx.tensor([[1.0, :nan], [2.0, :nan]]), id: :attr_states)
    end
  end

  test "options and labels", c do
    for {key, v} <- [examples: 0, steps: -1, keep: 0, steps: 1.5] do
      assert_raise ArgumentError, ~r/#{key}: must be a positive integer/, fn ->
        new(c, [{key, v}])
      end
    end

    assert_raise ArgumentError, ~r/baseline: must be :zeros, :mean, :rows/, fn ->
      new(c, baseline: :black)
    end

    assert_raise ArgumentError,
                 ~r/baseline: has the shape \{3\}, and an example \{6, 6, 1\}/,
                 fn ->
                   new(c, baseline: Nx.iota({3}))
                 end

    assert_raise ArgumentError, ~r/baseline: is not all numbers/, fn ->
      new(c, baseline: Nx.broadcast(:nan, {6, 6, 1}))
    end

    assert_raise ArgumentError, ~r/classes: has 2 names, the model 3 classes/, fn ->
      new(c, classes: ~w(a b))
    end

    assert_raise ArgumentError, ~r/a label is 7, but the model gives 3/, fn ->
      new(c, y: Nx.tensor([7, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]))
    end
  end
end
