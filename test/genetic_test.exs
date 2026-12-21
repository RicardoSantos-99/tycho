defmodule Tycho.GeneticTest do
  use ExUnit.Case, async: false
  alias Tycho.{Genetic, Topology}

  setup do
    parent = self()
    Tycho.listen(:test_genetic, fn m, meta -> send(parent, {:event, m, meta}) end)
    on_exit(fn -> Tycho.stop(:test_genetic) end)
  end

  defp model do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(4, activation: :tanh)
    |> Axon.dense(1, activation: :sigmoid)
  end

  test "size and to_params follow the kernel, bias order per layer" do
    assert Genetic.size(model()) == 2 * 4 + 4 + 4 * 1 + 1
    params = Genetic.to_params(Nx.iota({17}), model())

    assert Nx.to_list(params["dense_0"]["kernel"]) == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert Nx.to_list(params["dense_0"]["bias"]) == [8.0, 9.0, 10.0, 11.0]
    assert Nx.to_list(params["dense_1"]["kernel"]) == [[12.0], [13.0], [14.0], [15.0]]
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]

    assert_raise ArgumentError, ~r/\{17\}/, fn -> Genetic.to_params(Nx.iota({5}), model()) end
  end

  test "predict matches Axon for every individual" do
    {pop, _} = Nx.Random.normal(Nx.Random.key(1), shape: {4, 17})
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.9, 0.8]])
    out = Genetic.predict(pop, model(), x)
    assert Nx.shape(out) == {4, 3, 1}
    {_, predict} = Axon.build(model(), seed: 0)

    for i <- 0..3 do
      axon = predict.(Axon.ModelState.new(Genetic.to_params(pop[i], model())), x)
      assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(axon, out[i])))) < 1.0e-6
    end
  end

  test "topology without Axon, with softmax" do
    topo = Topology.new(3, [{5, :relu}, {3, :softmax}])
    assert Genetic.size(topo) == 3 * 5 + 5 + 5 * 3 + 3
    {pop, _} = Nx.Random.normal(Nx.Random.key(2), shape: {2, 38})
    sums = Genetic.predict(pop, topo, Nx.iota({4, 3}, type: :f32)) |> Nx.sum(axes: [2])
    assert Nx.all_close(sums, Nx.broadcast(1.0, {2, 4})) |> Nx.to_number() == 1
  end

  test "generation emits :generation, :step and :epoch with the best individual's weights" do
    pop = Nx.stack([Nx.broadcast(0.0, {17}), Nx.iota({17}, type: :f32), Nx.broadcast(1.0, {17})])

    :ok =
      Genetic.generation(3, [0.2, 0.9, 0.5],
        population: pop,
        topology: model(),
        run: :ga,
        hyperparams: [mutation: 0.1],
        metrics: %{"accuracy" => 0.75}
      )

    assert_received {:event, m,
                     %{type: :generation, generation: 3, fitness: [0.2, 0.9, 0.5]} = meta}

    assert_in_delta m["best"], 0.9, 1.0e-6
    assert_in_delta m["mean"], (0.2 + 0.9 + 0.5) / 3, 1.0e-6
    assert_in_delta m["worst"], 0.2, 1.0e-6
    assert m["accuracy"] == 0.75
    assert meta.run == :ga and meta.hyperparams == %{mutation: 0.1}
    assert meta.diversity > 0

    assert_received {:event, _, %{type: :step, step: 3}}
    assert_received {:event, _, %{type: :epoch, epoch: 3, params: params}}
    assert Nx.to_list(params["dense_1"]["bias"]) == [16.0]
  end

  test "without a topology there is no :epoch; population and fitness must match" do
    Genetic.generation(0, Nx.tensor([1.0, 2.0]))
    assert_received {:event, _, %{type: :generation, diversity: nil}}
    refute_received {:event, _, %{type: :epoch}}

    assert_raise ArgumentError, ~r/3 individuals/, fn ->
      Genetic.generation(0, [1.0, 2.0], population: Nx.iota({3, 4}))
    end
  end

  test "a layer without a bias has none, and predict still matches Axon" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh, use_bias: false)
      |> Axon.dense(1, activation: :sigmoid)

    assert Genetic.size(model) == 2 * 4 + 4 * 1 + 1
    params = Genetic.to_params(Nx.iota({13}, type: :f32), model)
    assert Map.keys(params["dense_0"]) == ["kernel"]
    assert Nx.to_list(params["dense_1"]["bias"]) == [12.0]

    {pop, _} = Nx.Random.normal(Nx.Random.key(4), shape: {3, 13})
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [-0.9, 0.8]])
    out = Genetic.predict(pop, model, x)
    {_, predict} = Axon.build(model, seed: 0)

    for i <- 0..2 do
      axon = predict.(Axon.ModelState.new(Genetic.to_params(pop[i], model)), x)
      assert Nx.to_number(Nx.reduce_max(Nx.abs(Nx.subtract(axon, out[i])))) < 1.0e-6
    end

    map = model |> Topology.from() |> Tycho.Architecture.from_topology()

    assert Enum.map(map.nodes, &{&1.name, Enum.map(&1.params, fn p -> p.name end), &1.size}) ==
             [{"x", [], 0}, {"dense_0", ["kernel"], 8}, {"dense_1", ["bias", "kernel"], 5}]

    assert map.size == 13
  end

  test "predict takes lists and says what shape it wants" do
    pop = Nx.to_list(Nx.broadcast(0.5, {2, 17}))
    assert Nx.shape(Genetic.predict(pop, model(), [[0.1, 0.2]])) == {2, 1, 1}

    assert_raise ArgumentError, ~r/\{individuals, genes\}/, fn ->
      Genetic.predict(Nx.broadcast(0.5, {17}), model(), Nx.tensor([[0.1, 0.2]]))
    end

    assert_raise ArgumentError, ~r/x must be \{samples, 2\}/, fn ->
      Genetic.predict(pop, model(), Nx.tensor([0.1, 0.2]))
    end

    assert_raise ArgumentError, ~r/x must be \{samples, 2\}/, fn ->
      Genetic.predict(pop, model(), Nx.tensor([[0.1, 0.2, 0.3]]))
    end
  end

  test "generation refuses what it cannot show, before emitting anything" do
    pop = Nx.broadcast(0.0, {2, 17})

    assert_raise ArgumentError, ~r/individual 1 is :nan/, fn ->
      Genetic.generation(0, Nx.tensor([1.0, :nan]))
    end

    assert_raise ArgumentError, ~r/individual 0 is :infinity/, fn ->
      Genetic.generation(0, [Nx.Constants.infinity() |> Nx.to_number(), 1.0])
    end

    assert_raise ArgumentError, ~r/:populaton/, fn ->
      Genetic.generation(0, [1.0, 2.0], populaton: pop)
    end

    assert_raise ArgumentError, ~r/empty/, fn -> Genetic.generation(0, []) end
    assert_raise ArgumentError, ~r/must be an integer/, fn -> Genetic.generation(1.0, [1.0]) end

    assert_raise ArgumentError, ~r/\{individuals, genes\}/, fn ->
      Genetic.generation(0, [1.0, 2.0], population: Nx.iota({2}))
    end

    assert_raise ArgumentError, fn ->
      Genetic.generation(0, [1.0, 2.0], best: Nx.iota({5}), topology: model())
    end

    refute_received {:event, _, _}

    # A list population works as a tensor does.
    Genetic.generation(0, [1, 2], population: Nx.to_list(pop), topology: model())
    assert_received {:event, _, %{type: :generation, diversity: +0.0}}
    assert_received {:event, _, %{type: :epoch, params: %{"dense_0" => _}}}
  end

  test "an evolution starts again when its numbering does" do
    for g <- [0, 1, 2, 0, 1, 5, 3], do: Genetic.generation(g, [1.0], run: "evo")
    Genetic.generation(4, [1.0], run: "other")

    starts =
      for {:event, _, %{type: :start} = meta} <- flush(), do: {meta.run, meta.epoch}

    assert starts == [{"evo", 0}, {"evo", 0}, {"evo", 3}, {"other", 4}]
  end

  defp flush(acc \\ []) do
    receive do
      {:event, _, _} = e -> flush([e | acc])
    after
      0 -> Enum.reverse(acc)
    end
  end
end
