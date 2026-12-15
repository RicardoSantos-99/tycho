defmodule Tycho.TopologyTest do
  use ExUnit.Case, async: true
  alias Tycho.Topology

  test "reads dense layers, units and activations, skipping dropout" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(6, activation: :tanh)
      |> Axon.dropout(rate: 0.1)
      |> Axon.dense(4)
      |> Axon.relu()
      |> Axon.dense(3, activation: :softmax)

    assert Topology.from_axon(model) == %{
             input: %{name: "x", units: 2},
             layers: [
               %{name: "dense_0", units: 6, activation: "tanh"},
               %{name: "dense_1", units: 4, activation: "relu"},
               %{name: "dense_2", units: 3, activation: "softmax"}
             ]
           }
  end

  test "names match Axon's parameters" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(5, activation: :relu) |> Axon.dense(1)
    {init, _} = Axon.build(model, seed: 0)
    params = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty()).data

    names = Enum.map(Topology.from_axon(model).layers, & &1.name)
    assert Enum.sort(names) == Enum.sort(Map.keys(params))
  end

  test "user-given names" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, name: "output")
    assert [%{name: "output"}] = Topology.from_axon(model).layers
  end

  test "new/3 builds a topology without Axon" do
    assert Topology.new(2, [{3, :tanh}, {1, :sigmoid}], input_name: "in") == %{
             input: %{name: "in", units: 2},
             layers: [
               %{name: "dense_0", units: 3, activation: "tanh"},
               %{name: "dense_1", units: 1, activation: "sigmoid"}
             ]
           }

    assert_raise ArgumentError, ~r/at least one layer/, fn -> Topology.new(2, []) end
  end

  test "rejects unsupported layers" do
    model = Axon.input("x", shape: {nil, 4}) |> Axon.layer_norm() |> Axon.dense(1)
    assert_raise ArgumentError, ~r/is not supported yet/, fn -> Topology.from_axon(model) end
  end

  test "an activation keeps its options" do
    input = Axon.input("x", shape: {nil, 2})

    for {name, opts} <- [leaky_relu: [alpha: 0.3], celu: [alpha: 2.0], elu: [alpha: 0.5]] do
      model = input |> Axon.dense(3) |> Axon.activation(name, opts) |> Axon.dense(1)
      topology = Topology.from_axon(model)
      assert [%{options: options}, last] = topology.layers
      assert options == Map.new(opts)
      refute Map.has_key?(last, :options)

      {init, _} = Axon.build(model, seed: 3)
      state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
      x = Nx.tensor([[-1.0, 2.0], [0.5, -3.0]])
      out = topology |> Topology.forward(state.data, x) |> List.last()
      assert_all_close(out, Axon.predict(model, state, x))
    end
  end

  test "a softmax over the samples is not a chain" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3) |> Axon.softmax(axis: 0)
    assert_raise ArgumentError, ~r/axis 0 is not supported/, fn -> Topology.from_axon(model) end
    assert Topology.try_from(model) == :error
  end

  defp assert_all_close(a, b),
    do: assert(Nx.to_number(Nx.all_close(a, b, atol: 1.0e-6)) == 1)

  test "rejects networks that are not a chain" do
    x = Axon.input("x", shape: {nil, 2})
    model = Axon.add(Axon.dense(x, 3), Axon.dense(x, 3))
    assert_raise ArgumentError, ~r/chained/, fn -> Topology.from_axon(model) end
  end
end
