defmodule Tycho.Kino.DecisionTest do
  # The widgets listen to any training, so to those of the other tests.
  use ExUnit.Case, async: false
  alias Tycho.Kino.Decision

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "binary with {n, 1} labels receives epoch events" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({10, 2}, type: :f32)
    y = Nx.iota({10, 1}) |> Nx.remainder(2)
    w = Decision.new(model, x, y, id: :test_decision, classes: ["no", "yes"])

    Tycho.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(w.pid)
    Tycho.stop(:test_decision)
  end

  test "several classes with one-hot and three inputs" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Decision.new(model, x, y, id: :test_decision_multi, axes: {0, 2})
    assert Process.alive?(w.pid)
    Tycho.stop(:test_decision_multi)
  end

  test "validates the shape of x and the axes" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    y = Nx.tensor([0, 1])

    assert_raise ArgumentError, ~r/shape/, fn ->
      Decision.new(model, Nx.iota({2, 3}), y, id: :t)
    end

    assert_raise ArgumentError, ~r/:axes/, fn ->
      Decision.new(model, Nx.iota({2, 2}), y, id: :t, axes: {0, 2})
    end

    one = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 inputs/, fn ->
      Decision.new(one, Nx.iota({2, 1}), y, id: :t)
    end
  end

  defp line, do: Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

  # Says class 1 where the first input is above 0.
  defp right_side(by \\ 1.0),
    do: %{"dense_0" => %{"kernel" => Nx.tensor([[by], [0.0]]), "bias" => Nx.tensor([0.0])}}

  defp epoch(run, epoch, params) do
    Tycho.emit(%{}, %{type: :epoch, run: run, epoch: epoch, params: params})
    Process.sleep(20)
  end

  defp state(widget), do: :sys.get_state(widget.pid).ctx.assigns
  defp epochs(widget), do: widget |> state() |> Map.fetch!(:history) |> Enum.map(& &1.epoch)

  defp new(opts, model \\ line(), y \\ [0, 0, 1, 1]) do
    x = Nx.tensor([[-1.0, 0.0], [-2.0, 1.0], [1.0, 0.5], [2.0, -1.0]])
    Decision.new(model, x, Nx.tensor(y), opts)
  end

  test "follows one training, and says which it leaves out" do
    w = new(id: :decision_two)
    epoch("a", 0, right_side())
    Task.await(Task.async(fn -> for e <- 0..1, do: epoch("b", e, right_side(-1.0)) end))
    epoch("a", 1, right_side(2.0))

    assert for(s <- state(w).history, l <- s.layers, do: hd(hd(l.kernel))) == [2.0, 1.0]
    assert state(w).left =~ "b trains at the same time as a"
    Tycho.stop(:decision_two)
  end

  test "a resumed training keeps the epochs it had until there, a new one keeps none" do
    w = new(id: :decision_again)
    for e <- 0..4, do: epoch("a", e, right_side())
    Tycho.emit(%{}, %{type: :start, run: "a", epoch: 3})
    epoch("a", 3, right_side(2.0))
    assert epochs(w) == [3, 2, 1, 0]

    Tycho.emit(%{}, %{type: :start, run: "a"})
    Process.sleep(20)
    assert epochs(w) == []
    Tycho.stop(:decision_again)
  end

  test "says why there is nothing to draw" do
    w = new(id: :decision_nothing)
    epoch("a", 0, nil)
    assert state(w).nothing =~ "sends no weights"
    epoch("a", 1, %{"other" => right_side()["dense_0"]})
    assert state(w).nothing =~ "it has no layer dense_0"
    epoch("a", 2, %{"dense_0" => dense(2, 5)})
    assert state(w).nothing =~ "its dense_0 has a"
    assert epochs(w) == []
    epoch("a", 3, right_side())
    assert state(w).nothing == nil
    assert epochs(w) == [3]
    Tycho.stop(:decision_nothing)
  end

  test "a row with a NaN among its inputs is left out, and counted" do
    x = Nx.tensor([[:nan, 0.0], [-2.0, 1.0], [1.0, :infinity], [2.0, -1.0]])
    w = Decision.new(line(), x, Nx.tensor([0, 1, 0, 1]), id: :decision_nan)

    assert %{samples: [[-2.0, 1.0], [2.0, -1.0]], labels: [1, 1], rows: 4, lost: 2} =
             state(w).client

    assert_raise ArgumentError, ~r/NaN or an infinite in every row/, fn ->
      Decision.new(line(), Nx.tensor([[:nan, 0.0]]), Nx.tensor([0]), id: :decision_nan)
    end

    Tycho.stop(:decision_nan)
  end

  test "names, labels and options that do not fit the model are refused" do
    three = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)

    for {message, opts} <- [
          {~r/classes: has 1 name,/, [classes: ["yes"]]},
          {~r/classes: has 3 names/, [classes: ~w(a b c)]},
          {~r/features: has 3 names, x 2 inputs/, [features: ~w(a b c)]},
          {~r/:axes must be/, [axes: [0, 1]]},
          {~r/:axes must be/, [axes: {0, 0}]},
          {~r/:resolution must be/, [resolution: 5]},
          {~r/:resolution must be/, [resolution: 50.5]}
        ] do
      assert_raise ArgumentError, message, fn -> new([id: :decision_refused] ++ opts) end
    end

    assert_raise ArgumentError, ~r/classes: has 2 names, the model 3/, fn ->
      new([id: :decision_refused, classes: ~w(a b)], three)
    end

    assert_raise ArgumentError, ~r/a label is 7/, fn ->
      new([id: :decision_refused], three, [0, 1, 2, 7])
    end

    assert_raise ArgumentError, ~r/each of 3 classes, the model 2/, fn ->
      new([id: :decision_refused], line(), [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]])
    end
  end
end
