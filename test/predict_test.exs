defmodule Tycho.PredictTest do
  use ExUnit.Case, async: true
  alias Tycho.Predict

  test "a topology's sigmoid output becomes two probabilities" do
    topo = Tycho.Topology.new(2, [{1, :sigmoid}])
    params = %{"dense_0" => %{"kernel" => Nx.tensor([[1.0], [-1.0]]), "bias" => Nx.tensor([0.0])}}
    probs = Predict.build(topo).(params, Nx.tensor([[1.0, 0.0], [0.0, 1.0]]))

    assert Nx.shape(probs) == {2, 2}
    [[a, b], [c, d]] = Nx.to_list(probs)
    assert_in_delta b, 0.7311, 1.0e-3
    assert_in_delta a + b, 1.0, 1.0e-6
    assert_in_delta c, 0.7311, 1.0e-3
    assert_in_delta c + d, 1.0, 1.0e-6
  end

  test "a score is told from a logit only when nothing says what the model gives" do
    score = Nx.tensor(for i <- 1..10, do: [i / 5])
    assert Predict.score?(score)
    refute Predict.score?(score, :logits)
    refute Predict.score?(Nx.divide(score, 2))
    refute Predict.score?(Nx.subtract(score, 0.3))
    refute Predict.score?(Nx.concatenate([score, score], axis: 1))
    assert Predict.score?(Nx.concatenate([score, Nx.tensor([[:nan]])]))
    # The logits of a few rows are all above 0 by chance.
    refute Predict.score?(score[0..8])

    # A widget reads the model at each epoch, and it is said once.
    predict = Predict.build(fn _params, x -> x end)
    log = ExUnit.CaptureLog.capture_log(fn -> for _ <- 1..3, do: predict.(%{}, score) end)
    assert [_, _] = String.split(log, "Tycho: These look like scores")

    # Nothing but the probabilities is needed when there are no logits.
    assert Predict.order(Nx.tensor([[0.2], [0.9]])) == nil
    assert Predict.order(Nx.tensor([[0.2, 0.8]])) == nil
    assert Predict.order(Nx.tensor([[20.0, 60.0], [1.0, 0.0]])) == [40.0, -1.0]
    assert Predict.order(Nx.tensor([[0.2], [0.9]]), :logits) |> length() == 2
  end

  test "linear scores get a softmax, probabilities stay as they are" do
    scores = Nx.tensor([[1.0, 2.0, 3.0]])

    assert scores |> Predict.probabilities() |> Nx.sum() |> Nx.to_number() |> Float.round(5) ==
             1.0

    probs = Nx.tensor([[0.2, 0.3, 0.5]])
    assert Predict.probabilities(probs) == probs
    # a single score from a linear output is a logit, even inside [0, 1]
    assert [[_, p]] = Predict.probabilities(Nx.tensor([[0.0]]), :logits) |> Nx.to_list()
    assert_in_delta p, 0.5, 1.0e-6
    assert [[_, p]] = Predict.probabilities(Nx.tensor([[3.0]])) |> Nx.to_list()
    assert_in_delta p, 0.9526, 1.0e-3
    assert [[_, p]] = Predict.probabilities(Nx.tensor([[0.5]]), :probs) |> Nx.to_list()
    assert_in_delta p, 0.5, 1.0e-6
  end

  test "works with a convolutional Axon model and checks the input shape" do
    model =
      Axon.input("img", shape: {nil, 6, 6, 1})
      |> Axon.conv(2, kernel_size: 3, activation: :relu)
      |> Axon.flatten()
      |> Axon.dropout(rate: 0.5)
      |> Axon.dense(3, activation: :softmax)

    {init, _} = Axon.build(model, seed: 0)
    params = init.(Nx.template({1, 6, 6, 1}, :f32), Axon.ModelState.empty()).data
    x = Nx.iota({5, 6, 6, 1}, type: :f32) |> Nx.divide(180)

    probs = Predict.build(model).(params, x)
    assert Nx.shape(probs) == {5, 3}
    # inference mode: no dropout, the same input gives the same output
    assert probs == Predict.build(model).(params, x)

    assert Predict.check_input!(model, x) == :ok
    assert_raise ArgumentError, ~r/shape/, fn -> Predict.check_input!(model, Nx.iota({2, 36})) end
  end

  defmodule Noted do
    @moduledoc false
    # The evaluator, telling the process that it was asked.
    @behaviour Nx.Defn.Compiler
    alias Nx.Defn.Evaluator

    @impl true
    defdelegate __partitions_options__(opts), to: Evaluator
    @impl true
    defdelegate __to_backend__(opts), to: Evaluator
    @impl true
    defdelegate __shard_jit__(key, mesh, vars, fun, args, opts), to: Evaluator

    @impl true
    def __jit__(key, vars, fun, args, opts) do
      send(self(), :compiled)
      Evaluator.__jit__(key, vars, fun, args, opts)
    end

    @impl true
    def __compile__(key, vars, fun, opts) do
      send(self(), :compiled)
      Evaluator.__compile__(key, vars, fun, opts)
    end
  end

  test "with a compiler, a chain of dense layers is compiled, wherever its rows are" do
    model =
      Axon.input("x", shape: {nil, 3})
      |> Axon.dense(4, activation: :relu)
      |> Axon.dense(2, activation: :softmax)

    {init, _} = Axon.build(model)
    params = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty()).data
    x = Nx.iota({5, 3}, type: :f32, backend: Nx.BinaryBackend)
    predict = Tycho.Predict.build(model)

    plain = predict.(params, x)
    refute_received :compiled

    before = Nx.Defn.default_options(compiler: Noted)
    on_exit(fn -> Nx.Defn.default_options(before) end)
    compiled = predict.(params, x)
    assert_received :compiled
    assert Nx.to_number(Nx.all_close(plain, compiled, atol: 1.0e-6)) == 1
  end

  test "the confusion snapshot rounds probabilities and picks the class" do
    probs = Nx.tensor([[0.12345, 0.87655], [0.9, 0.1], [:nan, :nan]])
    snap = Tycho.Kino.Confusion.snapshot(3, probs, [1, 1, 0])
    assert %{epoch: 3, k: 2, pred: [1, 0, nil]} = snap
    assert snap.probs == [[0.123, 0.877], [0.9, 0.1], nil]
  end

  test "of many classes, the confusion snapshot has the highest and that of the label" do
    row = for i <- 0..19, do: if(i in [4, 11, 17], do: 0.2 + i / 100, else: 0.01)
    snap = Tycho.Kino.Confusion.snapshot(0, Nx.tensor([row, row]), [11, 2])
    assert snap.pred == [17, 17]
    highest = [[17, 0.37], [11, 0.31], [4, 0.24]]
    assert snap.probs == [highest, highest ++ [[2, 0.01]]]
  end

  test "History thins the older half and keeps the first snapshot" do
    h = Enum.reduce(1..10, [], &Tycho.History.push(&2, &1, 8))
    chrono = Enum.reverse(h)
    assert hd(chrono) == 1
    assert List.last(chrono) == 10
    assert length(chrono) <= 8
    assert chrono == Enum.sort(chrono)
  end

  test "a number or a class: what the model gives decides when the targets do not" do
    one = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    five = Axon.input("x", shape: {nil, 2}) |> Axon.dense(5, activation: :softmax)
    x = Nx.iota({5, 2}, type: :f32)
    stars = Nx.tensor([[1.0], [5.0], [3.0], [4.0], [2.0]])

    assert Tycho.Predict.outputs(one, x) == 1 and Tycho.Predict.outputs(five, x) == 5
    assert Tycho.Predict.outputs(fn _, x -> x end, x) == nil
    assert Tycho.Predict.outputs(Tycho.Topology.new(2, [{3, :softmax}]), x) == 3

    assert Tycho.Predict.number?(one, x, stars)
    refute Tycho.Predict.number?(one, x, Nx.tensor([0, 1, 1, 0, 1]))
    refute Tycho.Predict.number?(five, x, Nx.tensor([0, 1, 4, 0, 1]))
    assert Tycho.Predict.number?(one, x)
    refute Tycho.Predict.number?(Axon.sigmoid(one), x)

    # Slices reads them as numbers; what needs classes says so at once.
    t = Tycho.Slices.track(one, x, stars, id: :stars)
    assert Tycho.Slices.result(t).task == :regression
    Tycho.Slices.stop(t)
    t = Tycho.Slices.track(five, x, Nx.tensor([0, 1, 4, 0, 1]), id: :stars)
    assert Tycho.Slices.result(t).task == :classification
    Tycho.Slices.stop(t)

    for new <- [&Tycho.Kino.Confusion.new/3, &Tycho.Kino.Examples.new/3, &Tycho.Examples.track/3] do
      assert_raise ArgumentError, ~r/a number to predict and not a class.*Regression/s, fn ->
        new.(one, x, stars)
      end
    end

    assert_raise ArgumentError, ~r/a label is 5, but the model gives 5 class/, fn ->
      Tycho.Kino.Calibration.new(five, x, Nx.tensor([0, 1, 5, 0, 1]))
    end
  end
end
