defmodule Tycho.Kino.ConfusionTest do
  # The widgets listen to any training, so to those of the other tests.
  use ExUnit.Case, async: false
  alias Tycho.Kino.Confusion

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "classes from indices, {n, 1} and one-hot; anything else is refused" do
    labels = &Tycho.Examples.labels!/1
    assert labels.(Nx.tensor([0, 2, 1])) == [0, 2, 1]
    assert labels.(Nx.tensor([[0.0], [1.0]])) == [0, 1]
    assert labels.(Nx.tensor([[0, 0, 1], [1, 0, 0], [0, 1, 0]])) == [2, 0, 1]
    assert labels.(Nx.iota({30})) == Enum.to_list(0..29)

    assert_raise ArgumentError, ~r/needs class labels.*0.5/, fn ->
      labels.(Nx.tensor([0.5, 1.0]))
    end

    assert_raise ArgumentError, ~r/needs class labels/, fn -> labels.(Nx.tensor([-1, 1])) end

    assert_raise ArgumentError, ~r/needs class labels.*:nan/, fn ->
      labels.(Nx.tensor([:nan, 1.0]))
    end
  end

  test "binary widget receives epoch events" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :relu)
      |> Axon.dense(1, activation: :sigmoid)

    x = Nx.iota({8, 2}, type: :f32)
    y = Nx.iota({8, 1}) |> Nx.remainder(2)
    w = Confusion.new(model, x, y, id: :test_confusion, classes: ["no", "yes"])

    Tycho.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(w.pid)
    Tycho.stop(:test_confusion)
  end

  test "several classes with one-hot" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)
    x = Nx.iota({6, 3}, type: :f32)
    y = Nx.equal(Nx.new_axis(Nx.tensor([0, 1, 2, 0, 1, 2]), 1), Nx.iota({1, 3}))
    w = Confusion.new(model, x, y, id: :test_confusion_multi, samples: 4)
    assert Process.alive?(w.pid)
    Tycho.stop(:test_confusion_multi)
  end

  test "validates the shape of x" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/shape/, fn ->
      Confusion.new(model, Nx.iota({2, 3}), Nx.tensor([0, 1]), id: :t)
    end
  end

  defp softmax(units \\ 2),
    do: Axon.input("x", shape: {nil, 2}) |> Axon.dense(units, activation: :softmax)

  # Says class 0 where the first input is below 0, and class 1 above.
  defp sides(by) do
    kernel = Nx.multiply(Nx.tensor([[-1.0, 1.0], [0.0, 0.0]]), Nx.tensor(by))
    %{"dense_0" => %{"kernel" => kernel, "bias" => Nx.tensor([0.0, 0.0])}}
  end

  defp epoch(run, epoch, params) do
    Tycho.emit(%{}, %{type: :epoch, run: run, epoch: epoch, params: params})
    Process.sleep(20)
  end

  defp payload(widget) do
    Process.sleep(80)
    {:ok, payload, _} = widget.module.handle_connect(:sys.get_state(widget.pid).ctx)
    payload
  end

  @x Nx.tensor([[-1.0, 0.0], [-2.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
  @y Nx.tensor([0, 1, 1, 1])

  describe "the training followed" do
    test "another at the same time is left out, and said" do
      widget = Confusion.new(softmax(), @x, @y, id: :confusion_two)
      epoch("confusion a", 0, sides(1.0))

      Task.await(Task.async(fn -> for e <- 0..3, do: epoch("confusion b", e, sides(-1.0)) end))

      epoch("confusion a", 1, sides(2.0))
      got = payload(widget)
      assert Enum.map(got.history, &{&1.epoch, &1.pred}) == [{0, [0, 0, 1, 1]}, {1, [0, 0, 1, 1]}]
      assert got.left =~ "confusion b"
      Tycho.stop(:confusion_two)
    end

    test "starts again from nothing, and goes on from its epoch" do
      widget = Confusion.new(softmax(), @x, @y, id: :confusion_again, run: "confusion again")
      start = &Tycho.emit(%{}, Map.merge(%{type: :start, run: "confusion again"}, &1))
      start.(%{})
      for e <- 0..2, do: epoch("confusion again", e, sides(1.0))
      start.(%{epoch: 2})
      epoch("confusion again", 2, sides(-1.0))
      got = payload(widget)
      assert Enum.map(got.history, & &1.epoch) == [0, 1, 2]
      assert List.last(got.history).pred == [1, 1, 0, 0]
      start.(%{})
      assert %{history: []} = payload(widget)
      Tycho.stop(:confusion_again)
    end

    test "says why there is no matrix" do
      widget = Confusion.new(softmax(), @x, @y, id: :confusion_none, run: "confusion none")
      epoch("confusion none", 0, nil)
      assert payload(widget).nothing =~ "sends no weights"

      epoch("confusion none", 1, %{"dense_0" => dense(5, 2)})
      got = payload(widget)
      assert got.error =~ "The weights of epoch 2 gave no prediction: "
      assert got.error =~ "Are these the weights of the model given here?"
      refute got.error =~ "\n"

      epoch("confusion none", 2, sides(:nan))
      assert payload(widget).error =~ "did the training diverge?"

      epoch("confusion none", 3, sides(1.0))
      assert %{error: nil, nothing: nil, history: [%{epoch: 3}]} = payload(widget)
      Tycho.stop(:confusion_none)
    end
  end

  test "a rare class that the sample misses is said, and an error read as a logit" do
    x = Nx.iota({5000, 1}, type: :f32)
    # 20 rows of the class, none of them among the 100 looked at.
    y = Nx.tensor(for i <- 0..4999, do: if(i in 10..29, do: 1, else: 0))
    fun = fn _params, x -> Nx.add(x, 0.5) end
    names = ~w(paid fraud)

    widget =
      Tycho.Kino.Confusion.new(fun, x, y, classes: names, samples: 100, id: :rare, run: "rare")

    assert payload(widget).opts.few ==
             "Among them there are none of the 20 fraud. samples: 5000 takes enough to tell."

    epoch("rare", 0, %{})
    assert %{history: [%{scores: said}]} = payload(widget)
    assert said =~ "One number a row, none below 0 and some above 1"
    assert said =~ "score / (score + 1)"

    # All of them, and logits: nothing to say.
    fun = fn _params, x -> Nx.subtract(x, 2500) end
    widget = Tycho.Kino.Confusion.new(fun, x, y, samples: 5000, id: :all, run: "all")
    epoch("all", 0, %{})
    assert %{opts: %{few: nil}, history: [%{scores: nil}]} = payload(widget)
    for id <- [:rare, :all], do: Tycho.stop(id)
  end

  test "a row the model gives NaN for is left out, and the others stay" do
    x = Nx.tensor([[-1.0, 0.0], [:nan, 0.0], [1.0, 0.0], [2.0, 0.0]])
    widget = Confusion.new(softmax(), x, @y, id: :confusion_nan, run: "confusion nan")
    epoch("confusion nan", 0, sides(1.0))

    assert %{error: nil, history: [%{pred: [0, nil, 1, 1], probs: [_, nil, _, _]}]} =
             payload(widget)

    Tycho.stop(:confusion_nan)
  end

  test "of many classes, and many rows, less goes to the page" do
    classes = 50
    x = Nx.iota({300, 2}, type: :f32)
    y = Nx.remainder(Nx.iota({300}), classes)
    fun = fn _params, x -> Nx.iota({Nx.axis_size(x, 0), classes}, type: :f32, axis: 1) end
    widget = Confusion.new(fun, x, y, id: :confusion_many, run: "confusion many")
    epoch("confusion many", 0, %{})
    assert [%{k: ^classes, probs: probs, max: max}] = payload(widget).history
    assert Enum.all?(probs, &(length(&1) in 3..4))
    assert max == 500
    Tycho.stop(:confusion_many)
  end

  test "the names are as many as what they name" do
    new = fn model, opts -> Confusion.new(model, @x, @y, [id: :confusion_names] ++ opts) end
    raises = &assert_raise(ArgumentError, &1, &2)
    sigmoid = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    raises.(~r/has 3 names, the model 2 classes/, fn -> new.(softmax(), classes: ~w(a b c)) end)
    raises.(~r/1 name, and a model with one output/, fn -> new.(sigmoid, classes: ["yes"]) end)
    raises.(~r/must be the list of their names/, fn -> new.(softmax(), classes: "ab") end)
    raises.(~r/has 1 name, x 2 inputs per row/, fn -> new.(softmax(), features: ["a"]) end)
    raises.(~r/image: must be/, fn -> new.(softmax(), image: "x") end)
    assert %{opts: %{classes: ["no", "1"]}} = payload(new.(sigmoid, classes: [:no, 1]))

    # One-hot for other classes than those of the model.
    hot = Nx.tensor([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]])

    raises.(~r/a column for each of 3 classes, the model 2/, fn ->
      Confusion.new(softmax(), @x, hot, id: :confusion_names)
    end)

    # What a function gives is known at the first epoch.
    fun = fn _params, x -> Nx.iota({Nx.axis_size(x, 0), 3}, type: :f32) end
    widget = new.(fun, classes: ~w(a b), run: "confusion names")
    epoch("confusion names", 0, %{})
    assert payload(widget).error =~ "classes: has 2 names, the model 3 classes"
    Tycho.stop(:confusion_names)
  end

  test "a series takes a name per feature, and says how many rows it has" do
    x = Nx.iota({10, 2, 2}, type: :f32)
    y = Nx.remainder(Nx.iota({10}), 2)
    fun = fn _params, x -> Nx.iota({Nx.axis_size(x, 0), 2}, type: :f32) end
    opts = [id: :confusion_series, features: ~w(temp wind), samples: 4, image: false]
    got = payload(Confusion.new(fun, x, y, opts))

    assert got.opts.inputs == [
             "temp (step 1)",
             "wind (step 1)",
             "temp (step 2)",
             "wind (step 2)"
           ]

    assert %{rows: 10, indices: [0, 3, 6, 9]} = got.opts
    Tycho.stop(:confusion_series)
  end
end
