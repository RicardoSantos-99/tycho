defmodule Tycho.TargetsTest do
  # A y with several columns is one class per row only when its rows are one-hot.
  use ExUnit.Case, async: true

  alias Tycho.{Calibration, Data, Embeddings, Examples, Slices}

  @labels Nx.tensor([[1, 1, 0], [0, 1, 0], [0, 0, 0], [1, 1, 1]])
  @numbers Nx.tensor([[0.5, -2.0, 100.0], [3.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.5, 2.0, 3.0]])

  test "what the columns of y are" do
    for {y, is} <- [
          {Nx.tensor([2, 0, 1]), :column},
          {Nx.tensor([[2.5], [0.1]]), :column},
          {Nx.tensor([[0, 1, 0], [1, 0, 0]]), :classes},
          {Nx.tensor([[[0, 1, 0]], [[1, 0, 0]]]), :classes},
          # Smoothed labels, the shares another model gives, and -1 for "not".
          {Nx.tensor([[0.05, 0.9, 0.05], [0.9, 0.05, 0.05]]), :classes},
          {Nx.tensor([[-1, 1], [1, -1]]), :classes},
          {@labels, :columns},
          {@numbers, :columns},
          {Nx.tensor([[0.0, 1.0], [:nan, 0.0]]), :columns}
        ],
        do: assert({y, Tycho.Args.targets(y)} == {y, is})
  end

  test "no class is made up from several labels or several numbers" do
    assert Examples.labels!(Nx.tensor([[[0, 1, 0]], [[1, 0, 0]]])) == [1, 0]
    assert Examples.labels!(Nx.tensor([[-1, 1], [1, -1]])) == [1, 0]

    for y <- [@labels, @numbers] do
      assert_raise ArgumentError,
                   ~r/Tycho.Calibration needs one class per row, and y has 3 col/,
                   fn ->
                     Calibration.observe(Nx.broadcast(0.5, {4, 3}), y)
                   end
    end

    assert Embeddings.labels(@labels) == {:values, [1.0, 0.0, 0.0, 1.0]}
    assert Embeddings.labels(@numbers) == {:values, [0.5, 3.0, 0.0, 1.5]}
  end

  test "the data check looks at x, and says that y was not checked" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})

    y = Nx.add(x, 1)
    r = Data.check(x[0..39], y[0..39], test: {x[40..59], y[40..59]})
    assert r.outputs == 3 and r.classes == nil and r.labels == nil
    assert [%{id: "several_outputs", level: "info", detail: detail}] = r.findings
    assert detail =~ "y has 3 columns of numbers that are neither one-hot nor labels"

    # An autoencoder's targets are its input: nothing is left unchecked, and no column to give.
    r = Data.check(x[0..39], x[0..39], test: {x[40..59], x[40..59]})
    assert r.outputs == :input and r.classes == nil and r.labels == nil and r.findings == []

    # Rows without a number are told all the same.
    y = Nx.indexed_put(x, Nx.tensor([[4, 1], [4, 2], [9, 0]]), Nx.tensor([:nan, :nan, :infinity]))
    r = Data.check(x, y)
    assert r.unlabeled.train == 2 and "target_nan" in Enum.map(r.findings, & &1.id)

    assert Data.check(x, x[[.., 0]]).outputs == nil
    assert Data.check(x).outputs == nil
  end

  test "the slices measure one output, and say which" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})
    off = Nx.add(x, Nx.tensor([1.0, 2.0, 3.0]))

    assert %{task: :regression, metric: "mean absolute error (output 0 of 3)", error: one} =
             Slices.find(off, x, x)

    assert %{metric: "mean absolute error (output 2 of 3)", error: three} =
             Slices.find(off, x, x, output: 2)

    # So does the finding, which the diagnosis shows without the metric.
    worse = Nx.add(x, Nx.reshape(Nx.greater_equal(Nx.iota({60}), 40), {60, 1}))
    half = {"half", for(i <- 0..59, do: if(i < 40, do: "a", else: "b"))}

    assert %{findings: [%{id: "served_worst", detail: detail} | _]} =
             Slices.find(worse, x, x, by: half)

    assert detail =~ "overall (output 0 of 3)."

    assert_in_delta one, 1.0, 1.0e-5
    assert_in_delta three, 3.0, 1.0e-5
    assert Slices.find(off[[.., 0]], x[[.., 0]], x).metric == "mean absolute error"
  end

  test "columns are read as classes, labels or numbers by all of their rows, in every type" do
    one = Nx.tensor(for i <- 0..699, do: for(j <- 0..2, do: if(rem(i, 3) == j, do: 1, else: 0)))
    # Only a row near the end tells what they are.
    with_last = &Nx.concatenate([one, Nx.tensor([&1])])

    for type <- [:u8, :s32, :s64, :bf16, :f16, :f32, :f64] do
      assert Tycho.Args.targets(Nx.as_type(one, type)) == :classes
      labels = Nx.as_type(with_last.([1, 0, 1]), type)
      assert {type, Tycho.Args.targets(labels)} == {type, :columns}
      assert {type, Tycho.Args.labels?(labels)} == {type, true}
      refute Tycho.Args.labels?(Nx.as_type(with_last.([1, 0, 2]), type))
    end

    refute Tycho.Args.labels?(with_last.([1.0, 1.0, :nan]))
    refute Tycho.Args.labels?(with_last.([1.0, 1.0, 0.5]))
  end

  test "several labels are not measured as numbers without a word" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})
    y = Nx.greater(x, 0)
    p = Nx.multiply(y, 0.8)

    for y <- [y, Nx.as_type(y, :f32)] do
      assert Tycho.Args.labels?(y)

      assert_raise ArgumentError, ~r/Tycho.Slices.*one class per row.*one label at a time/s, fn ->
        Slices.find(p, y, x)
      end

      assert_raise ArgumentError,
                   ~r/several labels a row.*y\[\[\.\., 1\]\].*task: :regression/,
                   fn ->
                     Slices.find(p, y, x, output: 1)
                   end

      assert %{metric: "mean absolute error (output 1 of 3)"} =
               Slices.find(p, y, x, output: 1, task: :regression)

      assert %{task: :regression} = Slices.find(p, y, x, task: :regression)
    end

    for y <- [@numbers, y[[.., 0]], Nx.tensor([[0, 1], [1, 0]]), Nx.tensor([[2, 1], [0, 0]])],
        do: refute(Tycho.Args.labels?(y))

    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :sigmoid)

    assert_raise ArgumentError, ~r/one label at a time/, fn ->
      Tycho.Kino.Embeddings.new(model, x, y, classes: ["a", "b", "c"])
    end
  end

  test "targets of 0 and 1 are said to look like labels" do
    y = Nx.tensor(for i <- 0..299, do: [rem(div(i, 3), 2), rem(div(i, 7), 2)])
    p = Nx.add(0.1, Nx.multiply(y, 0.6))
    ids = fn found -> Enum.map(found.findings, & &1.id) end

    for found <- [Tycho.Regression.find(p, y), Tycho.Regression.find(p[[.., 0]], y[[.., 0]])] do
      assert "yes_or_no" in ids.(found)
      assert ids.(found) -- ~w(yes_or_no bias one_output holds_back goes_too_far) == []
    end

    assert "yes_or_no" in ids.(Tycho.Forecast.find(p, y))
    refute "yes_or_no" in ids.(Tycho.Forecast.find(p, Nx.multiply(y, 3)))
    refute "yes_or_no" in ids.(Tycho.Regression.find(p, Nx.multiply(y, 3)))
  end

  test "one label at a time, as the error says" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 3})
    y = Nx.greater(x, 0)

    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :sigmoid)
    one = Axon.nx(model, & &1[[.., 1..1]])
    state = model |> Axon.build() |> elem(0) |> then(& &1.(x, Axon.ModelState.empty()))

    observed = Calibration.observe(Axon.predict(one, state, x), y[[.., 1]])
    assert observed.n == 60
  end

  test "of several numbers a row, attribution and embeddings say which they show" do
    x = Nx.iota({20, 4}, type: :f32) |> Nx.divide(80)
    y = Nx.multiply(x[[.., 0..0]], Nx.tensor([[1.0, 20.0, 300.0]]))
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(5, name: "h") |> Axon.dense(3)
    payload = fn widget -> Kino.Test.connect(widget) end

    first = Tycho.Kino.Attribution.new(model, x, y: y, id: :several_attribution) |> payload.()
    assert %{number: true, of: %{index: 0, of: 3}, labels: labels} = first
    assert Enum.all?(labels, &(&1 <= 1))

    last = Tycho.Kino.Attribution.new(model, x, y: y, output: 2, id: :several_attribution)
    assert %{of: %{index: 2, of: 3}, labels: labels} = payload.(last)
    assert Enum.max(labels) > 100

    # Without targets nothing tells them from classes, unless it is said.
    assert %{number: false} =
             Tycho.Kino.Attribution.new(model, x, id: :several_attribution) |> payload.()

    assert %{number: true, of: %{index: 0}} =
             Tycho.Kino.Attribution.new(model, x, task: :regression, id: :several_attribution)
             |> payload.()

    # Several labels are not numbers: refused as before.
    many = Nx.tensor(for i <- 0..19, do: [1, rem(i, 2), 1])

    assert_raise ArgumentError, ~r/one class per row/, fn ->
      Tycho.Kino.Attribution.new(model, x, y: many)
    end

    colored = Tycho.Kino.Embeddings.new(model, x, y, id: :several_embeddings) |> payload.()
    assert %{kind: :values, first_of: 3} = colored.labels
    alone = Tycho.Kino.Embeddings.new(model, x, y[[.., 1]], id: :several_embeddings)
    assert %{first_of: nil} = payload.(alone).labels

    for id <- [:several_attribution, :several_embeddings], do: Tycho.stop(id)
  end
end
