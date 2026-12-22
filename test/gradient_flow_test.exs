defmodule Tycho.Kino.GradientFlowTest do
  use ExUnit.Case, async: false
  import Kino.Test

  alias Tycho.Linalg

  setup :configure_livebook_bridge

  defp layer(k), do: %{"kernel" => Nx.tensor(k, type: :f32), "bias" => Nx.tensor([0.0])}

  test "gradient norms and update ratios per layer, input side first" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_basic)
    data = connect(widget)
    assert data.rows == []

    p0 = %{"dense_1" => layer([[2.0]]), "dense_0" => layer([[1.0, 1.0]])}
    p1 = %{"dense_1" => layer([[2.0]]), "dense_0" => layer([[1.0, 2.0]])}
    grads = %{"dense_0" => layer([[3.0, 4.0]]), "dense_1" => layer([[1.0e-9]])}

    Tycho.emit(%{}, %{type: :start, params: p0})
    assert_broadcast_event(widget, "reset", %{rows: [], columns: []})

    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: p1, gradients: grads})
    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [column]})
    assert Enum.map(rows, & &1.name) == ["dense_0", "dense_1"]
    assert [g0, g1] = column.gradient
    assert_in_delta g0, 5.0, 1.0e-6
    assert_in_delta g1, 1.0e-9, 1.0e-12
    assert [u0, u1] = column.update
    assert_in_delta u0, 1.0 / :math.sqrt(5.0), 1.0e-6
    assert u1 == +0.0

    # Later epochs come one column at a time; without gradients that view is nil.
    Tycho.emit(%{}, %{type: :epoch, epoch: 2, params: p0})
    assert_broadcast_event(widget, "column", %{epoch: 2, gradient: nil, update: [u, +0.0]})
    assert_in_delta u, 1.0 / :math.sqrt(2.0), 1.0e-6

    assert %{columns: [_, _]} = connect(widget)
  end

  test "non-finite gradients are marked, and deep models are grouped into blocks" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_blocks)
    connect(widget)

    params =
      for i <- 0..19, into: %{} do
        {"block_#{div(i, 4)}_dense_#{i}", layer([[i + 1.0]])}
      end

    grads = Map.put(params, "block_0_dense_0", layer([[:nan]]))

    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: params, gradients: grads})
    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [column]})
    assert length(rows) < 20
    assert Enum.sum(Enum.map(rows, & &1.members)) == 20
    assert hd(column.gradient) == "nan"

    # The norm of a block combines its layers: √(Σ‖g‖²).
    names = params |> Tycho.Topology.kernel_layers() |> Enum.map(&elem(&1, 0))
    groups = Tycho.Blocks.group(names)
    assert Enum.map(groups, &elem(&1, 0)) == Enum.map(rows, & &1.name)

    for {{_, members}, g} <- Enum.zip(groups, column.gradient), is_number(g) do
      norms = Enum.map(members, &Linalg.norm(params[&1]["kernel"]))
      assert_in_delta g, norms |> Enum.map(&(&1 * &1)) |> Enum.sum() |> :math.sqrt(), 1.0e-4
    end
  end

  defp square(v), do: %{"kernel" => Nx.broadcast(Nx.tensor(v, type: :f32), {2, 2})}

  defp emit(type, run, epoch, fields \\ []) do
    meta = Map.merge(%{type: type, run: run, epoch: epoch}, Map.new(fields))
    Tycho.emit(%{}, Map.reject(meta, fn {_, v} -> v == nil end))
  end

  # What a page opened now would get, once `done?` says so.
  defp shown(widget, done?, tries \\ 100) do
    data = connect(widget)

    cond do
      done?.(data) -> data
      tries == 0 -> flunk("the widget still shows #{inspect(data)}")
      true -> Process.sleep(20) && shown(widget, done?, tries - 1)
    end
  end

  defp epochs(data), do: Enum.map(data.columns, & &1.epoch)

  # A training in a process of its own, as each is.
  defp train(run, epochs, weight) do
    Task.async(fn ->
      emit(:start, run, hd(Enum.to_list(epochs)), params: %{"a" => square(weight)})

      for e <- epochs do
        emit(:epoch, run, e, params: %{"a" => square(weight)}, gradients: %{"a" => square(1.0)})
      end
    end)
    |> Task.await()
  end

  test "the rows follow the model, branches and all, and what a recording knows of it" do
    input = Axon.input("x", shape: {nil, 4})
    wide = input |> Axon.dense(8, name: "wide") |> Axon.dense(4, name: "after_wide")
    narrow = Axon.dense(input, 2, name: "narrow")

    model =
      [wide, narrow]
      |> Axon.concatenate()
      |> Axon.dense(4, name: "both")
      |> Axon.dense(1, name: "answer")

    names = ~w(wide after_wide narrow both answer)
    params = Map.new(names, &{&1, square(1.0)})
    recorded = %{topology: nil, architecture: Tycho.Architecture.from_axon(model)}
    chain = Tycho.Topology.from(Axon.dense(Axon.dense(input, 3, name: "z"), 1, name: "a"))

    for {given, names} <- [{model, names}, {recorded, names}, {chain, ~w(z a)}] do
      widget = Tycho.Kino.GradientFlow.new(given, id: :flow_order)

      emit(:epoch, "r", 0,
        params: Map.take(params, names) |> Map.merge(Map.new(names, &{&1, square(1.0)}))
      )

      data = shown(widget, &(&1.rows != []))
      assert Enum.map(data.rows, & &1.name) == names
      refute data.by_name
    end
  end

  test "the layers whose gradient vanishes, as Tycho.Health counts them, and not the frozen" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_low)

    grads = %{
      "a" => square(1.0e-5),
      "b" => square(0.0),
      "c" => square(2.0e-3),
      "d" => square(10.0)
    }

    emit(:epoch, "r", 0, gradients: grads)
    data = shown(widget, &(&1.columns != []))
    assert [%{vanishing: [1, 1, 0, 0], gradient: [_, +0.0, _, 20.0], update: nil}] = data.columns

    emit(:epoch, "r", 1, gradients: grads, frozen: ["b"])
    data = shown(widget, &(length(&1.columns) == 2))
    assert %{vanishing: [1, 0, 0, 0]} = List.last(data.columns)
    assert Enum.map(data.rows, & &1.frozen) == [false, true, false, false]

    # Next to a gradient that is NaN, a zero says nothing.
    emit(:epoch, "r", 2, gradients: %{grads | "d" => square(:nan)})
    data = shown(widget, &(length(&1.columns) == 3))
    assert %{vanishing: [0, 0, 0, 0], gradient: [_, _, _, "nan"]} = List.last(data.columns)
  end

  test "in a block, how many of its layers have a vanishing gradient" do
    widget = Tycho.Kino.GradientFlow.new(group: &String.first/1, id: :flow_low_block)
    grads = %{"a1" => square(0.0), "a2" => square(1.0), "b1" => square(1.0)}
    emit(:epoch, "r", 0, gradients: grads)

    assert %{rows: [%{name: "a", members: 2}, %{name: "b"}], columns: [%{vanishing: [1, 0]}]} =
             shown(widget, &(&1.columns != []))
  end

  test "one training at a time, with or without a name, and one cut short lets go" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_two)
    me = self()

    # It starts, sends an epoch and never says it ended.
    pid =
      spawn(fn ->
        emit(:start, "a", 0, params: %{"a" => square(1.0)})
        emit(:epoch, "a", 0, params: %{"a" => square(1.0)})
        send(me, :going)
        Process.sleep(:infinity)
      end)

    assert_receive :going, 1000
    shown(widget, &(epochs(&1) == [0]))

    train("b", 0..2, 100.0)
    data = shown(widget, & &1.left)
    assert data.left =~ "b trains at the same time as a"
    assert epochs(data) == [0] and hd(data.columns).update == [+0.0]

    ref = Process.monitor(pid)
    Process.exit(pid, :kill)
    assert_receive {:DOWN, ^ref, _, _, _}
    train(nil, 0..1, 5.0)
    assert %{left: nil} = shown(widget, &(epochs(&1) == [0, 1]))
    train("c", 0..2, 5.0)
    shown(widget, &(epochs(&1) == [0, 1, 2]))
  end

  test "a training that goes on from a checkpoint keeps the epochs it had until there" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_on)
    train("r", 0..4, 1.0)
    shown(widget, &(length(&1.columns) == 5))
    train("r", 3..6, 2.0)
    data = shown(widget, &(List.last(epochs(&1)) == 6))
    assert epochs(data) == Enum.to_list(0..6)
    # The change of its first epoch is since the weights it went on from.
    assert Enum.at(data.columns, 3).update == [+0.0]
  end

  test "layers measured where the training runs, in Python" do
    layers = fn values ->
      for {name, g, w, u} <- values, do: %{name: name, gradient: g, weight: w, update: u}
    end

    widget = Tycho.Kino.GradientFlow.new(id: :flow_measured)

    emit(:epoch, "py", 0,
      layers: layers.([{"z", 1.0, 2.0, 0.5}, {"b", 1.0e-6, 1.0, 0.1}, {"a", nil, 1.0, 0.0}]),
      frozen: ["a"],
      language: "python"
    )

    data = shown(widget, &(&1.columns != []))
    # In the order they came, which is that of the model.
    assert Enum.map(data.rows, &{&1.name, &1.frozen}) == [{"z", false}, {"b", false}, {"a", true}]
    refute data.by_name
    assert data.measured

    assert [%{gradient: [1.0, 1.0e-6, nil], update: [0.5, 0.1, +0.0], vanishing: [0, 1, 0]}] =
             data.columns

    emit(:epoch, "py", 1, layers: layers.([{"z", :nan, :nan, :nan}, {"b", 1.0, 1.0, nil}]))
    data = shown(widget, &match?([_, _], &1.columns))
    assert %{gradient: ["nan" | _], update: ["nan", nil | _]} = List.last(data.columns)
    emit(:done, "py", 1)

    # Without them, how to have them; and one of Axon after it is drawn as before.
    emit(:epoch, "bare", 0, language: "python")
    assert shown(widget, & &1.nothing).nothing =~ "model=model"
    emit(:done, "bare", 0)
    emit(:epoch, "ax", 0, params: %{"a" => square(1.0)})
    refute shown(widget, &(length(&1.columns) == 1)).measured

    # A block has the norms of its layers combined, and their change over their size.
    widget = Tycho.Kino.GradientFlow.new(group: fn _ -> "all" end, id: :flow_measured_block)
    emit(:epoch, "py", 0, layers: layers.([{"a", 3.0, 3.0, 1.0}, {"b", 4.0, 4.0, 0.0}]))
    assert [%{gradient: [5.0], update: [u]}] = shown(widget, &(&1.columns != [])).columns
    assert_in_delta u, 3 / 5, 1.0e-9
  end

  test "with nothing to draw, it says why, to a page opened later too" do
    widget = Tycho.Kino.GradientFlow.new(id: :flow_nothing)
    emit(:epoch, "r", 0)
    assert shown(widget, & &1.nothing).nothing =~ "sends no weights and no gradients"
    emit(:done, "r", 0)
    emit(:epoch, "tuple", 0, params: {Nx.tensor([1.0])})
    assert shown(widget, &(&1.nothing =~ "kernel")).rows == []
    emit(:done, "tuple", 0)
    emit(:epoch, "map", 0, params: %{"a" => square(1.0)})
    assert %{nothing: nil} = shown(widget, &(&1.columns != []))

    widget =
      Tycho.Kino.GradientFlow.new(group: fn _ -> raise "no such block" end, id: :flow_raise)

    emit(:epoch, "r", 0, params: %{"a" => square(1.0)})
    assert shown(widget, & &1.error).error == "Epoch 1 could not be drawn: no such block"
  end

  test "what it is given is checked when it is made" do
    new = &Tycho.Kino.GradientFlow.new/2

    assert_raise ArgumentError, ~r/group: must be :auto, false or a function/, fn ->
      new.(nil, group: 3)
    end

    assert_raise ArgumentError, ~r/group: must be/, fn -> new.(nil, group: fn a, _ -> a end) end

    assert_raise ArgumentError, ~r/expected an Axon model or a Tycho.Topology/, fn ->
      new.(:foo, [])
    end

    assert_raise ArgumentError, ~r/expected an Axon model/, fn -> new.(%{}, id: :flow_bad) end
  end

  test "a deep sigmoid network: the gradient fades toward the input" do
    model =
      Enum.reduce(1..6, Axon.input("x", shape: {nil, 4}), fn _, acc ->
        Axon.dense(acc, 16, activation: :sigmoid)
      end)
      |> Axon.dense(1, activation: :sigmoid)

    key = Nx.Random.key(1)
    {x, key} = Nx.Random.normal(key, shape: {64, 4})
    {noise, _} = Nx.Random.uniform(key, shape: {64, 1})
    y = Nx.greater(noise, 0.5)

    widget = Tycho.Kino.GradientFlow.new(model, id: :flow_deep)
    connect(widget)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: 0.1),
      seed: 0
    )
    |> Tycho.Axon.attach(
      model: model,
      loss: :binary_cross_entropy,
      gradients: {x[0..31], y[0..31]}
    )
    |> Axon.Loop.run(
      Stream.repeatedly(fn -> {x, y} end) |> Stream.take(4),
      Axon.ModelState.empty(),
      epochs: 2
    )

    assert_broadcast_event(widget, "reset", %{rows: rows, columns: [first]}, 5_000)
    assert length(rows) == 7
    assert hd(rows).name == "dense_0"
    assert_broadcast_event(widget, "column", %{epoch: _, update: update}, 5_000)
    assert Enum.all?(update, &(is_number(&1) and &1 > 0))

    [input_side | _] = first.gradient
    assert input_side < List.last(first.gradient) / 10
  end
end
