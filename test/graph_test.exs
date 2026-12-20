defmodule Tycho.Kino.GraphTest do
  # The widgets listen to any training, so to those of the other tests.
  use ExUnit.Case, async: false
  import Kino.Test
  alias Tycho.Kino.Graph

  setup :configure_livebook_bridge

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "sorts layers in natural order and skips what is not dense" do
    params = %{
      "dense_10" => dense(3, 1),
      "dense_2" => dense(4, 3),
      "dense_0" => dense(2, 4),
      "norm" => %{"gamma" => Nx.tensor([1.0])}
    }

    layers = Graph.layers(params)
    assert Enum.map(layers, & &1.name) == ["dense_0", "dense_2", "dense_10"]
    assert hd(layers).kernel == [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]]
    assert hd(layers).bias == [0.0, 1.0, 2.0, 3.0]
  end

  test "respects an explicit order" do
    params = %{"a" => dense(2, 2), "b" => dense(2, 1)}
    assert Enum.map(Graph.layers(params, ["b", "a"]), & &1.name) == ["b", "a"]
  end

  test "layer without bias" do
    params = %{"p" => %{"kernel" => Nx.iota({2, 1}, type: :f32)}}
    assert [%{bias: nil}] = Graph.layers(params)
  end

  test "widget receives epoch events without breaking" do
    widget = Graph.new(id: :test_graph)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: %{"dense_0" => dense(2, 1)}})
    Tycho.emit(%{loss: 1.0}, %{type: :step, step: 1})
    assert Process.alive?(widget.pid)
    Tycho.stop(:test_graph)
  end

  test "widget from an Axon model, with samples" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :tanh) |> Axon.dense(1)
    x = Nx.iota({5, 2}, type: :f32)
    widget = Graph.new(model, id: :test_graph_model, inputs: x, labels: Nx.iota({5, 1}))

    Tycho.emit(%{}, %{
      type: :epoch,
      epoch: 0,
      params: %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    })

    assert Process.alive?(widget.pid)
    Tycho.stop(:test_graph_model)
  end

  test "validates the style options" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    for a <- [:plot, :name, :both, false, true],
        e <- [:center, :border],
        shape <- [:circle, :square] do
      w = Graph.new(model, id: :test_style, activations: a, edges: e, thickness: 2, shape: shape)
      assert Process.alive?(w.pid)
    end

    assert_raise ArgumentError, ~r/:activations/, fn ->
      Graph.new(model, id: :test_style, activations: :bars)
    end

    assert_raise ArgumentError, ~r/:edges/, fn ->
      Graph.new(model, id: :test_style, edges: :middle)
    end

    assert_raise ArgumentError, ~r/:shape/, fn ->
      Graph.new(model, id: :test_style, shape: :hexagon)
    end

    Tycho.stop(:test_style)
  end

  test "a network with one input" do
    model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(2, activation: :tanh) |> Axon.dense(1)
    %{opts: opts} = connect(Graph.new(model, id: :test_one, inputs: Nx.iota({3, 1})))
    assert opts.neurons and opts.samples == [[0.0], [1.0], [2.0]]

    assert_raise ArgumentError, ~r/:heatmaps needs two inputs/, fn ->
      Graph.new(model, id: :test_one, heatmaps: true)
    end

    Tycho.stop(:test_one)
  end

  test "validates the heatmap options" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(2, activation: :relu) |> Axon.dense(1)
    w = Graph.new(model, id: :test_map, heatmaps: true, axes: {0, 2}, resolution: 16)
    assert Process.alive?(w.pid)

    assert_raise ArgumentError, ~r/out of the network's 3 inputs/, fn ->
      Graph.new(model, id: :test_map, heatmaps: true, axes: {0, 3})
    end

    assert_raise ArgumentError, ~r/:axes/, fn ->
      Graph.new(model, id: :test_map, axes: {1, 1})
    end

    Tycho.stop(:test_map)
  end

  describe "views" do
    test "a dense chain has both views; the map comes from the topology" do
      model =
        Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :tanh) |> Axon.dense(1)

      # Its own run: the trainings of other tests running at the same time are not its.
      %{opts: opts, history: [], stats: []} =
        connect(Graph.new(model, id: :test_views, run: "test_views"))

      assert opts.neurons
      assert opts.view == "neurons"

      assert [%{op: "input"}, %{name: "dense_0", ops: ["dense", "tanh"]}, %{name: "dense_1"}] =
               opts.map.nodes

      Tycho.stop(:test_views)
    end

    test "a model that is not a chain has only the map" do
      model =
        Axon.input("x", shape: {nil, 8, 8, 1})
        |> Axon.conv(4, kernel_size: 3, activation: :relu)
        |> Axon.global_avg_pool()
        |> Axon.dense(2, activation: :softmax)

      widget = Graph.new(model, id: :test_conv)
      %{opts: opts} = connect(widget)
      assert opts.neurons == false
      assert opts.view == "map"
      conv = Enum.find(opts.map.nodes, &(&1.op == "conv"))
      assert conv.ops == ["conv", "relu"]
      assert conv.shape == [nil, 6, 6, 4]
      assert conv.size == 3 * 3 * 1 * 4 + 4

      params = %{
        "conv_0" => %{
          "kernel" => Nx.broadcast(0.5, {3, 3, 1, 4}),
          "bias" => Nx.broadcast(0.0, {4})
        },
        "dense_0" => dense(4, 2)
      }

      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
      assert_broadcast_event(widget, "stats", %{epoch: 0, layers: %{"conv_0" => first}})
      refute Map.has_key?(first, :update)
      # The histogram is of the kernel: 3 × 3 × 1 × 4 weights.
      assert first.hist.counts |> Enum.sum() == 36

      moved = put_in(params, ["conv_0", "kernel"], Nx.broadcast(0.55, {3, 3, 1, 4}))
      Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: moved})
      assert_broadcast_event(widget, "stats", %{epoch: 1, layers: %{"conv_0" => second}})
      assert_in_delta second.update, 0.1, 0.01

      # Epochs skipped (a widget behind the training): the change per epoch.
      further = put_in(params, ["conv_0", "kernel"], Nx.broadcast(0.715, {3, 3, 1, 4}))
      Tycho.emit(%{}, %{type: :epoch, epoch: 4, params: further})
      assert_broadcast_event(widget, "stats", %{epoch: 4, layers: %{"conv_0" => third}})
      assert_in_delta third.update, 0.165 / 0.715 / 3, 1.0e-4

      Tycho.emit(%{}, %{type: :start})
      assert_broadcast_event(widget, "reset", _)
      Tycho.stop(:test_conv)
    end

    test "a model with branches keeps both parents of an addition" do
      x = Axon.input("x", shape: {nil, 4})
      h = Axon.dense(x, 4, name: "block.dense")
      out = Axon.add(x, h, name: "block.residual") |> Axon.dense(1, name: "head")
      %{opts: %{map: map}} = connect(Graph.new(out, id: :test_add))

      ids = Map.new(map.nodes, &{&1.name, &1.id})
      add = Enum.find(map.nodes, &(&1.name == "block.residual"))
      assert Enum.sort(add.parents) == Enum.sort([ids["x"], ids["block.dense"]])
      Tycho.stop(:test_add)
    end

    test "an image flattened into a chain draws as the image" do
      model =
        Axon.input("x", shape: {nil, 4, 4})
        |> Axon.flatten()
        |> Axon.dense(3, activation: :relu)
        |> Axon.dense(2, activation: :softmax)

      x = Nx.iota({6, 4, 4}, type: :f32)

      %{opts: opts} =
        connect(
          Graph.new(model, id: :test_image, inputs: x, labels: Nx.tensor([0, 1, 0, 1, 0, 1]))
        )

      assert opts.topology.input == %{name: "x", units: 16, image: [4, 4, 1]}
      assert length(opts.samples) == 6
      assert length(hd(opts.samples)) == 16
      Tycho.stop(:test_image)
    end

    test "an image given for flat inputs" do
      model = Axon.input("x", shape: {nil, 6}) |> Axon.dense(2)
      %{opts: opts} = connect(Graph.new(model, id: :test_flat_image, image: {2, 3}))
      assert opts.topology.input.image == [2, 3, 1]

      assert_raise ArgumentError, ~r/image/, fn ->
        Graph.new(model, id: :test_flat_image, image: {2, 2})
      end

      Tycho.stop(:test_flat_image)
    end

    test "the view option" do
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
      %{opts: opts} = connect(Graph.new(model, id: :test_view, view: :map))
      assert opts.view == "map"

      assert_raise ArgumentError, ~r/:view/, fn ->
        Graph.new(model, id: :test_view, view: :cubes)
      end

      conv =
        Axon.input("x", shape: {nil, 4, 4, 1}) |> Axon.conv(2) |> Axon.flatten() |> Axon.dense(1)

      assert_raise ArgumentError, ~r/neurons/, fn ->
        Graph.new(conv, id: :test_view, view: :neurons)
      end

      Tycho.stop(:test_view)
    end

    test "a recorded run's model: topology, architecture or both" do
      topology = Tycho.Topology.new(2, [{3, :relu}, {1, :sigmoid}])
      %{opts: opts} = connect(Graph.new(%{topology: topology, architecture: nil}, id: :test_rec))
      assert opts.neurons
      assert length(opts.map.nodes) == 3

      arch = Tycho.Architecture.from_topology(topology)
      %{opts: opts} = connect(Graph.new(%{topology: nil, architecture: arch}, id: :test_rec))
      assert opts.neurons == false
      assert opts.map == arch
      Tycho.stop(:test_rec)

      {run, opts} = {%Tycho.Run{topology: topology}, id: :test_rec, view: :map}
      assert %{opts: %{map: %{nodes: [_, _, _]}}} = connect(Graph.new(run, opts))
      Tycho.stop(:test_rec)
    end
  end

  defp mlp(units \\ 2, activation \\ :softmax),
    do:
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3)
      |> Axon.dense(units, activation: activation)

  defp weights(by, units \\ 2) do
    %{"dense_0" => dense(2, 3), "dense_1" => dense(3, units)}
    |> Map.new(fn {l, ps} -> {l, Map.new(ps, fn {k, t} -> {k, Nx.multiply(t, by)} end)} end)
  end

  # The widget's payload, once it has read what was sent to it.
  defp payload(widget) do
    Process.sleep(60)
    connect(widget)
  end

  defp epoch(run, epoch, by, more \\ %{}) do
    meta = %{type: :epoch, run: run, epoch: epoch, params: weights(by)}
    Tycho.emit(%{}, Map.merge(meta, more))
    Process.sleep(20)
  end

  describe "the training followed" do
    test "another at the same time is left out, and said" do
      widget = Graph.new(mlp(), id: :graph_two)
      epoch("graph a", 0, 1)
      other = Task.async(fn -> for e <- 0..3, do: epoch("graph b", e, 5) end)
      Task.await(other)
      epoch("graph a", 1, 2)
      got = payload(widget)
      assert Enum.map(got.history, & &1.epoch) == [0, 1]
      assert_in_delta Enum.at(got.stats, 1).layers["dense_0"].update, 0.5, 1.0e-5
      assert got.left =~ "graph b"
      Tycho.stop(:graph_two)
    end

    test "starts again from nothing, and goes on from its epoch" do
      widget = Graph.new(mlp(), id: :graph_again, run: "graph again")
      start = &Tycho.emit(%{}, Map.merge(%{type: :start, run: "graph again"}, &1))
      start.(%{params: weights(1)})
      epoch("graph again", 0, 2)
      epoch("graph again", 1, 3)
      epoch("graph again", 2, 4)
      got = payload(widget)
      # The first epoch against the weights it started with.
      assert_in_delta hd(got.stats).layers["dense_1"].update, 0.5, 1.0e-5

      start.(%{epoch: 2, params: weights(3)})
      epoch("graph again", 2, 6)
      got = payload(widget)
      assert Enum.map(got.history, & &1.epoch) == [0, 1, 2]
      assert_in_delta List.last(got.stats).layers["dense_1"].update, 0.5, 1.0e-5

      start.(%{params: weights(1)})
      assert %{history: [], stats: []} = payload(widget)
      Tycho.stop(:graph_again)
    end

    test "says why there is nothing to draw" do
      widget = Graph.new(mlp(), id: :graph_nothing, run: "graph nothing")
      epoch("graph nothing", 0, 1, %{params: nil})
      assert payload(widget).nothing =~ "sends no weights"

      epoch("graph nothing", 1, 1, %{params: %{"other" => dense(2, 2)}})

      assert payload(widget).nothing =~
               "not those of the model given here: it has no layer dense_0"

      epoch("graph nothing", 2, 1, %{params: weights(1, 5)})
      assert payload(widget).nothing =~ "its dense_1 has a bias of 5, not 2"

      for odd <- [[1, 2], Nx.tensor(1.0), "x", %{"dense_0" => 3}] do
        epoch("graph nothing", 3, 1, %{params: odd})
        assert payload(widget).nothing =~ "it has no layer dense_0"
      end

      epoch("graph nothing", 4, 1)
      assert payload(widget).nothing == nil
      Tycho.stop(:graph_nothing)

      widget = Graph.new(id: :graph_nothing, run: "graph nothing")
      epoch("graph nothing", 0, 1, %{params: %{"norm" => %{"gamma" => Nx.tensor([1.0])}}})
      assert payload(widget).nothing =~ "No dense layer"
      Tycho.stop(:graph_nothing)
    end

    test "a large network keeps few epochs, its first and its last among them" do
      widget = Graph.new(id: :graph_large, run: "graph large")
      params = %{"dense_0" => %{"kernel" => Nx.iota({1200, 1000}, type: :f32)}}

      for e <- 0..5,
          do: Tycho.emit(%{}, %{type: :epoch, run: "graph large", epoch: e, params: params})

      epochs = fn ->
        Enum.map(:sys.get_state(widget.pid, 60_000).ctx.assigns.history, & &1.epoch)
      end

      wait = fn wait ->
        if 5 in epochs.(),
          do: epochs.(),
          else:
            (
              Process.sleep(50)
              wait.(wait)
            )
      end

      kept = wait.(wait)
      assert length(kept) <= 3 and hd(kept) == 5 and List.last(kept) == 0
      Tycho.stop(:graph_large)
    end
  end

  describe "the answers" do
    defp answers(model, labels, opts \\ []) do
      labels = Nx.tensor(labels)
      x = Nx.iota({Nx.axis_size(labels, 0), 2}, type: :f32)
      widget = Graph.new(model, [inputs: x, labels: labels, id: :graph_answers] ++ opts)
      %{opts: opts} = connect(widget)
      Tycho.stop(:graph_answers)
      {opts.answers, opts.labels}
    end

    test "are read by what the network gives" do
      assert answers(mlp(3), [2, 0, 1]) == {:class, [2, 0, 1]}
      assert answers(mlp(3), [[0, 0, 1], [1, 0, 0]]) == {:class, [2, 0]}
      assert answers(mlp(3, :sigmoid), [[0, 1, 1], [0, 0, 0]]) == {:classes, [[1, 2], []]}
      assert answers(mlp(1, :sigmoid), [[1.0], [0.0]]) == {:binary, [1, 0]}
      assert answers(mlp(1), [1, -1, 1]) == {:binary, [1, 0, 1]}
      assert answers(mlp(1, :linear), [0.5, 2.0, 7.25]) == {:values, [[0.5], [2.0], [7.25]]}

      assert answers(mlp(2, :linear), [[0.5, 2.0], [1.5, 3.0]]) ==
               {:values, [[0.5, 2.0], [1.5, 3.0]]}

      assert answers(mlp(1, :sigmoid), [1, 0], classes: ["no", "yes"]) == {:binary, [1, 0]}
    end

    test "that the network cannot give, or that answer nothing, are refused" do
      x = Nx.iota({4, 2}, type: :f32)

      for {opts, message} <- [
            {[inputs: x, labels: [0, 1]], ~r/4 rows but labels: has 2/},
            {[inputs: x, labels: [0, 1, 2, 0]], ~r/class 2, and the network has 2 outputs/},
            {[inputs: x, labels: Nx.iota({4, 3})], ~r/3 columns, and the network has 2 outputs/},
            {[labels: [0, 1]], ~r/inputs:, which was not given/},
            {[inputs: Nx.iota({4, 3})], ~r/{rows, 2}/},
            {[inputs: Nx.tensor([[1.0, :nan]])], ~r/not all numbers/},
            {[features: ["a"]], ~r/1 names, the network 2 inputs/},
            {[classes: ~w(a b c)], ~r/3 names, the network 2 outputs/},
            {[layers: ["a"]], ~r/when there is no model/},
            {[thickness: 0], ~r/:thickness/},
            {[resolution: 500], ~r/:resolution/},
            {[range: {1, 1}], ~r/:range/},
            {[heatmaps: 3], ~r/:heatmaps/}
          ] do
        assert_raise ArgumentError, message, fn -> Graph.new(mlp(), opts) end
      end
    end

    test "of many rows, some over all of them, with the row each one is" do
      x = Nx.iota({2500, 2}, type: :f32)
      y = Nx.greater_equal(Nx.iota({2500}), 1250)
      %{opts: opts} = connect(Graph.new(mlp(), id: :graph_rows, inputs: x, labels: y))
      assert length(opts.samples) == 1000 and opts.of == 2500
      assert hd(opts.rows) == 0 and List.last(opts.rows) == 2499

      for {row, sample, label} <- Enum.zip([opts.rows, opts.samples, opts.labels]) do
        assert hd(sample) == row * 2.0
        assert label == if(row >= 1250, do: 1, else: 0)
      end

      Tycho.stop(:graph_rows)
    end

    test "what only the neurons use is said when there are none" do
      conv =
        Axon.input("x", shape: {nil, 4, 4, 1}) |> Axon.conv(2) |> Axon.flatten() |> Axon.dense(2)

      x = Nx.iota({3, 4, 4, 1}, type: :f32)
      %{opts: opts} = connect(Graph.new(conv, id: :graph_unused, inputs: x, labels: [0, 1, 0]))
      assert opts.unused == [:inputs, :labels]
      Tycho.stop(:graph_unused)
    end
  end
end
