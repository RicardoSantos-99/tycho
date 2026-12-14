defmodule Tycho.Kino.GraphTest do
  use ExUnit.Case, async: true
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
      assert_in_delta third.update, 0.3 / 3, 0.01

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
    end
  end
end
