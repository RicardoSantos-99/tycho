defmodule Tycho.Kino.HistogramsTest do
  use ExUnit.Case, async: false
  import Kino.Test

  alias Tycho.Activations
  alias Tycho.Kino.Histograms

  setup :configure_livebook_bridge

  defp dense(i, o),
    do: %{"kernel" => Nx.iota({i, o}, type: :f32), "bias" => Nx.iota({o}, type: :f32)}

  test "with a model and samples, receives epochs with gradients" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :relu) |> Axon.dense(1)
    w = Histograms.new(model, inputs: Nx.iota({5, 2}, type: :f32), id: :test_hist)
    params = %{"dense_0" => dense(2, 3), "dense_1" => dense(3, 1)}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params, gradients: params})
    assert Process.alive?(w.pid)
    Tycho.stop(:test_hist)
  end

  test "without a model, and sample validation" do
    w = Histograms.new(id: :test_hist_no_model)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: %{"a" => dense(2, 2)}})
    assert Process.alive?(w.pid)
    Tycho.stop(:test_hist_no_model)

    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)

    assert_raise ArgumentError, ~r/2 columns/, fn ->
      Histograms.new(model, inputs: Nx.iota({3, 3}), id: :t)
    end
  end

  test "summarize computes statistics on all values and samples at fixed positions" do
    t = Nx.iota({100, 50}, type: :f32)
    s = Histograms.summarize(t)

    assert s.n == 5000
    assert_in_delta s.mean, 2499.5, 1.0e-6
    assert s.absmax == 4999.0
    assert hd(s.pct) == 0.0 and List.last(s.pct) == 4999.0
    assert length(s.sample) <= 1024
    assert length(s.sample) > 1000 and hd(s.sample) == 0.0
    assert s.change == nil

    s2 = Histograms.summarize(Nx.add(t, 1), t)
    assert s2.change > 0 and s2.change < 1.0e-3
    # a convolution kernel is just another tensor
    assert %{n: 54} = Histograms.summarize(Nx.iota({3, 3, 2, 3}))
  end

  test "activations find dead and saturated neurons" do
    topo = Tycho.Topology.new(1, [{2, :relu}, {1, :sigmoid}])

    params = %{
      "dense_0" => %{"kernel" => Nx.tensor([[1.0, -1.0]]), "bias" => Nx.tensor([0.0, 0.0])},
      "dense_1" => %{"kernel" => Nx.tensor([[50.0], [0.0]]), "bias" => Nx.tensor([10.0])}
    }

    [relu, sig] = Activations.summarize(topo, params, Nx.tensor([[1.0], [2.0], [3.0]]))
    assert relu.dead == [1]
    assert relu.units == 2 and relu.rows == 3
    assert sig.saturated == [0]
    assert {sig.lo, sig.hi} == {0.0, 1.0}

    # 5,000 rows, in batches: only the last one wakes the second neuron.
    x = Nx.concatenate([Nx.broadcast(1.0, {4999, 1}), Nx.tensor([[-2.0]])])
    [relu, sig] = Activations.summarize(topo, params, x)
    assert relu.dead == [] and relu.rows == 5000
    assert {relu.lo, relu.hi} == {0.0, 2.0}
    assert length(relu.sample) in 900..1100
    assert sig.saturated == [0]
    assert [%{dead: [1]}, _] = Activations.summarize(topo, params, x[0..4998])

    # Infinite weights are summarized, not a crash.
    broken = put_in(params["dense_0"]["kernel"], Nx.tensor([[:nan, :infinity]]))
    assert [%{units: 2}, _] = Activations.summarize(topo, broken, x)
  end

  test "the rows are evenly spaced, as many as asked, and the count is shown" do
    model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(2, activation: :relu)
    inputs = Nx.iota({2000, 1}, type: :f32)
    rows = &connect(Histograms.new(model, [inputs: inputs, id: :test_hist_rows] ++ &1)).opts

    assert %{n_samples: 500, n_inputs: 2000} = rows.([])
    assert %{n_samples: 1500, n_inputs: 2000} = rows.(samples: 1500)
    assert %{n_samples: 2000, n_inputs: 2000} = rows.(samples: :all)
    assert %{n_samples: 2000} = rows.(samples: 9000)

    for wrong <- [0, "all", 1.5],
        do:
          assert_raise(ArgumentError, ~r/samples: must be a number/, fn ->
            rows.(samples: wrong)
          end)

    # Before 0.1 the inputs themselves went there.
    assert_raise ArgumentError, ~r/give inputs: too/, fn ->
      Histograms.new(model, samples: inputs)
    end

    # Only the last row wakes a neuron that fires above 1998.5: the sample has it.
    w = Histograms.new(model, inputs: inputs, id: :test_hist_rows)
    kernel = %{"kernel" => Nx.tensor([[1.0, 1.0]]), "bias" => Nx.tensor([0.0, -1998.5])}
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: %{"dense_0" => kernel}})

    assert_broadcast_event(
      w,
      "snapshot",
      %{layers: [%{activations: %{dead: [], rows: 500}}]},
      2000
    )

    Tycho.stop(:test_hist_rows)
  end

  test "the layers of a model with branches, the input side first, and those that vanish" do
    input = Axon.input("x", shape: {nil, 2})
    branch = Axon.dense(input, 2, name: "z")
    model = [branch, input] |> Axon.concatenate() |> Axon.dense(1, name: "a")
    kernel = &%{"kernel" => Nx.broadcast(Nx.tensor(&1, type: :f32), {2, 2})}
    params = %{"z" => kernel.(1.0), "a" => kernel.(1.0)}
    gradients = %{"z" => kernel.(1.0e-5), "a" => kernel.(1.0)}
    assigns = %{layers: [], measure: nil, previous: %{}, order: Tycho.Topology.order(model)}
    show = &Tycho.Kino.Histograms.snapshot(0, params, gradients, Map.merge(assigns, &1))

    # As Tycho.Health counts them: over 10,000 times below the largest.
    assert {%{layers: [%{name: "z", vanishing: true}, %{name: "a", vanishing: false}]}, _} =
             show.(%{})

    assert {%{layers: [%{vanishing: false}, _]}, _} = show.(%{frozen: ["z"]})
  end

  test "snapshot orders layers, pairs gradients and keeps kernels for the next change" do
    params = %{
      "dense_1" => dense(3, 1),
      "dense_0" => dense(2, 3),
      "norm" => %{"gamma" => Nx.iota({3})}
    }

    assigns = %{layers: [], measure: nil, previous: %{}}
    {snap, kernels} = Histograms.snapshot(4, params, params, assigns)

    assert snap.epoch == 4
    assert Enum.map(snap.layers, & &1.name) == ["dense_0", "dense_1"]
    assert hd(snap.layers).gradients.n == 6
    assert Map.keys(kernels) == ["dense_0", "dense_1"]

    {snap, _} = Histograms.snapshot(5, params, nil, %{assigns | previous: kernels})
    assert hd(snap.layers).weights.change == 0.0
    assert hd(snap.layers).gradients == nil
  end

  test "with many layers, a panel per block summarizes its kernels together" do
    params = for i <- 0..19, into: %{}, do: {"blocks.#{i}.dense", dense(2, 3)}
    assigns = %{layers: [], measure: nil, previous: %{}, group: :auto}
    {snap, kernels} = Histograms.snapshot(0, params, params, assigns)

    assert length(snap.layers) <= 16
    first = hd(snap.layers)
    assert first.name == "blocks.0 … blocks.1"
    assert first.members == 2
    assert first.weights.n == 12 and first.gradients.n == 12
    assert first.activation == nil

    {snap, _} = Histograms.snapshot(1, params, nil, %{assigns | previous: kernels})
    assert hd(snap.layers).weights.change == 0.0

    {snap, _} = Histograms.snapshot(0, params, nil, %{assigns | group: false})
    assert length(snap.layers) == 20
    assert hd(snap.layers).members == 1
  end

  test "summarize a tensor with NaN does not crash" do
    s = Histograms.summarize(Nx.tensor([1.0, :nan, 3.0]), Nx.tensor([1.0, 2.0, 3.0]))
    assert s.n == 3
    assert s.mean == :nan
  end

  test "percentiles of a large tensor come from values spread over it" do
    s = Histograms.summarize(Nx.iota({3_000_000}, type: :f32))
    assert s.n == 3_000_000
    assert hd(s.pct) == 0.0 and List.last(s.pct) == 2_999_999.0
    assert_in_delta Enum.at(s.pct, 4), 1_500_000, 30
  end

  test "a convolutional model has activations: its units are the channels" do
    model =
      Axon.input("img", shape: {nil, 2, 2, 1})
      |> Axon.conv(2, kernel_size: 1, activation: :relu)
      |> Axon.flatten()
      |> Axon.dense(1)

    # The first channel is the picture, the second is below zero all over it.
    params = %{
      "conv_0" => %{"kernel" => Nx.tensor([[[[1.0, -1.0]]]]), "bias" => Nx.tensor([0.0, 0.0])},
      "dense_0" => dense(8, 1)
    }

    x = Nx.iota({5, 2, 2, 1}, type: :f32)
    w = Histograms.new(model, inputs: x, samples: 3, id: :test_hist_conv)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})

    assert_broadcast_event(
      w,
      "snapshot",
      %{failed: nil, layers: [%{name: "conv_0"} = conv, %{name: "dense_0"} = last]},
      2000
    )

    assert %{activation: "relu", activations: %{units: 2, dead: [1], rows: 3, hi: 19.0}} = conv
    assert %{activation: nil, activations: %{units: 1, dead: []}} = last
    assert %{opts: %{none: nil, asked: true, n_samples: 3, n_inputs: 5}} = connect(w)
    Tycho.stop(:test_hist_conv)

    assert_raise ArgumentError, ~r/2, 2, 1/, fn ->
      Histograms.new(model, inputs: Nx.iota({5, 3, 3, 1}), id: :test_hist_conv)
    end
  end

  test "channels first, and a layer applied to each position" do
    x = Nx.tensor([[[[1.0, 2.0]]], [[[3.0, 4.0]]]])

    first =
      Axon.input("img", shape: {nil, 1, 1, 2})
      |> Axon.conv(3, kernel_size: 1, channels: :first, activation: :relu)

    weights = %{
      "conv_0" => %{
        "kernel" => Nx.tensor([1.0, -1.0, 2.0]) |> Nx.reshape({3, 1, 1, 1}),
        "bias" => Nx.broadcast(0.0, {3})
      }
    }

    {[%{name: "conv_0"}], measure} = Activations.graph(first, x)
    assert [%{units: 3, dead: [1], hi: 8.0}] = measure.(weights, x)

    # Word by word: a unit at its end in half of the positions is not saturated.
    words = Axon.input("w", shape: {nil, 4}) |> Axon.embedding(2, 2, name: "e") |> Axon.tanh()
    ids = Nx.tensor([[0, 1, 0, 1], [1, 0, 1, 0]])
    {[%{name: "e", activation: "tanh"}], measure} = Activations.graph(words, ids)
    kernel = Nx.tensor([[9.0, 9.0], [0.0, 9.0]])
    assert [%{units: 2, saturated: [1], rows: 2}] = measure.(%{"e" => %{"kernel" => kernel}}, ids)
  end

  test "a model with no layer to measure, and a recording of one that is no chain" do
    x = Nx.iota({4, 2}, type: :f32)
    bare = Axon.input("x", shape: {nil, 2}) |> Axon.softmax()
    w = Histograms.new(bare, inputs: x, id: :test_hist_none)
    assert connect(w).opts.none =~ "no layer with a kernel"

    recorded = %{topology: nil, architecture: Tycho.Architecture.from_axon(bare)}
    w = Histograms.new(recorded, inputs: x, id: :test_hist_none)
    assert connect(w).opts.none =~ "a recording"
    Tycho.stop(:test_hist_none)
  end

  test "the sample comes from all the units, and keeps small values apart" do
    # 500 rows of 16 units, the value being the unit: every 8th would give two of them.
    rows = Nx.broadcast(Nx.iota({1, 16}, type: :f32), {500, 16})
    sample = Activations.sample(Nx.flatten(rows))
    assert length(sample) in 1000..1024
    counts = sample |> Enum.frequencies() |> Map.values()
    assert length(counts) == 16
    assert Enum.max(counts) < 1.5 * Enum.min(counts)

    for {n, max} <- [{1, 5}, {5, 5}, {7, 5}, {2048, 1024}, {192_768, 1024}] do
      at = Activations.positions(n, max)
      assert at == Enum.uniq(at) and at == Enum.sort(at)
      assert hd(at) == 0 and List.last(at) < n and length(at) <= max
    end

    # Gradients of 1.0e-6 were all rounded to 0.
    assert Activations.sample(Nx.tensor([1.234567e-6, -2.0e-7, 0.0], type: :f64)) ==
             [1.2346e-6, -2.0e-7, 0.0]
  end

  test "NaN outputs are said to be so" do
    topo = Tycho.Topology.new(1, [{2, :relu}])
    weights = &%{"dense_0" => %{"kernel" => Nx.tensor([&1]), "bias" => Nx.tensor([0.0, 0.0])}}
    x = Nx.tensor([[1.0], [2.0]])
    assert [%{broken: :nan}] = Activations.summarize(topo, weights.([:nan, :nan]), x)
    assert [%{broken: nil}] = Activations.summarize(topo, weights.([1.0, 2.0]), x)
  end

  test "weights that do not fit the model are shown, without activations" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :relu)
    w = Histograms.new(model, inputs: Nx.iota({5, 2}, type: :f32), id: :test_hist_other)
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: %{"other" => dense(2, 3)}})

    assert_broadcast_event(w, "snapshot", %{
      failed: "the weights have no \"dense_0\"",
      layers: [%{name: "other", weights: %{n: 6}, activations: nil}]
    })

    Tycho.stop(:test_hist_other)
  end

  test "options and inputs are checked" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    x = Nx.iota({5, 2})

    for {model, opts, says} <- [
          {model, [group: "x"], ~r/group: must be :auto, false or a function/},
          {model, [inputs: "x"], ~r/inputs: must be a tensor/},
          {model, [inputs: Nx.iota({2})], ~r/2 columns/},
          {nil, [inputs: x], ~r/takes the model too/},
          {%{a: 1}, [], ~r/expected an Axon model/}
        ],
        do: assert_raise(ArgumentError, says, fn -> Histograms.new(model, opts) end)
  end

  test "two trainings at once: it follows the first; one going on keeps its epochs" do
    w = Histograms.new(id: :test_hist_two)

    {a, b} =
      {start_supervised!({Agent, fn -> 1 end}, id: 1),
       start_supervised!({Agent, fn -> 2 end}, id: 2)}

    emit = fn pid, meta ->
      Agent.get(pid, fn _ -> Tycho.emit(%{}, Map.new(meta)) end)
    end

    epoch = fn pid, run, e ->
      emit.(pid, type: :epoch, run: run, epoch: e, params: %{"a" => dense(2, 2)})
    end

    emit.(a, type: :start, run: "a")
    epoch.(a, "a", 0)
    emit.(b, type: :start, run: "b")
    epoch.(b, "b", 0)
    epoch.(a, "a", 1)
    epoch.(a, "a", 2)
    emit.(a, type: :done, run: "a")
    assert_broadcast_event(w, "left", "b trains at the same time as a" <> _, 2000)
    assert_broadcast_event(w, "snapshot", %{epoch: 2}, 2000)
    assert %{history: [%{epoch: 0}, %{epoch: 1}, %{epoch: 2}], left: "b trains" <> _} = connect(w)

    # Resumed from its second epoch on.
    emit.(a, type: :start, run: "a", epoch: 2)
    assert_broadcast_event(w, "reset", %{history: [%{epoch: 0}, %{epoch: 1}]}, 2000)
    epoch.(a, "a", 2)
    assert_broadcast_event(w, "snapshot", %{epoch: 2}, 2000)
    assert Enum.map(connect(w).history, & &1.epoch) == [0, 1, 2]
    Tycho.stop(:test_hist_two)
  end

  describe "weights measured where they are, in Python" do
    # Values evenly spread between two ends, as the Python package sends them.
    defp measured(low, high, n) do
      most = max(abs(low), abs(high))
      curve = for i <- 0..100, do: (low + (high - low) * i / 100) / most

      %{
        n: n,
        mean: (low + high) / 2,
        sd: (high - low) / :math.sqrt(12),
        low: low,
        high: high,
        percentiles: for(x <- curve, into: <<>>, do: <<x::float-16-little>>)
      }
    end

    defp layer(name, weights, gradient) do
      norm = :math.sqrt(weights.n * (weights.sd ** 2 + weights.mean ** 2))
      grads = gradient && measured(-gradient, gradient, weights.n)
      gradient = gradient && gradient * :math.sqrt(weights.n / 3)
      base = %{name: name, weight: norm, update: 0.1, gradient: gradient, weights: weights}
      if grads, do: Map.put(base, :gradients, grads), else: base
    end

    test "have their histograms, statistics and warnings" do
      w = Histograms.new(id: :test_hist_measured, run: "py")

      layers = [
        layer("a", measured(-1.0, 3.0, 5000), 1.0e-9),
        layer("b", measured(-2.0, 2.0, 300), 1.0)
      ]

      Tycho.emit(%{}, %{type: :start, run: "py"})
      Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "py", layers: layers})
      Process.sleep(200)
      shown = connect(w)
      Tycho.stop(:test_hist_measured)

      assert [%{epoch: 0, layers: [a, b]}] = shown.history
      assert %{name: "a", members: 1, vanishing: true} = a
      assert %{name: "b", vanishing: false, gradients: %{absmax: 1.0}} = b
      assert %{n: 5000, mean: 1.0, absmax: 3.0, change: change} = a.weights
      assert_in_delta change, 0.1, 1.0e-9
      assert_in_delta a.weights.sd, 4 / :math.sqrt(12), 1.0e-9
      assert length(a.weights.sample) == 400
      # As even as what was measured: a fourth of them in each fourth of the way.
      for i <- -1..2,
          do: assert(Enum.count(a.weights.sample, &(&1 >= i and &1 < i + 1)) in 98..102)

      for {p, want} <-
            Enum.zip(a.weights.pct, [-1.0, -0.72, -0.36, 0.24, 1.0, 1.76, 2.36, 2.72, 3.0]),
          do: assert_in_delta(p, want, 2.0e-3)
    end

    test "of a deep model, a panel for each block, of the weights of its layers together" do
      small = for i <- 0..9, do: layer("blocks.#{i}.a", measured(-1.0, 1.0, 100), 0.1)
      large = for i <- 0..9, do: layer("blocks.#{i}.b", measured(9.0, 11.0, 300), 0.1)
      layers = small |> Enum.zip(large) |> Enum.flat_map(&Tuple.to_list/1)
      snap = Histograms.measured(3, layers, %{group: :auto})
      assert length(snap.layers) == 10
      assert %{members: 2, weights: w, gradients: %{norm: norm}} = hd(snap.layers)
      assert w.n == 400 and w.absmax == 11.0
      assert_in_delta w.mean, 7.5, 1.0e-9
      assert_in_delta w.sd, :math.sqrt(1 / 3 + 0.75 * 100 - 7.5 ** 2), 1.0e-6
      assert Enum.count(w.sample, &(&1 < 5)) == 100 and length(w.sample) == 400
      assert List.first(w.pct) == -1.0 and List.last(w.pct) == 11.0
      assert_in_delta norm, 0.1 * :math.sqrt(400 / 3), 1.0e-9
    end

    test "that are NaN, or whose layer got no gradient" do
      nan = %{n: 9, mean: :nan, sd: :nan, low: :nan, high: :nan, percentiles: nil}

      broken = %{
        name: "a",
        weight: :nan,
        update: :nan,
        gradient: :nan,
        weights: nan,
        gradients: nan
      }

      layers = [broken, layer("b", measured(-1.0, 1.0, 9), nil)]
      %{layers: [a, b]} = Histograms.measured(0, layers, %{})
      assert %{mean: :nan, sample: [], change: nil} = a.weights
      assert b.gradients == nil and b.weights.absmax == 1.0
    end

    test "all the same" do
      zeros = %{measured(-1.0, 1.0, 9) | mean: 0.0, sd: 0.0, low: 0.0, high: 0.0}
      zeros = %{zeros | percentiles: :binary.copy(<<0, 0>>, 101)}
      l = %{name: "a", weight: 0.0, update: nil, gradient: 0.0, weights: zeros, gradients: zeros}
      assert %{layers: [%{weights: w}]} = Histograms.measured(0, [l], %{})
      assert w.absmax == 0.0 and Enum.uniq(w.sample) == [0.0]
    end
  end
end
