defmodule Tycho.BrokenTraining do
  # Every widget that follows a training, and one whose weights break (a NaN, an infinity,
  # all of them) and are then taken back to before: for the tests of what the widgets do.
  alias Tycho.Kino, as: W

  defp input(shape), do: Axon.input("x", shape: shape)
  defp classes(net), do: Axon.dense(net, 3, activation: :softmax)

  def models do
    image =
      input({nil, 8, 8, 1})
      |> Axon.conv(3, kernel_size: 3, padding: :same, activation: :relu)
      |> Axon.flatten()

    %{
      dense: input({nil, 4}) |> Axon.dense(6, activation: :relu) |> classes(),
      flat: input({nil, 2}) |> Axon.dense(4, activation: :tanh) |> classes(),
      number: input({nil, 4}) |> Axon.dense(6, activation: :tanh) |> Axon.dense(1),
      line: input({nil, 2}) |> Axon.dense(1, activation: :sigmoid),
      labels:
        input({nil, 4}) |> Axon.dense(6, activation: :tanh) |> Axon.dense(3, activation: :sigmoid),
      copier: input({nil, 4}) |> Axon.dense(2, activation: :tanh) |> Axon.dense(4),
      conv: classes(image)
    }
  end

  @doc "`{kind, model, fn opts -> widget end}` for each, `opts` with the id and the run."
  def widgets(models) do
    [xd, xc, xp] = for shape <- [{60, 4}, {60, 8, 8, 1}, {60, 2}], do: x(shape)
    y = Nx.remainder(Nx.iota({60}), 3)
    hot = Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3}))
    t = Nx.multiply(xd[[.., 0]], 2.5)
    several = Nx.greater(xd[[.., 0..2]], 0.3)
    odd = Nx.equal(Nx.remainder(Nx.iota({60}), 5), 0)
    %{dense: dense, flat: flat, number: number, conv: conv, labels: labels} = models
    cross = &([loss: :categorical_cross_entropy] ++ &1)

    [
      {:health, :dense, &W.Health.new/1},
      {:health_units, :dense, &W.Health.new([model: dense, inputs: xd] ++ &1)},
      {:flow, :dense, &W.GradientFlow.new(dense, &1)},
      {:graph, :dense, &W.Graph.new(dense, &1)},
      {:graph_map, :dense, &W.Graph.new(dense, [view: :map] ++ &1)},
      {:histograms, :dense, &W.Histograms.new(dense, &1)},
      {:diagnosis, :dense, &W.Diagnosis.new/1},
      {:progress, :dense, &W.Progress.new/1},
      {:performance, :dense, &W.Performance.new/1},
      {:flight, :dense, &W.Flight.new/1},
      {:curves, :dense, &W.Curves.new(Keyword.delete(&1, :run))},
      {:compare, :dense, &W.Compare.new(Keyword.delete(&1, :run))},
      {:slices, :dense, &W.Slices.new(dense, xd, y, &1)},
      {:calibration, :dense, &W.Calibration.new(dense, xd, y, &1)},
      {:confusion, :dense, &W.Confusion.new(dense, xd, y, &1)},
      {:examples, :dense, &W.Examples.new(dense, xd, y, &1)},
      {:attribution, :dense, &W.Attribution.new(dense, xd, &1)},
      {:embeddings, :dense, &W.Embeddings.new(dense, xd, y, &1)},
      {:landscape, :dense, &W.Landscape.new(dense, xd, hot, cross.([resolution: 5] ++ &1))},
      {:sharpness, :dense, &W.Sharpness.new(dense, xd, hot, cross.([directions: 2] ++ &1))},
      {:threshold, :dense, &W.Threshold.new(dense, xd, y, [class: 1] ++ &1)},
      {:conv, :conv, &W.Conv.new(conv, xc, &1)},
      {:conv_attribution, :conv, &W.Attribution.new(conv, xc, &1)},
      {:conv_embeddings, :conv, &W.Embeddings.new(conv, xc, y, &1)},
      {:conv_graph, :conv, &W.Graph.new(conv, &1)},
      {:conv_histograms, :conv, &W.Histograms.new(conv, &1)},
      {:regression, :number, &W.Regression.new(number, xd, t, &1)},
      {:forecast, :number, &W.Forecast.new(number, xd, t, &1)},
      {:labels, :labels, &W.Labels.new(labels, xd, several, &1)},
      {:anomaly, :copier, &W.Anomaly.new(models.copier, xd, [anomalies: odd] ++ &1)},
      {:number_slices, :number, &W.Slices.new(number, xd, t, &1)},
      {:number_attribution, :number, &W.Attribution.new(number, xd, [task: :regression] ++ &1)},
      {:number_embeddings, :number, &W.Embeddings.new(number, xd, t, &1)},
      {:decision, :flat, &W.Decision.new(flat, xp, y, &1)},
      {:boundary, :line, &W.Boundary.new(xp, Nx.remainder(y, 2), &1)}
    ]
  end

  defp x(shape), do: Nx.Random.key(1) |> Nx.Random.normal(shape: shape) |> elem(0)

  @well %{"loss" => 1.0, "validation_loss" => 1.1, "accuracy" => 0.5}

  @doc "Two epochs that go well, and then four that do not."
  def breaks(model, run) do
    params = params(model)
    emit(:start, run, %{epochs: 8, optimizer: "adam"}, %{})
    epoch(run, 0, params, @well)
    epoch(run, 1, params, %{@well | "loss" => 0.9})
    epoch(run, 2, one(params, :nan), %{@well | "loss" => :nan})
    epoch(run, 3, one(params, :infinity), %{@well | "validation_loss" => :infinity})
    all = %{@well | "loss" => :infinity, "accuracy" => :nan}
    epoch(run, 4, filled(params, :neg_infinity), all)
    epoch(run, 5, filled(params, 1.0e30), %{@well | "loss" => 1.0e30})
    epoch(run, 6, filled(params, :nan), Map.new(@well, fn {k, _} -> {k, :nan} end))
  end

  @doc "Two epochs that go well, and all the others NaN, to the end."
  def ends(model, run) do
    params = params(model)
    emit(:start, run, %{epochs: 5, optimizer: "adam"}, %{})
    for e <- 0..1, do: epoch(run, e, params, %{@well | "loss" => 1.0 - e / 10})

    for e <- 2..4,
        do: epoch(run, e, filled(params, :nan), Map.new(@well, fn {k, _} -> {k, :nan} end))

    emit(:done, run, %{epochs: 5}, %{})
  end

  @doc "The training goes on from before it broke."
  def recovers(model, run) do
    epoch(run, 7, params(model), @well)
    emit(:done, run, %{epochs: 8}, %{})
  end

  defp epoch(run, epoch, params, numbers) do
    for step <- 1..3 do
      norm = Map.put(numbers, "gradient_norm", numbers["loss"])
      emit(:step, run, %{step: 3 * epoch + step, epoch: epoch}, norm)
    end

    emit(:epoch, run, %{epoch: epoch, params: params, gradients: params}, numbers)
  end

  defp emit(type, run, meta, numbers),
    do: Tycho.emit(numbers, Map.merge(%{type: type, run: run}, meta))

  def params(model, seed \\ 1) do
    [{_, shape}] = model |> Axon.get_inputs() |> Map.to_list()
    {init, _} = Axon.build(model, seed: seed)
    init.(Nx.template(put_elem(shape, 0, 1), :f32), Axon.ModelState.empty()).data
  end

  defp filled(%Nx.Tensor{} = t, v), do: Nx.broadcast(Nx.tensor(v, type: Nx.type(t)), Nx.shape(t))
  defp filled(params, v), do: Map.new(params, fn {k, p} -> {k, filled(p, v)} end)

  # One weight only, as the first step that goes wrong may leave them.
  defp one(params, v) do
    {layer, %{"kernel" => k} = p} = Enum.at(params, 0)
    rank = Nx.rank(k)
    v = v |> Nx.tensor(type: Nx.type(k)) |> Nx.reshape(Tuple.duplicate(1, rank))
    %{params | layer => %{p | "kernel" => Nx.put_slice(k, List.duplicate(0, rank), v)}}
  end
end
