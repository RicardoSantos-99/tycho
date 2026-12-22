defmodule Tycho.PositionsTest do
  # Models with an answer for each position of a row: a class per pixel, a tag per word.
  use ExUnit.Case, async: false

  alias Tycho.{Args, Calibration, Embeddings, Examples, Health, Regression, Slices, Versus}

  @n 60

  setup_all do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {@n, 8, 8, 1})
    mask = Nx.greater(x, 0.8) |> Nx.squeeze(axes: [3]) |> Nx.as_type(:u8)
    hot = Nx.equal(Nx.new_axis(mask, -1), Nx.iota({2})) |> Nx.as_type(:u8)
    model = net(2, :softmax)
    {init, _} = Axon.build(model)
    params = init.(Nx.template({1, 8, 8, 1}, :f32), Axon.ModelState.empty())
    %{x: x, mask: mask, hot: hot, model: model, params: params}
  end

  defp net(outputs, act) do
    Axon.input("x", shape: {nil, 8, 8, 1})
    |> Axon.conv(4, kernel_size: 3, padding: :same, activation: :relu)
    |> Axon.conv(outputs, kernel_size: 1, activation: act)
  end

  test "which shapes have an answer for each position" do
    for s <- [{9, 8, 8}, {9, 8, 8, 1}, {9, 8, 8, 3}, {9, 5, 2}, {9, 4, 4, 4}],
        do: assert(Args.positions?(s))

    for s <- [{9}, {9, 1}, {9, 5}, {9, 1, 5}, {9, 1, 1, 5}, {9, 5, 1}, {9, 1, 1}],
        do: refute(Args.positions?(s))
  end

  test "what measures one answer per row says so, and does not read the corner", c do
    one = ~r/one answer per row/

    for y <- [c.mask, c.hot, Nx.new_axis(c.mask, -1)] do
      for call <- [
            fn -> Slices.find(c.x, y, Nx.broadcast(0.5, {@n, 1}), min_size: 5) end,
            fn -> Tycho.Kino.Slices.new(c.model, c.x, y) end,
            fn -> Tycho.Kino.Regression.new(c.model, c.x, y) end,
            fn -> Regression.track(c.model, c.x, y) end,
            fn -> Regression.targets!(y) end,
            fn -> Tycho.Kino.Confusion.new(c.model, c.x, y) end,
            fn -> Tycho.Kino.Examples.new(c.model, c.x, y) end,
            fn -> Tycho.Kino.Calibration.new(c.model, c.x, y) end,
            fn -> Tycho.Kino.Threshold.new(c.model, c.x, y) end,
            fn -> Examples.labels!(y) end,
            fn -> Calibration.track(c.model, c.x, y) end,
            fn ->
              Versus.models([a: {c.model, c.params}, b: {c.model, c.params}], c.x, y)
            end
          ],
          do: assert_raise(ArgumentError, one, call)

      assert_raise ArgumentError, ~r/colored by one value per row/, fn -> Embeddings.labels(y) end

      assert_raise ArgumentError, ~r/colored by one value per row/, fn ->
        Tycho.Kino.Embeddings.new(c.model, c.x, y, classes: ["a", "b"])
      end
    end

    # A label for each row, and a model that answers for each pixel.
    y = Nx.remainder(Nx.iota({@n}), 2)

    for new <- [
          &Tycho.Kino.Slices.new/3,
          &Tycho.Kino.Confusion.new/3,
          &Tycho.Kino.Examples.new/3,
          &Tycho.Kino.Calibration.new/3
        ],
        do: assert_raise(ArgumentError, one, fn -> new.(c.model, c.x, y) end)

    assert_raise ArgumentError, one, fn -> Tycho.Kino.Attribution.new(c.model, c.x) end
  end

  test "a position that is asked for, or alone, is measured", c do
    corner = c.mask[[.., 0, 0]]
    assert Regression.targets!(c.mask, output: 0) == Enum.map(Nx.to_list(corner), &(&1 * 1.0))
    alone = Axon.nx(c.model, & &1[[.., 0, 0]])
    assert %Kino.JS.Live{} = Tycho.Kino.Slices.new(alone, c.x, corner)
    assert %Kino.JS.Live{} = Tycho.Kino.Attribution.new(alone, c.x, y: corner)
    # Several numbers per row are read as before.
    assert Regression.targets!(Nx.tensor([[1, 2], [3, 5]])) == [1.0, 3.0]
    assert Embeddings.labels(Nx.tensor([[1.5, 2], [3, 5]])) == {:values, [1.5, 3.0]}
  end

  test "the maps of a convolution, without a prediction for the picture", c do
    w = Tycho.Kino.Conv.new(c.model, c.x, id: :positions_conv, classes: ["a", "b"])
    assert %Kino.JS.Live{} = w
    y = Nx.remainder(Nx.iota({@n}), 2)

    assert_raise ArgumentError, ~r/one answer per row/, fn ->
      Tycho.Kino.Conv.new(c.model, c.x, y: y)
    end
  end

  test "the check of the data says what the targets are", c do
    for y <- [c.mask, c.hot] do
      f = Enum.find(Tycho.Data.check(c.x, y).findings, &(&1.id == "several_outputs"))
      assert f.detail =~ "an answer for each position of a row"
      refute f.hint =~ "y[["
    end
  end

  test "how often always saying the most common class is right, of the positions", c do
    b = &Tycho.Axon.baseline/1
    share = 1 - Nx.to_number(Nx.mean(c.mask))
    total = @n * 64

    for y <- [c.mask, c.hot, Nx.new_axis(c.mask, -1), Nx.as_type(c.mask, :f32)] do
      assert %{rows: ^total, accuracy: a, positions: true} = b.(y)
      assert_in_delta a, share, 1.0e-6
    end

    # Pictures to predict are no classes.
    assert b.(c.x) == nil
    assert b.(Nx.subtract(c.mask, 1) |> Nx.as_type(:s8) |> Nx.subtract(1)) == nil
  end

  # Axon loses the averages of a batch norm whose branch comes before the layer it started from.
  test "a batch norm whose averages were never written, and no overfitting for it" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), 3.0, 2.0, shape: {40, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)
    me = self()
    Tycho.listen(:averages, fn m, meta -> if meta.type == :epoch, do: send(me, {m, meta}) end)
    on_exit(fn -> Tycho.stop(:averages) end)
    bn = fn n, name -> n |> Axon.dense(4) |> Axon.batch_norm(name: name) end
    stem = Axon.input("x", shape: {nil, 4}) |> bn.("stem")

    alerts = fn model ->
      model
      |> Axon.Loop.trainer(:mean_squared_error, :adam, log: 0)
      |> Tycho.Axon.attach()
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

      for e <- 1..2, reduce: Health.new() do
        s ->
          assert_receive {_, meta}, 5000
          # The losses of an overfitting.
          m = %{"loss" => 1.0 / e, "validation_loss" => e * 1.0}
          s = Health.observe(s, m, meta)

          Enum.reduce(1..3, s, fn i, s ->
            m = %{"loss" => 0.5 / e - i * 0.01, "validation_loss" => e + i * 0.5}
            Health.observe(s, m, %{meta | epoch: e * 10 + i})
          end)
      end
      |> Health.alerts()
      |> Enum.filter(& &1.active)
    end

    found = alerts.(Axon.add(bn.(stem, "branch"), stem) |> Axon.dense(1))
    assert %{level: "critical"} = a = Enum.find(found, &(&1.id == "stuck_averages"))
    assert a.title == "branch never updates its averages"
    refute "overfitting" in Enum.map(found, & &1.id)

    found = alerts.(Axon.add(stem, bn.(stem, "branch")) |> Axon.dense(1))
    refute "stuck_averages" in Enum.map(found, & &1.id)
    assert "overfitting" in Enum.map(found, & &1.id)
  end

  test "the validation accuracy of masks, and the warning of one that only says background", c do
    me = self()
    Tycho.listen(:positions, fn m, meta -> if meta.type == :epoch, do: send(me, {m, meta}) end)
    on_exit(fn -> Tycho.stop(:positions) end)
    # Of a sigmoid, one-hot and as indices: always background.
    dark = &Axon.nx(&1, fn t -> Nx.multiply(t, 1.0e-3) end)
    soft = Axon.nx(net(2, :softmax), &Nx.add(Nx.multiply(&1, 0.01), Nx.tensor([0.9, 0.09])))
    sparse = &Axon.Losses.categorical_cross_entropy(&1, &2, sparse: true, reduction: :mean)
    share = 1 - Nx.to_number(Nx.mean(c.mask))

    for {model, y, loss} <- [
          {dark.(net(1, :sigmoid)), Nx.new_axis(c.mask, -1), :binary_cross_entropy},
          {soft, c.hot, :categorical_cross_entropy},
          {soft, Nx.new_axis(c.mask, -1), sparse}
        ] do
      loss =
        if is_atom(loss), do: &apply(Axon.Losses, loss, [&1, &2, [reduction: :mean]]), else: loss

      model
      |> Axon.Loop.trainer(loss, Polaris.Optimizers.sgd(learning_rate: 0.0), log: 0)
      |> Tycho.Axon.attach(
        model: model,
        loss: loss,
        validation: {c.x, y},
        metrics: [:accuracy]
      )
      |> Axon.Loop.run([{c.x, y}], Axon.ModelState.empty(), epochs: 3)

      state =
        for _ <- 1..3, reduce: Health.new() do
          s ->
            assert_receive {m, meta}, 5000
            assert_in_delta m["validation_accuracy"], share, 1.0e-4
            Health.observe(s, m, meta)
        end

      assert [a] = Enum.filter(Health.alerts(state), &(&1.id == "one_class"))
      assert a.hint =~ "IoU" and not (a.hint =~ "Confusion")
    end
  end
end
