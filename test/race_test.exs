defmodule Tycho.RaceTest do
  use ExUnit.Case, async: true

  alias Tycho.Race

  defp bowl do
    Race.function(fn x, y -> Nx.add(Nx.pow(x, 2), Nx.pow(y, 2)) end,
      x: {-2, 2},
      y: {-2, 2},
      minima: [{0, 0}],
      start: {1, 1},
      name: "bowl"
    )
  end

  test "the built-in functions have their minima where they say" do
    for name <- Race.functions() do
      f = Race.resolve(name)
      lowest = if name == :saddle, do: -0.25, else: 0.0

      for {x, y} <- f.minima do
        value = f.fun.(Nx.tensor(x), Nx.tensor(y)) |> Nx.to_number()
        assert_in_delta value, lowest, 1.0e-4, "#{name} at #{inspect({x, y})}"
      end

      surface = Race.surface(name, 11)
      assert length(surface.xs) == 11 and length(surface.zs) == 11
      assert Enum.all?(surface.zs, &(length(&1) == 11))
    end
  end

  test "plain gradient descent on a bowl: exact steps, reached on time" do
    # f = x² + y², gradient 2p: each SGD step multiplies p by (1 - 2·lr) = 0.8.
    race = Race.run(bowl(), [sgd: 0.1], steps: 30)
    [run] = race.runs
    assert length(run.points) == 31

    for {[x, y, f], k} <- Enum.with_index(run.points) do
      assert_in_delta x, 0.8 ** k, 1.0e-5
      assert_in_delta y, 0.8 ** k, 1.0e-5
      assert_in_delta f, 2 * 0.8 ** (2 * k), 1.0e-5
    end

    # Within 1% of the diagonal (√32 / 100) of (0, 0): √2 · 0.8^k ≤ 0.0566 from k = 15.
    assert run.status == :reached and run.at == 15
  end

  test "a learning rate too large diverges, and the path stops before it" do
    # Each step multiplies p by (1 - 2 · 1.5) = -2; beyond two map widths (|x| > 10) at
    # step 4.
    [run] = Race.run(bowl(), sgd: 1.5).runs
    assert run.status == :diverged and run.at == 4
    assert Enum.map(run.points, &hd/1) == [1.0, -2.0, 4.0, -8.0]
  end

  test "stuck in a local minimum, or at a saddle" do
    [run] = Race.run(:rastrigin, sgd: 0.002).runs
    assert run.status == :stuck and run.kind == :local_minimum
    [x, y, _] = List.last(run.points)
    assert_in_delta x, 4.0, 0.1
    assert_in_delta y, 3.0, 0.1

    # On the saddle's ridge (y = 0) the gradient never points off it.
    [run] = Race.run(:saddle, [sgd: 0.05], start: {1.5, 0.0}).runs
    assert run.status == :stuck and run.kind == :saddle
    [x, y, _] = List.last(run.points)
    assert abs(x) < 1.0e-3 and y == 0.0
  end

  test "still moving: plain SGD crawling along Rosenbrock's valley" do
    [run] = Race.run(:rosenbrock, sgd: 1.0e-3).runs
    assert run.status == :moving and run.at == nil
  end

  test "slowing down on a slope is still moving, not stuck" do
    # LAMB's trust ratio shrinks its steps as the point nears the origin: it settles at
    # (0.001, 0), where the gradient is 2. Adam pressed against a slope of Beale's
    # function settles where the curvature is a saddle's, but the gradient is 0.2.
    for {f, opts, start} <- [
          {:rosenbrock, [lamb: 0.05], nil},
          {:beale, [adam: 0.015], {1.05, -3.74}}
        ] do
      race = Race.run(f, opts, steps: 400, start: start || Race.resolve(f).start)
      [run] = race.runs

      assert run.status == :moving and run.kind == nil,
             "#{f}: #{inspect(Map.take(run, [:status, :at, :kind]))}"

      [a, b] = Enum.take(run.points, -2)
      assert Enum.take(a, 2) != Enum.take(b, 2)
    end
  end

  test "adamw decays the weights, adam does not" do
    # The first step of Adam is lr times the sign of the gradient; AdamW adds lr · 0.01 · p.
    [adam, adamw] = Race.run(bowl(), [adam: 0.1, adamw: 0.1], steps: 1).runs
    assert_in_delta hd(Enum.at(adam.points, 1)), 0.9, 1.0e-5
    assert_in_delta hd(Enum.at(adamw.points, 1)), 1 - 0.1 * (1 + 0.01), 1.0e-5
  end

  test "several optimizers, any Polaris optimizer by function" do
    race =
      Race.run(:himmelblau,
        momentum: 0.01,
        adam: 0.1,
        "adam slow": {&Polaris.Optimizers.adam/1, learning_rate: 0.001, b1: 0.5}
      )

    assert Enum.map(race.runs, & &1.name) == ["momentum", "adam", "adam slow"]
    assert Enum.map(race.runs, & &1.learning_rate) == [0.01, 0.1, 0.001]
    assert race.function.name == "Himmelblau"

    for run <- race.runs do
      [x, y, _] = hd(run.points)
      assert_in_delta x, -0.3, 1.0e-6
      assert_in_delta y, -0.9, 1.0e-6
    end
  end

  test "errors" do
    assert_raise ArgumentError, ~r/unknown function/, fn -> Race.run(:nope, sgd: 0.1) end
    assert_raise ArgumentError, ~r/unknown optimizer/, fn -> Race.run(:saddle, foo: 0.1) end
    assert_raise ArgumentError, ~r/range/, fn -> Race.function(fn x, _ -> x end, x: {1, 0}) end

    for {opts, message} <- [
          {[steps: 0], ~r/steps: must be an integer of 1 or more/},
          {[steps: -5], ~r/steps/},
          {[steps: 2.5], ~r/steps/},
          {[tolerance: 0], ~r/tolerance: must be a number above 0 and below 1/},
          {[tolerance: 2], ~r/tolerance/},
          {[start: {50, 50}], ~r/start: .* is off the map/},
          {[start: [1, 1]], ~r/start: expects points/}
        ] do
      assert_raise ArgumentError, message, fn -> Race.run(:saddle, [sgd: 0.01], opts) end

      assert_raise ArgumentError, message, fn ->
        Tycho.Kino.Race.new(:saddle, [sgd: 0.01], opts)
      end
    end

    for optimizers <- [[sgd: 0], [sgd: -0.01], [sgd: :x], [sgd: {1, 2}], []] do
      assert_raise ArgumentError, ~r/learning rate|optimizer/, fn ->
        Race.run(:saddle, optimizers)
      end
    end

    assert_raise ArgumentError, ~r/function of two tensors/, fn ->
      Race.function(fn x -> x end, x: {-1, 1}, y: {-1, 1})
    end

    assert_raise ArgumentError, ~r/minima: expects points/, fn ->
      Race.function(fn x, _ -> x end, x: {-1, 1}, y: {-1, 1}, minima: [1])
    end

    assert_raise ArgumentError, ~r/resolution/, fn -> Race.surface(:saddle, 1) end
  end
end

defmodule Tycho.Kino.RaceTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "each learning-rate slider moves its own optimizer, names alike or not" do
    widget = Tycho.Kino.Race.new(:saddle, [sgd: 0.01, sgd: 0.05], steps: 20)
    _ = connect(widget)
    assert_broadcast_event(widget, "race", %{race: %{runs: [_, _]}}, 5000)

    push_event(widget, "lr", %{"i" => 1, "lr" => 0.002})

    assert_broadcast_event(
      widget,
      "race",
      %{race: %{runs: [%{lr: 0.01, lr0: 0.01}, %{lr: 0.002, lr0: 0.05}]}},
      5000
    )
  end

  test "runs the race, and again on each change" do
    widget = Tycho.Kino.Race.new(:himmelblau, [sgd: 0.01, adam: 0.1], steps: 50)
    _ = connect(widget)

    assert_broadcast_event(
      widget,
      "race",
      %{race: %{name: "Himmelblau", runs: [sgd, _]}} = first,
      5000
    )

    assert length(first.surface.xs) == 71
    assert sgd.lr == 0.01 and sgd.lr0 == 0.01 and length(sgd.points) <= 51
    assert Enum.all?(first.race.minima, fn [_, _, f] -> abs(f) < 1.0e-3 end)

    push_event(widget, "lr", %{"i" => 0, "lr" => 0.002})
    assert_broadcast_event(widget, "race", %{race: %{runs: [%{lr: 0.002, lr0: 0.01}, _]}}, 5000)

    push_event(widget, "start", %{"x" => 1.0, "y" => 1.0})
    assert_broadcast_event(widget, "race", %{race: %{start: [1.0, 1.0]}}, 5000)

    push_event(widget, "function", %{"name" => "saddle"})

    assert_broadcast_event(
      widget,
      "race",
      %{function: "saddle", race: %{name: "Saddle", start: [1.8, 1.0e-3]}, surface: %{}},
      5000
    )
  end
end
