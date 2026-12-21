defmodule Tycho.SharpnessTest do
  use ExUnit.Case, async: true
  alias Tycho.Sharpness

  # A quadratic bowl: loss = Σ c·(w − 1)², minimum at w = 1; larger c is sharper.
  defp bowl(c) do
    fn params ->
      params["d"]["kernel"] |> Nx.subtract(1.0) |> Nx.pow(2) |> Nx.sum() |> Nx.multiply(c)
    end
  end

  defp params,
    do: %{"d" => %{"kernel" => Nx.broadcast(1.0, {4, 3}), "bias" => Nx.broadcast(0.0, {3})}}

  test "a sharper bowl climbs earlier and has a shorter reach" do
    flat = Sharpness.profile(params(), evaluate: bowl(1.0), directions: 8)
    sharp = Sharpness.profile(params(), evaluate: bowl(100.0), directions: 8)

    assert flat.base == 0.0 and sharp.base == 0.0
    assert length(flat.directions) == 8 and length(hd(flat.directions)) == length(flat.radii)
    assert Enum.zip(flat.median, sharp.median) |> Enum.all?(fn {f, s} -> s >= f end)
    assert sharp.reach < flat.reach

    # Loss = c·r²·‖w‖² along a filter-normalized direction: ‖w‖² = 12, so 0.1 at r = √(0.1/12c),
    # between two radii and below the first.
    assert_in_delta sharp.reach, :math.sqrt(0.1 / 1200), 1.0e-6
    assert_in_delta flat.reach, :math.sqrt(0.1 / 12), 1.0e-6
    early = Sharpness.profile(params(), evaluate: bowl(1.0e4), directions: 2)
    assert_in_delta early.reach, :math.sqrt(0.1 / 1.2e5), 1.0e-6
    assert Enum.all?(Enum.zip(flat.low, flat.high), fn {l, h} -> l <= h end)
  end

  test "reach is nil when the loss never rises enough, and handles non-finite losses" do
    still = Sharpness.profile(params(), evaluate: fn _ -> 0.5 end, directions: 2)
    assert still.reach == nil

    exploding =
      Sharpness.profile(params(),
        evaluate: fn p ->
          if Nx.to_number(Nx.sum(p["d"]["kernel"])) == 12.0, do: 0.1, else: :nan
        end,
        directions: 2
      )

    assert exploding.median |> hd() == nil
    assert exploding.reach == hd(exploding.radii)
  end

  test "a ReLU layer scaled up and the next one down keeps its profile" do
    model =
      Axon.input("x", shape: {nil, 3})
      |> Axon.dense(8, activation: :relu)
      |> Axon.dense(1)

    {init, _} = Axon.build(model, seed: 3)
    p = init.(Nx.template({1, 3}, :f32), Axon.ModelState.empty()).data
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {100, 3})
    y = x |> Nx.sum(axes: [1], keep_axes: true) |> Nx.max(0)

    scaled = fn a ->
      %{
        p
        | "dense_0" => Map.new(p["dense_0"], fn {k, t} -> {k, Nx.multiply(t, a)} end),
          "dense_1" => %{p["dense_1"] | "kernel" => Nx.divide(p["dense_1"]["kernel"], a)}
      }
    end

    [one, small, large] =
      for a <- [1.0, 0.01, 100.0],
          do:
            Sharpness.profile(scaled.(a),
              model: model,
              data: {x, y},
              loss: :mean_squared_error,
              directions: 6
            )

    for other <- [small, large] do
      assert_in_delta other.reach, one.reach, 1.0e-5

      for {a, b} <- Enum.zip(other.median, one.median),
          do: assert_in_delta(a, b, 1.0e-4 * max(1.0, b))
    end
  end

  test "options that make no sense, and weights with nothing to move, raise before any work" do
    bowl = [evaluate: bowl(1.0)]

    for {opts, message} <- [
          {[radii: []], "radii: must be a list of growing numbers above 0"},
          {[radii: [0.0, 0.1]], "radii: must be"},
          {[radii: [0.5, 0.1]], "radii: must be"},
          {[radii: 0.1], "radii: must be"},
          {[directions: 0], "directions: must be an integer of 1 or more"},
          {[directions: 1.5], "directions: must be"},
          {[rise: 0], "rise: must be a number above 0"},
          {[seed: :x], "seed: must be an integer"},
          {[on_progress: 3], "on_progress: must be a function of 2 arguments"}
        ] do
      assert_raise ArgumentError, ~r/#{Regex.escape(message)}/, fn ->
        Sharpness.profile(params(), opts ++ bowl)
      end
    end

    assert_raise ArgumentError, ~r/these weights have none/, fn ->
      Sharpness.profile(%{"d" => %{"bias" => Nx.tensor([1.0, 2.0])}}, bowl)
    end

    assert_raise ArgumentError, ~r/no floating-point tensor/, fn ->
      Sharpness.profile(%{"d" => %{"kernel" => Nx.tensor([[1, 2]])}}, bowl)
    end
  end

  test "with a model and data" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {50, 2})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    p =
      Sharpness.profile(state,
        model: model,
        data: {x, y},
        loss: :binary_cross_entropy,
        directions: 3
      )

    assert is_float(p.base) and length(p.median) == 10
  end
end

defmodule Tycho.Kino.SharpnessTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "measures each run when it ends, and weights given directly" do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {40, 2})
    y = x[[.., 0]] |> Nx.greater(0.5) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    widget =
      Tycho.Kino.Sharpness.new(model, x, y,
        loss: :binary_cross_entropy,
        directions: 4,
        id: :sharpness_test
      )

    data = connect(widget)
    assert data.results == []

    Tycho.emit(%{}, %{type: :start, run: "a", params: state.data})
    Tycho.emit(%{}, %{type: :epoch, run: "a", epoch: 0, params: state.data})
    Tycho.emit(%{}, %{type: :done, run: "a", status: :completed})

    assert_broadcast_event(
      widget,
      "state",
      %{results: [%{run: "a", epoch: 0, directions: d}]},
      10_000
    )

    assert length(d) == 4

    Tycho.Kino.Sharpness.measure(widget, "b", state)

    assert_broadcast_event(
      widget,
      "state",
      %{results: [%{run: "a"}, %{run: "b", epoch: nil}]},
      10_000
    )

    Tycho.emit(%{}, %{type: :done, run: "c", status: :completed})
    assert_broadcast_event(widget, "state", %{error: "c ended without weights" <> _}, 2000)

    Tycho.stop(:sharpness_test)
  end

  defp small do
    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(3, activation: :tanh)
      |> Axon.dense(1)

    {init, _} = Axon.build(model, seed: 0)
    p = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty()).data
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {40, 2})
    {model, p, x, Nx.sum(x, axes: [1], keep_axes: true)}
  end

  defp scaled(p, a), do: put_in(p, ["dense_1", "kernel"], Nx.multiply(p["dense_1"]["kernel"], a))

  defp results(widget) do
    Enum.find_value(1..500, fn _ ->
      a = :sys.get_state(widget.pid).ctx.assigns
      if a.job == nil and a.queue == [], do: a, else: Process.sleep(10) && nil
    end)
  end

  test "each run is measured from its own last weights, or said why not" do
    {model, p, x, y} = small()

    base = fn q ->
      Tycho.Sharpness.profile(q,
        model: model,
        data: {x, y},
        loss: :mean_squared_error,
        directions: 2
      ).base
    end

    id = :sharpness_own
    w = Tycho.Kino.Sharpness.new(model, x, y, loss: :mean_squared_error, directions: 2, id: id)
    connect(w)

    # Epochs without weights: not measured from the starting ones.
    Tycho.emit(%{}, %{type: :start, run: "z", epoch: 0, params: p})
    Tycho.emit(%{}, %{type: :epoch, run: "z", epoch: 0})
    Tycho.emit(%{}, %{type: :done, run: "z"})
    a = results(w)
    assert a.results == [] and a.error == "z ended without weights in its epoch events"

    # Stopped in its first epoch: the weights it started from are not where it ended.
    Tycho.emit(%{}, %{type: :start, run: "s", epoch: 0, params: p})
    Tycho.emit(%{}, %{type: :step, run: "s", epoch: 0, step: 1})
    Tycho.emit(%{}, %{type: :done, run: "s", status: :halted})
    a = results(w)
    assert a.results == [] and a.error == "s ended before the end of its first epoch"

    # Resumed, and stopped before another epoch ends: where the one before left it.
    Tycho.emit(%{}, %{type: :start, run: "g", epoch: 3, params: p})
    Tycho.emit(%{}, %{type: :done, run: "g", status: :halted})
    assert [%{run: "g", epoch: 2}] = results(w).results
    :sys.replace_state(w.pid, fn s -> put_in(s.ctx.assigns.results, []) end)

    # Resumed from an epoch: its last weights, with the epoch they are of.
    Tycho.emit(%{}, %{type: :start, run: "r", epoch: 0, params: scaled(p, 0.5)})
    Tycho.emit(%{}, %{type: :epoch, run: "r", epoch: 0, params: p})
    Tycho.emit(%{}, %{type: :done, run: "r", status: :stopped})
    Tycho.emit(%{}, %{type: :start, run: "r", epoch: 1, params: p})
    Tycho.emit(%{}, %{type: :epoch, run: "r", epoch: 1, params: scaled(p, 2.0)})
    Tycho.emit(%{}, %{type: :done, run: "r"})
    assert [%{run: "r", epoch: 1} = r] = results(w).results
    assert_in_delta r.base, base.(scaled(p, 2.0)), 1.0e-6

    # Weights that give NaN: said, not drawn.
    nan = put_in(p, ["dense_1", "kernel"], Nx.broadcast(:nan, {3, 1}))
    Tycho.emit(%{}, %{type: :start, run: "n", epoch: 0, params: p})
    Tycho.emit(%{}, %{type: :epoch, run: "n", epoch: 0, params: nan})
    Tycho.emit(%{}, %{type: :done, run: "n"})
    a = results(w)
    assert Enum.map(a.results, & &1.run) == ["r"]
    assert a.error == "n: the loss at its last weights (epoch 1) is not a number"

    # A layer missing: the error, without the stack.
    Tycho.emit(%{}, %{type: :start, run: "part", epoch: 0, params: Map.take(p, ["dense_0"])})
    Tycho.emit(%{}, %{type: :epoch, run: "part", epoch: 0, params: Map.take(p, ["dense_0"])})
    Tycho.emit(%{}, %{type: :done, run: "part"})
    a = results(w)

    assert a.error =~
             ~r/^part: (the weights have no "dense_1"|parameter "kernel" for layer: "dense_1")/

    refute a.error =~ "lib/"

    assert_raise ArgumentError, ~r/params must be a map of weights/, fn ->
      Tycho.Kino.Sharpness.measure(w, "given", :foo)
    end

    Tycho.stop(id)
  end

  test "two trainings with the same name at once are not mixed" do
    {model, p, x, y} = small()
    id = :sharpness_same
    w = Tycho.Kino.Sharpness.new(model, x, y, loss: :mean_squared_error, directions: 2, id: id)
    connect(w)
    me = self()

    held = fn a ->
      spawn(fn ->
        Tycho.emit(%{}, %{type: :start, run: "same", epoch: 0, params: scaled(p, a)})
        Tycho.emit(%{}, %{type: :epoch, run: "same", epoch: 0, params: scaled(p, a)})
        send(me, {:sent, a})
        receive do: (:end -> Tycho.emit(%{}, %{type: :done, run: "same"}))
        send(me, {:ended, a})
      end)
    end

    one = held.(0.5)
    receive do: ({:sent, 0.5} -> :ok)

    # Messages of two processes may arrive in any order: the widget has seen the first.
    Enum.find(1..200, fn _ ->
      entry = :sys.get_state(w.pid).ctx.assigns.last["same"]
      if entry != nil and entry.epoch == 0, do: true, else: Process.sleep(10) && false
    end) || flunk("the widget never saw the first training")

    two = held.(2.0)
    receive do: ({:sent, 2.0} -> :ok)

    Enum.find(1..200, fn _ ->
      if MapSet.size(:sys.get_state(w.pid).ctx.assigns.left) == 1,
        do: true,
        else: Process.sleep(10) && false
    end) || flunk("the widget never left the second training out")

    send(one, :end)
    receive do: ({:ended, 0.5} -> :ok)
    send(two, :end)
    receive do: ({:ended, 2.0} -> :ok)

    a = results(w)

    own =
      Tycho.Sharpness.profile(scaled(p, 0.5),
        model: model,
        data: {x, y},
        loss: :mean_squared_error,
        directions: 2
      )

    assert [%{run: "same", base: measured}] = a.results
    assert_in_delta measured, own.base, 1.0e-6

    assert a.notes == [
             "same trains twice at the same time, and the second is not measured: give each training its own run: name."
           ]

    Tycho.stop(id)
  end

  test "run: keeps one run, and options are checked when the widget is made" do
    {model, p, x, y} = small()

    new = fn opts ->
      Tycho.Kino.Sharpness.new(model, x, y, opts ++ [loss: :mean_squared_error, directions: 2])
    end

    for {opts, message} <- [
          {[runs: "a"],
           "runs: must be a list of run names, got: \"a\" (for one run, run: \"a\")"},
          {[runs: ["a"], run: "a"], "give :runs or :run, not both"},
          {[directions: 0], "directions: must be an integer of 1 or more"},
          {[radii: []], "radii: must be a list of growing numbers above 0"},
          {[rise: -1], "rise: must be a number above 0"}
        ] do
      assert_raise ArgumentError, ~r/#{Regex.escape(message)}/, fn -> new.(opts) end
    end

    w = new.(run: :b, id: :sharpness_one)
    connect(w)

    for run <- [:a, :b] do
      Tycho.emit(%{}, %{type: :start, run: run, epoch: 0, params: p})
      Tycho.emit(%{}, %{type: :epoch, run: run, epoch: 0, params: p})
      Tycho.emit(%{}, %{type: :done, run: run})
    end

    assert [%{run: "b"}] = results(w).results
    Tycho.stop(:sharpness_one)
  end
end
