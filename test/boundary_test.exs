defmodule Tycho.Kino.BoundaryTest do
  # The widgets listen to any training, so to those of the other tests.
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog

  alias Tycho.Kino.Boundary

  defp x, do: Nx.tensor([[-1.0, 0.0], [-2.0, 1.0], [1.0, 0.5], [2.0, -1.0]])

  defp weights(kernel, bias \\ [0.0]) do
    layer = %{"kernel" => Nx.tensor(kernel)}
    %{"dense_0" => if(bias, do: Map.put(layer, "bias", Nx.tensor(bias)), else: layer)}
  end

  defp epoch(run, epoch, params),
    do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: epoch, params: params})

  # What a page gets.
  defp page(widget) do
    ref = widget.ref
    send(widget.pid, {:connect, self(), %{origin: "test", ref: ref}})
    assert_receive {:connect_reply, data, %{ref: ^ref}}
    data
  end

  defp line(widget),
    do: for([a, b] <- page(widget).now.line, do: {Float.round(a, 4), Float.round(b, 4)})

  defp classes(widget), do: for([_, _, class] <- page(widget).points, do: class)

  defp said(widget) do
    %{about: about, now: now, left: left} = page(widget)
    Enum.join(about ++ Enum.reject([now.why, left], &is_nil/1), " ")
  end

  test "the line where the sigmoid is a half, cut at the edges of the chart" do
    w = Boundary.new(x(), Nx.tensor([0, 0, 1, 1]), id: :boundary_line)
    # The points go from -2 to 2 and from -1 to 1, and the chart a tenth further.
    epoch("a", 0, weights([[1.0], [2.0]], [0.5]))
    assert line(w) == [{-2.4, 0.95}, {1.9, -1.2}]
    assert page(w).now.epoch == 0

    for {params, ends} <- [
          {weights([[1.0], [0.0]], [0.5]), [{-0.5, -1.2}, {-0.5, 1.2}]},
          {weights([[0.0], [1.0]], [0.5]), [{-2.4, -0.5}, {2.4, -0.5}]},
          # Small ones are weights as any other, and so are those without a bias.
          {weights([[1.0e-10], [2.0e-10]]), [{-2.4, 1.2}, {2.4, -1.2}]},
          {weights([[1.0], [2.0]], nil), [{-2.4, 1.2}, {2.4, -1.2}]}
        ] do
      epoch("a", 1, params)
      assert line(w) == ends
      assert said(w) == ""
    end

    Tycho.stop(:boundary_line)
  end

  test "says why there is no line, and goes on" do
    w = Boundary.new(x(), Nx.tensor([0, 0, 1, 1]), id: :boundary_none)
    two = Map.put(weights([[1.0, 2.0], [0.0, 1.0]], [0.5, 0.0]), "dense_1", weights([[1.0]]))
    two = Map.update!(two, "dense_1", & &1["dense_0"])

    log =
      capture_log(fn ->
        for {params, why} <- [
              {nil, "sends no weights"},
              {%{}, "no dense layer"},
              {weights([[0.0], [0.0]], [0.5]), "Both weights are 0"},
              {weights([[:nan], [0.0]]), "NaN or infinite"},
              {weights([[1.0, 2.0, 3.0], [0.0, 1.0, 2.0]], [0.5, 0.0, 0.0]), "weights of 2×3"},
              {weights([[1.0], [0.0], [1.0]]), "weights of 3×1"},
              {weights([[1.0], [0.1]], [50.0]), "outside the chart"},
              {two, "2 layers with weights (dense_0, dense_1)"}
            ] do
          epoch("a", 0, weights([[1.0], [2.0]]))
          assert line(w) != []
          epoch("a", 1, params)
          assert line(w) == []
          assert said(w) =~ why
        end
      end)

    refute log =~ "detached"
    epoch("a", 2, weights([[1.0], [2.0]]))
    assert line(w) != []
    assert said(w) == ""
    Tycho.stop(:boundary_none)

    w = Boundary.new(x(), Nx.tensor([0, 0, 1, 1]), id: :boundary_layer, layer: "out")
    epoch("a", 0, weights([[1.0], [2.0]]))
    assert said(w) =~ "no dense layer out"
    epoch("a", 1, Map.put(two, "out", weights([[1.0], [2.0]])["dense_0"]))
    assert line(w) == [{-2.4, 1.2}, {2.4, -1.2}]
    Tycho.stop(:boundary_layer)
  end

  test "follows one training, starts over with it, and says when it is replaced" do
    y = Nx.tensor([0, 0, 1, 1])
    w = Boundary.new(x(), y, id: :boundary_two)
    epoch("a", 0, weights([[1.0], [2.0]]))
    Task.await(Task.async(fn -> epoch("b", 0, weights([[-1.0], [2.0]])) end))
    assert line(w) == [{-2.4, 1.2}, {2.4, -1.2}]
    assert said(w) =~ "b trains at the same time as a"

    Tycho.emit(%{}, %{type: :start, run: "a"})
    assert {line(w), page(w).now.epoch, said(w)} == {[], nil, ""}

    Boundary.new(x(), y, id: :boundary_two)
    page(w)
    assert :sys.get_state(w.pid).ctx.assigns.tycho_replaced
    Tycho.stop(:boundary_two)
  end

  test "labels as 0 and 1, -1 and 1, a column or one-hot" do
    for {y, classes} <- [
          {[0, 0, 1, 1], [0, 0, 1, 1]},
          {[[0.0], [0.0], [1.0], [1.0]], [0, 0, 1, 1]},
          {[[1, 0], [1, 0], [0, 1], [0, 1]], [0, 0, 1, 1]},
          {[-1, -1, 1, 1], [-1, -1, 1, 1]},
          {[1, 1, 1, 1], [1, 1, 1, 1]}
        ] do
      assert classes(Boundary.new(x(), Nx.tensor(y), id: :boundary_labels)) == classes
    end

    for {y, message} <- [
          {[0, 1, 2, 1], ~r/a label is 2/},
          {[0.4, 0.0, 1.0, 1.0], ~r/needs class labels/},
          {[[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]], ~r/each of 3 classes/}
        ] do
      assert_raise ArgumentError, message, fn ->
        Boundary.new(x(), Nx.tensor(y), id: :boundary_labels)
      end
    end

    assert_raise ArgumentError, ~r/x must have shape {samples, 2}/, fn ->
      Boundary.new(Nx.iota({4, 3}), Nx.tensor([0, 0, 1, 1]), id: :boundary_labels)
    end

    Tycho.stop(:boundary_labels)
  end

  test "rows it does not draw are counted" do
    x = Nx.tensor([[:nan, 0.0], [-2.0, 1.0], [1.0, 0.5], [2.0, -1.0]])
    w = Boundary.new(x, Nx.tensor([0, 0, 1, 1]), id: :boundary_rows)
    assert length(page(w).points) == 3
    assert said(w) =~ "1 of the 4 rows"

    many = Nx.iota({6000, 2}, type: :f32)
    w = Boundary.new(many, Nx.remainder(Nx.iota({6000}), 2), id: :boundary_rows)
    assert length(page(w).points) == 5000
    assert said(w) =~ "5000 of the 6000 rows"
    Tycho.stop(:boundary_rows)
  end
end
