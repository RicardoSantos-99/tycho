defmodule Tycho.LRFinderTest do
  use ExUnit.Case, async: false
  import Kino.Test
  alias Tycho.LRFinder

  setup :configure_livebook_bridge

  test "suggest takes the rate of the lowest loss, with a margin" do
    lrs = for i <- 0..40, do: 1.0e-5 * :math.pow(10, i / 8)
    # flat, then a steep drop around 1e-3, a minimum near 1e-1, then explosion
    smooth = fn lr ->
      x = :math.log10(lr)

      cond do
        x < -3.5 -> 1.0
        x < -1 -> 1.0 - 0.36 * (x + 3.5)
        true -> 0.1 + (x + 1) ** 2
      end
    end

    points = for lr <- lrs, do: %{lr: lr, loss: smooth.(lr), smooth: smooth.(lr)}
    r = LRFinder.suggest(points)
    assert r.steepest > 1.0e-4 and r.steepest < 1.0e-1
    assert_in_delta :math.log10(r.min_loss), -2, 0.2
    assert r.suggestion == r.min_loss and r.clear
    refute r.lowest_at_end

    # Still falling at the last rate: where the rates are too big was not seen.
    falling = for lr <- lrs, do: %{lr: lr, smooth: 1.0 - :math.log10(lr) / 10}
    assert %{lowest_at_end: true, clear: true} = LRFinder.suggest(falling)

    assert %{suggestion: nil, steepest: nil, clear: false, lowest_at_end: false} =
             LRFinder.suggest([])

    assert %{clear: false} = LRFinder.suggest([%{lr: 0.1, smooth: 1.0}])
  end

  # The loss of a batch around 1, with the noise of the batches.
  defp noisy(n, fall) do
    {z, _} = Nx.Random.normal(Nx.Random.key(3), 0.0, 0.1, shape: {n})

    for {e, i} <- Enum.with_index(Nx.to_flat_list(z)) do
      x = -6 + 7 * i / (n - 1)
      %{lr: :math.pow(10, x), loss: 1.0 + e - fall.(x)}
    end
    |> Enum.map(&Map.put(&1, :smooth, &1.loss))
  end

  test "a loss that goes below zero does not stop the test" do
    {x, _} = Nx.Random.normal(Nx.Random.key(2), shape: {64, 3})
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1)
    # Minus how far the answers reach: from about 0 to far below.
    loss = fn _y, p -> Nx.mean(Nx.negate(Nx.tanh(p))) end
    data = Stream.zip(Nx.to_batched(x, 16), Nx.to_batched(x, 16))
    r = LRFinder.run(model, data, loss: loss, steps: 40, max: 1.0)
    assert length(r.points) == 40
    # (The smoothed one can still be on its way there: the weights start anywhere.)
    assert List.last(r.points).loss < 0
  end

  test "the noise from batch to batch is no fall, and does not move the suggestion" do
    refute LRFinder.suggest(noisy(100, fn _ -> 0.0 end)).clear

    # It falls from 1.0e-3 on, and is the lowest at 0.1.
    r = LRFinder.suggest(noisy(100, fn x -> if x < -3, do: 0.0, else: 0.8 - (x + 1) ** 2 / 5 end))
    assert r.clear
    assert_in_delta :math.log10(r.suggestion), -2, 0.4
    assert_in_delta :math.log10(r.steepest), -2.5, 0.8
  end

  test "runs on a real model, emits events and stops when the loss explodes" do
    parent = self()
    Tycho.listen(:test_lr, fn m, meta -> send(parent, {meta.type, m, meta}) end)

    {x, _} = Nx.Random.uniform(Nx.Random.key(0), -1.0, 1.0, shape: {256, 2})
    y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    data =
      Enum.zip(Nx.to_batched(x, 32) |> Enum.to_list(), Nx.to_batched(y, 32) |> Enum.to_list())

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(8, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    r =
      LRFinder.run(model, data,
        loss: :binary_cross_entropy,
        optimizer: :sgd,
        min: 1.0e-4,
        max: 100.0,
        steps: 60
      )

    assert length(r.points) in 11..60
    assert r.suggestion > 1.0e-4 and r.suggestion < 100.0
    assert Enum.all?(r.points, &(is_number(&1.loss) and is_number(&1.smooth)))
    assert_received {:lr_range_start, _, _}
    assert_received {:lr_range, %{"lr" => lr0}, _}
    assert_in_delta lr0, 1.0e-4, 1.0e-9
    assert_received {:lr_range_done, _, %{result: ^r}}

    Tycho.stop(:test_lr)
  end

  test "the chart marks the suggestion, or says what is wrong with it" do
    mark = &Tycho.Kino.LRFinder.mark/1
    good = mark.(%{suggestion: 0.01, clear: true, steepest: 0.03})
    assert %{lr: 0.01, kind: "suggestion", label: "suggested 1.0e-02", text: text} = good
    assert text =~ "fell fastest at 3.0e-02"

    assert %{lr: 0.01, kind: "unclear", label: "no clear fall", text: text} =
             mark.(%{suggestion: 0.01, clear: false, steepest: 0.03})

    assert text =~ "(1.0e-02) is chance" and not (text =~ "fastest")

    assert %{kind: "unclear", label: "1.0e-02 may diverge"} =
             mark.(%{suggestion: 0.01, clear: true, lowest_at_end: true})

    assert %{lr: nil, kind: "none"} = mark.(%{suggestion: nil, clear: false})
  end

  test "a page that opens midway has what the others have" do
    chart = Tycho.Kino.LRFinder.new(id: :test_lr_chart)
    assert %{points: [], mark: nil, range: nil} = connect(chart)
    Tycho.emit(%{}, %{type: :lr_range_start, min: 1.0e-3, max: 1.0})
    assert_broadcast_event(chart, "start", %{range: [1.0e-3, 1.0], points: []})
    m = %{"lr" => 0.1, "loss" => 9.0, "smooth" => 1.0, "shown" => 4.0}
    Tycho.emit(m, %{type: :lr_range})
    assert_broadcast_event(chart, "point", %{n: 0, point: [0.1, 9.0, 1.0, 4.0]})
    # Read back from a recording, or sent by another language.
    Tycho.emit(%{"lr" => 0.2, "loss" => :nan}, %{type: :lr_range})
    assert_broadcast_event(chart, "point", %{n: 1, point: [0.2, nil, nil, nil]})
    assert %{points: [[0.1 | _], [0.2 | _]], running: true} = connect(chart)
    Tycho.emit(%{}, %{type: :lr_range_done, result: %{suggestion: 0.01, min_loss: 0.002}})
    assert_broadcast_event(chart, "done", %{lr: 0.01})
    assert %{mark: %{lr: 0.01}, running: false} = connect(chart)
    Tycho.stop(:test_lr_chart)
  end

  test "a chart whose place another one took says so on itself" do
    old = Tycho.Kino.LRFinder.new(id: :test_lr_replaced)
    connect(old)
    _new = Tycho.Kino.LRFinder.new(id: :test_lr_replaced)
    assert_broadcast_event(old, "tycho_replaced", text)
    assert text =~ "no longer follows" and text =~ "id: :second"
    Tycho.stop(:test_lr_replaced)
  end

  test "a chart follows one test at a time, and says it leaves another out" do
    chart = Tycho.Kino.LRFinder.new(id: :test_lr_two)
    parent = self()

    test = fn loss ->
      spawn_link(fn ->
        Tycho.emit(%{}, %{type: :lr_range_start})
        send(parent, :started)
        receive do: (:go -> :ok)
        Tycho.emit(%{"lr" => 0.1, "loss" => loss, "smooth" => loss}, %{type: :lr_range})
        Tycho.emit(%{}, %{type: :lr_range_done, result: %{suggestion: loss, min_loss: loss}})
        send(parent, :done)
      end)
    end

    first = test.(1.0)
    assert_receive :started
    second = test.(2.0)
    assert_receive :started

    # (The widget has to see the second start before the first one is gone.)
    assert %{beside: "Another range test runs at the same time" <> _} = connect(chart)

    for pid <- [second, first] do
      send(pid, :go)
      assert_receive :done
    end

    assert %{points: [[0.1, 1.0, 1.0, nil]], mark: %{lr: 1.0}} = connect(chart)

    # The next one is shown.
    Tycho.emit(%{}, %{type: :lr_range_start})
    assert %{points: [], mark: nil, beside: nil} = connect(chart)
    Tycho.stop(:test_lr_two)
  end

  # Before each step the trainer averages the loss of every batch so far, in 32-bit floats;
  # a loss near 0 after a large one, taken back out of that average, came out below 0.
  test "each point has the loss of its batch, to the last bit" do
    x = Nx.iota({40, 1}, type: :f32)
    # The first batch far off, the others almost right.
    y = Nx.concatenate([Nx.broadcast(300.0, {4, 1}), Nx.broadcast(1.0e-3, {36, 1})])
    data = Enum.zip(Nx.to_batched(x, 4) |> Enum.to_list(), Nx.to_batched(y, 4) |> Enum.to_list())

    model =
      Axon.input("x", shape: {nil, 1})
      |> Axon.dense(1, kernel_initializer: :zeros, bias_initializer: :zeros)

    # The weights never move: the prediction is 0, the loss of a batch the mean of y².
    still = fn schedule ->
      Polaris.Optimizers.sgd(learning_rate: &Nx.multiply(schedule.(&1), 0))
    end

    r =
      LRFinder.run(model, data,
        loss: :mean_squared_error,
        optimizer: still,
        steps: 30,
        stop_factor: 1.0e9
      )

    expected =
      for {_, b} <- Stream.cycle(data) |> Enum.take(30),
          do: b |> Nx.pow(2) |> Nx.mean() |> Nx.to_number()

    assert Enum.map(r.points, & &1.loss) == expected
  end

  test "options it cannot use, and a loss that is not a number from the start, are said" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(0), shape: {64, 2})

    data =
      Enum.zip(Nx.to_batched(x, 16) |> Enum.to_list(), Nx.to_batched(x, 16) |> Enum.to_list())

    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2)
    run = &LRFinder.run(model, data, Keyword.merge([loss: :mean_squared_error], &1))

    for {opts, text} <- [
          {[steps: 10.5], ":steps must be an integer of 10 or more, got: 10.5"},
          {[steps: nil], ":steps must be an integer"},
          {[min: 0], "need numbers 0 < :min < :max"},
          {[max: :infinity], "got: min 1.0e-6, max :infinity"},
          {[max: 1.0e308], "from 1.0e-30 to 1.0e30"},
          {[stop_factor: 1], ":stop_factor must be a number above 1"},
          {[stop_factor: nil], ":stop_factor must be a number above 1"},
          {[optimizer: :nope], "no optimizer :nope in Polaris.Optimizers"},
          {[optimizer: Polaris.Optimizers.adam(learning_rate: 0.01)],
           "keeps its own learning rate"},
          {[optimizer: "adam"], "got: \"adam\""},
          {[
             loss: fn y, p ->
               Nx.add(Axon.Losses.mean_squared_error(y, p, reduction: :mean), Nx.Constants.nan())
             end
           ], "the loss was :nan from the first step"}
        ] do
      assert_raise ArgumentError, ~r/#{Regex.escape(text)}/, fn -> run.(opts) end
    end

    assert_raise ArgumentError, "the data has no batches", fn ->
      LRFinder.run(model, [], loss: :mean_squared_error)
    end
  end

  test "a loss that falls from the first rates, as with inputs not scaled, does fall" do
    # From 100,000 to 0.1 in the first quarter of the test.
    points = noisy(100, fn x -> 1 - 1.0e5 * 10 ** (-6 * min(1.0, (x + 6) / 1.5)) end)
    assert LRFinder.suggest(points).clear
  end

  test "suggest takes the points in any order, with string keys, and leaves out NaN" do
    points = noisy(100, fn x -> if x < -3, do: 0.0, else: 0.8 - (x + 1) ** 2 / 5 end)
    r = LRFinder.suggest(points)
    strings = for p <- points, do: Map.new(p, fn {k, v} -> {to_string(k), v} end)
    nan = List.insert_at(points, 40, %{lr: 1.0e-3, loss: :nan, smooth: :nan})

    for other <- [Enum.shuffle(points), strings, nan] do
      assert Map.delete(LRFinder.suggest(other), :points) == Map.delete(r, :points)
    end
  end
end
