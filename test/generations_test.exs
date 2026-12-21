defmodule Tycho.Kino.GenerationsTest do
  use ExUnit.Case, async: false
  alias Tycho.Kino.Generations

  test "summary computes quartiles and samples large populations" do
    r = Generations.summary(%{generation: 2, fitness: Enum.map(0..999, &(&1 / 1.0))})
    assert r.g == 2 and r.n == 1000
    assert r.best == 999.0 and r.worst == 0.0
    assert_in_delta r.mean, 499.5, 1.0e-9
    assert r.q1 == 250.0 and r.median == 500.0 and r.q3 == 749.0
    assert length(r.points) == 200
    assert hd(r.points) == 0.0 and List.last(r.points) == 999.0
    assert r.div == nil
  end

  test "widget receives generations without crashing" do
    w = Generations.new(id: :test_generations, range: {0, 1})

    for g <- 0..4 do
      Tycho.Genetic.generation(g, Enum.map(1..30, &(&1 / 30 * g / 4)),
        population: Nx.iota({30, 5})
      )
    end

    assert Process.alive?(w.pid)

    assert :telemetry.list_handlers([:tycho, :event])
           |> Enum.any?(&(&1.id == :test_generations))

    Tycho.stop(:test_generations)

    assert_raise ArgumentError, ~r/:range/, fn -> Generations.new(id: :t, range: {1, 0}) end
  end

  defp history(w) do
    send(w.pid, {:connect, self(), %{ref: w.ref, origin: inspect(self())}})

    receive do
      {:connect_reply, data, %{ref: ref}} when ref == w.ref ->
        {Enum.map(data.history, &{&1.g, &1.best}), data.left}
    after
      5000 -> flunk("no reply")
    end
  end

  defp wait(w, n) do
    Enum.reduce_while(1..100, nil, fn _, _ ->
      {h, _} = got = history(w)
      if length(h) >= n, do: {:halt, got}, else: Process.sleep(10) && {:cont, got}
    end)
  end

  test "it follows one evolution: run again, it starts over" do
    w = Generations.new(id: :test_generations_again)
    for g <- 0..4, do: Tycho.Genetic.generation(g, [1.0 * g])
    for g <- 0..1, do: Tycho.Genetic.generation(g, [10.0 + g])
    for g <- 0..1, do: Tycho.Genetic.generation(g, [20.0 + g], run: "other")
    _ = wait(w, 2)
    Process.sleep(50)
    assert history(w) == {[{0, 20.0}, {1, 21.0}], nil}
    Tycho.stop(:test_generations_again)
  end

  test "another evolution at the same time is left out, and said so" do
    w = Generations.new(id: :test_generations_two)
    parent = self()

    a =
      spawn(fn ->
        for g <- 0..2, do: Tycho.Genetic.generation(g, [1.0 * g], run: "a")
        send(parent, :a)
        Process.sleep(:infinity)
      end)

    assert_receive :a
    _ = wait(w, 3)
    for g <- 0..1, do: Tycho.Genetic.generation(g, [9.0], run: "b")
    Process.sleep(100)
    {h, left} = history(w)
    assert h == [{0, 0.0}, {1, 1.0}, {2, 2.0}]
    assert left =~ "b trains at the same time as a"

    # Once the first is gone, the one left out is not taken up halfway: its first
    # generations would be missing.
    Process.exit(a, :kill)
    Process.sleep(20)
    Tycho.Genetic.generation(2, [9.0], run: "b")
    Tycho.Genetic.generation(3, [9.5], run: "b")
    Process.sleep(100)
    {h, _} = history(w)
    assert h == [{0, 0.0}, {1, 1.0}, {2, 2.0}]

    # The next evolution is shown.
    for g <- 0..1, do: Tycho.Genetic.generation(g, [3.0 + g], run: "b")
    Process.sleep(100)
    assert history(w) == {[{0, 3.0}, {1, 4.0}], nil}
    Tycho.stop(:test_generations_two)
  end
end
