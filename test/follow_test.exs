defmodule Tycho.Kino.FollowTest do
  use ExUnit.Case, async: true

  alias Tycho.Kino.Follow

  defp process, do: start_supervised!({Agent, fn -> nil end}, id: make_ref())

  defp events(f, list) do
    Enum.map_reduce(list, f, fn {meta, pid}, f ->
      case Follow.event(f, Map.new(meta), pid) do
        {:leave, f, name} -> {{:leave, name}, f}
        {what, f} -> {what, f}
      end
    end)
  end

  test "one at a time, the first until it ends, and the other is told of once" do
    {a, b} = {process(), process()}

    {what, f} =
      events(Follow.new(), [
        {[type: :start, run: "a"], a},
        {[type: :start, run: "b"], b},
        {[type: :epoch, run: "b"], b},
        {[type: :epoch, run: "a"], a},
        {[type: :done, run: "a"], a},
        {[type: :epoch, run: "b"], b},
        {[type: :done, run: "b"], b},
        {[type: :start, run: "b"], b}
      ])

    assert [:clear, {:leave, "b"}, {:leave, nil}, :keep, :keep] = Enum.take(what, 5)
    assert [{:leave, nil}, {:leave, nil}, :clear] = Enum.drop(what, 5)
    assert f.run == "b"
  end

  test "one after another: the earlier ones are said, each once" do
    a = process()
    run = fn name -> [{[type: :start, run: name], a}, {[type: :done, run: name], a}] end
    {_, f} = events(Follow.new(), run.("a"))
    assert Follow.shown(f) == nil

    {_, f} = events(f, run.("b") ++ run.("a") ++ run.("c"))
    assert f.before == ["b", "a"]

    assert Follow.shown(f) ==
             "Shows c, the latest training: b and a before it are not shown here (run: picks one)."

    {_, f} = events(f, Enum.flat_map(1..30, &run.("trial #{&1}")))

    assert Follow.shown(f) ==
             "Shows trial 30, the latest training: 32 others before it are not shown here " <>
               "(run: picks one)."

    {_, f} = events(Follow.new(), [{[type: :start], a}, {[type: :done], a}] ++ run.("x"))
    assert Follow.shown(f) =~ "Shows x, the latest training: a run without a name before it is"
  end

  test "one cut short is over with its process, or when its process starts another" do
    a = process()
    {[:clear], f} = events(Follow.new(), [{[type: :start, run: "a"], a}])

    # The same process (a cell that raised), another training.
    assert {:clear, %{run: "b"}} = Follow.event(f, %{type: :start, run: "b"}, a)

    Agent.stop(a)
    assert {:clear, %{run: "b"}} = Follow.event(f, %{type: :start, run: "b"}, process())
    # What a widget found about it, from a process of its own, does not keep it going.
    {:keep, f} = Follow.event(f, %{type: :finding, run: "a"}, process())
    assert {:clear, %{run: "b"}} = Follow.event(f, %{type: :epoch, run: "b"}, process())
  end

  test "without a name, without its start, and going on from an epoch" do
    a = process()

    {what, _} =
      events(Follow.new(), [
        {[type: :finding], a},
        {[type: :step], a},
        {[type: :step], a},
        {[type: :start, epoch: 4], a},
        {[type: :start], a}
      ])

    assert what == [{:leave, nil}, :clear, :keep, :goes_on, :clear]
  end

  test "two trainings at once under one name, or none, are told apart by their process" do
    {a, b} = {process(), process()}

    for run <- ["a", nil] do
      {what, f} =
        events(Follow.new(), [
          {[type: :start, run: run], a},
          {[type: :start, run: run], b},
          {[type: :epoch, run: run], b},
          {[type: :epoch, run: run], a},
          {[type: :done, run: run], a},
          {[type: :epoch, run: run], b},
          {[type: :done, run: run], b}
        ])

      assert what == [
               :clear,
               {:leave, {:twin, run}},
               {:leave, nil},
               :keep,
               :keep,
               {:leave, nil},
               {:leave, nil}
             ]

      assert f.pid == a
      assert Follow.left_out({:twin, run}, f) =~ "trains twice at the same time"
    end
  end

  test "a second training that does not say it starts is told by where it goes back" do
    a = process()
    step = fn step, epoch -> {[type: :step, step: step, epoch: epoch], a} end
    epoch = fn n -> {[type: :epoch, epoch: n], a} end
    done = {[type: :done], a}
    start = {[type: :start], a}
    what = fn list -> Follow.new() |> events(list) |> elem(0) end

    # Once one has ended, by its steps or its epochs.
    assert what.([start, step.(40, 0), done, step.(5, nil)]) == [:clear, :keep, :keep, :clear]
    assert what.([start, epoch.(0), epoch.(1), done, epoch.(0)]) |> List.last() == :clear
    # What is said of it after its end (its result on the test set) is still of it.
    assert what.([start, step.(40, 0), epoch.(0), done, epoch.(0)]) |> List.last() == :keep
    assert what.([start, step.(40, 0), done, step.(40, 0)]) |> List.last() == :keep

    # One that never says it starts nor ends: a cell evaluated again.
    assert what.([epoch.(0), epoch.(1), epoch.(0)]) == [:clear, :keep, :clear]
    # Steps counted from 1 in each epoch are not another training.
    assert what.([step.(1, 0), step.(9, 0), epoch.(0), step.(1, 1)]) == [
             :clear,
             :keep,
             :keep,
             :keep
           ]

    assert what.([step.(1, nil), step.(9, nil), step.(1, nil)]) == [:clear, :keep, :keep]
    # One that said so is one until it says another.
    assert what.([start, epoch.(1), epoch.(0)]) == [:clear, :keep, :keep]
  end
end
