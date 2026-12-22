defmodule Tycho.Kino.CompareTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Compare

  setup :configure_livebook_bridge

  # The chart in its frame, drawn again when a run comes.
  defp chart(frame), do: frame |> Kino.Frame.get_items() |> hd()

  defp points(frame) do
    data = connect(chart(frame))

    Enum.flat_map(data.datasets, fn d ->
      d |> then(&if(is_tuple(&1), do: Tuple.to_list(&1), else: &1)) |> List.last()
    end)
  end

  defp colors(frame) do
    scale = connect(chart(frame)).spec["layer"] |> hd() |> get_in(["encoding", "color", "scale"])
    Enum.zip(scale["domain"], scale["range"])
  end

  defp table(frame) do
    [%Kino.Markdown{text: text}] = Kino.Frame.get_items(frame)
    text
  end

  test "takes steps and epochs from several runs without crashing" do
    layout = Compare.new(id: :test_compare, metrics: [:loss, "accuracy"])
    assert %Kino.Layout{} = layout

    for {run, lr} <- [{"slow", 0.001}, {:fast, 0.1}, {nil, nil}], step <- 0..3 do
      hyper = if lr, do: %{lr: lr}, else: %{}
      meta = %{type: :step, step: step, run: run, hyperparams: hyper}
      Tycho.emit(%{"loss" => 1.0 / (step + 1), "accuracy" => step / 4}, meta)
    end

    Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "slow", params: %{}})
    # an epoch from a run that has not sent any steps yet
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "new", params: %{}})

    assert :telemetry.list_handlers([:tycho, :event])
           |> Enum.any?(&(&1.id == :test_compare))

    Tycho.stop(:test_compare)
  end

  test "validation values become dashed points at the run's step and new columns" do
    state = %{}

    {[own, p], state} =
      Compare.validation(
        state,
        "a",
        %{},
        %{"validation_loss" => 0.5, "loss" => 0.4},
        %{step: 30},
        ["loss", "accuracy"]
      )

    # That of training too: no step gave it.
    assert %{metric: "loss", step: 30, split: "train", raw: 0.4} = own
    assert %{metric: "loss", step: 30, split: "validation", raw: 0.5} = p

    {[], state} = Compare.validation(state, "a", %{}, %{}, %{}, ["loss"])
    {_, state} = Compare.validation(state, "a", %{}, %{"validation_loss" => 0.7}, %{}, ["loss"])

    assert state["a"].best["validation_loss"] == 0.5
    assert state["a"].last["validation_loss"] == 0.7

    assert Compare.columns(state, ["loss", "accuracy"]) ==
             [
               "run",
               "hyperparams",
               "epochs",
               "loss (last)",
               "loss (best)",
               "val loss (last)",
               "val loss (best)",
               "accuracy (last)",
               "accuracy (best)"
             ]
  end

  test "options are checked" do
    for {opts, message} <- [
          {[metrics: "loss"], ~r/metrics: is a list of metric names, got: "loss"/},
          {[metrics: []], ~r/metrics: is a list of metric names/},
          {[metrics: ["validation_loss"]], ~r/metrics: give "loss" for "validation_loss"/},
          {[smoothing: "a"], ~r/smoothing: is a number from 0 \(none\) to 0.99/},
          {[smoothing: 1], ~r/smoothing:/},
          {[window: 0], ~r/window: is a positive integer/},
          {[runs: "a"], ~r/runs: is a list of run names/}
        ] do
      assert_raise ArgumentError, message, fn -> Compare.new([id: :test_compare] ++ opts) end
    end
  end

  test "a run has its color in every chart, whichever runs the chart has" do
    %Kino.Layout{items: [loss, acc, _]} = Compare.new(id: :test_compare, metrics: ["loss", "acc"])
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: "only loss"})
    Tycho.emit(%{"loss" => 1.0, "acc" => 0.5}, %{type: :step, step: 1, run: "both"})
    Process.sleep(50)

    assert colors(loss) == [{"only loss", "#257de0"}, {"both", "#f47230"}]
    assert colors(acc) == [{"both", "#f47230"}]
    Tycho.stop(:test_compare)
  end

  test "past the window, long runs are thinned and keep their start; short ones stay whole" do
    %Kino.Layout{items: [loss, _]} =
      Compare.new(id: :test_compare, metrics: ["loss"], window: 200)

    for s <- 1..300, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "long"})
    for s <- 1..10, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "short"})
    for s <- 1..300, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "later"})
    Process.sleep(50)

    by_run = loss |> points() |> Enum.group_by(& &1.run, & &1.step)
    assert length(points(loss)) <= 200
    assert Enum.sort(by_run["short"]) == Enum.to_list(1..10)

    for run <- ["long", "later"] do
      steps = Enum.sort(by_run[run])
      assert hd(steps) == 1 and List.last(steps) == 300
    end

    Tycho.stop(:test_compare)
  end

  test "charts of metrics that no run reports say which there are" do
    %Kino.Layout{items: [_, _, table]} = Compare.new(id: :test_compare)
    gan = %{"d_loss" => 0.6, "g_loss" => 2.0}
    Tycho.emit(gan, %{type: :epoch, epoch: 0, step: 1, run: "gan"})
    assert table(table) =~ ~s|No run reports loss or accuracy|
    assert table(table) =~ ~s|metrics: ["d_loss", "g_loss"]|

    # One of the two is enough: a regression has no accuracy.
    Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, epoch: 0, step: 1, run: "reg"})
    refute table(table) =~ "No run reports"
    Tycho.stop(:test_compare)
  end

  test "a training that reports only at the end of each epoch, as a loop without step/2" do
    %Kino.Layout{items: [loss, score, table]} =
      Compare.new(id: :test_compare, metrics: ["loss", "score"])

    train = fn s, run ->
      n = run.epoch + 1
      {s, %{"loss" => 1.0 / n, "validation_loss" => 2.0 / n, "score" => n}}
    end

    Tycho.Loop.run(Tycho.Loop.new(train, 0, run: "loop", epochs: 2))

    # By epoch, from 1: it has no step to be drawn at.
    assert for(p <- points(loss), do: {p.split, p.step, p.raw, p.smooth}) |> Enum.sort() == [
             {"train", 1, 1.0, 1.0},
             {"train", 2, 0.5, 0.5},
             {"validation", 1, 2.0, 2.0},
             {"validation", 2, 1.0, 1.0}
           ]

    assert for(p <- points(score), do: {p.step, p.raw}) == [{1, 1}, {2, 2}]
    x = fn frame -> hd(connect(chart(frame)).spec["layer"])["encoding"]["x"]["title"] end
    assert x.(loss) == "epoch"
    assert table(table) =~ "| loop | - | 2 | 0.5 | 0.5 | 1.0 | 1.0 | 2 | 2 |"

    # Next to one that reports steps, whose epochs give only what its steps did not.
    meta = %{run: "steps", step: 40, epoch: 0}
    Tycho.emit(%{"loss" => 0.3}, Map.put(meta, :type, :step))
    Tycho.emit(%{"loss" => 0.4, "score" => 5}, Map.put(meta, :type, :epoch))
    assert for(%{run: "steps"} = p <- points(loss), do: {p.step, p.raw}) == [{40, 0.3}]
    assert for(%{run: "steps"} = p <- points(score), do: {p.step, p.raw}) == [{40, 5}]
    assert x.(loss) == "step (epoch: loop)"
    Tycho.stop(:test_compare)
  end

  test "the table: runs in the order they came, NaN, and numbers to six digits" do
    %Kino.Layout{items: [_, table]} = Compare.new(id: :test_compare, metrics: ["loss"])

    for {run, lr, loss, val} <- [{"b", 0.009000000000000001, 0.5, 0.6}, {"a", 0.1, :nan, :nan}] do
      meta = %{run: run, hyperparams: %{lr: lr}}
      Tycho.emit(%{"loss" => loss}, Map.merge(meta, %{type: :step, step: 1}))
      Tycho.emit(%{"validation_loss" => val}, Map.merge(meta, %{type: :epoch, epoch: 0, step: 1}))
    end

    rows = table |> table() |> String.split("\n") |> Enum.drop(4)

    assert rows == [
             "| b | lr: 0.009 | 1 | 0.5 | 0.5 | 0.6 | 0.6 |",
             "| a | lr: 0.1 | 1 | NaN | - | NaN | - |"
           ]

    Tycho.stop(:test_compare)
  end

  test "two trainings at once under one name get a line each" do
    [_, table] = Compare.new(id: :test_compare_twins, metrics: ["loss"]).items
    parent = self()

    train = fn loss ->
      spawn_link(fn ->
        Tycho.emit(%{}, %{type: :start, run: "a"})
        send(parent, {:started, self()})

        for epoch <- 0..2 do
          receive do: (:go -> :ok)
          Tycho.emit(%{"loss" => loss}, %{type: :step, step: epoch, run: "a"})
          Tycho.emit(%{}, %{type: :epoch, epoch: epoch, run: "a", step: epoch})
          send(parent, :done)
        end

        receive do: (:end -> :ok)
        Tycho.emit(%{}, %{type: :done, status: :completed, run: "a"})
        send(parent, :ended)
      end)
    end

    first = train.(1.0)
    assert_receive {:started, ^first}
    second = train.(2.0)
    assert_receive {:started, ^second}

    for _ <- 0..2, pid <- [first, second] do
      send(pid, :go)
      assert_receive :done
    end

    text = table(table)
    assert text =~ ~r/\| a \| - \| 3 \| 1(\.0)? \|/
    assert text =~ ~r/\| a \(2\) \| - \| 3 \| 2(\.0)? \|/

    for pid <- [first, second] do
      send(pid, :end)
      assert_receive :ended
    end

    # Once both ended, the name is free: trained again, it replaces the first line.
    Tycho.emit(%{}, %{type: :start, run: "a"})
    Tycho.emit(%{"loss" => 3.0}, %{type: :step, step: 0, run: "a"})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "a", step: 0})
    assert table(table) =~ ~r/\| a \| - \| 1 \| 3(\.0)? \|/
    Tycho.stop(:test_compare_twins)
  end
end
