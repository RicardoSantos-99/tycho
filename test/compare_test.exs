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

    {[p], state} =
      Compare.validation(
        state,
        "a",
        %{},
        %{"validation_loss" => 0.5, "loss" => 0.4},
        %{step: 30},
        ["loss", "accuracy"]
      )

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

    assert colors(loss) == [{"only loss", "#1f77b4"}, {"both", "#ff7f0e"}]
    assert colors(acc) == [{"both", "#ff7f0e"}]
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
end
