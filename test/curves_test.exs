defmodule Tycho.Kino.CurvesTest do
  # Not async: listens to the global telemetry event.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Curves

  setup :configure_livebook_bridge

  defp points(chart, dataset \\ nil) do
    data = connect(chart)
    datasets = for d <- data.datasets, do: if(is_tuple(d), do: Tuple.to_list(d), else: d)
    Enum.find_value(datasets, [], fn [name, rows] -> name == dataset && rows end)
  end

  # Each training in a process of its own, as two that run at once are.
  defp trainer(run) do
    start_supervised!({Agent, fn -> nil end}, id: run)
  end

  defp by(trainer, fun), do: Agent.get(trainer, fn _ -> fun.() end)

  defp epoch(run, e, loss, val) do
    Tycho.emit(%{"loss" => loss}, %{type: :step, run: run, epoch: e, step: 2 * e + 2})

    Tycho.emit(%{"loss" => loss, "validation_loss" => val}, %{
      type: :epoch,
      run: run,
      epoch: e,
      step: 2 * e + 2
    })
  end

  test "two trainings at once: it follows the first, and says it left the other out" do
    %Kino.Layout{items: [by_step, frame, notes]} = Curves.new(id: :curves_test)
    {first, second} = {trainer("first"), trainer("second")}
    by(first, fn -> Tycho.emit(%{}, %{type: :start, run: "first", epochs: 3}) end)
    by(first, fn -> epoch("first", 0, 1.0, 1.1) end)
    by(second, fn -> Tycho.emit(%{}, %{type: :start, run: "second", epochs: 3}) end)

    for e <- 0..2 do
      by(second, fn -> epoch("second", e, 9.0, 9.0) end)
      if e > 0, do: by(first, fn -> epoch("first", e, 1.0 - e / 10, 1.1 - e / 10) end)
    end

    by(first, fn -> Tycho.emit(%{}, %{type: :done, run: "first"}) end)
    # The one left out goes on for a while: it does not take the place of the other.
    by(second, fn -> epoch("second", 3, 9.0, 9.0) end)
    by(second, fn -> Tycho.emit(%{}, %{type: :done, run: "second"}) end)

    # One chart per metric, with the first training's epochs only, counted from 1.
    assert [chart] = Kino.Frame.get_items(frame)

    assert for(p <- points(chart, "curves"), p.split == "validation", do: {p.epoch, p.value}) ==
             [{1, 1.1}, {2, 1.0}, {3, 0.9000000000000001}]

    assert [%{epoch: 3, label: "best: epoch 3 (0.9)"}] = points(chart, "best")
    assert Enum.all?(points(by_step), &(&1.value < 2))

    assert [%Kino.Markdown{text: text}] = Kino.Frame.get_items(notes)
    assert text =~ "second trains at the same time as first, and is not shown here"
    assert text =~ "Tycho.Kino.Compare"

    # Once it is done, the next training is followed.
    Tycho.emit(%{}, %{type: :start, run: "third", epochs: 1})
    epoch("third", 0, 0.5, 0.6)

    assert [%{epoch: 1, value: 0.6}] =
             for(p <- points(chart, "curves"), p.split == "validation", do: p)

    Tycho.stop(:curves_test)
  end

  test "a metric that comes only at the end of the epochs has a chart by epoch" do
    %Kino.Layout{items: [by_step, frame, _]} = Curves.new(id: :curves_test)

    train = fn s, run ->
      Tycho.Loop.step(run, %{"g_loss" => 1.0})
      {s, %{"g_loss" => 1.0, "score" => run.epoch / 10}}
    end

    Tycho.Loop.run(Tycho.Loop.new(train, 0, run: "gan", epochs: 3, every: 1))
    # The loss is in the chart by step already.
    assert [chart] = Kino.Frame.get_items(frame)
    assert connect(chart).spec["title"]["text"] == "score, by epoch"

    assert for(p <- points(chart, "curves"), do: {p.epoch, p.value, p.split}) ==
             [{1, 0.0, "train"}, {2, 0.1, "train"}, {3, 0.2, "train"}]

    assert points(chart, "best") == []
    assert length(points(by_step)) == 3

    # Another training starts it over; without steps, its loss is by epoch too.
    Tycho.Loop.run(Tycho.Loop.new(fn s, _ -> {s, %{"g_loss" => 2.0}} end, 0, run: "b", epochs: 1))

    assert [loss] = Kino.Frame.get_items(frame) -- [chart]
    assert points(chart, "curves") == []
    assert [%{epoch: 1, value: 2.0}] = points(loss, "curves")
    Tycho.stop(:curves_test)
  end

  test "a training cut short does not keep the next one out, nor does one without a name" do
    %Kino.Layout{items: [by_step, _, notes]} = Curves.new(id: :curves_test)
    killed = trainer("killed")
    by(killed, fn -> Tycho.emit(%{}, %{type: :start, run: "killed", epochs: 3}) end)
    by(killed, fn -> epoch("killed", 0, 1.0, 1.1) end)
    stop_supervised!("killed")

    Tycho.emit(%{}, %{type: :start, run: "next", epochs: 3})
    epoch("next", 0, 2.0, 2.1)
    assert [%{value: 2.0}] = points(by_step)

    # Not left out, but said to have come before.
    assert [%{text: "Shows next, the latest training: killed before it is not shown" <> _}] =
             Kino.Frame.get_items(notes)

    Tycho.emit(%{}, %{type: :start, epochs: 3})
    Tycho.emit(%{"loss" => 3.0}, %{type: :step, epoch: 0, step: 1})
    assert [%{value: 3.0}] = points(by_step)

    assert [%{text: "Shows a run without a name, the latest training: killed and next" <> _}] =
             Kino.Frame.get_items(notes)

    Tycho.stop(:curves_test)
  end

  test "each metric of the steps on its own row and scale; NaN is no point" do
    %Kino.Layout{items: [by_step, _, _]} = Curves.new(id: :curves_test)
    Tycho.emit(%{}, %{type: :start, run: "r", epochs: 1})

    for {s, loss} <- [{1, 2.0}, {2, :nan}, {3, 1.5}],
        do: Tycho.emit(%{"loss" => loss, "lr" => 1.0e-3}, %{type: :step, run: "r", step: s})

    Process.sleep(50)
    assert length(points(by_step)) == 5
    spec = connect(by_step).spec
    assert spec["facet"]["row"]["field"] == "metric"
    assert spec["resolve"]["scale"]["y"] == "independent"
    Tycho.stop(:curves_test)
  end
end
