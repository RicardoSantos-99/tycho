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
    Tycho.emit(%{}, %{type: :start, run: "first", epochs: 3})
    epoch("first", 0, 1.0, 1.1)
    Tycho.emit(%{}, %{type: :start, run: "second", epochs: 3})

    for e <- 0..2 do
      epoch("second", e, 9.0, 9.0)
      if e > 0, do: epoch("first", e, 1.0 - e / 10, 1.1 - e / 10)
    end

    Tycho.emit(%{}, %{type: :done, run: "second"})
    Tycho.emit(%{}, %{type: :done, run: "first"})

    # One chart per metric, with the first training's epochs only, counted from 1.
    assert [chart] = Kino.Frame.get_items(frame)

    assert for(p <- points(chart, "curves"), p.split == "validation", do: {p.epoch, p.value}) ==
             [{1, 1.1}, {2, 1.0}, {3, 0.9000000000000001}]

    assert [%{epoch: 3, label: "best: epoch 3 (0.9)"}] = points(chart, "best")
    assert Enum.all?(points(by_step), &(&1.value < 2))

    assert [%Kino.Markdown{text: text}] = Kino.Frame.get_items(notes)
    assert text =~ "**second** started while **first** trains, and is not drawn here"

    # Once it is done, the next training is followed.
    Tycho.emit(%{}, %{type: :start, run: "third", epochs: 1})
    epoch("third", 0, 0.5, 0.6)

    assert [%{epoch: 1, value: 0.6}] =
             for(p <- points(chart, "curves"), p.split == "validation", do: p)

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
