defmodule Tycho.Kino.CurvesTest do
  # Not async: listens to the global telemetry event.
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Curves

  setup :configure_livebook_bridge

  # The points a page that opens now has: of the run, by :step or :epoch, of the metric.
  defp points(widget, run, kind, metric) do
    page = connect(widget)
    key = Enum.find_value(page.runs, &(&1.name == run && &1.key))

    Enum.find_value(page.points, [], fn p ->
      {p.run, p.kind, p.metric} == {key, kind, metric} && p.points
    end)
  end

  defp values(widget, run, kind, metric),
    do: for(p <- points(widget, run, kind, metric), do: {hd(p), List.last(p)})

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
    widget = Curves.new(id: :curves_test)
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

    page = connect(widget)
    assert [%{name: "first", status: "done", labels: labels}] = page.runs
    assert labels == %{"loss" => "best: epoch 3 (0.9)"}

    # Its epochs only, counted from 1.
    assert values(widget, "first", :epoch, "validation_loss") ==
             [{1, 1.1}, {2, 1.0}, {3, 0.9000000000000001}]

    assert [text] = page.notes
    assert text =~ "second trains at the same time as first, and is not shown here"
    assert text =~ "Tycho.Kino.Compare"

    # Once it is done, the next training is followed.
    Tycho.emit(%{}, %{type: :start, run: "third", epochs: 1})
    epoch("third", 0, 0.5, 0.6)

    assert [%{name: "third", color: 0}] = connect(widget).runs
    assert values(widget, "third", :epoch, "validation_loss") == [{1, 0.6}]
    Tycho.stop(:curves_test)
  end

  test "a metric that comes only at the end of the epochs, and a loop without steps" do
    widget = Curves.new(id: :curves_test)

    train = fn s, run ->
      Tycho.Loop.step(run, %{"g_loss" => 1.0})
      {s, %{"g_loss" => 1.0, "score" => run.epoch / 10}}
    end

    Tycho.Loop.run(Tycho.Loop.new(train, 0, run: "gan", epochs: 3, every: 1))
    assert values(widget, "gan", :epoch, "score") == [{1, 0.0}, {2, 0.1}, {3, 0.2}]
    assert values(widget, "gan", :step, "g_loss") == [{1, 1.0}, {2, 1.0}, {3, 1.0}]
    assert [%{step: 3, epoch: 3, labels: labels}] = connect(widget).runs
    assert labels == %{}

    # Another training starts it over; without steps, its loss is by epoch.
    Tycho.Loop.run(Tycho.Loop.new(fn s, _ -> {s, %{"g_loss" => 2.0}} end, 0, run: "b", epochs: 1))

    assert [%{name: "b", step: nil}] = connect(widget).runs
    assert values(widget, "b", :epoch, "g_loss") == [{1, 2.0}]
    assert values(widget, "b", :step, "g_loss") == []
    Tycho.stop(:curves_test)
  end

  test "a training cut short does not keep the next one out, nor does one without a name" do
    widget = Curves.new(id: :curves_test)
    killed = trainer("killed")
    by(killed, fn -> Tycho.emit(%{}, %{type: :start, run: "killed", epochs: 3}) end)
    by(killed, fn -> epoch("killed", 0, 1.0, 1.1) end)
    stop_supervised!("killed")

    Tycho.emit(%{}, %{type: :start, run: "next", epochs: 3})
    epoch("next", 0, 2.0, 2.1)
    assert values(widget, "next", :step, "loss") == [{2, 2.0}]

    # Not left out, but said to have come before.
    assert ["Shows next, the latest training: killed before it is not shown" <> _] =
             connect(widget).notes

    Tycho.emit(%{}, %{type: :start, epochs: 3})
    Tycho.emit(%{"loss" => 3.0}, %{type: :step, epoch: 0, step: 1})
    assert values(widget, "unnamed", :step, "loss") == [{1, 3.0}]

    assert ["Shows a run without a name, the latest training: killed and next" <> _] =
             connect(widget).notes

    Tycho.stop(:curves_test)
  end

  test "a loop by hand run after a training, both without a name and it without a start" do
    curves = Curves.new(id: :curves_test)
    compare = Tycho.Kino.Compare.new(id: :compare_curves_test, metrics: ["loss", "error"])
    Tycho.emit(%{}, %{type: :start, epochs: 1})
    for s <- 1..8, do: Tycho.emit(%{"loss" => 1.0 / s}, %{type: :step, step: s, epoch: 0})
    Tycho.emit(%{}, %{type: :done})

    for s <- 1..3, do: Tycho.emit(%{"error" => 0.1 * s}, %{type: :step, step: s})

    for widget <- [curves, compare] do
      assert [%{step: 3, status: "training"}] = connect(widget).runs
      assert Enum.map(values(widget, "unnamed", :step, "error"), &elem(&1, 0)) == [1, 2, 3]
      assert values(widget, "unnamed", :step, "loss") == []
    end

    Tycho.stop(:curves_test)
    Tycho.stop(:compare_curves_test)
  end

  test "NaN is no point of the curve, and is the last value" do
    widget = Curves.new(id: :curves_test)
    Tycho.emit(%{}, %{type: :start, run: "r", epochs: 1})

    for {s, loss} <- [{1, 2.0}, {2, 1.5}, {3, :nan}],
        do: Tycho.emit(%{"loss" => loss, "lr" => 1.0e-3}, %{type: :step, run: "r", step: s})

    assert values(widget, "r", :step, "loss") == [{1, 2.0}, {2, 1.5}]
    assert length(points(widget, "r", :step, "lr")) == 3

    assert [%{last: %{"loss" => :nan}, best: %{"loss" => %{value: 1.5}}} = run] =
             connect(widget).runs

    # And the alert, where it came.
    assert [%{kind: "alert", level: "critical", step: 3, over: false}] = run.marks
    Tycho.stop(:curves_test)
  end

  test "epochs of a validation at NaN are epochs without improving" do
    widget = Curves.new(id: :curves_test)

    for {v, e} <- Enum.with_index([1.0, 0.5, :nan, :nan]) do
      Tycho.emit(%{"validation_loss" => v}, %{type: :epoch, run: "r", epoch: e, step: e + 1})
    end

    assert [%{labels: labels}] = connect(widget).runs
    assert labels == %{"loss" => "best: epoch 2 (0.5) · 2 epochs without improving"}
    Tycho.stop(:curves_test)
  end

  test "an alert that comes and goes has one mark, where it last came" do
    widget = Curves.new(id: :curves_test)

    for {v, s} <- Enum.with_index([1.0, :nan, 1.0, :nan, 1.0, :nan], 1) do
      Tycho.emit(%{"loss" => 1.0, "f1" => 1.0, "validation_loss" => v}, %{
        type: :epoch,
        run: "r",
        epoch: s - 1,
        step: s
      })
    end

    assert [%{marks: [mark]}] = connect(widget).runs
    assert %{id: "nan_metric", times: 3, step: 6, first: %{epoch: 2}, over: false} = mark
    Tycho.stop(:curves_test)
  end

  test "what changed while it trained is marked where it did" do
    widget = Curves.new(id: :curves_test)
    Tycho.emit(%{}, %{type: :start, run: "r", epochs: 3})
    epoch("r", 0, 1.0, 1.1)
    change = %{type: :change, run: "r", epoch: 1, step: 3}
    Tycho.emit(%{}, Map.merge(change, %{change: :learning_rate, value: 0.005, previous: 0.01}))
    # One that failed changed nothing, and a checkpoint changes nothing.
    Tycho.emit(%{}, Map.merge(change, %{change: :learning_rate, value: 1.0, error: "no"}))
    Tycho.emit(%{}, Map.merge(change, %{change: :checkpoint}))
    epoch("r", 1, 0.9, 1.0)

    assert [%{marks: [mark]}] = connect(widget).runs
    assert %{kind: "change", step: 3, epoch: 2, text: "learning rate 0.01 → 0.005"} = mark
    Tycho.stop(:curves_test)
  end

  test "a training that goes on from the middle of an epoch keeps the steps until there" do
    widget = Curves.new(id: :curves_test)

    # Epochs of 10 steps, with an event at each 2.
    train = fn from, to, start ->
      Tycho.emit(%{}, Map.merge(%{type: :start, run: "a", epoch: div(from, 10)}, start))

      for s <- (from + 2)..to//2 do
        meta = %{type: :step, run: "a", epoch: div(s - 1, 10), step: s}
        Tycho.emit(%{"loss" => 1.0 / s}, meta)

        if rem(s, 10) == 0,
          do: Tycho.emit(%{"loss" => 1.0 / s}, %{meta | type: :epoch})
      end
    end

    steps = fn -> for {s, _} <- values(widget, "a", :step, "loss"), do: s end
    epochs = fn -> for {e, _} <- values(widget, "a", :epoch, "loss"), do: e end

    train.(0, 8, %{step: 0})
    train.(6, 18, %{step: 6})
    assert steps.() == Enum.to_list(2..18//2)
    train.(14, 30, %{step: 14})
    assert steps.() == Enum.to_list(2..30//2)
    assert epochs.() == [1, 2, 3]
    assert [%{name: "a", step: 30}] = connect(widget).runs

    # From the end of an epoch, and from the first step again.
    train.(20, 24, %{step: 20})
    assert steps.() == Enum.to_list(2..24//2)
    assert epochs.() == [1, 2]
    train.(0, 4, %{step: 0})
    assert steps.() == [2, 4]
    assert epochs.() == []
  end

  # Whatever was done after the epoch it goes on from leaves nothing: the last and the best
  # values are those of a training that was never past it.
  test "a training that goes on from an epoch is as it was at its end" do
    alias Tycho.Kino.Lines
    :rand.seed(:exsss, {1, 2, 3})
    any = fn p, a, b -> if :rand.uniform() < p, do: a, else: b end

    for _ <- 1..150 do
      epochs = Enum.random(2..9)
      from = Enum.random(1..(epochs - 1))
      every = Enum.random(1..3)
      by_step? = any.(0.5, true, false)

      events =
        for e <- 0..(epochs - 1),
            {type, step} <- [step: 5 * e + 2, step: 5 * e + 4, epoch: 5 * e + 5] do
          meta = %{type: type, run: "a", epoch: e, step: step}
          loss = any.(0.05, :nan, :rand.uniform())
          unread = any.(0.05, %{unread: %{"loss" => 0.5}}, %{})

          case type do
            :step when by_step? ->
              {%{"loss" => loss}, meta}

            :step ->
              {%{"norm" => :rand.uniform()}, meta}

            :epoch ->
              own = if unread == %{}, do: %{"loss" => loss}, else: %{}
              val = %{"validation_loss" => any.(0.1, :nan, :rand.uniform())}

              {if(rem(e, every) == 0, do: Map.merge(own, val), else: own),
               Map.merge(meta, unread)}
          end
        end

      fed = fn events ->
        lines = Lines.new(1000, %{}) |> Lines.start("a", %{type: :start, epochs: epochs}, 0)

        for {m, meta} <- events, reduce: lines do
          lines when meta.type == :step -> Lines.step(lines, "a", m, meta, 10 * meta.step)
          lines -> Lines.epoch(lines, "a", m, meta, 10 * meta.step + 1)
        end
      end

      start = %{type: :start, epochs: epochs, epoch: from}
      whole = Lines.start(fed.(events), "a", start, 9000)

      cut =
        Lines.start(fed.(Enum.filter(events, fn {_, m} -> m.epoch < from end)), "a", start, 9000)

      [a] = Lines.all(whole).runs
      [b] = Lines.all(cut).runs
      # (`names` has all it ever reported, and so does `directions`.)
      seen = [:last, :final, :best, :labels, :step, :epoch, :epochs]
      assert Map.take(a, seen) == Map.take(b, seen)
      # NaN is in the last values, and in no line.
      [done] = Lines.all(fed.(Enum.filter(events, fn {_, m} -> m.epoch < from end))).runs
      assert Map.take(a, seen) == Map.take(done, seen)
    end
  end

  test "from the middle of an epoch, the best step is of that epoch" do
    alias Tycho.Kino.Lines

    step = fn lines, s, v ->
      Lines.step(lines, "a", %{"x" => v}, %{type: :step, epoch: div(s - 1, 10), step: s}, s)
    end

    lines = Lines.new(100, %{"x" => :min}) |> Lines.start("a", %{type: :start}, 0)
    lines = for s <- 1..10, reduce: lines, do: (lines -> step.(lines, s, 5.0))
    lines = Lines.epoch(lines, "a", %{}, %{type: :epoch, epoch: 0, step: 10}, 10)
    lines = lines |> step.(12, 3.0) |> step.(14, 4.0) |> step.(18, 1.0)
    lines = Lines.start(lines, "a", %{type: :start, epoch: 1, step: 15}, 100)

    assert [%{last: %{"x" => 4.0}, best: %{"x" => %{value: 3.0, step: 12, epoch: 2}}}] =
             Lines.all(lines).runs
  end

  test "the options are checked, and the page gets them" do
    for {opts, message} <- [
          {[by: "step"], ~r/Curves.new\/1: by: is :step, :epoch or :time, got: "step"/},
          {[smoothing: 1], ~r/smoothing: is a number from 0 \(none\) to 0.99/},
          {[window: 0], ~r/window: is a positive integer/},
          {[metrics: ["loss"]], ~r/metrics/}
        ] do
      assert_raise ArgumentError, message, fn -> Curves.new([id: :curves_test] ++ opts) end
    end

    assert %{by: nil, smoothing: +0.0, runs: []} = connect(Curves.new(id: :curves_test))

    assert %{by: "time", smoothing: 0.5} =
             connect(Curves.new(id: :curves_test, by: :time, smoothing: 0.5))

    Tycho.stop(:curves_test)
  end
end
