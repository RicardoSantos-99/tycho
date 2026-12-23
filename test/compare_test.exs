defmodule Tycho.Kino.CompareTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Compare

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

  defp run(widget, name), do: Enum.find(connect(widget).runs, &(&1.name == name))

  test "takes steps and epochs from several runs without crashing" do
    widget = Compare.new(id: :test_compare, metrics: [:loss, "accuracy"])
    assert %Kino.JS.Live{} = widget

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

    # In the order they came, each with its color.
    page = connect(widget)
    assert page.metrics == ["loss", "accuracy"]

    assert for(r <- page.runs, do: {r.name, r.color, r.hyper}) == [
             {"slow", 0, [["lr", "0.001"]]},
             {"fast", 1, [["lr", "0.1"]]},
             {"unnamed", 2, []},
             {"new", 3, []}
           ]

    Tycho.stop(:test_compare)
  end

  test "validation values, at the epoch and the step of its end" do
    widget = Compare.new(id: :test_compare)
    meta = %{type: :epoch, run: "a"}
    Tycho.emit(%{"validation_loss" => 0.5, "loss" => 0.4}, Map.merge(meta, %{epoch: 0, step: 30}))
    Tycho.emit(%{}, Map.merge(meta, %{epoch: 1, step: 60}))
    Tycho.emit(%{"validation_loss" => 0.7}, Map.merge(meta, %{epoch: 2, step: 90}))

    assert [[1, 30, _, 0.5], [3, 90, _, 0.7]] = points(widget, "a", :epoch, "validation_loss")
    # That of training too: no step gave it.
    assert [[1, 30, _, 0.4]] = points(widget, "a", :epoch, "loss")

    assert %{epochs: 3, last: %{"validation_loss" => 0.7}, best: best} = run(widget, "a")
    assert %{value: 0.5, epoch: 1, step: 30} = best["validation_loss"]
    Tycho.stop(:test_compare)
  end

  test "of a loss that could not be read, neither the last nor the best is an old one" do
    widget = Compare.new(id: :test_compare)
    at = fn e -> %{type: :epoch, run: "a", epoch: e, step: 10 * (e + 1)} end
    Tycho.emit(%{"loss" => 5.0, "validation_loss" => 0.5}, at.(0))
    assert %{best: %{"loss" => %{value: 5.0}}, final: %{"loss" => 5.0}} = run(widget, "a")

    Tycho.emit(%{"validation_loss" => 0.4}, Map.put(at.(1), :unread, %{"loss" => 13.0}))
    a = run(widget, "a")
    assert a.last["loss"] == %{under: 13.0} and a.final["loss"] == %{under: 13.0}
    refute is_map_key(a.best, "loss")
    assert a.best["validation_loss"].value == 0.4
    # What was read stays drawn.
    assert values(widget, "a", :epoch, "loss") == [{1, 5.0}]

    # The epoch in between may have been the best: there is none, though this one is read.
    Tycho.emit(%{"loss" => 4.0}, at.(2))
    a = run(widget, "a")
    assert a.final["loss"] == 4.0 and not is_map_key(a.best, "loss")
    Tycho.stop(:test_compare)
  end

  test "options are checked" do
    for {opts, message} <- [
          {[metrics: "loss"], ~r/metrics: is a list of metric names, got: "loss"/},
          {[metrics: []], ~r/metrics: is a list of metric names/},
          {[metrics: ["validation_loss"]], ~r/metrics: give "loss" for "validation_loss"/},
          {[smoothing: "a"], ~r/smoothing: is a number from 0 \(none\) to 0.99/},
          {[smoothing: 1], ~r/smoothing:/},
          {[window: 0], ~r/window: is a positive integer/},
          {[runs: "a"], ~r/runs: is a list of run names/},
          {[by: :steps], ~r/by: is :step, :epoch or :time, got: :steps/}
        ] do
      assert_raise ArgumentError, message, fn -> Compare.new([id: :test_compare] ++ opts) end
    end
  end

  test "past the window, long runs are thinned and keep their start; short ones stay whole" do
    widget = Compare.new(id: :test_compare, metrics: ["loss"], window: 200)

    for s <- 1..300, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "long"})
    for s <- 1..10, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "short"})
    for s <- 1..300, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "later"})

    [long, short, later] =
      for r <- ~w(long short later), do: for({s, _} <- values(widget, r, :step, "loss"), do: s)

    assert length(long ++ short ++ later) in 100..200
    assert short == Enum.to_list(1..10)

    for steps <- [long, later] do
      assert steps == Enum.sort(steps)
      assert hd(steps) == 1 and List.last(steps) == 300
    end

    Tycho.stop(:test_compare)
  end

  test "it draws the metrics asked for, and knows the names of the others" do
    widget = Compare.new(id: :test_compare)
    gan = %{"d_loss" => 0.6, "g_loss" => 2.0}
    Tycho.emit(gan, %{type: :epoch, epoch: 0, step: 1, run: "gan"})
    page = connect(widget)
    assert [%{names: ["d_loss", "g_loss"]}] = page.runs
    assert [%{kind: :ends}] = page.points
    Tycho.stop(:test_compare)
  end

  test "a training that reports only at the end of each epoch, as a loop without step/2" do
    widget = Compare.new(id: :test_compare, metrics: ["loss", "score"])

    train = fn s, run ->
      n = run.epoch + 1
      {s, %{"loss" => 1.0 / n, "validation_loss" => 2.0 / n, "score" => n}}
    end

    Tycho.Loop.run(Tycho.Loop.new(train, 0, run: "loop", epochs: 2))

    # By epoch, from 1: it has no step to be drawn at.
    assert [[1, nil, _, 1.0], [2, nil, _, 0.5]] = points(widget, "loop", :epoch, "loss")
    assert values(widget, "loop", :epoch, "validation_loss") == [{1, 2.0}, {2, 1.0}]
    assert values(widget, "loop", :epoch, "score") == [{1, 1}, {2, 2}]
    assert %{step: nil, epochs: 2, last: %{"loss" => 0.5}} = run(widget, "loop")

    # Next to one that reports steps: the last of its loss is that of its steps.
    meta = %{run: "steps", step: 40, epoch: 0}
    Tycho.emit(%{"loss" => 0.3}, Map.put(meta, :type, :step))
    Tycho.emit(%{"loss" => 0.4, "score" => 5}, Map.put(meta, :type, :epoch))
    assert values(widget, "steps", :step, "loss") == [{40, 0.3}]
    assert [[1, 40, _, 5]] = points(widget, "steps", :epoch, "score")
    assert %{step: 40, last: %{"loss" => 0.3, "score" => 5}} = run(widget, "steps")
    Tycho.stop(:test_compare)
  end

  test "the last and the best to compare are of the epochs, not of the steps" do
    widget = Compare.new(id: :test_compare, metrics: ["loss"])

    # Of small batches, a step has a low loss by chance, and the run is the worse one.
    give = fn run, epoch, steps, mean ->
      for {loss, i} <- Enum.with_index(steps, 1),
          do:
            Tycho.emit(%{"loss" => loss}, %{
              type: :step,
              run: run,
              epoch: epoch,
              step: 3 * epoch + i
            })

      if mean,
        do:
          Tycho.emit(%{"loss" => mean}, %{
            type: :epoch,
            run: run,
            epoch: epoch,
            step: 3 * epoch + 3
          })
    end

    give.("small", 0, [0.9, 0.1, 0.8], nil)
    assert %{final: final, best: %{"loss" => %{value: 0.1}}} = run(widget, "small")
    assert final == %{}

    Tycho.emit(%{"loss" => 0.6}, %{type: :epoch, run: "small", epoch: 0, step: 3})
    give.("small", 1, [0.7, 0.05, 0.2], 0.65)
    give.("large", 0, [0.6, 0.5, 0.55], 0.55)
    give.("large", 1, [0.5, 0.52, 0.51], 0.51)

    # What Curves shows while it trains is still that of the last step.
    assert %{last: %{"loss" => 0.2}, final: %{"loss" => 0.65}} = small = run(widget, "small")
    assert %{value: 0.6, epoch: 1, step: 3} = small.best["loss"]
    assert %{final: %{"loss" => 0.51}, best: %{"loss" => %{value: 0.51}}} = run(widget, "large")

    # Trained again from the end of its first epoch: the second is not of it any more.
    Tycho.emit(%{}, %{type: :start, run: "large", resumed: true, epoch: 1, step: 3})
    give.("large", 1, [0.01], nil)
    assert %{final: %{"loss" => 0.55}, best: %{"loss" => %{value: 0.55}}} = run(widget, "large")
    Tycho.stop(:test_compare)
  end

  test "NaN, the direction of each metric, and hyperparameters to six digits" do
    widget = Compare.new(id: :test_compare, metrics: ["loss"])

    for {run, lr, loss, val} <- [{"b", 0.009000000000000001, 0.5, 0.6}, {"a", :auto, :nan, :nan}] do
      meta = %{run: run, hyperparams: %{lr: lr, nesterov: true}}
      Tycho.emit(%{"loss" => loss}, Map.merge(meta, %{type: :step, step: 1}))

      Tycho.emit(
        %{"validation_loss" => val, "elo" => 1},
        Map.merge(meta, %{type: :epoch, epoch: 0, step: 1})
      )
    end

    assert %{hyper: [["lr", "0.009"], ["nesterov", "true"]]} = b = run(widget, "b")
    assert %{"loss" => "min", "validation_loss" => "min", "elo" => "assumed"} = b.directions
    assert %{hyper: [["lr", "auto"], _], last: last, best: best} = run(widget, "a")
    assert %{"loss" => :nan, "validation_loss" => :nan} = last
    refute is_map_key(best, "loss") or is_map_key(best, "validation_loss")
    Tycho.stop(:test_compare)
  end

  test "runs: only those named, and what changed in one from another process" do
    widget = Compare.new(id: :test_compare, runs: ["a", :b])
    for r <- ["a", :b, "c"], do: Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: r})

    change = %{type: :change, run: "a", change: :learning_rate, value: 0.1, epoch: 0, step: 2}
    Task.await(Task.async(fn -> Tycho.emit(%{}, change) end))

    assert [%{name: "a", marks: [mark]}, %{name: "b", marks: []}] = connect(widget).runs
    assert mark.text == "learning rate → 0.1"
    Tycho.stop(:test_compare)
  end

  test "the page hears of what is new in one message now and then" do
    widget = Compare.new(id: :test_compare, metrics: ["loss"])
    assert %{n: 0, runs: [], points: []} = connect(widget)
    for s <- 1..500, do: Tycho.emit(%{"loss" => 1 / s}, %{type: :step, step: s, run: "a"})
    assert_receive {:runtime_broadcast, "js_live", _, {:event, "new", %{n: 1} = told, _}}, 2_000
    assert %{runs: [%{name: "a", key: key}], points: points} = told

    # A page that opens now: the others are told what it already has.
    page = connect(widget)
    assert [%{run: ^key, points: all}] = page.points
    assert Enum.map(all, &hd/1) == Enum.to_list(1..500)
    told = Enum.flat_map(points, & &1.points)

    rest =
      if length(told) < 500 do
        assert_broadcast_event(widget, "new", %{n: 2, points: [%{whole: false, points: rest}]})
        rest
      else
        []
      end

    assert told ++ rest == all
    assert page.n == if(rest == [], do: 1, else: 2)
    Tycho.stop(:test_compare)
  end

  test "two trainings at once under one name get a line each" do
    widget = Compare.new(id: :test_compare_twins, metrics: ["loss"])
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

    assert %{epochs: 3, last: %{"loss" => 1.0}, status: "training"} = run(widget, "a")
    assert %{epochs: 3, last: %{"loss" => 2.0}} = run(widget, "a (2)")

    for pid <- [first, second] do
      send(pid, :end)
      assert_receive :ended
    end

    # Once both ended, the name is free: trained again, it replaces the first line.
    Tycho.emit(%{}, %{type: :start, run: "a"})
    Tycho.emit(%{"loss" => 3.0}, %{type: :step, step: 0, run: "a"})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "a", step: 0})
    assert %{epochs: 1, color: 0, last: %{"loss" => 3.0}} = run(widget, "a")
    assert %{status: "done", color: 1} = run(widget, "a (2)")

    # One cut short never says that it ended: its line is free once its process is gone.
    for _ <- 1..2 do
      cut = spawn(fn -> Tycho.emit(%{}, %{type: :start, run: "a"}) end)
      ref = Process.monitor(cut)
      assert_receive {:DOWN, ^ref, _, _, _}
      assert %{status: "training"} = run(widget, "a (2)")
    end

    assert length(connect(widget).runs) == 2
    Tycho.stop(:test_compare_twins)
  end
end
