Code.require_file("support/alone.exs", __DIR__)

defmodule Tycho.PerformanceTest do
  use ExUnit.Case, async: false

  alias Tycho.Performance

  defp step(step, compute, data, overhead \\ 0.0, steps \\ 10),
    do: %{
      type: :step,
      epoch: 0,
      step: step,
      timing: %{steps: steps, compute: compute, data: data, overhead: overhead, first_step: 3.0}
    }

  defp epoch(n, timing),
    do: %{
      type: :epoch,
      epoch: n,
      timing:
        Map.merge(
          %{
            steps: 100,
            compute: 1.0,
            data: 0.1,
            overhead: 0.01,
            busy: 0.0,
            seconds: 1.11,
            params: 0.001,
            gradients: nil,
            validation: nil,
            memory: 1
          },
          timing
        )
    }

  defp findings(perf), do: perf |> Performance.summary() |> Map.fetch!(:findings)
  defp ids(perf), do: perf |> findings() |> Enum.map(& &1.id)

  test "names the bottleneck" do
    p = Performance.new(batch_size: 32)
    assert %{rate: nil, findings: []} = Performance.summary(p)

    # Steps only, before an epoch ends: 10 steps take 0.1 s of compute and 0.3 s waiting.
    p = Performance.observe(p, step(10, 0.1, 0.3))
    s = Performance.summary(p)
    assert s.window == "the last 10 steps"
    assert_in_delta s.rate, 25.0, 1.0e-9
    assert_in_delta s.samples, 800.0, 1.0e-9
    assert_in_delta s.shares.data, 0.75, 1.0e-9
    assert hd(s.findings).id == "data"
    # The first step (3 s) is 75 times a normal one: compiling.
    assert "compile" in ids(p)

    # An epoch whose validation takes as long as its steps.
    p = Performance.observe(p, epoch(0, %{validation: 1.2}))
    s = Performance.summary(p)
    assert s.window == "epoch 1"
    assert hd(s.findings).id == "after_epoch"
    assert hd(s.findings).detail =~ "the validation"

    # A healthy epoch: the steps are the limit.
    p = Performance.observe(p, epoch(1, %{}))
    assert ids(p) |> hd() == "compute"

    # A bit of each: none is large alone, and together they are a third of the time.
    some = Performance.observe(p, epoch(2, %{data: 0.35, overhead: 0.02, validation: 0.3}))
    assert [%{id: "around", detail: detail} | _] = findings(some)

    assert detail =~
             "The rest: 21% waiting for the next batch, 18% after the steps of the epoch, 1% Tycho's own events."

    # Tycho's own events.
    p = Performance.observe(p, epoch(2, %{compute: 1.0, data: 0.0, overhead: 0.3, seconds: 1.3}))
    assert hd(ids(p)) == "overhead"

    # A third of a second in all is a note, and ten seconds a warning.
    assert [%{level: "info", detail: detail} | _] = Performance.summary(p).findings
    assert detail =~ "In all, 320 ms so far."

    p = Performance.observe(p, epoch(3, %{compute: 20.0, data: 0.0, overhead: 10.0, seconds: 30}))

    assert [%{id: "overhead", level: "warning", detail: detail} | _] =
             Performance.summary(p).findings

    assert detail =~ "In all, 10 s so far."

    # The widgets that run the model on the training's device: not its data, nor its limit.
    held = epoch(4, %{compute: 1.0, data: 0.05, overhead: 0.0, widgets: 1.0, seconds: 2.05})
    p = Performance.observe(p, held)
    assert [%{id: "widgets", level: "info", detail: detail} | _] = Performance.summary(p).findings
    assert detail =~ "10.5 ms or less, and 20.5 ms with them"
    refute "data" in ids(p) or "compute" in ids(p)

    # At it most of the time and hardly in the way, as far as it is known: not said to be nothing.
    busy = %{compute: 1.0, data: 0.05, overhead: 0.0, widgets: 0.1, busy: 0.92, seconds: 1.15}
    p = Performance.observe(p, epoch(5, busy))
    assert [%{id: "compute", title: title, detail: detail, hint: hint} | _] = findings(p)
    assert title == "The steps take the time"
    assert detail =~ "running the model for 80% of the time"
    assert hint =~ "with the widgets closed" and hint =~ "larger batches"
    p = Performance.observe(p, epoch(6, %{busy | widgets: 0.0, busy: 0.1}))
    assert [%{title: "The computation is the limit"} | _] = findings(p)

    # The same when the getting of the batches is not told apart.
    p = Performance.observe(p, epoch(7, %{busy | data: nil}))
    assert [%{detail: detail, hint: hint} | _] = findings(p)
    assert detail =~ "Tycho.Loop.data/2" and detail =~ "running the model for 84% of the time"
    assert hint =~ "with the widgets closed"

    # And of a wait for data, unless it is told already.
    slow = %{busy | data: 1.0, seconds: 2.1}
    p = Performance.observe(p, epoch(8, slow))
    assert [%{id: "data", detail: detail}] = findings(p) |> Enum.reject(&(&1.id == "compile"))
    assert detail =~ "running the model for 44% of the time"
    p = Performance.observe(p, epoch(9, %{slow | widgets: 1.0}))
    assert [%{id: "data", detail: detail}, %{id: "widgets"} | _] = findings(p)
    refute detail =~ "running the model"

    # A new run starts over, keeping the batch size.
    p = Performance.observe(p, %{type: :start, compiler: "EXLA"})
    assert p.epochs == [] and p.batch_size == 32

    # What compiles already is not told to.
    p = Performance.observe(p, epoch(0, %{}))
    refute hd(Performance.summary(p).findings).hint =~ "EXLA"
  end

  test "a recording that does not say when the widgets were at it, as those of 0.4.0" do
    old = fn meta -> update_in(meta.timing, &Map.drop(&1, [:busy, :widgets])) end

    for events <- [[old.(epoch(0, %{}))], for(i <- 1..5, do: old.(step(10 * i, 1.0, 0.1)))] do
      p = Enum.reduce(events, Performance.new(), &Performance.observe(&2, &1))

      assert [%{id: "compute", title: "The steps take the time", detail: detail} | _] =
               findings(p)

      assert detail =~ "Nothing says here whether a widget was running the model"

      # In Python they do not run on what the training runs on.
      p = Enum.reduce(events, p, &Performance.observe(&2, Map.put(&1, :language, "python")))
      assert [%{title: "The computation is the limit"} | _] = findings(p)
    end

    p = Performance.observe(Performance.new(), old.(epoch(0, %{data: 1.0})))
    assert [%{id: "data", detail: detail} | _] = findings(p)
    assert detail =~ "the next batch being made. Nothing says here"

    # Intervals merged two by two: one that does not say is enough.
    p = %{Performance.new() | max: 4}
    known = put_in(step(1, 1.0, 0.1).timing[:busy], 0.0)

    p =
      Enum.reduce(
        [old.(step(1, 1.0, 0.1)) | List.duplicate(known, 4)],
        p,
        &Performance.observe(&2, &1)
      )

    assert Enum.map(p.intervals, & &1.busy) == [nil, 0.0, 0.0]
  end

  test "a loop that does not tell its data from its steps, or has no steps" do
    # As Tycho.Loop sends them: data: nil is not known, rest: what comes after the last step.
    p = Performance.new(batch_size: 10)
    p = Performance.observe(p, step(10, 0.4, nil))
    assert %{split: false, rate: 25.0, shares: %{compute: 1.0}} = Performance.summary(p)

    p = Performance.observe(p, epoch(0, %{data: nil, seconds: 1.01, rest: 0.0}))
    s = Performance.summary(p)
    assert [%{id: "compute", level: "info", title: title, detail: detail} | _] = s.findings
    assert title == "The steps take the time"
    assert detail =~ "with the getting of their batches" and detail =~ "Tycho.Loop.data/2"

    # Told apart, it is as with Axon.
    p = Performance.observe(p, epoch(1, %{data: 0.0, seconds: 1.01, rest: 0.0}))

    assert %{split: true, findings: [%{title: "The computation is the limit"} | _]} =
             Performance.summary(p)

    p = Performance.observe(p, epoch(2, %{data: nil, seconds: 1.01, rest: 3.0}))
    s = Performance.summary(p)
    assert_in_delta s.shares.rest, 3 / 4.011, 1.0e-6
    assert_in_delta s.shares |> Map.values() |> Enum.sum(), 1.0, 1.0e-9
    assert [%{id: "after_epoch", detail: detail} | _] = s.findings
    assert detail =~ "what your function does after its last step (3.0 s)"

    # No step/2: whole epochs, and no rate.
    whole = %{steps: 0, compute: 2.0, data: nil, overhead: 0, seconds: 2.0, rest: nil}
    p = Performance.new() |> Performance.observe(%{type: :start})
    s = p |> Performance.observe(epoch(0, whole)) |> Performance.summary()
    assert %{rate: nil, step: nil, window: "epoch 1", split: false} = s
    assert [%{title: "Only whole epochs are timed", hint: hint}] = s.findings
    assert hint =~ "Tycho.Loop.step/2"

    # An epoch of Axon with the first step only has nothing timed yet.
    one = %{steps: 0, compute: 0.0, data: 0.0, overhead: 0.0, seconds: 3.0}
    s = Performance.new() |> Performance.observe(epoch(0, one)) |> Performance.summary()
    assert %{rate: nil, findings: []} = s
    refute Map.has_key?(s, :shares)
  end

  test "speaks to a training in Python of what it has there" do
    summary = fn timing ->
      meta = Map.merge(epoch(0, timing), %{language: "python"})
      Performance.new() |> Performance.observe(meta) |> Performance.summary()
    end

    text = fn timing -> Enum.map_join(summary.(timing).findings, &(&1.detail <> &1.hint)) end
    assert text.(%{data: 2.0}) =~ "num_workers"
    assert text.(%{overhead: 1.0}) =~ "every= in tycho.Run"
    assert text.(%{params: 1.0}) =~ "Leave model= out"
    assert text.(%{rest: 1.0}) =~ "the training does after its last step"
    assert text.(%{data: nil}) =~ "run.data(loader)"
    assert text.(%{first_step: 5.0}) =~ "torch.compile"

    for t <- [%{data: 2.0}, %{overhead: 1.0}, %{params: 1.0}, %{rest: 1.0}, %{data: nil}, %{}],
        do: refute(text.(t) =~ ~r/Axon|Nx|Tycho\.[A-Z]/)

    assert %{shares: %{rest: rest}, seconds: %{rest: 1.0}} = summary.(%{rest: 1.0})
    assert_in_delta rest, 1.0 / 2.111, 1.0e-9
  end

  test "says what it cannot use" do
    for bad <- ["64", 0, -1, 2.5] do
      assert_raise ArgumentError, ~r/:batch_size must be a whole number above 0/, fn ->
        Performance.new(batch_size: bad)
      end
    end

    assert_raise ArgumentError, ~r/unknown option :batch/, fn -> Performance.new(batch: 64) end

    # Seconds given as whole numbers, in events of one's own.
    p = Performance.observe(Performance.new(), step(10, 1, 3))
    assert hd(Performance.summary(p).findings).detail =~ "75% of each step"
  end

  test "keeps a long run within its budget by merging neighbours" do
    p =
      Enum.reduce(1..1500, Performance.new(), fn i, p ->
        Performance.observe(p, step(i, 0.1, 0.0))
      end)

    assert length(p.intervals) <= 600
    assert p.intervals |> Enum.map(& &1.steps) |> Enum.sum() == 15_000
    assert List.last(p.intervals).step == 1500
  end

  test "says which runs its figures come from" do
    at = fn meta, run -> Map.put(meta, :run, run) end

    # Two runs at once: each figure is from the one that reported last.
    p =
      Performance.new()
      |> Performance.observe(%{type: :start, run: "a"})
      |> Performance.observe(%{type: :start, run: "b"})
      |> Performance.observe(at.(step(10, 0.1, 0.0), "a"))
      |> Performance.observe(at.(step(10, 0.1, 0.3), "b"))

    assert %{runs: ["b", "a"], run: nil} = Performance.summary(p)

    p = Performance.observe(p, at.(epoch(0, %{}), "b"))
    assert %{runs: ["b", "a"], run: "b", window: "epoch 1"} = Performance.summary(p)

    # One after the other: a start starts over.
    p = Performance.observe(p, %{type: :start, run: "c"})
    assert %{runs: ["c"], rate: nil} = Performance.summary(p)
    p = Performance.observe(p, at.(step(10, 0.1, 0.0), "c"))
    assert %{runs: ["c"], run: "c"} = Performance.summary(p)
  end

  describe "the adapter's timing" do
    setup do
      Tycho.Alone.alone()
      test = self()
      id = {:perf_test, make_ref()}

      :telemetry.attach(id, [:tycho, :event], &__MODULE__.forward/4, test)
      on_exit(fn -> :telemetry.detach(id) end)
      :ok
    end

    def forward(_event, _measurements, meta, test), do: send(test, {:meta, meta})

    test "splits steps into compute and waiting for data; epochs into steps and after" do
      {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {200, 4})
      y = Nx.sum(x, axes: [1], keep_axes: true) |> Nx.greater(2) |> Nx.as_type(:f32)
      model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(1, activation: :sigmoid)

      # Each batch takes 4 ms to arrive.
      data =
        Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(y, 20))
        |> Stream.map(fn b ->
          Process.sleep(4)
          b
        end)

      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(
        every: 5,
        model: model,
        loss: :binary_cross_entropy,
        validation: {x, y}
      )
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

      metas = collect([])
      steps = Enum.filter(metas, &(&1.type == :step))
      epochs = Enum.filter(metas, &(&1.type == :epoch))

      # Step events come after 5, 10... steps; the first step of the run is left out.
      assert [%{step: 5, timing: %{steps: 4}}, %{step: 10, timing: %{steps: 5} = t} | _] = steps
      assert t.data >= 5 * 0.004
      assert t.compute > 0 and is_number(t.first_step)

      assert [%{timing: e0}, %{timing: e1}] = epochs
      # The first step of the run is left out of the counts.
      assert e0.steps == 9 and e1.steps == 10
      assert e1.data >= 10 * 0.004
      assert e1.seconds >= e1.compute + e1.data
      assert e1.validation > 0 and e1.gradients == nil and is_number(e1.params)
      assert e1.memory > 0

      # Off on request.
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(every: 5, timing: false)
      |> Axon.Loop.run(
        Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(y, 20)),
        Axon.ModelState.empty(),
        epochs: 1
      )

      refute Enum.any?(collect([]), &Map.has_key?(&1, :timing))
    end

    # A widget that runs the model holds the device, and the training waits for it: here, a
    # process that says it does, while the batch or the step waits for its end.
    test "waiting for a widget that runs the model is neither data nor compute" do
      x = Nx.iota({200, 4}, type: :f32) |> Nx.divide(800)
      batches = Enum.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.broadcast(0.5, {200, 1}), 10))

      # A sleep takes longer on a busy machine: it is compared with what it took.
      slept = :counters.new(1, [])

      sleep = fn ->
        {us, :ok} = :timer.tc(fn -> Process.sleep(15) end)
        :counters.add(slept, 1, us)
      end

      busy = fn -> Task.await(Task.async(fn -> Tycho.Busy.run(sleep) end)) end

      train = fn data, options ->
        Axon.input("x", shape: {nil, 4})
        |> Axon.dense(1)
        |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
        |> Tycho.Axon.attach(Keyword.merge([every: 1000], options))
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

        metas = collect([])
        assert [_, %{timing: t}] = Enum.filter(metas, &(&1.type == :epoch))
        send(self(), {:metas, metas})
        t
      end

      # In the coming of the last eight batches of twenty; a wait of 3 ms is of the data.
      waited = :counters.new(1, [])

      held =
        batches
        |> Enum.with_index()
        |> Stream.map(fn {batch, i} ->
          {us, :ok} = :timer.tc(fn -> Process.sleep(3) end)
          :counters.add(waited, 1, us)
          if i >= 12, do: busy.()
          batch
        end)

      t = train.(held, [])
      assert t.steps == 20
      # Of the two epochs, the last one.
      assert_in_delta t.widgets, :counters.get(slept, 1) / 2 / 1.0e6, 0.03
      assert t.data >= 19 * 0.003 and t.data < :counters.get(waited, 1) / 2 / 1.0e6 + 0.06
      assert_in_delta t.seconds, t.compute + t.data + t.widgets + t.overhead, 0.01

      # With an event every 8 steps, one of them has steps of both epochs: what was waited for is
      # the same, by epoch and by interval.
      assert_received {:metas, _}
      train.(held, every: 8)
      assert_received {:metas, metas}
      sums = fn type -> for(%{type: ^type, timing: t} <- metas, do: t.widgets) end
      assert length(sums.(:step)) == 5
      assert_in_delta Enum.sum(sums.(:step)), Enum.sum(sums.(:epoch)), 1.0e-6
      assert Enum.all?(sums.(:epoch), &(&1 > 0))

      # The same wait for something else is of the data.
      slow =
        batches
        |> Enum.with_index()
        |> Stream.map(fn {batch, i} ->
          if i >= 12, do: Process.sleep(15)
          batch
        end)

      t = train.(slow, [])
      assert t.widgets == 0 and t.data >= 8 * 0.015
    end

    test "a handler of the loop is between steps, wherever it was added; the flight recorder is Tycho's" do
      x = Nx.iota({100, 4}, type: :f32) |> Nx.divide(400)
      data = Enum.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.broadcast(0.5, {100, 1}), 10))

      # 4 ms after every step, by a handler added before Tycho's.
      Axon.input("x", shape: {nil, 4})
      |> Axon.dense(1)
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
      |> Axon.Loop.handle_event(:iteration_completed, fn state ->
        Process.sleep(4)
        {:continue, state}
      end)
      |> Tycho.Axon.attach(every: 1000)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

      assert [_, %{timing: e1}] = Enum.filter(collect([]), &(&1.type == :epoch))
      assert e1.steps == 10 and e1.data >= 10 * 0.004
      assert e1.compute < 10 * 0.004 and e1.overhead == 0

      # No step event (every: 1000): what is Tycho's is the flight recorder's.
      Axon.input("x", shape: {nil, 4})
      |> Axon.dense(1)
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(every: 1000, flight: true)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

      assert [_, %{timing: e1}] = Enum.filter(collect([]), &(&1.type == :epoch))
      assert e1.overhead > 0
    end

    test "a pause is not a wait for data" do
      x = Nx.iota({40, 4}, type: :f32)
      data = Enum.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.broadcast(0.5, {40, 1}), 10))
      run = "perf_paused"
      id = {:pause, make_ref()}

      # Asked in the middle of epoch 1, and given back 300 ms later.
      Tycho.listen(id, fn _, meta ->
        if meta.type == :step and meta.step == 6 do
          Tycho.Control.request(run, :pause)
          spawn(fn -> Process.sleep(300) && Tycho.Control.request(run, :resume) end)
        end
      end)

      Axon.input("x", shape: {nil, 4})
      |> Axon.dense(1)
      |> Axon.Loop.trainer(:mean_squared_error, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(every: 1, run: run)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)

      Tycho.stop(id)

      assert [e0, e1, e2] = Enum.filter(collect([]), &(&1.type == :epoch))
      assert e1.held >= 0.25
      refute Map.has_key?(e0, :held) or Map.has_key?(e2, :held)
      assert e1.timing.data < 0.1 and e1.timing.seconds < 0.2
    end

    defp collect(acc) do
      receive do
        {:meta, meta} -> collect([meta | acc])
      after
        50 -> Enum.reverse(acc)
      end
    end
  end

  test "the wait for the widgets when the training ends, in the time of no epoch" do
    # The widget takes over a second with what came before the end.
    parent = self()

    relay =
      spawn(fn ->
        receive do
          {:cast, {:finish, ref}, nil} ->
            Process.sleep(1_200)
            Tycho.Kino.Relay.finished(ref)
        end
      end)

    Tycho.listen(:slow_at_the_end, fn _, meta ->
      send(parent, {:seen, meta[:type], meta})
      if meta[:type] == :done, do: Tycho.Kino.Relay.finish(relay)
    end)

    on_exit(fn -> Tycho.stop(:slow_at_the_end) end)
    held = epoch(4, %{compute: 1.0, data: 0.05, overhead: 0.0, widgets: 1.0, seconds: 2.05})
    p = Performance.observe(Performance.new(), held)
    assert %{id: "widgets", detail: detail} = hd(Performance.summary(p).findings)
    assert detail =~ "In all, 1.0 s up to the end of epoch 5."

    Tycho.emit(%{}, %{type: :done, run: "w", epoch: 4})
    assert_received {:seen, :findings, %{run: "w", epoch: 4, source: :performance} = meta}
    assert [%{id: "widgets_at_end", level: "info", detail: detail}] = meta.findings
    assert detail =~ ~r/^1\.[2-9]\d* s after its last epoch/

    p = Performance.observe(p, meta)
    assert ["widgets" | rest] = for(f <- Performance.summary(p).findings, do: f.id)
    assert "widgets_at_end" in rest
    d = Tycho.Diagnosis.observe(Tycho.Diagnosis.new(), %{}, meta)
    assert [%{id: "widgets_at_end", source: "performance"}] = Tycho.Diagnosis.findings(d)

    # Played back, nobody trained: the wait of now is not of that training.
    Tycho.relay(%{}, %{type: :done, run: "w", epoch: 4})
    refute_received {:seen, :findings, _}
    # And the next training starts from none.
    Tycho.emit(%{}, %{type: :done, run: "w", epoch: 4})
    refute_received {:seen, :findings, _}
  end

  describe "widget" do
    import Kino.Test

    setup :configure_livebook_bridge

    test "shows the summary as events come" do
      widget = Tycho.Kino.Performance.new(batch_size: 8, id: :perf_widget_test)
      assert %{status: "waiting", summary: %{rate: nil}} = connect(widget)

      Tycho.emit(%{}, %{type: :start, epochs: 1})
      assert_broadcast_event(widget, "state", %{status: "running"}, 2000)

      Tycho.emit(%{}, step(10, 0.1, 0.3))

      assert_broadcast_event(
        widget,
        "state",
        %{summary: %{rate: rate, findings: [_ | _]}, intervals: [_]},
        2000
      )

      assert_in_delta rate, 25.0, 1.0e-9

      Tycho.emit(%{}, epoch(0, %{validation: 0.5}))
      assert_broadcast_event(widget, "state", %{epochs: [%{validation: 0.5}]}, 2000)

      # Another run still training after one is done.
      Tycho.emit(%{}, %{type: :done})
      assert_broadcast_event(widget, "state", %{status: "done"}, 2000)
      Tycho.emit(%{}, epoch(1, %{}))
      assert_broadcast_event(widget, "state", %{status: "running"}, 2000)
    end

    test "says when the events carry no timings" do
      widget = Tycho.Kino.Performance.new(id: :perf_widget_untimed)
      connect(widget)

      Tycho.emit(%{}, %{type: :start, epochs: 1})
      Tycho.emit(%{}, %{type: :step, epoch: 0, step: 10})
      Tycho.emit(%{}, %{type: :done})
      assert_broadcast_event(widget, "state", %{untimed: true, status: "done"}, 2000)
    end
  end
end
