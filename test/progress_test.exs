defmodule Tycho.Kino.ProgressTest do
  use ExUnit.Case, async: false
  import Kino.Test
  alias Tycho.Kino.Progress

  setup :configure_livebook_bridge

  test "follows start, steps, epochs and done, with rate and ETA" do
    s = Progress.fresh(nil)
    s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 10, run: "a"})
    assert %{status: "running", total: 10, run: "a"} = s

    s =
      Progress.apply_event(s, 1000, %{"loss" => 0.9}, %{type: :step, step: 10, epoch: 0, run: "a"})

    s =
      Progress.apply_event(s, 2000, %{"loss" => 0.8}, %{type: :step, step: 30, epoch: 0, run: "a"})

    assert_in_delta s.rate, 20.0, 1.0e-9

    s =
      Progress.apply_event(s, 2000, %{"loss" => 0.7, "validation_loss" => 0.9}, %{
        type: :epoch,
        epoch: 0,
        run: "a"
      })

    s = Progress.apply_event(s, 4000, %{"loss" => 0.6}, %{type: :epoch, epoch: 1, run: "a"})

    v = Progress.view(s, 4500)
    assert v.completed == 2
    assert v.elapsed == 4500
    # 2 s per epoch, 8 epochs left
    assert v.eta == 16_000
    assert v.metrics == [["loss", 0.6], ["validation_loss", 0.9]]

    s = Progress.apply_event(s, 5000, %{}, %{type: :done, status: :halted, step: 50, run: "a"})
    v = Progress.view(s, 9000)
    assert %{status: "stopped", elapsed: 5000, eta: nil, step: 50} = v
  end

  test "a training that goes on from an epoch has the ones before it done from the start" do
    start = %{type: :start, epochs: 5, run: "a"}
    now = fn meta -> Progress.fresh(nil) |> Progress.apply_event(0, %{}, meta) end

    s = now.(Map.merge(start, %{epoch: 2, step: 74}))
    assert %{completed: 2, epoch: 1, step: 74, total: 5} = Progress.view(s, 10)
    s = Progress.apply_event(s, 1000, %{}, %{type: :epoch, epoch: 2, step: 111, run: "a"})
    assert %{completed: 3, step: 111, eta: 2000} = Progress.view(s, 1000)

    # From the middle of the first epoch, and from the start.
    assert %{completed: 0, epoch: nil, step: 6} =
             Progress.view(now.(Map.merge(start, %{epoch: 0, step: 6})), 10)

    assert %{completed: 0, epoch: nil, step: 0} =
             Progress.view(now.(Map.put(start, :epoch, 0)), 10)
  end

  test "a loss that can no longer be read does not stay at its last value" do
    s = Progress.apply_event(Progress.fresh(nil), 0, %{}, %{type: :start, epochs: 3, run: "a"})
    step = %{type: :step, step: 10, epoch: 0, run: "a"}
    s = Progress.apply_event(s, 10, %{"loss" => 9.0e5, "acc" => 0.1}, step)
    lost = Map.put(step, :unread, %{"loss" => 47.0})
    s = Progress.apply_event(s, 20, %{"acc" => 0.2}, lost)
    assert Progress.view(s, 20).metrics == [["acc", 0.2], ["loss", %{under: 47.0}]]

    epoch = %{type: :epoch, epoch: 0, run: "a", unread: %{"loss" => 14.0}}
    s = Progress.apply_event(s, 30, %{}, epoch)
    assert ["loss", %{under: 14.0}] in Progress.view(s, 30).metrics
    s = Progress.apply_event(s, 40, %{"loss" => 12.0}, step)
    assert ["loss", 12.0] in Progress.view(s, 40).metrics
  end

  test "trainings in a row: it says which one it shows, and the ones before" do
    s =
      Enum.reduce(["a", "b", "a", "c"], Progress.fresh(nil), fn run, s ->
        s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 1, run: run})
        assert Progress.view(s, 0).shown == nil or s.run == run
        Progress.apply_event(s, 1, %{}, %{type: :done, run: run, status: :completed})
      end)

    assert s.before == ["b", "a"]

    assert Progress.view(s, 1).shown ==
             "Shows c, the latest training: b and a before it are not shown here (run: picks one)."

    # The same training run again is not another one.
    s = Progress.apply_event(Progress.fresh(nil), 0, %{}, %{type: :start, run: "a"})
    s = Progress.apply_event(s, 1, %{}, %{type: :done, run: "a", status: :completed})
    s = Progress.apply_event(s, 2, %{}, %{type: :start, run: "a"})
    assert Progress.view(s, 2).shown == nil
  end

  test "a pause is not how long an epoch takes" do
    s = Progress.fresh(10) |> Progress.apply_event(0, %{}, %{type: :start, run: "a"})

    epoch = fn s, t, n, m ->
      Progress.apply_event(s, t, %{}, Map.merge(%{type: :epoch, epoch: n, run: "a"}, m))
    end

    # Paused for a minute in the first epoch, and again in the third; 2 s of training each.
    s = epoch.(s, 62_000, 0, %{held: 60.0})
    assert Progress.view(s, 62_000).eta == 9 * 2000
    s = s |> epoch.(64_000, 1, %{}) |> epoch.(126_000, 2, %{held: 60.0})
    assert %{eta: 14_000, elapsed: 126_000} = Progress.view(s, 126_000)
  end

  test "generations count as epochs and a fixed total wins" do
    s = Progress.fresh(100)
    s = Progress.apply_event(s, 0, %{"best" => 1.0}, %{type: :generation, generation: 4})
    assert %{status: "running", completed: 5, total: 100} = s
  end

  test "control requests reach the Axon loop" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)
    parent = self()

    Tycho.listen(:test_control, fn _, meta ->
      # stop as soon as the second epoch ends
      if meta[:type] == :epoch and meta.epoch == 1, do: Tycho.Control.request("ctl", :stop)
      if meta[:type] == :done, do: send(parent, {:done, meta})
    end)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
    |> Tycho.Axon.attach(every: 1, run: "ctl")
    |> Axon.Loop.run(List.duplicate({x, y}, 3), Axon.ModelState.empty(), epochs: 20)

    assert_received {:done, %{status: :halted, epoch: epoch}}
    assert epoch <= 3
    Tycho.stop(:test_control)

    # the next run starts clean
    assert Tycho.Control.status("ctl") == :stop
    Tycho.Control.reset("ctl")
    assert Tycho.Control.check("ctl") == :continue
  end

  test "a training that starts forgets what was asked of the last one; a replay does not" do
    path = Path.join(System.tmp_dir!(), "control-#{System.unique_integer([:positive])}.tycho")
    on_exit(fn -> File.rm(path) end)

    recorder = Tycho.record(path, run: "again")

    Tycho.Control.request("again", :stop)
    Tycho.Control.change("again", :checkpoint)
    Tycho.emit(%{}, %{type: :start, run: "again", epochs: 1})
    assert Tycho.Control.check("again") == :continue
    assert Tycho.Control.take_changes("again") == []

    # An atom names the same run.
    Tycho.Control.request("again", :stop)
    Tycho.emit(%{}, %{type: :start, run: :again})
    assert Tycho.Control.check("again") == :continue

    # Any other event leaves the request, and so does the start of another run.
    Tycho.Control.request("again", :stop)
    Tycho.emit(%{}, %{type: :epoch, run: "again", epoch: 0})
    Tycho.emit(%{}, %{type: :start, run: "another"})
    assert Tycho.Control.check("again") == :stop

    Tycho.Recorder.stop(recorder)
    Tycho.Control.request("again", :pause)
    assert Tycho.Recorder.replay(path) > 0
    assert Tycho.Control.status("again") == :pause
    Tycho.Control.reset("again")
  end

  test "pause blocks until resumed" do
    Tycho.Control.request("p", :pause)
    task = Task.async(fn -> Tycho.Control.check("p") end)
    refute Task.yield(task, 150)
    Tycho.Control.request("p", :resume)
    assert Task.await(task) == :continue
    Tycho.Control.reset("p")
  end

  defp shown(w, want, tries \\ 200) do
    state = :sys.get_state(w.pid).ctx.assigns.state

    cond do
      state.control == want -> state
      tries == 0 -> flunk("the panel says #{state.control}, not #{want}")
      true -> Process.sleep(10) && shown(w, want, tries - 1)
    end
  end

  test "a pause and a stop asked elsewhere show in every panel of the run" do
    [a, b] = for id <- [:asked_a, :asked_b], do: Progress.new(id: id, run: "q")
    other = Progress.new(id: :asked_other, run: "o")
    for run <- ["q", "o"], do: Tycho.emit(%{}, %{type: :start, run: run, epochs: 3})
    for w <- [a, b, other], do: shown(w, "run")

    # By a function or an action, and by the button of one of them.
    Tycho.Control.request("q", :pause)
    for w <- [a, b], do: shown(w, "pause")
    push_event(a, "control", %{"action" => "resume"})
    for w <- [a, b], do: shown(w, "run")
    push_event(b, "control", %{"action" => "pause"})
    for w <- [a, b], do: shown(w, "pause")
    Tycho.Control.request("q", :stop)
    for w <- [a, b], do: shown(w, "stop")
    shown(other, "run")

    # Ended, and read again from a recording: what was asked of it then is not asked now.
    Tycho.emit(%{}, %{type: :done, run: "q", status: :halted})
    assert shown(a, "run").status == "stopped"
    assert Tycho.Control.status("q") == :stop
    Tycho.relay(%{}, %{type: :start, run: "q", epochs: 3})
    Process.sleep(700)
    assert %{status: "running", control: "run"} = shown(a, "run")

    for id <- [:asked_a, :asked_b, :asked_other], do: Tycho.stop(id)
    Tycho.Control.reset("q")
  end

  test "a training says once that it is held, and once that it goes on" do
    test = self()

    Tycho.listen(:told, fn _, m -> if m.type == :change, do: send(test, {m.change, m}) end,
      run: "told"
    )

    Tycho.Control.request("told", :pause)
    task = Task.async(fn -> for _ <- 1..3, do: Tycho.Control.check("told") end)
    assert_receive {:pause, %{run: "told"}}
    Process.sleep(250)
    Tycho.Control.request("told", :resume)
    assert Task.await(task) == [:continue, :continue, :continue]
    assert_receive {:resume, _}
    refute_received {_, _}

    # Stopped, its end says it.
    Tycho.Control.request("told", :pause)
    task = Task.async(fn -> Tycho.Control.check("told") end)
    assert_receive {:pause, _}
    Tycho.Control.request("told", :stop)
    assert Task.await(task) == :stop
    refute_received {_, _}
    Tycho.stop(:told)
    Tycho.Control.reset("told")
  end

  test "a pause asked where a followed training runs shows here, and so does its end" do
    w = Progress.new(id: :asked_there, run: "there")
    far = &Tycho.relay(%{}, %{type: :change, change: &1, run: "there", epoch: 0, step: 3})
    Tycho.relay(%{}, %{type: :start, run: "there", epochs: 3})
    far.(:pause)
    shown(w, "pause")
    # Nothing was asked here: that is no reason to take it for going on.
    Process.sleep(700)
    shown(w, "pause")
    far.(:resume)
    assert shown(w, "run").changes == []

    # Paused here, and resumed there.
    push_event(w, "control", %{"action" => "pause"})
    far.(:pause)
    shown(w, "pause")
    far.(:resume)
    shown(w, "run")
    Process.sleep(700)
    shown(w, "run")

    # A Stop asked before the training said that it was held.
    push_event(w, "control", %{"action" => "stop"})
    far.(:pause)
    Process.sleep(50)
    shown(w, "stop")
    Tycho.stop(:asked_there)
    Tycho.Control.reset("there")
  end

  test "a breakpoint of a training elsewhere stays, with nothing asked here" do
    w = Progress.new(id: :asked_break, run: "far")
    Tycho.relay(%{}, %{type: :start, run: "far", epochs: 3})
    Tycho.relay(%{}, %{type: :change, change: :break, run: "far", epoch: 0, title: "NaN"})
    shown(w, "pause")
    Process.sleep(700)
    shown(w, "pause")
    push_event(w, "control", %{"action" => "resume"})
    shown(w, "run")
    Tycho.stop(:asked_break)
    Tycho.Control.reset("far")
  end

  test "a pause is not in the steps per second" do
    step = fn s, t, n -> Progress.apply_event(s, t, %{}, %{type: :step, step: n, run: "a"}) end

    s =
      Progress.fresh(nil)
      |> Progress.apply_event(0, %{}, %{type: :start, run: "a"})
      |> step.(100, 1)
      |> step.(200, 2)

    assert_in_delta s.rate, 10.0, 1.0e-9

    # Paused for a minute: seen to go on before the next step, or only after it.
    paused = Progress.asked(s, :pause)
    assert paused.control == "pause"
    before = paused |> Progress.asked(:run) |> step.(60_200, 3) |> step.(60_300, 4)
    later = paused |> step.(60_200, 3) |> Progress.asked(:run) |> step.(60_300, 4)
    for s <- [before, later, step.(later, 60_400, 5)], do: assert_in_delta(s.rate, 10.0, 1.0e-9)
  end

  test "a training that says nothing for longer than it uses to is not said to run" do
    step = fn s, t, n -> Progress.apply_event(s, t, %{}, %{type: :step, step: n, run: "a"}) end
    start = %{type: :start, epochs: 3, run: "a"}
    s = Progress.fresh(nil) |> Progress.apply_event(0, %{}, start) |> step.(1000, 1)

    # The page tells one from the other: `quiet` past `patience`.
    assert %{status: "running", quiet: 500, patience: 30_000} = Progress.view(s, 1500)
    assert %{status: "running", quiet: 99_000, patience: 30_000} = Progress.view(s, 100_000)

    # A long validation once is no surprise the second time.
    slow = step.(s, 61_000, 2)
    assert %{quiet: 0, patience: 180_000} = Progress.view(slow, 61_000)

    # Held is no silence, seen to go on by the event that says so or by the next one.
    held = Progress.asked(s, :pause)
    on = Progress.apply_event(held, 900_000, %{}, %{type: :change, change: :resume, run: "a"})

    for s <- [on, step.(held, 900_000, 2)],
        do: assert(Progress.view(s, 900_000).patience == 30_000)

    # Nor is there any before the start, or after the end.
    assert Progress.view(Progress.fresh(nil), 10).quiet == nil
    ended = Progress.apply_event(s, 2000, %{}, %{type: :done, run: "a"})
    assert %{status: "done", quiet: nil} = Progress.view(ended, 100_000)
  end

  test "a pause is believed for as long as the training holds" do
    start = %{type: :start, epochs: 3, run: "a"}
    told = %{type: :change, change: :pause, run: "a"}
    s = Progress.fresh(nil) |> Progress.apply_event(0, %{}, start)
    quiet = fn s -> Progress.view(s, 100_000).quiet end

    # Asked for, and not seen by the training: it may be gone.
    asked = Progress.asked(s, :pause)
    assert quiet.(asked) == 100_000 and not Progress.view(asked, 0).holding

    # It said that it holds; so did one played back, of which nobody asked it here; and of one
    # elsewhere that is all there is to know.
    held = Progress.apply_event(s, 1000, %{}, told, nil, :pause)
    assert quiet.(held) == nil and Progress.view(held, 0).holding
    assert quiet.(Progress.apply_event(s, 1000, %{}, told, nil, :run)) == 99_000
    far = Map.put(told, :remote, :other@far)
    assert quiet.(Progress.apply_event(s, 1000, %{}, far, self(), :run)) == nil

    # Resumed here, the panel knows before the training says so: that is no silence either.
    on = Progress.asked(held, :run)
    on = Progress.apply_event(on, 900_000, %{}, %{told | change: :resume}, nil, :run)
    assert %{patience: 30_000, quiet: 0, holding: false} = Progress.view(on, 900_000)
  end

  test "a training killed while it was paused is not said to be paused" do
    w = Progress.new(id: :paused_gone, run: "gone")
    view = fn -> Progress.view(:sys.get_state(w.pid).ctx.assigns.state, 9.0e15) end
    Tycho.Control.reset("gone")

    {pid, ref} =
      spawn_monitor(fn ->
        Tycho.emit(%{}, %{type: :start, run: "gone", epochs: 3})
        Tycho.Control.request("gone", :pause)
        Tycho.Control.check("gone")
      end)

    shown(w, "pause")
    Process.sleep(700)
    assert %{control: "pause", holding: true, quiet: nil} = view.()
    connect(w)

    said = fn said ->
      receive(do: ({:runtime_broadcast, _, _, _} -> said.(said)), after: (0 -> :ok))
    end

    said.(said)
    Process.exit(pid, :kill)
    assert_receive {:DOWN, ^ref, _, _, _}

    # The page is told, with nothing else happening.
    assert_broadcast_event(w, "state", %{control: "pause", quiet: quiet}, 2000)
    assert is_number(quiet)
    # Nor does resuming it bring it back.
    push_event(w, "control", %{"action" => "resume"})
    assert view.().quiet > 1.0e9
    Tycho.stop(:paused_gone)
    Tycho.Control.reset("gone")
  end

  test "the recording of a training that was cut, played back, is not said to run" do
    w = Progress.new(id: :test_progress_cut)
    ago = System.os_time(:millisecond) - 3_600_000
    Tycho.emit(%{}, %{type: :start, epochs: 8, run: "cut", emitted_at: ago})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, run: "cut", emitted_at: ago + 5000})
    s = :sys.get_state(w.pid).ctx.assigns.state
    v = Progress.view(s, System.monotonic_time(:millisecond))
    assert v.quiet > 3_500_000 and v.patience == 30_000
    assert_in_delta v.elapsed - v.quiet, 5000, 50
    Tycho.stop(:test_progress_cut)
  end

  test "the widget starts" do
    w = Progress.new(id: :test_progress, total: 3)
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1})
    assert Process.alive?(w.pid)
    Tycho.stop(:test_progress)
  end

  defp feed(state, events),
    do: Enum.reduce(events, state, fn {t, m, meta}, s -> Progress.apply_event(s, t, m, meta) end)

  test "two trainings at once: one is shown, and not the other once it ends" do
    s =
      Progress.fresh(nil)
      |> feed([
        {0, %{}, %{type: :start, run: "a", epochs: 12}},
        {500, %{}, %{type: :start, run: "b", epochs: 8}},
        {600, %{"loss" => 0.5}, %{type: :epoch, run: "a", epoch: 2}},
        {800, %{"loss" => 0.9}, %{type: :epoch, run: "b", epoch: 0}},
        {900, %{"loss" => 0.4}, %{type: :epoch, run: "a", epoch: 3}}
      ])

    # The latest that started; a's epochs do not count for it.
    assert %{run: "b", completed: 1, total: 8, metrics: %{"loss" => 0.9}} = s

    # After its Stop, a, still training, does not take its place.
    s =
      feed(s, [
        {1000, %{}, %{type: :done, run: "b", status: :halted}},
        {1100, %{}, %{type: :epoch, run: "a", epoch: 4}}
      ])

    assert %{run: "b", status: "stopped", completed: 1} = s

    # One it had not heard of does (a genetic algorithm has no start event), and so does a start.
    assert %{run: "ga", status: "running", completed: 1} =
             feed(s, [{1200, %{"best" => 1.0}, %{type: :generation, run: "ga", generation: 0}}])

    assert %{run: :a, total: 12, completed: 0} =
             feed(s, [{1200, %{}, %{type: :start, run: :a, epochs: 12}}])
  end

  test "a generation and the epoch of the same number are one, for the time left" do
    s =
      Enum.reduce(0..5, Progress.fresh(20), fn g, s ->
        t = 100 * (g + 1)

        s
        |> Progress.apply_event(t, %{"best" => 1.0}, %{
          type: :generation,
          run: "ga",
          generation: g
        })
        |> Progress.apply_event(t, %{"best" => 1.0}, %{type: :step, run: "ga", step: g, epoch: g})
        |> Progress.apply_event(t + 1, %{"best" => 1.0}, %{type: :epoch, run: "ga", epoch: g})
      end)

    assert s.completed == 6
    assert Progress.view(s, 600).eta == 14 * 100
  end

  test "the time left leaves the first epoch out, once there is a second" do
    # The first carries the compilation: 6 s, then 50 ms each.
    s =
      Progress.fresh(nil)
      |> feed([
        {0, %{}, %{type: :start, run: "a", epochs: 30}},
        {6000, %{}, %{type: :epoch, run: "a", epoch: 0}}
      ])

    assert Progress.view(s, 6000).eta == 29 * 6000

    s = feed(s, for(e <- 1..3, do: {6000 + 50 * e, %{}, %{type: :epoch, run: "a", epoch: e}}))
    assert Progress.view(s, 6150).eta == 26 * 50
  end

  test "past a total that was wrong, no time left; a wrong total is refused" do
    s = Progress.fresh(5) |> feed([{0, %{}, %{type: :start, run: "a", epochs: 10}}])
    s = feed(s, for(e <- 0..7, do: {100 * (e + 1), %{}, %{type: :epoch, run: "a", epoch: e}}))
    assert %{completed: 8, total: 5, eta: nil, status: "running"} = Progress.view(s, 800)

    for total <- [0, -3, 2.5, "10"] do
      assert_raise ArgumentError, ~r/total: is how many epochs/, fn ->
        Progress.new(total: total)
      end
    end

    assert_raise ArgumentError, ~r/run: is the name of a run/, fn ->
      Progress.new(run: {:a, 1})
    end
  end

  test "events written by hand, as they come, do not stop the panel" do
    odd = [
      %{type: :epoch},
      %{type: :epoch, epoch: "3"},
      %{type: :epoch, epoch: 2.0},
      %{type: :epoch, epoch: 4, held: "2"},
      %{type: :generation, generation: "1"},
      %{type: :step, step: "7", epoch: 0},
      %{type: :change, change: {:something, 1}},
      %{type: :change, change: :learning_rate, value: "0.1", previous: 0.2},
      %{type: :checkpoint},
      %{type: :done, status: :weird}
    ]

    s =
      Progress.fresh(nil)
      |> Progress.apply_event(0, %{}, %{
        type: :start,
        run: "o",
        epochs: "10",
        learning_rate: "0.1"
      })

    assert %{total: nil, learning_rate: nil} = s

    s =
      Enum.reduce(odd, s, fn meta, s ->
        Progress.apply_event(s, 10, %{"loss" => 1.0}, Map.put(meta, :run, "o"))
      end)

    assert %{status: "done", step: 0} = Progress.view(s, 20)

    assert [%{text: "learning rate 0.2 → 0.1"}, %{text: "{:something, 1}"}] =
             Progress.view(s, 20).changes

    w = Progress.new(id: :test_progress_odd)
    Tycho.emit(%{}, %{type: :start, run: "o", epochs: 10})
    for meta <- odd, do: Tycho.emit(%{"loss" => 1.0}, Map.put(meta, :run, "o"))
    send(w.pid, {:event, "control", %{"action" => "bogus"}, %{origin: "test"}})
    :sys.get_state(w.pid)
    assert Process.alive?(w.pid)
    Tycho.stop(:test_progress_odd)
  end

  test "a request is :pause, :resume or :stop; 5 and \"5\" are one run" do
    assert_raise ArgumentError, ~r/the action is :pause, :resume or :stop/, fn ->
      Tycho.Control.request("x", :bogus)
    end

    Tycho.Control.request(5, :pause)
    assert Tycho.Control.status("5") == :pause
    Tycho.Control.reset("5")
  end

  test "a second training under the same name, from another process, is left out" do
    {a, b} =
      {spawn(fn -> Process.sleep(:infinity) end), spawn(fn -> Process.sleep(:infinity) end)}

    on_exit(fn -> Enum.each([a, b], &Process.exit(&1, :kill)) end)

    epoch = fn s, pid, n, loss ->
      Progress.apply_event(s, n, %{"loss" => loss}, %{type: :epoch, epoch: n, run: "p"}, pid)
    end

    s = Progress.fresh(nil)
    s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 4, run: "p"}, a)
    s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 4, run: "p"}, b)
    s = s |> epoch.(a, 0, 9.0) |> epoch.(b, 0, 1.0) |> epoch.(a, 1, 9.0)
    assert s.epoch == 0 and s.metrics["loss"] == 1.0

    # Its end is not the end of the one shown, nor are its epochs once that one ends.
    s = Progress.apply_event(s, 2, %{}, %{type: :done, status: :completed, run: "p"}, a)
    assert s.status == "running"
    s = Progress.apply_event(s, 3, %{}, %{type: :done, status: :completed, run: "p"}, b)
    s = epoch.(s, a, 2, 9.0)
    assert s.status == "done" and s.metrics["loss"] == 1.0
  end
end
