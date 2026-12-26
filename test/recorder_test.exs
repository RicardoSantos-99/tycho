defmodule Tycho.RecorderTest do
  use ExUnit.Case, async: false
  import ExUnit.CaptureLog
  alias Tycho.Recorder

  @moduletag :tmp_dir

  setup do
    parent = self()
    Tycho.listen(:test_replay, fn m, meta -> send(parent, {:replayed, m, meta}) end)
    on_exit(fn -> Tycho.stop(:test_replay) end)
  end

  test "records events with parameters and replays them", %{tmp_dir: dir} do
    path = Path.join(dir, "runs/a.tycho")
    topology = Tycho.Topology.new(2, [{1, :sigmoid}])
    rec = Tycho.record(path, run: "a", model: topology)

    params = %{"dense_0" => %{"kernel" => Nx.tensor([[1.0], [2.0]]), "bias" => Nx.tensor([0.5])}}
    Tycho.emit(%{"loss" => 0.5}, %{type: :step, step: 1, run: "a"})
    Tycho.emit(%{"loss" => 9.9}, %{type: :step, step: 1, run: "other"})
    Tycho.emit(%{"loss" => 0.4}, %{type: :epoch, epoch: 0, run: "a", params: params})
    ref = Process.monitor(rec)
    Tycho.emit(%{}, %{type: :done, run: "a"})
    assert_receive {:DOWN, ^ref, :process, ^rec, _}

    assert [%{run: "a", topology: ^topology, started_at: %DateTime{}}] = Recorder.info(path)
    assert Recorder.runs(path) == ["a"]

    assert [
             %{measurements: %{"loss" => 0.5}, metadata: %{type: :step}},
             %{metadata: %{type: :epoch, params: p}},
             %{metadata: %{type: :done}}
           ] = Recorder.read(path)

    assert Nx.to_flat_list(p["dense_0"]["kernel"]) == [1.0, 2.0]

    # flush the live events
    for _ <- 1..4, do: assert_received({:replayed, _, _})

    assert Tycho.replay(path, as: "a (yesterday)") == 3
    assert_received {:replayed, %{"loss" => 0.5}, %{run: "a (yesterday)", type: :step}}
    assert_received {:replayed, _, %{type: :epoch, params: _}}
  end

  test "appends recordings, filters by run, drops params and keeps the pace", %{tmp_dir: dir} do
    path = Path.join(dir, "b.tycho")

    for run <- ["x", "y"] do
      rec = Tycho.record(path, params: false, until: :stop)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: run, params: %{}})
      Process.sleep(60)
      Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: run, params: %{}})
      Recorder.stop(rec)
    end

    assert length(Recorder.info(path)) == 2
    assert Recorder.runs(path) == ["x", "y"]
    refute Enum.any?(Recorder.read(path), &Map.has_key?(&1.metadata, :params))

    flush()
    {time, 2} = :timer.tc(fn -> Tycho.replay(path, only: "y", speed: 1) end)
    assert time >= 50_000
    assert_received {:replayed, _, %{run: "y", epoch: 0}}
    refute_received {:replayed, _, %{run: "x"}}

    {time, 2} =
      :timer.tc(fn -> Tycho.replay([Path.join(dir, "*.tycho")], only: "x", speed: 10) end)

    assert time < 50_000
  end

  defp record_epochs(path, run, epochs) do
    rec = Tycho.record(path, run: run, until: :stop, git: false)

    for e <- 0..(epochs - 1) do
      params = %{"d" => %{"kernel" => Nx.iota({20, 20})}}
      Tycho.emit(%{"loss" => 1.0 / (e + 1)}, %{type: :epoch, epoch: e, run: run, params: params})
    end

    :sys.get_state(rec)
    rec
  end

  defp listed(dir), do: for(r <- Tycho.Runs.list(dir), do: {r.name, r.status, r.epochs})

  test "a node that went down halfway through a write: the rest is kept", %{tmp_dir: dir} do
    path = Path.join(dir, "cut.tycho")
    rec = record_epochs(path, "first", 3)
    Process.exit(rec, :kill)
    whole = File.read!(path)

    for cut <- [1, 30, 200] do
      File.write!(path, binary_part(whole, 0, byte_size(whole) - cut))
      assert listed(dir) == [{"first", :interrupted, 2}]

      # What is written after it can be read, and so can what was there.
      [run] = Tycho.Runs.list(dir)
      Tycho.Runs.annotate(run, note: "kept")
      path |> record_epochs("second", 3) |> Recorder.stop()
      assert listed(dir) == [{"second", :stopped, 3}, {"first", :interrupted, 2}]
      assert [_, %{note: "kept"}] = Tycho.Runs.list(dir)
      assert length(Recorder.read(path)) == 5
    end
  end

  test "a damaged file is never taken for one with its last write cut", %{tmp_dir: dir} do
    path = Path.join(dir, "damaged.tycho")
    path |> record_epochs("first", 3) |> Recorder.stop()
    data = File.read!(path)

    # Wherever it was cut before being appended to: all of it stays, whether by chance the
    # bytes in the middle look like the start of a write or not.
    for at <- 1..(byte_size(data) - 1) do
      File.write!(path, [binary_part(data, 0, at), data])

      case Recorder.written(path) do
        size when size == at + byte_size(data) -> :ok
        size -> assert at + byte_size(data) - size < 516
      end
    end

    # And a last write that was cut is seen wherever it was.
    for at <- 1..(byte_size(data) - 1), at > 1000 do
      File.write!(path, binary_part(data, 0, at))
      assert Recorder.written(path) in (at - 2000)..at
    end
  end

  test "a file that is not a recording, or is damaged, is not written to", %{tmp_dir: dir} do
    notes = Path.join(dir, "notes.txt")
    File.write!(notes, "what I learned today")
    assert_raise ArgumentError, ~r/not a recording/, fn -> Tycho.record(notes) end
    assert File.read!(notes) == "what I learned today"

    # As a recording cut by 0.3.0 and then appended to: what comes before it is read.
    path = Path.join(dir, "damaged.tycho")
    path |> record_epochs("first", 3) |> Recorder.stop()
    data = File.read!(path)
    # (100 bytes are missing: what comes next is in the middle of the header of the other one.)
    File.write!(path, [binary_part(data, 0, byte_size(data) - 100), data])
    before = File.read!(path)
    assert_raise ArgumentError, ~r/damaged at byte \d+/, fn -> Tycho.record(path) end
    assert File.read!(path) == before

    log = capture_log(fn -> assert [{"first", :interrupted, _}] = listed(dir) end)
    assert log =~ "damaged.tycho is damaged at byte"
  end

  test "tensors recorded with another version of Nx", %{tmp_dir: dir} do
    path = Path.join(dir, "other.tycho")
    rec = Tycho.record(path)
    now = Nx.tensor([[1.0, 2.0]])
    # A field this one does not know, and one it has and that one did not.
    then = now |> Map.put(:gone, 1) |> Map.delete(:vectorized_axes)
    state = %{"d" => %{"kernel" => then, "both" => {then, [then]}}}
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "old", epoch: 0, params: state})
    Recorder.stop(rec)

    assert [%{metadata: %{params: %{"d" => layer}}}] = Recorder.read(path)
    assert layer == %{"kernel" => now, "both" => {now, [now]}}
  end

  test "recording again to the same path closes the recorder before it", %{tmp_dir: dir} do
    path = Path.join(dir, "again.tycho")
    old = record_epochs(path, "a", 1)
    new = record_epochs(path, "b", 1)
    refute Process.alive?(old)
    assert [{"b", :running, 1}, {"a", :stopped, 1}] = listed(dir)
    Recorder.stop(new)
  end

  test "a missing file raises", %{tmp_dir: dir} do
    assert_raise File.Error, fn -> Tycho.replay(Path.join(dir, "nope.tycho")) end
  end

  test "the Axon adapter emits :start and :done" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    result =
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
      |> Tycho.Axon.attach(every: 1, run: "life")
      |> Axon.Loop.run([{x, y}], Axon.ModelState.empty(), epochs: 2)

    # Axon 0.8 returns the model state, 0.9 the loop state.
    assert match?(%Axon.ModelState{}, result) or match?(%Axon.Loop.State{}, result)
    assert_received {:replayed, _, %{type: :start, run: "life"}}
    assert_received {:replayed, _, %{type: :epoch, run: "life", epoch: 1}}
    assert_received {:replayed, _, %{type: :done, status: :completed, run: "life", step: 2}}
    refute_received {:replayed, _, %{type: :done}}
  end

  test "Tycho.Axon.run/4 sends :done when another handler halts the loop" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
    |> Tycho.Axon.attach(every: 1, run: "early")
    |> Axon.Loop.handle_event(:epoch_completed, &{:halt_loop, &1})
    |> Tycho.Axon.run([{x, y}], Axon.ModelState.empty(), epochs: 5)

    assert_received {:replayed, _, %{type: :epoch, run: "early", epoch: 0}}
    assert_received {:replayed, _, %{type: :done, status: :halted, run: "early"}}
    refute_received {:replayed, _, %{type: :done}}
  end

  test "a stop from Tycho.Control ends with :done, halted" do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3]])
    y = Nx.tensor([[1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, :sgd, log: 0, seed: 0)
    |> Tycho.Axon.attach(every: 1, run: "stopped")
    |> Axon.Loop.handle_event(:epoch_completed, fn state ->
      Tycho.Control.request("stopped", :stop)
      {:continue, state}
    end)
    |> Axon.Loop.run(List.duplicate({x, y}, 3), Axon.ModelState.empty(), epochs: 5)

    assert_received {:replayed, _, %{type: :done, status: :halted, run: "stopped"}}
    refute_received {:replayed, _, %{type: :epoch, run: "stopped", epoch: 2}}
  end

  defp flush do
    receive do
      {:replayed, _, _} -> flush()
    after
      0 -> :ok
    end
  end

  @tag :tmp_dir
  test "played back at once, each event says when it was recorded", %{tmp_dir: dir} do
    path = Path.join(dir, "timed.tycho")
    recorder = Tycho.record(path, run: "timed")
    Tycho.emit(%{}, %{type: :start, run: "timed", epochs: 2})
    Process.sleep(200)
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "timed", epoch: 0})
    Tycho.emit(%{}, %{type: :done, run: "timed", status: :completed})
    Tycho.Recorder.stop(recorder)
    times = for e <- Tycho.Recorder.read(path), do: e.t

    widget = Tycho.Kino.Progress.new(id: :test_timed)
    assert Tycho.replay(path) == 3
    state = :sys.get_state(widget.pid).ctx.assigns.state
    Tycho.stop(:test_timed)
    # Within the millisecond: the widget reads two clocks.
    assert_in_delta Tycho.Kino.Progress.view(state, 0).elapsed, List.last(times) - hd(times), 2
    assert Tycho.Kino.Progress.view(state, 0).elapsed >= 198

    stamps = for _ <- 1..3, do: assert_receive({:replayed, _, %{emitted_at: at}}) && at

    flush = fn ->
      receive do
        {:replayed, _, _} -> :ok
      after
        0 -> :ok
      end
    end

    flush.()

    assert Enum.map(stamps, &(&1 - hd(stamps))) == Enum.map(times, &(&1 - hd(times)))

    # At a pace, the time is the replay's.
    Tycho.replay(path, speed: 100)
    refute_receive {:replayed, _, %{emitted_at: _}}, 100
  end

  @tag :tmp_dir
  test "played back right after its training, a recording is not recorded again", %{tmp_dir: dir} do
    path = Path.join(dir, "again.tycho")
    found = %{type: :findings, run: "again", source: :health, findings: []}

    for {until, late} <- [done: true, stop: false] do
      File.rm(path)
      recorder = Tycho.record(path, run: "again", until: until)
      Tycho.emit(%{}, %{type: :start, run: "again", epochs: 1})
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "again", epoch: 0})
      Tycho.emit(%{}, found)
      Tycho.emit(%{}, %{type: :done, run: "again", status: :completed})

      # A widget that reports a moment after the end.
      if late, do: Task.start(fn -> Process.sleep(300) && Tycho.emit(%{}, found) end)

      player = Task.async(fn -> Tycho.replay(path) end)
      events = if late, do: 5, else: 4
      assert (Task.yield(player, 10_000) || Task.shutdown(player, :brutal_kill)) == {:ok, events}
      Tycho.Recorder.stop(recorder)
      assert length(Tycho.Recorder.read(path)) == events
    end
  end

  @tag :tmp_dir
  test "the end of a second training of the same name is not that of the first", %{tmp_dir: dir} do
    train = fn status, epochs ->
      Tycho.emit(%{}, %{type: :start, run: "twice", epochs: 3})
      for e <- 0..(epochs - 1), do: Tycho.emit(%{}, %{type: :epoch, run: "twice", epoch: e})
      Tycho.emit(%{}, %{type: :findings, run: "twice", source: status, findings: []})
      Tycho.emit(%{}, %{type: :done, run: "twice", status: status})
    end

    for {name, elsewhere?} <- [{"same", false}, {"other", true}, {"unnamed", false}] do
      path = Path.join(dir, name <> ".tycho")
      opts = if name == "unnamed", do: [], else: [run: "twice"]
      Tycho.record(path, opts)
      train.(:completed, 3)

      if elsewhere?,
        do: Task.await(Task.async(fn -> train.(:halted, 1) end)),
        else: train.(:halted, 1)

      wait(fn -> not Tycho.Recorder.recording?(hd(Tycho.Runs.list(path)).session) end)
      assert [%{status: :completed, epochs: 3}] = Tycho.Runs.list(path)

      sources =
        for e <- Tycho.Recorder.read(path), e.metadata.type == :findings, do: e.metadata.source

      assert sources == [:completed]
    end
  end

  test "the weights of a large model are written as they are, and wait for the disk", %{
    tmp_dir: dir
  } do
    path = Path.join(dir, "large.tycho")
    rec = Tycho.record(path, run: "large")
    {w, _} = Nx.Random.normal(Nx.Random.key(1), shape: {1_000, 400})
    w = Nx.backend_copy(w, Nx.BinaryBackend)
    params = %{"dense_0" => %{"kernel" => w}}

    # 160 epochs of 1.6 MB are the 256 MB that may wait for a recorder that does not write.
    :sys.suspend(rec)
    parent = self()

    spawn_link(fn ->
      for epoch <- 0..169 do
        Tycho.emit(%{"loss" => 0.4}, %{type: :epoch, epoch: epoch, run: "large", params: params})
        send(parent, {:sent, epoch})
      end

      Tycho.emit(%{}, %{type: :done, run: "large"})
      send(parent, :trained)
    end)

    assert_receive {:sent, 159}, 5_000
    refute_receive {:sent, 160}, 200
    ref = Process.monitor(rec)
    :sys.resume(rec)
    assert_receive :trained, 20_000
    assert_receive {:DOWN, ^ref, :process, ^rec, _}, 5_000

    assert [%{status: :completed, epochs: 170}] = Tycho.Runs.list(path)
    assert_in_delta File.stat!(path).size / (170 * 1.6e6), 1, 0.01
    weights = for {_, _, %{params: p}} <- Recorder.stream(path) |> Stream.take(3), do: p
    assert Enum.all?(weights, &(&1["dense_0"]["kernel"] == w)) and weights != []
    File.rm!(path)
  end

  defp wait(done?, left \\ 100) do
    cond do
      done?.() -> :ok
      left == 0 -> flunk("it did not happen in 10 s")
      true -> Process.sleep(100) && wait(done?, left - 1)
    end
  end
end
