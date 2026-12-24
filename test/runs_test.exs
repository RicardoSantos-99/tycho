defmodule Tycho.RunsTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.{Recorder, Run, Runs}

  @moduletag :tmp_dir

  setup :configure_livebook_bridge

  # A run the way the Axon adapter emits it, by hand.
  defp emit_run(name, losses, opts) do
    hyper = Keyword.get(opts, :hyperparams, %{})

    params = %{
      "dense_0" => %{"kernel" => Nx.iota({3, 2}, type: :f32), "bias" => Nx.tensor([0.0, 0.0])}
    }

    base = %{run: name, hyperparams: hyper}
    Tycho.emit(%{}, Map.merge(base, %{type: :start, epochs: length(losses), params: params}))

    for {loss, e} <- Enum.with_index(losses) do
      Tycho.emit(%{"loss" => loss}, Map.merge(base, %{type: :step, step: e * 10 + 5}))

      Tycho.emit(
        %{"loss" => loss, "validation_loss" => loss + 0.1, "accuracy" => 1 - loss},
        Map.merge(base, %{
          type: :epoch,
          epoch: e,
          params: params,
          timing: %{steps: 1, compute: 0.08, data: 0.01, overhead: 0.01, seconds: 0.1}
        })
      )
    end

    if status = Keyword.get(opts, :done, :completed) do
      Tycho.emit(
        %{},
        Map.merge(base, %{type: :done, status: status, epoch: length(losses) - 1})
      )
    end
  end

  test "a recording carries what describes the run, and a summary", %{tmp_dir: dir} do
    path = Path.join(dir, "a.tycho")
    x = Nx.iota({10, 3}, type: :f32)

    Tycho.record(path,
      run: "adam",
      params: false,
      hyperparams: [batch: 32],
      note: "first try",
      tags: [:baseline],
      data: {x, Nx.iota({10})},
      model: Tycho.Topology.new(3, [{2, :tanh}])
    )

    emit_run("adam", [0.9, 0.5, 0.6], hyperparams: %{lr: 0.01})
    Process.sleep(50)

    assert [%Run{} = run] = Runs.list(dir)
    assert run.name == "adam" and run.status == :completed
    assert run.epochs == 3 and run.epochs_planned == 3 and run.steps == 25
    assert run.hyperparams == %{batch: 32, lr: 0.01}
    assert run.note == "first try" and run.tags == ["baseline"]
    assert run.metrics["loss"] == 0.6
    assert run.best["loss"] == {0.5, 1}
    assert run.best["accuracy"] == {0.5, 1}
    assert [%{epoch: 0, metrics: %{"loss" => 0.9}} | _] = run.history
    # The weights were left out of the file, but their count was kept.
    assert run.params == 8
    # So the run cannot be opened in the widgets that need them.
    assert :timing in run.has and :validation in run.has
    refute :params in run.has
    assert run.data.shapes == [{10, 3}, {10}]
    assert run.data.fingerprint == elem(Tycho.Selection.link(x, []), 1)
    assert run.topology.layers == [%{name: "dense_0", units: 2, activation: "tanh"}]
    assert run.backend =~ "BinaryBackend"
    assert is_binary(run.versions.nx) and run.versions.elixir == System.version()
    assert %DateTime{} = run.started_at
    assert run.duration_ms >= 0
    refute Enum.any?(Recorder.read(path), &Map.has_key?(&1.metadata, :params))
  end

  test "status: stopped, running, interrupted, halted", %{tmp_dir: dir} do
    # Stopped before the training ended: a summary, no :done.
    rec = Tycho.record(Path.join(dir, "stopped.tycho"), run: "s", until: :stop, git: false)
    emit_run("s", [0.5], done: nil)
    Recorder.stop(rec)

    # Still recording.
    running = Tycho.record(Path.join(dir, "running.tycho"), run: "r", git: false)
    emit_run("r", [0.5], done: nil)

    # The recorder died without writing its summary.
    dead = Tycho.record(Path.join(dir, "dead.tycho"), run: "d", git: false)
    emit_run("d", [0.5, 0.4], done: nil)
    :sys.get_state(dead)
    Process.exit(dead, :kill)
    Tycho.stop({Recorder, Path.expand(Path.join(dir, "dead.tycho"))})

    Tycho.record(Path.join(dir, "halted.tycho"), run: "h", git: false)
    emit_run("h", [0.5], done: :halted)
    :sys.get_state(running)

    statuses = dir |> Runs.list() |> Map.new(&{&1.name, &1.status})
    assert statuses == %{"s" => :stopped, "r" => :running, "d" => :interrupted, "h" => :halted}

    # One that raised in a cell still there goes on as running: when it last wrote is told.
    File.touch!(Path.join(dir, "running.tycho"), 1_700_000_000)
    %Kino.Layout{items: [widget, _]} = Tycho.Kino.Runs.new(dir, id: :runs_quiet)
    at = for r <- connect(widget).runs, r[:written_at], do: {r.name, r.written_at}
    assert at == [{"r", "2023-11-14T22:13:20Z"}]

    # Without a summary, the history comes from the events.
    assert [%Run{epochs: 2, metrics: %{"loss" => 0.4}}] = Runs.list(dir, name: "d")
    Recorder.stop(running)
  end

  test "a training that was stopped halfway, and the next one", %{tmp_dir: dir} do
    # By hand, as Tycho.Axon.attach/2 does: one recorder per training.
    begin = fn -> Tycho.Recorder.begin({dir, [git: false]}, "adam", %{}) end

    epochs = fn n ->
      Tycho.emit(%{}, %{type: :start, run: "adam", epochs: 5})

      for e <- 0..(n - 1),
          do: Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: e, run: "adam"})
    end

    listed = fn -> for r <- Enum.reverse(Runs.list(dir)), do: {r.status, r.epochs} end

    gone = fn pid ->
      with ref = Process.monitor(pid), do: assert_receive({:DOWN, ^ref, _, _, _})
    end

    # The cell was interrupted: its process is gone.
    {pid, _} = spawn_monitor(fn -> begin.() && epochs.(3) && Process.sleep(:infinity) end)
    Process.sleep(50)
    assert listed.() == [{:running, 3}]
    Process.exit(pid, :kill)
    gone.(pid)
    Process.sleep(50)
    assert listed.() == [{:interrupted, 3}]

    # It raised, in a process that lives on (a notebook's, IEx): known when it starts over.
    raised = begin.()
    epochs.(2)
    new = begin.()
    epochs.(5)
    gone.(raised)

    # Another one with the same name at the same time is not mixed in either.
    Task.await(Task.async(fn -> epochs.(4) end))
    Tycho.emit(%{}, %{type: :done, run: "adam", epoch: 4})
    gone.(new)
    assert listed.() == [{:interrupted, 3}, {:interrupted, 2}, {:completed, 5}]
  end

  test "a training that raised, and the next one recorded to the same file", %{tmp_dir: dir} do
    path = Path.join(dir, "adam.tycho")

    for epochs <- [2, 3] do
      Tycho.Recorder.begin({path, [git: false]}, "adam", %{})
      Tycho.emit(%{}, %{type: :start, run: "adam", epochs: 3})
      for e <- 0..(epochs - 1), do: Tycho.emit(%{}, %{type: :epoch, epoch: e, run: "adam"})
    end

    Tycho.emit(%{}, %{type: :done, run: "adam", epoch: 2})
    assert for(r <- Runs.list(path), do: r.status) |> Enum.sort() == [:completed, :interrupted]
  end

  test "a training that ended in its first epoch has what its steps say", %{tmp_dir: dir} do
    path = Path.join(dir, "nan.tycho")
    Tycho.record(path, run: "nan", git: false)
    Tycho.emit(%{}, %{type: :start, run: "nan", epochs: 3})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, run: "nan", epoch: 0, step: 10})
    Tycho.emit(%{}, %{type: :done, run: "nan", status: :halted})
    assert [%{status: :halted, epochs: 0} = run] = Runs.list(path)
    assert [:curves, :diagnosis, :health] = Tycho.Run.analyses(run)
    assert Tycho.Report.html(run) =~ "loss became NaN or infinite"
  end

  test "trained again into the same recording, what counts is the last time", %{tmp_dir: dir} do
    path = Path.join(dir, "same.tycho")
    rec = Tycho.record(path, until: :stop, git: false)

    train = fn lr, from, to ->
      meta = %{run: "a", hyperparams: %{lr: lr}}
      Tycho.emit(%{}, Map.merge(meta, %{type: :start, epoch: from, epochs: to}))

      for e <- from..(to - 1) do
        Tycho.emit(%{"loss" => lr}, Map.merge(meta, %{type: :step, step: e + 1, epoch: e}))
        Tycho.emit(%{"loss" => lr}, Map.merge(meta, %{type: :epoch, epoch: e}))
      end
    end

    seen = fn ->
      :sys.get_state(rec)
      [run] = Runs.list(path)
      {Enum.map(run.history, &{&1.epoch, &1.metrics["loss"]}), run.hyperparams.lr, run.steps}
    end

    train.(0.1, 0, 4)
    train.(0.2, 0, 2)
    assert seen.() == {[{0, 0.2}, {1, 0.2}], 0.2, 2}

    # One that goes on from where it was adds to it.
    train.(0.3, 2, 3)
    assert {[{0, 0.2}, {1, 0.2}, {2, 0.3}], _, 3} = seen.()
    Tycho.Recorder.stop(rec)
    assert {[{0, 0.2}, {1, 0.2}, {2, 0.3}], _, 3} = seen_after(path)
    page = Tycho.Report.html(path, analyses: [])
    assert page =~ ~s("steps":{"loss":[[1,0.2],[2,0.2],[3,0.3]]})
  end

  test "a training that goes on in another session of the file is one run", %{tmp_dir: dir} do
    path = Path.join(dir, "resumed.tycho")
    names = %{classes: ["no", "yes"]}

    train = fn from, epochs, planned, opts ->
      rec = Tycho.record(path, until: :stop, git: false, tags: opts[:tags] || [])
      meta = %{run: "a", hyperparams: %{lr: opts[:lr] || 0.1}}
      Tycho.emit(%{}, Map.merge(meta, %{type: :start, epoch: from, epochs: planned}))
      # In Elixir the steps go on from those of the state; a loop of one's own may count anew.
      first = opts[:first] || 0

      for e <- from..(from + epochs - 1)//1 do
        for s <- 1..2 do
          step = first + (e - from) * 2 + s
          Tycho.emit(%{"loss" => step / 1}, Map.merge(meta, %{type: :step, step: step, epoch: e}))
        end

        Tycho.emit(%{}, %{
          type: :predictions,
          run: "a",
          epoch: e,
          predictions:
            Map.merge(if(e == from, do: names, else: %{}), %{
              task: "classification",
              shape: [4, 1],
              outputs: Nx.to_binary(Nx.tensor([0.1, 0.2, 0.8, 0.9 - e / 10], type: :f32)),
              y: Nx.to_binary(Nx.tensor([0, 1, 1, 1], type: :f32))
            })
        })

        step = first + (e - from + 1) * 2
        done = Map.merge(meta, %{type: :epoch, epoch: e, step: step})
        Tycho.emit(%{"loss" => 1.0 / (step + e)}, done)
      end

      if opts[:cut],
        do: Tycho.emit(%{"loss" => 99.0}, Map.merge(meta, %{type: :step, step: first + 99})),
        else: Tycho.emit(%{}, Map.merge(meta, %{type: :done, status: :completed}))

      :sys.get_state(rec)
      Recorder.stop(rec)
    end

    epochs = fn run -> Enum.map(run.history, & &1.epoch) end
    train.(0, 4, 6, cut: true, tags: ["x"])
    # From epoch 3, one that was not the last: it is done again, with the steps from 0.
    train.(3, 1, 6, cut: true, lr: 0.05)
    # And from there, as Axon counts them.
    train.(4, 2, 6, first: 8)

    assert [run] = Runs.list(path)
    assert epochs.(run) == [0, 1, 2, 3, 4, 5]
    assert {run.status, run.epochs, run.epochs_planned, run.steps} == {:completed, 6, 6, 12}
    assert run.hyperparams == %{lr: 0.1} and run.tags == ["x"]
    assert length(run.parts) == 3
    assert run.duration_ms <= DateTime.diff(run.ended_at, run.started_at, :millisecond) + 1

    events = Enum.to_list(Recorder.of_run(run, timed: true))
    of = fn type -> for {_, m, %{type: ^type} = meta} <- events, do: {m, meta} end
    assert for({_, meta} <- of.(:step), do: meta.step) == Enum.to_list(1..12)
    assert for({_, meta} <- of.(:epoch), do: {meta.epoch, meta.step}) == Enum.zip(0..5, 2..12//2)
    assert [_] = of.(:start)
    assert [_] = of.(:done)
    times = for {t, _, _} <- events, do: t
    assert times == Enum.sort(times)
    clock = for {_, _, meta} <- events, do: meta.emitted_at
    assert clock == Enum.sort(clock)

    # What reads a run reads all of it.
    page = Tycho.Report.html(run, analyses: [:confusion, :examples])
    assert page =~ ~s("steps":{"loss":[[1,1.0],[2,2.0],[3,3.0],[4,4.0],[5,5.0],[6,6.0],[7,1.0])
    assert page =~ "yes"
    assert Tycho.diagnose(run).epoch == 5
    sent = Tycho.Predictions.read(run)
    assert Enum.map(sent, & &1.epoch) == [0, 1, 2, 3, 4, 5]
    assert List.last(sent).classes == ["no", "yes"]

    # A note is kept with it.
    assert Runs.annotate(run, note: "two nights").note == "two nights"
    assert [%{note: "two nights", epochs: 6}] = Runs.list(path)

    # One that ended is not cut short by another way on from its middle: they are two. More
    # epochs after its end are the same training.
    train.(2, 2, 4, [])
    assert [[2, 3], [0, 1, 2, 3, 4, 5]] = Enum.map(Runs.list(path), epochs)
    File.rm!(path)
    train.(0, 2, 2, [])
    train.(2, 2, 4, [])
    assert [[0, 1, 2, 3]] = Enum.map(Runs.list(path), epochs)
  end

  test "a learning rate that a later session starts with is a change of the run", %{tmp_dir: dir} do
    path = Path.join(dir, "rates.tycho")

    session = fn from, rate, change ->
      rec = Tycho.record(path, until: :stop, git: false)
      meta = %{run: "a"}
      start = %{type: :start, epoch: from, epochs: 6, learning_rate: rate}
      Tycho.emit(%{}, Map.merge(meta, start))
      done = Map.merge(meta, %{type: :epoch, epoch: from, step: 5 * from + 5})
      Tycho.emit(%{"loss" => 1.0}, done)

      if change do
        change = %{type: :change, change: :learning_rate, value: change, previous: rate}
        Tycho.emit(%{}, Map.merge(done, change))
      end

      Tycho.emit(%{"loss" => 0.9}, %{done | epoch: from + 1, step: 5 * from + 10})
      Tycho.emit(%{}, Map.merge(meta, %{type: :done, status: :completed}))
      :sys.get_state(rec)
      Recorder.stop(rec)
    end

    session.(0, 0.01, 0.003)
    session.(2, 0.01, nil)
    session.(4, 0.01, nil)

    assert [run] = Runs.list(path)
    assert length(run.parts) == 3

    changes =
      for {_, _, %{type: :change} = m} <- Recorder.of_run(run), do: {m.previous, m.value, m.epoch}

    assert changes == [{0.01, 0.003, 0}, {0.003, 0.01, 2}]
  end

  test "a training that goes on from the middle of an epoch", %{tmp_dir: dir} do
    path = Path.join(dir, "long.tycho")

    # Epochs of 10 steps, from a step to another, with an event at each 2.
    train = fn from, to, status, opts ->
      rec = Tycho.record(path, until: :stop, git: false)
      meta = %{run: "a", epoch: opts[:epoch] || div(from, 10), step: opts[:step] || from}
      Tycho.emit(%{}, Map.merge(meta, %{type: :start, epochs: 3}))

      for s <- (from + 1)..to//1 do
        e = div(s - 1, 10)
        meta = %{run: "a", step: s, epoch: e}
        if rem(s, 2) == 0, do: Tycho.emit(%{"loss" => 1.0 / s}, Map.put(meta, :type, :step))
        if rem(s, 10) == 0, do: Tycho.emit(%{"loss" => 1.0 / s}, Map.put(meta, :type, :epoch))
      end

      if status, do: Tycho.emit(%{}, %{type: :done, run: "a", status: status})
      :sys.get_state(rec)
      Recorder.stop(rec)
    end

    steps = fn run -> for {_, _, %{type: :step, step: s}} <- Recorder.of_run(run), do: s end

    # Cut in the first epoch, whose checkpoint is of step 6; and in the second, of step 15.
    train.(0, 9, nil, [])
    train.(6, 17, nil, [])
    train.(15, 30, :completed, [])
    assert [run] = Runs.list(path)
    assert Enum.map(run.history, & &1.epoch) == [0, 1, 2]
    assert {run.status, run.steps, length(run.parts)} == {:completed, 30, 3}
    assert steps.(run) == Enum.to_list(2..30//2)

    # A start that says a step no epoch got to: only the epochs are gone by.
    File.rm!(path)
    train.(0, 12, nil, [])
    train.(10, 30, :completed, step: 100)
    assert [run] = Runs.list(path)
    assert steps.(run) == Enum.to_list(2..30//2)

    # Trained again from the start: two.
    train.(0, 30, :completed, [])
    assert length(Runs.list(path)) == 2
  end

  defp seen_after(path) do
    [run] = Runs.list(path)
    {Enum.map(run.history, &{&1.epoch, &1.metrics["loss"]}), run.hyperparams.lr, run.steps}
  end

  test "recordings of format 1 (TrainViz, .tvr) are listed from their events", %{tmp_dir: dir} do
    # Tycho was named TrainViz before: its recordings, their tags and their .tvr files.
    File.mkdir_p!(Path.join(dir, "old"))
    path = Path.join([dir, "old", "old.tvr"])

    frames = [
      {:train_viz_recording, 1,
       %{started_at: ~U[2026-01-02 03:04:05Z], run: "old", topology: nil}},
      {5, %{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "old"}},
      {9, %{"loss" => 0.5}, %{type: :epoch, epoch: 1, run: "old"}},
      {10, %{}, %{type: :done, run: "old", status: :completed}}
    ]

    File.write!(
      path,
      for(f <- frames, data = :erlang.term_to_binary(f), do: [<<byte_size(data)::32>>, data])
    )

    assert [%Run{name: "old", status: :completed, epochs: 2, duration_ms: 10} = run] =
             Runs.list(dir)

    assert Recorder.decode(:erlang.term_to_binary({:train_viz_summary, "s", %{}})) ==
             {:summary, "s", %{}}

    assert Recorder.decode(:erlang.term_to_binary({:train_viz_annotation, {"s", "r"}, %{}})) ==
             {:annotation, {"s", "r"}, %{}}

    assert run.started_at == ~U[2026-01-02 03:04:05Z] and run.best["loss"] == {0.5, 1}

    # Annotations work on them too.
    Runs.annotate(run, note: "from before")
    assert [%Run{note: "from before"}] = Runs.list(path)
  end

  test "filters, differences, annotations and replaying one run", %{tmp_dir: dir} do
    path = Path.join(dir, "many.tycho")

    for {name, lr, opt} <- [{"a", 0.1, :adam}, {"b", 0.01, :adam}, {"c", 0.1, :sgd}] do
      Tycho.record(path,
        run: name,
        params: false,
        git: false,
        tags: if(name == "c", do: ["odd"], else: [])
      )

      emit_run(name, [0.5, 0.3], hyperparams: %{lr: lr, optimizer: opt})
      Process.sleep(5)
    end

    Process.sleep(50)
    runs = Runs.list(dir)
    assert Enum.map(runs, & &1.name) == ["c", "b", "a"]
    assert Enum.map(Runs.list(dir, hyperparams: [optimizer: "adam"]), & &1.name) == ["b", "a"]
    assert Enum.map(Runs.list(dir, hyperparams: [lr: 0.1, optimizer: :sgd]), & &1.name) == ["c"]
    assert Enum.map(Runs.list(dir, tag: "odd"), & &1.name) == ["c"]
    assert Enum.map(Runs.list(dir, name: ~r/^[ab]$/), & &1.name) == ["b", "a"]
    assert Enum.map(Runs.list(dir, where: &(&1.hyperparams.lr < 0.05)), & &1.name) == ["b"]

    assert Runs.differences(runs) == %{
             "lr" => [0.1, 0.01, 0.1],
             "optimizer" => [:sgd, :adam, :adam]
           }

    b = Enum.find(runs, &(&1.name == "b"))
    b = Runs.annotate(b, note: "keep", tags: ["best", "best"])
    b = Runs.annotate(b, artifact: {:checkpoint, "ckpt/b.nx"})
    assert b.tags == ["best"] and b.artifacts == [%{kind: :checkpoint, path: "ckpt/b.nx"}]
    assert [%Run{name: "b", note: "keep", artifacts: [_]}] = Runs.list(dir, tag: "best")
    Runs.annotate(b, note: nil)
    assert [%Run{note: nil}] = Runs.list(dir, tag: "best")

    # Only that run's session is replayed, under another name.
    me = self()
    Tycho.listen(:runs_test, fn m, meta -> send(me, {:replayed, m, meta}) end)
    assert Runs.replay(b, as: "b again") == length(Runs.events(b))
    assert_received {:replayed, _, %{run: "b again", type: :start}}
    refute_received {:replayed, _, %{run: "a"}}
    Tycho.stop(:runs_test)
  end

  test "the Axon adapter records each run by itself", %{tmp_dir: dir} do
    x = Nx.tensor([[0.1, 0.2], [0.5, -0.3], [0.3, 0.3], [-0.2, 0.1]])
    y = Nx.tensor([[1.0], [0.0], [1.0], [0.0]])
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    for lr <- [0.1, 0.5] do
      model
      |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.sgd(learning_rate: lr),
        log: 0,
        seed: 0
      )
      |> Tycho.Axon.attach(
        run: "sgd #{lr}",
        hyperparams: [lr: lr],
        model: model,
        record: [path: Path.join(dir, "runs"), tags: ["auto"], params: false]
      )
      |> Tycho.Axon.run([{x, y}], Axon.ModelState.empty(), epochs: 2)
    end

    Process.sleep(50)
    assert length(Path.wildcard(Path.join(dir, "runs/sgd-0.*.tycho"))) == 2
    runs = Runs.list(Path.join(dir, "runs"))
    assert Enum.map(runs, & &1.name) |> Enum.sort() == ["sgd 0.1", "sgd 0.5"]

    for run <- runs do
      assert run.status == :completed and run.epochs == 2 and run.tags == ["auto"]
      assert run.topology.layers == [%{name: "dense_0", units: 1, activation: "sigmoid"}]
      assert run.params == 3
    end

    assert_raise ArgumentError, ~r/record: needs a :path/, fn ->
      Tycho.Axon.attach(Axon.Loop.trainer(model, :mean_squared_error, :sgd, seed: 0),
        record: [note: "x"]
      )
    end
  end

  test "the widget lists, annotates and opens runs", %{tmp_dir: dir} do
    path = Path.join(dir, "w.tycho")
    Tycho.record(path, run: "w", git: false)
    emit_run("w", [0.5, 0.25], hyperparams: %{lr: 0.1})
    Tycho.record(path, run: "v", git: false, params: false)
    emit_run("v", [0.6, 0.35], hyperparams: %{lr: 0.2})
    Process.sleep(50)

    layout = Tycho.Kino.Runs.new(dir, id: :runs_widget)
    %Kino.Layout{items: [widget, _frame]} = layout
    %{runs: [v, w], differences: ["lr"]} = connect(widget)

    assert v.name == "v" and
             w.history == [
               [0, %{"loss" => 0.5, "validation_loss" => 0.6, "accuracy" => 0.5}],
               [1, %{"loss" => 0.25, "validation_loss" => 0.35, "accuracy" => 0.75}]
             ]

    assert "histograms" in w.analyses and "health" in w.analyses and "performance" in w.analyses
    refute "histograms" in v.analyses
    refute Map.has_key?(w, :written_at)

    push_event(widget, "annotate", %{"key" => w.key, "note" => " good ", "tags" => "a, b,"})
    assert_broadcast_event(widget, "runs", %{runs: [_, %{note: "good", tags: ["a", "b"]}]})

    # Opening a run replays it into widgets listening under its replay name.
    me = self()
    [run] = Runs.list(dir, name: "w")
    as = Tycho.Kino.Runs.replay_name(run)
    Tycho.listen(:runs_widget_test, fn _, meta -> send(me, {:got, meta.type}) end, run: as)
    push_event(widget, "open", %{"key" => w.key})
    assert_receive {:got, :done}, 2000

    handlers = for %{id: id} <- :telemetry.list_handlers(Tycho.event()), do: id
    assert {{:runs_widget, :curves}, {:run, as}} in handlers
    assert {{:runs_widget, :histograms}, {:run, as}} in handlers
    Tycho.stop(:runs_widget_test)

    push_event(widget, "refresh", %{})
    assert_broadcast_event(widget, "runs", %{runs: [_, _]})
  end

  test "opens a run with any of the predictions that a training sends", %{tmp_dir: dir} do
    x = Nx.iota({40, 3}, type: :f32) |> Nx.divide(120)
    half = Nx.greater(x[[.., 0]], 0.5)

    for {name, analysis, send} <- [
          {"classes", :confusion, &Tycho.Predictions.emit(x, half, run: "classes", epoch: &1)},
          {"numbers", :regression,
           &Tycho.Predictions.emit(x[[.., 0]], x[[.., 1]],
             run: "numbers",
             epoch: &1,
             task: :regression
           )},
          {"labels", :labels,
           &Tycho.Predictions.emit(x, Nx.greater(x, 0.4), run: "labels", epoch: &1)},
          {"copies", :anomaly,
           &Tycho.Predictions.emit(Nx.multiply(x, 0.5), x,
             run: "copies",
             epoch: &1,
             task: :copies
           )}
        ] do
      Tycho.record(Path.join(dir, name <> ".tycho"), run: name, git: false)
      Tycho.emit(%{}, %{type: :start, run: name, epochs: 1})
      send.(0)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: name, epoch: 0})
      Tycho.emit(%{}, %{type: :done, run: name, status: :completed})
      Process.sleep(50)

      %Kino.Layout{items: [widget, _frame]} = Tycho.Kino.Runs.new(dir, id: {:opens, name})
      connect(widget)
      [run] = Runs.list(dir, name: name)
      as = Tycho.Kino.Runs.replay_name(run)
      me = self()
      Tycho.listen(:opens_test, fn _, meta -> send(me, {:got, meta.type}) end, run: as)
      push_event(widget, "open", %{"key" => run.key})
      assert_receive {:got, :done}, 5000
      handlers = for %{id: id} <- :telemetry.list_handlers(Tycho.event()), do: id
      assert {{{:opens, name}, analysis}, {:run, as}} in handlers
      Tycho.stop(:opens_test)
      Tycho.stop({{:opens, name}, analysis})
    end
  end

  test "a long run's summary, larger than the events left out of a listing, is read", %{
    tmp_dir: dir
  } do
    # Thousands of epochs of several metrics make a summary of more than 64 KB, the size
    # above which a listing skips a frame (the weights) unread.
    path = Path.join(dir, "long.tycho")
    rec = Tycho.record(path, run: "long", params: false, git: false)
    ref = Process.monitor(rec)
    :rand.seed(:exsss, {1, 2, 3})
    names = for i <- 1..8, do: "metric_#{i}"
    Tycho.emit(%{}, %{run: "long", type: :start, epochs: 2000})

    for e <- 0..1999 do
      metrics = Map.new(names, &{&1, :rand.uniform()}) |> Map.put("loss", 1 / (e + 1))
      Tycho.emit(metrics, %{run: "long", type: :epoch, epoch: e})
    end

    Tycho.emit(%{}, %{run: "long", type: :done, status: :completed, epoch: 1999})
    # It stops by itself at :done, after writing the summary.
    assert_receive {:DOWN, ^ref, :process, _, _}, 5000

    sizes = frame_sizes(File.read!(path))
    assert Enum.max(sizes) > 65_536 and Enum.count(sizes, &(&1 > 65_536)) == 1

    assert [{:summary, _, %{"long" => _}}] =
             for({:summary, _, _} = s <- Recorder.scan(path), do: s)

    assert [%Run{epochs: 2000, status: :completed, events: 2002} = run] = Runs.list(path)
    assert run.metrics["loss"] == 1 / 2000 and run.best["loss"] == {1 / 2000, 1999}
    assert length(run.history) == 2000
  end

  defp frame_sizes(<<size::32, _::binary-size(size), rest::binary>>),
    do: [size | frame_sizes(rest)]

  defp frame_sizes(<<>>), do: []

  test "a metric that became NaN or infinite says so, where a missing one would not", %{
    tmp_dir: dir
  } do
    path = Path.join(dir, "lost.tycho")
    Tycho.record(path, run: "lost", params: false, git: false)

    for {values, e} <- Enum.with_index([{1.0, 0.5}, {:nan, 0.4}, {:nan, :infinity}]) do
      {loss, acc} = values
      Tycho.emit(%{"loss" => loss, "accuracy" => acc}, %{run: "lost", type: :epoch, epoch: e})
    end

    Tycho.emit(%{}, %{run: "lost", type: :done, status: :completed, epoch: 2})
    Process.sleep(100)

    [run] = Runs.list(path)
    # The numbers only: the last epoch has none, the run's last numbers are not it.
    assert run.metrics == %{} and run.best == %{"loss" => {1.0, 0}, "accuracy" => {0.5, 0}}
    assert run.diverged == %{"loss" => {1, :nan}, "accuracy" => {2, :infinity}}

    assert [%{epoch: 0}, %{epoch: 1, lost: %{"loss" => :nan}}, %{epoch: 2, lost: lost}] =
             run.history

    assert lost == %{"loss" => :nan, "accuracy" => :infinity}
    refute Map.has_key?(hd(run.history), :lost)

    json = Run.to_json(run)

    assert json.diverged == %{
             "loss" => %{epoch: 1, value: "NaN"},
             "accuracy" => %{epoch: 2, value: "∞"}
           }

    assert json.lost == %{"loss" => "NaN", "accuracy" => "∞"}

    # A run that never measured the metric has none of it.
    Tycho.record(Path.join(dir, "plain.tycho"), run: "plain", params: false, git: false)
    Tycho.emit(%{"loss" => 1.0}, %{run: "plain", type: :epoch, epoch: 0})
    Tycho.emit(%{}, %{run: "plain", type: :done, status: :completed, epoch: 0})
    Process.sleep(100)
    assert [%Run{diverged: diverged} = plain] = Runs.list(dir, name: "plain")

    assert (diverged == %{} and not Map.has_key?(Run.to_json(plain), :lost)) or
             Run.to_json(plain).lost == %{}
  end

  test "a loss that could not be read has a limit, and no best epoch", %{tmp_dir: dir} do
    path = Path.join(dir, "unread.tycho")
    Tycho.record(path, run: "u", params: false, git: false)
    at = fn e -> %{run: "u", type: :epoch, epoch: e} end
    Tycho.emit(%{"loss" => 5.0, "validation_loss" => 0.5}, at.(0))
    Tycho.emit(%{"validation_loss" => 0.4}, Map.put(at.(1), :unread, %{"loss" => 13.0}))
    Tycho.emit(%{}, %{run: "u", type: :done, status: :completed, epoch: 1})
    Process.sleep(100)

    assert [run] = Runs.list(path)
    assert [first, %{epoch: 1, unread: %{"loss" => 13.0}}] = run.history
    refute is_map_key(first, :unread)
    assert run.metrics == %{"validation_loss" => 0.4}
    assert run.best == %{"validation_loss" => {0.4, 1}} and run.diverged == %{}
    json = Run.to_json(run)
    assert json.lost == %{"loss" => "< 13.0"}
    assert Tycho.Report.html(run) =~ ~S(\u003c 13.0)
  end

  test "odd requests are refused with what was expected", %{tmp_dir: dir} do
    path = Path.join(dir, "good.tycho")
    Tycho.record(path, run: "g", params: false, git: false)
    emit_run("g", [0.5], [])
    Process.sleep(100)
    [run] = Runs.list(path)

    for filter <- [status: nil, tag: 3, name: nil, hyperparams: :x, where: 3] do
      assert_raise ArgumentError, ~r/Tycho.Runs.list\/2: \w+: is /, fn ->
        Runs.list(dir, [filter])
      end
    end

    assert [_] = Runs.list(dir, status: "completed")
    assert_raise ArgumentError, ~r/takes a folder/, fn -> Runs.list(nil) end

    for changes <- [tags: [%{}], artifact: "x", artifact: {:checkpoint, 3}] do
      assert_raise ArgumentError, ~r/Tycho.Runs.annotate\/2/, fn ->
        Runs.annotate(run, [changes])
      end
    end

    assert_raise ArgumentError, ~r/is not there/, fn -> Runs.annotate(%Run{}, note: "x") end
    assert [%Run{note: nil, tags: []}] = Runs.list(path)

    for opts <- [[speed: 0], [speed: "fast"], [speed: 2, max_gap: -1], [as: nil], [only: 3]] do
      assert_raise ArgumentError, ~r/Tycho.replay\/2: \w+: is /, fn ->
        Tycho.replay(path, opts)
      end
    end

    assert_raise ArgumentError, ~r/no run named "h" .* the runs there: "g"/, fn ->
      Tycho.replay(path, only: "h")
    end

    assert_raise ArgumentError, ~r/speed: is/, fn -> Runs.replay(run, speed: -1) end
    assert_raise ArgumentError, ~r/takes runs/, fn -> Runs.replay([run, :x]) end

    for {opts, message} <- [
          {[params: "no"], ~r/params: is true or false/},
          {[until: :end], ~r/until: is :done or :stop/},
          {[tags: [nil]], ~r/tags: are strings or atoms/},
          {[hyperparams: 3], ~r/hyperparams: is a map/},
          {[note: 3], ~r/note: is a string/},
          {[model: 3], ~r/model: is an Axon model/},
          {[data: 3], ~r/data: is the training data/}
        ] do
      other = Path.join(dir, "other.tycho")
      assert_raise ArgumentError, message, fn -> Tycho.record(other, opts) end
      refute File.exists?(other)
    end

    assert_raise ArgumentError, ~r/is a folder/, fn -> Tycho.record(dir) end
    assert_raise ArgumentError, ~r/the path of a file/, fn -> Tycho.record("") end

    # A file that is not a recording is left out of a folder's listing, and the log says so.
    File.write!(Path.join(dir, "notes.tycho"), "not a recording")
    File.mkdir_p!(Path.join(dir, "folder.tycho"))
    log = ExUnit.CaptureLog.capture_log(fn -> assert [%Run{name: "g"}] = Runs.list(dir) end)
    assert log =~ "notes.tycho is not a recording of Tycho: left out"

    assert_raise ArgumentError, ~r/not a recording/, fn ->
      Recorder.read(Path.join(dir, "notes.tycho"))
    end
  end

  test "Compare follows only the runs it is given" do
    Tycho.Kino.Compare.new(runs: ["mine"], metrics: ["loss"], id: :compare_only)
    # Nothing to assert on the chart from here; it must simply ignore other runs.
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: "other"})
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, step: 1, run: "mine"})
    Tycho.stop(:compare_only)
  end
end
