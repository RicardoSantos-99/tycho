defmodule Tycho.CheckpointTest do
  use ExUnit.Case, async: false

  alias Tycho.Checkpoint

  @moduletag :tmp_dir

  def setup_data do
    {x, _} = Nx.Random.normal(Nx.Random.key(0), shape: {128, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)
    data = Stream.zip(Nx.to_batched(x, 32), Nx.to_batched(y, 32))
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(1)

    build = fn v ->
      opt =
        if v[:opt] == :sgd,
          do: Polaris.Optimizers.sgd(learning_rate: 1.0e-2),
          else: Polaris.Optimizers.adam(learning_rate: v[:learning_rate] || 1.0e-2)

      Axon.Loop.trainer(model, :mean_squared_error, opt, log: 0, seed: 0)
    end

    %{data: data, model: model, build: build}
  end

  defp events(path, run, type) do
    for {_, m, %{type: ^type, run: ^run} = meta} <- Tycho.Recorder.stream(path), do: {m, meta}
  end

  test "keeps the best epoch, every few, on request; loads and resumes one", %{tmp_dir: dir} do
    %{data: data, build: build} = setup_data()
    path = Path.join(dir, "c.tycho")
    Tycho.record(path, run: "c")

    build.(%{})
    |> Axon.Loop.handle_event(:iteration_completed, fn st ->
      if st.epoch == 1 and st.iteration == 1 do
        Tycho.Control.change("c", {:learning_rate_by, 0.5})
        Tycho.Control.change("c", :checkpoint)
      end

      {:continue, st}
    end)
    |> Tycho.Axon.attach(run: "c", checkpoint: [best: true, every: 2], every: 1)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 4)

    Process.sleep(100)

    # The loss falls every epoch: each is the best so far, and one more on request.
    list = Checkpoint.list(path)

    assert Enum.map(list, &{&1.epoch, &1.reason}) == [
             {0, :best},
             {1, :requested},
             {1, :best},
             {2, :best},
             {3, :best}
           ]

    assert {"loss", last_loss} = List.last(list).metric
    assert is_float(last_loss)

    # The learning rate, from the optimizer's state, and its change, as events.
    [{_, start}] = events(path, "c", :start)
    assert_in_delta start.learning_rate, 1.0e-2, 1.0e-9

    assert [
             {_, %{change: :learning_rate, value: lr, previous: prev}},
             {_, %{change: :checkpoint}}
           ] =
             events(path, "c", :change)

    assert_in_delta lr, 5.0e-3, 1.0e-9
    assert_in_delta prev, 1.0e-2, 1.0e-9

    [run] = Tycho.Runs.list(dir)
    assert :checkpoints in run.has and :changes in run.has
    # A report of it leaves the checkpoints out.
    assert byte_size(Tycho.Report.html(path)) < 200_000

    best = Checkpoint.load(path)
    assert best.epoch == 3
    assert %Axon.ModelState{} = Checkpoint.model_state(best)
    assert Checkpoint.load(path, epoch: 1).reason == :best
    assert Checkpoint.load(path, epoch: :last).epoch == 3

    assert_raise ArgumentError,
                 ~r/no checkpoint at epoch 9 .* \(it has epochs 0, 1, 2, 3\)/,
                 fn ->
                   Checkpoint.load(path, epoch: 9)
                 end

    # Train on: the epochs after it, the loss going on from where it was.
    Tycho.record(path, run: "c2")

    build.(%{})
    |> Tycho.Axon.attach(run: "c2", every: 1)
    |> Checkpoint.resume(best)
    |> Axon.Loop.run(data, %{}, epochs: 2)

    Process.sleep(100)
    [{_, start}] = events(path, "c2", :start)
    assert start.epoch == 4 and start.epochs == 6

    epochs = for {m, meta} <- events(path, "c2", :epoch), do: {meta.epoch, m["loss"]}
    assert [{4, first}, {5, _}] = epochs
    assert first < last_loss
    # Steps go on counting.
    [{_, step} | _] = events(path, "c2", :step)
    assert step.step > 4 * 4

    assert_raise ArgumentError, ~r/checkpoint:/, fn ->
      Tycho.Axon.attach(build.(%{}), checkpoint: [every: 0])
    end
  end

  test "a training resumed from a checkpoint goes on as the one that was not stopped",
       %{tmp_dir: dir} do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {96, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)

    data =
      Enum.zip(Nx.to_batched(x, 32) |> Enum.to_list(), Nx.to_batched(y, 32) |> Enum.to_list())

    model =
      Axon.input("x", shape: {nil, 4})
      |> Axon.dense(8, activation: :relu)
      |> Axon.dropout(rate: 0.3)
      |> Axon.dense(1)

    loop = fn run, opts ->
      model
      |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 1.0e-2),
        log: 0,
        seed: 2
      )
      |> Tycho.Axon.attach([run: run, every: 100] ++ opts)
    end

    path = Path.join(dir, "same.tycho")

    whole =
      loop.("whole", checkpoint: [every: 1], record: path)
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 5)
      |> Tycho.Axon.model_state()

    Process.sleep(100)
    kept = Checkpoint.load(path, epoch: 1)

    # epochs: 3 is three more: 2, 3 and 4, as the whole training ended.
    resumed =
      loop.("resumed", [])
      |> Checkpoint.resume(kept)
      |> Axon.Loop.run(data, %{}, epochs: 3)
      |> Tycho.Axon.model_state()

    numbers = fn state ->
      for {layer, ps} <- Enum.sort(state.data),
          {name, t} <- Enum.sort(ps),
          do: {layer, name, Nx.to_flat_list(t)}
    end

    assert numbers.(resumed) == numbers.(whole)
  end

  test "the best checkpoint skips what is not a number, and says when its metric is missing",
       %{tmp_dir: dir} do
    %{data: data, build: build} = setup_data()
    path = Path.join(dir, "nan.tycho")

    Tycho.listen(:blow_up, fn _, meta ->
      if meta.type == :epoch and meta.run == "n" and meta.epoch == 1,
        do: Tycho.Control.change("n", {:learning_rate, 1.0e30})
    end)

    build.(%{})
    |> Tycho.Axon.attach(run: "n", checkpoint: true, record: path)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 4)

    Tycho.stop(:blow_up)
    Process.sleep(100)
    losses = for {m, meta} <- events(path, "n", :epoch), do: {meta.epoch, m["loss"]}
    assert [{0, a}, {1, b}, {2, _}, {3, nan}] = losses
    assert is_number(a) and is_number(b) and not is_number(nan)
    assert Enum.map(Checkpoint.list(path), & &1.epoch) == [0, 1]
    assert Checkpoint.load(path).epoch == 1

    log =
      ExUnit.CaptureLog.capture_log(fn ->
        build.(%{})
        |> Tycho.Axon.attach(run: "t", checkpoint: [best: "validation_los"], record: path)
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

        Process.sleep(100)
      end)

    assert log =~ ~s(the epochs have no "validation_los". They have: "loss")
    assert length(String.split(log, "keeps no checkpoint")) == 2

    assert_raise ArgumentError, ~r/only when its metric is in the epochs/, fn ->
      Checkpoint.load(path, run: "t")
    end
  end

  test "odd checkpoints and options are refused with what to give", %{tmp_dir: dir} do
    %{build: build} = setup_data()

    for {given, message} <- [
          {[best: 3], ~r/best: is true or the name of a metric, got: 3/},
          {[best: false], ~r/keeps nothing: give best: or every:/}
        ] do
      assert_raise ArgumentError, message, fn ->
        Tycho.Axon.attach(build.(%{}), checkpoint: given)
      end
    end

    assert_raise ArgumentError, ~r/takes a checkpoint, from load/, fn ->
      Checkpoint.model_state(nil)
    end

    assert_raise ArgumentError, ~r/an Axon loop and a checkpoint from load/, fn ->
      Checkpoint.resume(build.(%{}), nil)
    end

    assert_raise ArgumentError, ~r/has no state \(list\/2 leaves it out\)/, fn ->
      Checkpoint.resume(build.(%{}), %{epoch: 1, reason: :best, metric: nil})
    end

    text = Path.join(dir, "text.tycho")
    File.write!(text, "hello")

    assert_raise ArgumentError, ~r/it has none: not a recording/, fn ->
      Checkpoint.load(text)
    end
  end

  test "a learning rate that cannot change says why" do
    %{data: data, model: model} = setup_data()
    parent = self()

    Tycho.listen(:ckpt_refused, fn _, meta ->
      if meta[:type] == :change, do: send(parent, meta)
    end)

    schedule = Polaris.Schedules.exponential_decay(1.0e-2)

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: schedule),
      log: 0,
      seed: 0
    )
    |> Axon.Loop.handle_event(:iteration_completed, fn st ->
      if st.iteration == 1, do: Tycho.Control.change("refused", {:learning_rate, 0.1})
      {:continue, st}
    end)
    |> Tycho.Axon.attach(run: "refused")
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 1)

    assert_received %{change: :learning_rate, error: error}
    assert error =~ "schedule"
    Tycho.stop(:ckpt_refused)

    assert_raise ArgumentError, ~r/a change is/, fn ->
      Tycho.Control.change("x", {:learning_rate, -1})
    end
  end
end

defmodule Tycho.ForkTest do
  use ExUnit.Case, async: false

  alias Tycho.Fork

  @moduletag :tmp_dir

  # Slow enough for every branch to keep pace with the others.
  def slow(build, ms) do
    fn v ->
      build.(v)
      |> Axon.Loop.handle_event(:epoch_completed, fn st ->
        Process.sleep(ms)
        {:continue, st}
      end)
    end
  end

  test "branches train on from the base's state, each with its change", %{tmp_dir: dir} do
    %{data: data, build: fast} = Tycho.CheckpointTest.setup_data()
    # The rule waits for every member of the group to reach its epoch: the base trains
    # long enough to still be running then, however slowly the branches start.
    build = slow(fast, 30)

    fork =
      Fork.start(
        run: "base",
        build: build,
        data: data,
        attach: [every: 1, record: dir],
        keep: [best: 2, after: 2]
      )

    names = Fork.fork(fork, [[learning_rate: 0.1], [learning_rate: 1.0e-3], %{opt: :sgd}], at: 1)
    assert names == ["base › learning_rate=0.1", "base › learning_rate=0.001", "base › opt=sgd"]

    build.(%{})
    |> Tycho.Axon.attach(run: "base", hyperparams: %{batch: 32}, every: 1)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 20)

    states = Fork.await(fork, 60_000)
    assert Map.keys(states) |> Enum.sort() == Enum.sort(names)
    assert Enum.all?(Map.values(states), &match?(%Axon.ModelState{}, &1))

    [base | branches] = Fork.branches(fork)
    assert base.name == "base" and base.parent == nil

    by_name = Map.new(branches, &{&1.name, &1})
    fast = by_name["base › learning_rate=0.1"]
    slow = by_name["base › learning_rate=0.001"]
    sgd = by_name["base › opt=sgd"]

    for b <- branches do
      assert b.parent == "base" and b.forked_at == 1
      assert [{2, _} | _] = b.history
    end

    loss = fn b, e -> b.history |> List.keyfind(e, 0) |> elem(1) |> Map.fetch!("loss") end
    base_at = fn e -> loss.(base, e) end

    # Each branch has its own learning rate; the same at the start of the fork, though.
    assert loss.(fast, 3) < base_at.(3)
    assert loss.(slow, 3) > base_at.(3)
    # The rule: 2 epochs after the fork (epoch 3), the two best of the four go on.
    assert fast.status == :completed and sgd.status == :completed
    assert {slow.status, base.status} == {:halted, :halted}

    # A branch is a run of its own, which says where it comes from.
    Process.sleep(100)
    runs = Tycho.Runs.list(dir)
    run = Enum.find(runs, &(&1.name == "base › learning_rate=0.1"))
    assert run.forked_from == %{run: "base", epoch: 1}
    assert run.hyperparams == %{batch: 32, learning_rate: 0.1}
    assert run.epochs_planned == 20

    Fork.close(fork)
  end

  test "the rule and the branches know which way a metric is better, as the base says" do
    %{data: data, model: model, build: fast} = Tycho.CheckpointTest.setup_data()
    build = slow(fast, 30)
    {x, _} = Nx.Random.normal(Nx.Random.key(0), shape: {128, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)
    # A name that does not say that it is to lower.
    moves = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end

    attach = [
      model: model,
      loss: :mean_squared_error,
      validation: {x, y},
      metrics: [{"moves", moves}]
    ]

    fork =
      Fork.start(
        run: "modes",
        build: build,
        data: data,
        attach: attach,
        keep: [best: 1, after: 2, by: "validation_moves"]
      )

    [good, bad] = Fork.fork(fork, [[learning_rate: 0.1], [learning_rate: 1.0e-5]], at: 1)
    test = self()

    Tycho.listen(:fork_modes, fn _, meta ->
      if meta[:type] == :start, do: send(test, {:modes, meta.run, meta[:modes]})
    end)

    build.(%{})
    |> Tycho.Axon.attach([run: "modes", modes: [moves: :min]] ++ attach)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 20)

    Fork.await(fork, 60_000)
    Tycho.stop(:fork_modes)
    for run <- ["modes", good, bad], do: assert_received({:modes, ^run, %{"moves" => :min}})

    status = Map.new(Fork.branches(fork), &{&1.name, &1.status})
    assert status == %{"modes" => :halted, good => :completed, bad => :halted}

    payload = Tycho.Kino.Fork.payload(%{fork: fork, metric: "validation_moves", variants: []})
    assert payload.directions["validation_moves"] == "min"
    Fork.close(fork)

    assert_raise ArgumentError, ~r/Tycho.Fork.start\/1 \(attach:\): modes:/, fn ->
      Fork.start(run: "modes", build: build, data: data, attach: [modes: [moves: :low]])
    end
  end

  test "a new fork process of the same run replaces the previous one" do
    %{data: data, build: build} = Tycho.CheckpointTest.setup_data()
    first = Fork.start(run: "twice", build: build, data: data)
    Fork.fork(first, [[learning_rate: 0.1]], at: 0)
    second = Fork.start(run: "twice", build: build, data: data)
    refute Process.alive?(first)
    Fork.fork(second, [[learning_rate: 0.1]], at: 0)

    build.(%{})
    |> Tycho.Axon.attach(run: "twice")
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)

    assert [_] = Map.keys(Fork.await(second, 30_000))
    Fork.close(second)
  end

  test "keep one, stop the rest, fork a branch" do
    %{data: data, build: build} = Tycho.CheckpointTest.setup_data()
    build = slow(build, 30)

    fork = Fork.start(run: "k", build: build, data: data)
    [a, b] = Fork.fork(fork, [[name: "a", learning_rate: 0.05], [name: "b"]], at: 0)
    assert [a, b] == ["a", "b"]

    task =
      Task.async(fn ->
        build.(%{})
        |> Tycho.Axon.attach(run: "k")
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 30)
      end)

    wait = fn wait, test, n ->
      cond do
        test.() -> :ok
        n == 0 -> flunk("timed out")
        true -> Process.sleep(20) && wait.(wait, test, n - 1)
      end
    end

    running? = fn name ->
      Enum.any?(Fork.branches(fork), &(&1.name == name and &1.status == :running))
    end

    wait.(wait, fn -> running?.("a") and running?.("b") end, 500)

    # A branch of a branch adds to its changes.
    [c] = Fork.fork(fork, [[learning_rate: 0.2]], from: "a")
    assert c == "a › learning_rate=0.2"
    wait.(wait, fn -> running?.(c) end, 500)
    assert Enum.find(Fork.branches(fork), &(&1.name == c)).variant == %{learning_rate: 0.2}

    Fork.keep(fork, "a")
    Task.await(task, 60_000)
    Fork.await(fork, 60_000)

    status = Map.new(Fork.branches(fork), &{&1.name, &1.status})
    assert status == %{"k" => :halted, "a" => :completed, "b" => :halted, c => :halted}

    assert_raise ArgumentError, ~r/no branch named "nobody"/, fn ->
      Fork.fork(fork, [[x: 1]], from: "nobody")
    end

    assert_raise ArgumentError, fn -> Fork.fork(fork, [:bad]) end
    assert_raise ArgumentError, ~r/needs build:/, fn -> Fork.start(run: "k", data: data) end
    Fork.close(fork)
  end

  test "a branch goes on as a training whose learning rate changed at that step" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {96, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)

    data =
      Enum.zip(Nx.to_batched(x, 32) |> Enum.to_list(), Nx.to_batched(y, 32) |> Enum.to_list())

    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(8, activation: :relu) |> Axon.dense(1)
    decay = fn c -> Nx.multiply(1.0e-2, Nx.pow(0.5, Nx.divide(c, 4))) end

    trainer = fn lr ->
      Axon.Loop.trainer(model, :mean_squared_error, Polaris.Optimizers.adam(learning_rate: lr),
        log: 0,
        seed: 1
      )
    end

    numbers = fn state ->
      for {layer, ps} <- Enum.sort(state.data),
          {name, t} <- Enum.sort(ps),
          do: {layer, name, Nx.to_flat_list(t)}
    end

    # The base forks at the end of epoch 1: after 6 steps, at the rate of the branch.
    switched = fn before, later -> fn c -> Nx.select(Nx.less(c, 6), before.(c), later.(c)) end end
    constant = fn lr -> fn _ -> lr end end

    for {base_rate, branch_rate, before, later} <- [
          {5.0e-3, 2.0e-2, constant.(5.0e-3), constant.(2.0e-2)},
          {decay, 2.0e-3, decay, constant.(2.0e-3)},
          {5.0e-3, decay, constant.(5.0e-3), decay}
        ] do
      build = fn v -> trainer.(Map.get(v, :learning_rate, base_rate)) end
      fork = Fork.start(run: "rate", build: build, data: data)
      Fork.fork(fork, [[name: "branch", learning_rate: branch_rate], [name: "same"]], at: 1)

      base =
        build.(%{})
        |> Tycho.Axon.attach(run: "rate")
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 4)
        |> Tycho.Axon.model_state()

      states = Fork.await(fork, 30_000)
      Fork.close(fork)

      reference =
        trainer.(switched.(before, later))
        |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 4)
        |> Tycho.Axon.model_state()

      # Adam's moments go on, and a schedule goes on from the step the training is at.
      assert numbers.(states["branch"]) == numbers.(reference)
      assert numbers.(states["same"]) == numbers.(base)
    end
  end

  test "odd requests are refused or said, and none is done halfway" do
    import ExUnit.CaptureLog
    %{data: data, build: build} = Tycho.CheckpointTest.setup_data()
    build = slow(build, 20)

    run = fn fork, epochs ->
      build.(%{})
      |> Tycho.Axon.attach(run: "odd")
      |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: epochs)

      Fork.await(fork, 30_000)
    end

    fork = Fork.start(run: "odd", build: build, data: data)

    # The same change again is another branch, numbered; a name taken is refused.
    assert ["odd › learning_rate=0.05", "odd › learning_rate=0.05 (2)", "odd › no change"] =
             Fork.fork(fork, [[learning_rate: 0.05], [learning_rate: 0.05], []], at: 1)

    assert ["odd › learning_rate=0.05 (3)"] = Fork.fork(fork, [[learning_rate: 0.05]], at: 2)

    assert_raise ArgumentError, ~r/a branch named "odd" is there already/, fn ->
      Fork.fork(fork, [[name: "odd", learning_rate: 0.05]])
    end

    assert_raise ArgumentError, ~r/a list of variants, as \[\[learning_rate/, fn ->
      Fork.fork(fork, learning_rate: 0.05)
    end

    # Asked for an epoch it does not reach: it does not start, and the log says so.
    log = capture_log(fn -> Fork.fork(fork, [[name: "late"]], at: 50) && run.(fork, 4) end)

    assert log =~
             ~s["odd" ended (completed) at epoch 3, before the end of epoch 50: "late" did not start]

    branches = Fork.branches(fork)
    names = Enum.map(branches, & &1.name)
    refute "late" in names
    assert length(names) == 5
    assert Enum.all?(branches, &(&1.status == :completed))
    histories = for b <- branches, b.parent, do: Enum.map(b.history, &elem(&1, 0))
    assert Enum.sort(histories) == [[2, 3], [2, 3], [2, 3], [3]]

    # An ended training is not forked, and a name it does not have is not stopped or kept.
    assert_raise ArgumentError, ~r/"odd" has ended \(completed, at epoch 3\)/, fn ->
      Fork.fork(fork, [[learning_rate: 0.05]])
    end

    assert_raise ArgumentError, ~r/keep\/2: no branch named "od"; the branches are "odd"/, fn ->
      Fork.keep(fork, "od")
    end

    assert_raise ArgumentError, ~r/stop\/2: no branch named "od"/, fn -> Fork.stop(fork, "od") end
    Fork.close(fork)

    assert_raise ArgumentError, ~r/keep: is \[best: n/, fn ->
      Fork.start(run: "odd", build: build, data: data, keep: %{best: 1})
    end

    # keep: by a metric the epochs do not have stops none, and says so.
    fork =
      Fork.start(run: "odd", build: build, data: data, keep: [by: "validation_los", after: 1])

    Fork.fork(fork, [[learning_rate: 0.05]], at: 0)
    log = capture_log(fn -> run.(fork, 4) end)

    assert log =~
             ~s(keep: stops none of "odd", "odd › learning_rate=0.05" at epoch 1: "validation_los" is not in their epochs, which have "loss")

    refute log =~ "keeps the branches with"
    assert Enum.all?(Fork.branches(fork), &(&1.status == :completed))
    Fork.close(fork)
  end
end

defmodule Tycho.ActTest do
  use ExUnit.Case, async: false

  alias Tycho.Diagnosis

  defp findings(source, ids, epoch),
    do: %{
      type: :findings,
      source: source,
      findings: Enum.map(ids, &%{id: &1, level: "warning", title: &1}),
      run: "act",
      epoch: epoch
    }

  test "a finding acts once when it appears" do
    on =
      Diagnosis.actions!(%{
        "overfitting" => :checkpoint,
        {"slices", "got_worse"} => {:learning_rate_by, 0.5}
      })

    state = Diagnosis.new()
    Tycho.Control.reset("act")

    {state, acted} =
      Diagnosis.step_acting(
        state,
        MapSet.new(),
        on,
        "act",
        %{},
        findings("slices", ["got_worse"], 0)
      )

    assert Tycho.Control.take_changes("act") == [{:learning_rate_by, 0.5}]

    # Reported again: no second action. Another source with the same id: not mapped.
    {state, acted} =
      Diagnosis.step_acting(state, acted, on, "act", %{}, findings("slices", ["got_worse"], 1))

    {_state, acted} =
      Diagnosis.step_acting(
        state,
        acted,
        on,
        "act",
        %{},
        findings("calibration", ["overfitting", "got_worse"], 1)
      )

    assert Tycho.Control.take_changes("act") == [{:checkpoint, "overfitting"}]

    # A new training acts again.
    {state, _} =
      Diagnosis.step_acting(Diagnosis.new(), acted, on, "act", %{}, %{type: :start, run: "act"})

    Diagnosis.step_acting(
      state,
      MapSet.new(),
      on,
      "act",
      %{},
      findings("slices", ["got_worse"], 0)
    )

    assert Tycho.Control.take_changes("act") == [{:learning_rate_by, 0.5}]
    Tycho.Control.reset("act")

    assert_raise ArgumentError, ~r/an action is/, fn -> Diagnosis.actions!(%{"x" => :explode}) end
  end

  test "act/2 listens, and stops the run on a critical finding" do
    Tycho.Control.reset("act2")
    pid = Diagnosis.act(%{"nan" => :stop, "plateau" => fn _finding -> :ok end}, run: "act2")
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "act2"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 3, epoch: 1, run: "act2"})
    Process.sleep(100)
    assert Tycho.Control.status("act2") == :stop

    # Acting again with the same id replaces it.
    Diagnosis.act(%{}, run: "act2")
    Process.sleep(50)
    refute Process.alive?(pid)
    Tycho.Control.reset("act2")
    Tycho.stop({Diagnosis, :act, "act2"})
  end

  test "act/2 without run: each run on its own, as a base and its forks" do
    Enum.each(["act base", "act fork"], &Tycho.Control.reset/1)
    pid = Diagnosis.act(%{"nan" => :stop}, id: :act_all)

    # A fork breaks: it stops, the base goes on. Then the base breaks too: it stops as
    # well (the finding acted on the fork, not yet on the base).
    Tycho.emit(%{}, %{type: :start, run: "act base", epochs: 5})
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, epoch: 0, run: "act base"})
    Tycho.emit(%{}, %{type: :start, run: "act fork", epochs: 5})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 9, epoch: 1, run: "act fork"})
    Process.sleep(100)
    assert Tycho.Control.status("act fork") == :stop
    assert Tycho.Control.status("act base") == :run

    Tycho.emit(%{"loss" => 0.9}, %{type: :epoch, epoch: 1, run: "act base"})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, step: 10, epoch: 2, run: "act base"})
    Process.sleep(100)
    assert Tycho.Control.status("act base") == :stop

    send(pid, :stop)
    Tycho.stop(:act_all)
    Enum.each(["act base", "act fork"], &Tycho.Control.reset/1)
  end
end

defmodule Tycho.Kino.ForkTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.Kino.Progress

  setup :configure_livebook_bridge

  test "Progress keeps the learning rate, the changes and the checkpoints" do
    s = Progress.fresh(nil)
    s = Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 4, run: "p", learning_rate: 0.01})
    assert Progress.view(s, 0).learning_rate == 0.01

    s =
      Progress.apply_event(s, 10, %{}, %{
        type: :change,
        change: :learning_rate,
        value: 0.005,
        previous: 0.01,
        epoch: 1,
        step: 12,
        run: "p"
      })

    s =
      Progress.apply_event(s, 20, %{}, %{
        type: :checkpoint,
        epoch: 1,
        reason: :requested,
        run: "p"
      })

    s =
      Progress.apply_event(s, 30, %{}, %{
        type: :change,
        change: :learning_rate,
        error: "no",
        epoch: 1,
        step: 13,
        run: "p"
      })

    v = Progress.view(s, 30)

    assert v.learning_rate == 0.005

    assert [%{error: true}, %{at: "epoch 2, step 12", text: "learning rate 0.01 → 0.005"}] =
             v.changes

    assert v.checkpoints == 1 and v.last_checkpoint == %{epoch: 1, reason: "requested"}
  end

  test "Progress's slider and button ask the run" do
    Tycho.Control.reset("slider")
    widget = Progress.new(run: "slider", id: :slider_progress)
    _ = connect(widget)
    push_event(widget, "learning_rate", %{"value" => 0.02})
    push_event(widget, "checkpoint", %{})
    Process.sleep(100)
    assert Tycho.Control.take_changes("slider") == [{:learning_rate, 0.02}, :checkpoint]
    Tycho.Control.reset("slider")
    Tycho.stop(:slider_progress)
  end

  test "the fork widget follows the branches" do
    %{data: data, build: build} = Tycho.CheckpointTest.setup_data()
    fork = Tycho.Fork.start(run: "kf", build: build, data: data)
    widget = Tycho.Kino.Fork.new(fork, variants: [[[learning_rate: 0.1], [opt: :sgd]]])
    payload = connect(widget)
    assert payload.variants == ["learning_rate=0.1 · opt=sgd"]
    assert [%{name: "kf", status: "waiting"}] = payload.branches

    Tycho.Fork.fork(fork, [[learning_rate: 0.1]], at: 0)

    build.(%{})
    |> Tycho.Axon.attach(run: "kf")
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 3)

    Tycho.Fork.await(fork, 60_000)

    assert_broadcast_event(widget, "update", %{branches: [_, _]}, 3000)
    payload = connect(widget)
    assert payload.metric == "loss" and "loss" in payload.metrics
    [base, branch] = payload.branches
    assert base.status == "completed" and length(base.history) == 3

    assert %{parent: "kf", forked_at: 0, status: "completed", history: [[1, %{"loss" => _}], _]} =
             branch

    # Closed: it keeps the branches it showed, and a late click does nothing.
    Tycho.Fork.close(fork)
    assert_broadcast_event(widget, "update", %{alive: false, branches: [_, _]}, 3000)
    push_event(widget, "stop", %{"name" => "kf"})
    assert %{alive: false, branches: [_, _]} = connect(widget)
  end
end
