defmodule Tycho.MetricTest do
  # Not async: listens to the global telemetry event.
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog

  alias Tycho.Metric
  alias Tycho.Kino.{Curves, Lines}

  @moduletag :tmp_dir

  describe "which way a metric is better" do
    test "the names that say it" do
      for name <- ~w(loss validation_loss mean_absolute_error rmse perplexity regret
                     validation_regret cost nll val_nll WER word_error_rate edit_distance
                     kl_divergence binary_cross_entropy neg_log_likelihood) do
        assert Metric.mode(name) == :min, name
        assert Metric.known?(name), name
      end

      for name <- ~w(accuracy validation_accuracy f1_score AUC reward win_rate bleu
                     log_likelihood r2 win_loss_ratio) do
        assert Metric.mode(name) == :max, name
        assert Metric.known?(name), name
      end
    end

    test "a name that says nothing is assumed, and known to be" do
      # "wer" is inside "answers" and "cost" inside "costumes": whole words only.
      for name <- ~w(elo answers costumes entropy moves distance) do
        assert Metric.mode(name) == :max
        refute Metric.known?(name), name
        assert Metric.best_word(name) == "highest"
        assert Metric.direction(name) == "assumed"
      end
    end

    test "what is declared wins over the name, and holds for the validation value" do
      modes = Metric.modes!([moves: :min, accuracy: :min], "here")
      assert Metric.mode("moves", modes) == :min
      assert Metric.mode("validation_moves", modes) == :min
      assert Metric.mode(:accuracy, modes) == :min
      assert Metric.best_word("validation_moves", modes) == "best"
      # The validation's own declaration first.
      modes = Metric.modes!(%{"moves" => :min, "validation_moves" => :max}, "here")
      assert Metric.mode("validation_moves", modes) == :max
      assert Metric.mode("moves", modes) == :min
      # Declared for the validation value only: it holds for the training one too.
      modes = Metric.modes!(%{"validation_foo" => :min}, "here")
      assert Metric.mode("foo", modes) == :min
      assert Metric.best_word("foo", modes) == "best"
    end

    test "a wrong option is refused, naming where" do
      assert_raise ArgumentError, ~r/Tycho.Axon.attach\/2: modes: .*got: {:regret, :lower}/, fn ->
        Metric.modes!([regret: :lower], "Tycho.Axon.attach/2")
      end

      assert_raise ArgumentError, ~r/modes:/, fn -> Metric.modes!(:min, "x") end

      assert_raise ArgumentError, ~r/mode: must be :min/, fn ->
        Tycho.Search.run(%{a: 1}, fn _, _ -> 1 end, mode: :lower)
      end

      assert_raise ArgumentError, ~r/modes:/, fn -> Curves.new(modes: :min) end
    end

    test "modes of an event are read leniently (they may come from any code)" do
      assert Metric.of_event(%{modes: %{"a" => "min", b: :max, c: :lower}}) ==
               %{"a" => :min, "b" => :max}

      assert Metric.of_event(%{modes: :min}) == %{}
      assert Metric.of_event(%{}) == %{}
    end
  end

  # A training whose metric falls as it learns, under a name that does not say so.
  defp train(dir, run, opts) do
    {x, _} = Nx.Random.normal(Nx.Random.key(0), shape: {128, 4})
    y = Nx.sum(x, axes: [1], keep_axes: true)
    data = Stream.zip(Nx.to_batched(x, 32), Nx.to_batched(y, 32))
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(1)
    opt = Polaris.Optimizers.adam(learning_rate: 1.0e-2)
    path = Path.join(dir, "#{run}.tycho")

    moves = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end

    Axon.Loop.trainer(model, :mean_squared_error, opt, log: 0, seed: 0)
    |> Tycho.Axon.attach(
      [
        run: run,
        model: model,
        loss: :mean_squared_error,
        validation: {x, y},
        metrics: [{"moves", moves}],
        checkpoint: [best: "validation_moves"],
        record: [path: path, git: false]
      ] ++ opts
    )
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 4)

    Process.sleep(100)
    path
  end

  test "a run says it once: events, best checkpoint, runs, recording", %{tmp_dir: dir} do
    me = self()
    Tycho.listen(:metric_test, fn _m, meta -> send(me, {meta.type, meta[:modes]}) end)
    path = train(dir, "declared", modes: [moves: :min])
    Tycho.stop(:metric_test)

    for type <- [:start, :step, :epoch, :checkpoint, :done],
        do: assert_received({^type, %{"moves" => :min}})

    # It fell every epoch: each one is the best so far.
    assert Enum.map(Tycho.Checkpoint.list(path), & &1.epoch) == [0, 1, 2, 3]

    [run] = Tycho.Runs.list(path)
    assert run.modes == %{"moves" => :min}
    assert {value, 3} = run.best["validation_moves"]
    assert value == run.metrics["validation_moves"]

    json = Tycho.Run.to_json(run)
    assert json.directions["validation_moves"] == "min"
    assert json.directions["loss"] == "min"
  end

  test "undeclared: a warning when it decides, and never called the best", %{tmp_dir: dir} do
    log = capture_log(fn -> train(dir, "silent", []) end)
    assert log =~ "keeps the epoch with the highest validation_moves"
    assert log =~ "modes: [moves: :min]"

    path = Path.join(dir, "silent.tycho")
    [run] = Tycho.Runs.list(path)
    assert {_, 0} = run.best["validation_moves"]
    assert Tycho.Run.to_json(run).directions["validation_moves"] == "assumed"

    # Said later, the best follows, and so does the next reading of the file.
    fixed = Tycho.Runs.annotate(run, modes: [moves: :min])
    assert {_, 3} = fixed.best["validation_moves"]
    assert [%{best: %{"validation_moves" => {_, 3}}}] = Tycho.Runs.list(path)
    assert Tycho.Report.html(fixed) =~ ~s("validation_moves":"min")
  end

  test "a metric whose name says it gives no warning" do
    assert capture_log(fn -> Metric.warn_assumed("validation_regret", %{}, "Keeps") end) == ""
  end

  test "the curves say highest until they know" do
    best = %{epoch: 2, value: 0.51}
    assert Lines.best_label("loss", best, 2, %{}) == "best: epoch 2 (0.51)"
    # What rounds to 0, or to all of them, does not read so.
    assert Lines.best_label("loss", %{best | value: 3.2e-5}, 2, %{}) == "best: epoch 2 (3.20e-5)"
    most = %{best | value: 59_998 / 60_000}
    assert Lines.best_label("accuracy", most, 2, %{}) == "best: epoch 2 (0.99997)"
    assert Lines.best_label("accuracy", %{best | value: 1.0}, 2, %{}) == "best: epoch 2 (1.0)"

    assert Lines.best_label("loss", best, 3, %{}) ==
             "best: epoch 2 (0.51) · 1 epoch without improving"

    assert Lines.best_label("elo", best, 5, %{}) ==
             "highest: epoch 2 (0.51) · lower is better? see modes:"

    assert Lines.best_label("elo", best, 5, %{"elo" => :max}) ==
             "best: epoch 2 (0.51) · 3 epochs without improving"
  end

  test "the comparison keeps the lowest, once it knows" do
    compare = fn modes ->
      new = Lines.new(100, %{}, ["moves"])

      lines =
        for {v, e} <- Enum.with_index([3.0, 1.0, 2.0]), reduce: new do
          lines ->
            meta = %{type: :epoch, epoch: e, step: e + 1, modes: modes}
            Lines.epoch(lines, "a", %{"validation_moves" => v}, meta, e)
        end

      [run] = Lines.all(lines).runs
      {run.best["validation_moves"].value, run.directions["validation_moves"]}
    end

    assert compare.(%{"moves" => :min}) == {1.0, "min"}
    assert compare.(%{}) == {3.0, "assumed"}
  end

  describe "a search and a comparison of seeds" do
    defp epochs(run, values, modes) do
      Tycho.emit(%{}, %{type: :start, run: run, epochs: length(values), modes: modes})

      for {v, e} <- Enum.with_index(values),
          do: Tycho.emit(%{"moves" => v}, %{type: :epoch, epoch: e, run: run, modes: modes})

      :ok
    end

    test "take the direction the runs declare" do
      search =
        Tycho.Search.run(
          %{n: [1, 2, 3]},
          fn %{n: n}, run -> epochs(run, [n * 1.0, n * 2.0], moves: :min) end,
          trials: 6,
          metric: "moves"
        )

      assert search.mode == :min
      assert search.best.config == %{n: search.trials |> Enum.map(& &1.config.n) |> Enum.min()}
      # The best of a trial is its lowest, not its last.
      assert search.best.value == search.best.config.n * 1.0

      seeds =
        Tycho.Seeds.run(
          [few: 10, many: 100],
          fn n, seed, run -> epochs(run, [n + seed * 1.0], moves: :min) end,
          seeds: 8,
          metric: "moves"
        )

      assert seeds.mode == :min
      assert [%{other: "many", losses: 8, wins: 0, better: "few"}] = seeds.comparisons
    end

    test "mode: asked for wins, and the name decides without either" do
      run = fn opts ->
        Tycho.Search.run(
          %{n: [1, 2, 3]},
          fn %{n: n}, run -> epochs(run, [n * 1.0], moves: :min) end,
          [trials: 4] ++ opts
        )
      end

      assert run.(metric: "moves", mode: :max).mode == :max
      assert run.(metric: "regret").mode == :min
      assert run.([]).mode == :min
    end
  end

  test "an experiment of WhatIf: the run's modes, then mode:" do
    branch = fn name, role, seed, v ->
      %{
        name: name,
        role: role,
        seed: seed,
        status: :completed,
        history: [{1, %{"moves" => v}}]
      }
    end

    e = %{
      id: 1,
      label: "x",
      change: %{x: 1},
      from: "base",
      epoch: 0,
      epochs: 1,
      seeds: [1, 2, 3],
      treatment: ["t1", "t2", "t3"],
      placebo: ["p1", "p2", "p3"]
    }

    branches =
      for s <- 1..3,
          {r, n, v} <- [{:treatment, "t", 1.0}, {:placebo, "p", 5.0}],
          do: branch.("#{n}#{s}", r, s, v + s / 100)

    lower = fn e, opts -> Tycho.WhatIf.analyze(e, branches, [metric: "moves"] ++ opts) end

    assert %{lower_is_better: false, wins: 0} = lower.(e, [])
    assert %{lower_is_better: true, wins: 3} = lower.(Map.put(e, :modes, %{"moves" => :min}), [])
    assert %{lower_is_better: true, wins: 3} = lower.(e, mode: :min)
  end

  test "the terminal's last line names the best of a declared metric" do
    {:ok, device} = StringIO.open("", encoding: :unicode)

    {:ok, _} =
      Tycho.Terminal.start(id: :metric_terminal, device: device, color: false, health: false)

    meta = %{run: "t", modes: %{"moves" => :min}}
    Tycho.emit(%{}, Map.merge(meta, %{type: :start, epochs: 3}))

    for {v, e} <- Enum.with_index([3.0, 1.0, 2.0]),
        do: Tycho.emit(%{"moves" => v}, Map.merge(meta, %{type: :epoch, epoch: e}))

    Tycho.emit(%{}, Map.merge(meta, %{type: :done, status: :completed}))
    Tycho.Terminal.stop(:metric_terminal)

    {_, out} = StringIO.contents(device)
    assert out =~ ~r/best moves 1(\.0+)? \(epoch 2\)/
  end
end
