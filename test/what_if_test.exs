defmodule Tycho.WhatIfTest do
  use ExUnit.Case, async: false

  alias Tycho.{Fork, WhatIf}

  setup do
    fixtures()
  end

  def fixtures do
    {x, _} = Nx.Random.uniform(Nx.Random.key(4), -1.0, 1.0, shape: {160, 2})
    y = Nx.add(Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 0)) |> Nx.as_type(:s64)
    y1 = Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})) |> Nx.as_type(:f32)
    data = Stream.zip(Nx.to_batched(x, 32), Nx.to_batched(y1, 32))

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(12, activation: :tanh)
      |> Axon.dropout(rate: 0.2)
      |> Axon.dense(3, activation: :softmax)

    build = fn v ->
      optimizer = Polaris.Optimizers.adam(learning_rate: v[:learning_rate] || 0.02)
      Axon.Loop.trainer(model, :categorical_cross_entropy, optimizer, log: 0, seed: 0)
    end

    %{x: x, y: y, y1: y1, data: data, model: model, build: build}
  end

  test "a change against placebo branches from the same state, paired by seed", c do
    me = self()

    Tycho.listen(:what_if_test, fn _m, meta ->
      if meta[:type] == :findings and meta[:source] == "what_if", do: send(me, {:finding, meta})
    end)

    fork =
      Fork.start(
        run: "w",
        build: c.build,
        data: c.data,
        attach: [
          every: 1,
          model: c.model,
          loss: :categorical_cross_entropy,
          validation: {c.x, c.y1}
        ],
        keep: [best: 1, after: 1]
      )

    e = WhatIf.ask(fork, [learning_rate: 0.002], at: 1, epochs: 2, seeds: 3)
    assert e.id == 1 and e.label == "learning_rate=0.002"
    # The same experiment, followed from the events of its branches.
    follower = WhatIf.follow(run: "w", id: :what_if_test_follower)

    assert e.treatment == [
             "w › what if 1: learning_rate=0.002 · seed 1",
             "w › what if 1: learning_rate=0.002 · seed 2",
             "w › what if 1: learning_rate=0.002 · seed 3"
           ]

    assert hd(e.placebo) == "w › what if 1: placebo · seed 1"
    assert [%{status: :waiting}] = WhatIf.experiments(fork)
    assert WhatIf.result(fork, 1).verdict == :pending

    c.build.(%{})
    |> Tycho.Axon.attach(run: "w", hyperparams: %{learning_rate: 0.02}, every: 1)
    |> Axon.Loop.run(c.data, Axon.ModelState.empty(), epochs: 5)

    r = WhatIf.await(fork, 1, 120_000)
    assert r.status == :done and r.epoch == 1 and r.reached == 3

    followed = WhatIf.await(follower, 1, 5_000)
    keys = [:verdict, :diff, :interval, :spread, :n, :reached, :curve, :text, :warnings, :change]
    assert Map.take(followed, keys) == Map.take(r, keys)
    WhatIf.stop(follower)
    assert r.metric == "validation_loss"
    assert Enum.map(r.curve, & &1.epoch) == [2, 3]
    assert %{min: lo, max: hi, n: 3} = List.last(r.curve).placebo
    # Other batch orders and dropout masks: the placebo branches spread.
    assert hi > lo and r.spread > 0
    assert r.n == 3 and r.verdict in [:helped, :hurt, :unclear]
    assert is_number(r.diff) and match?({a, b} when a <= b, r.interval)
    assert r.text =~ "learning_rate=0.002, from epoch 2,"
    # A lower learning rate that helped over 2 epochs: the warning says it may not last.
    if r.verdict == :helped, do: assert(Enum.any?(r.warnings, &(&1 =~ "short-horizon")))
    if r.verdict == :hurt, do: assert(Enum.any?(r.warnings, &(&1 =~ "not at the end")))

    # The rule of the fork leaves the experiment's branches alone.
    branches = Fork.branches(fork)
    mine = Enum.filter(branches, &(&1.experiment == 1))
    assert length(mine) == 6 and Enum.all?(mine, &(&1.status == :completed))
    assert Enum.frequencies_by(mine, & &1.role) == %{treatment: 3, placebo: 3}
    assert Enum.all?(mine, &(&1.variant.seed in 1..3))
    assert %{role: :base} = hd(branches)

    # The verdict went to the diagnosis.
    assert_receive {:finding, %{findings: [f], run: "w", key: {:what_if, 1}, epoch: 1}}, 5_000
    assert f.id == "what_if_1" and f.level in ["good", "warning", "info"]

    # The examples it changed.
    ex = WhatIf.examples(fork, 1, c.model, c.x, c.y, classes: ~w(none one both))
    assert ex.kind == :class and ex.n == 160 and ex.seeds == 3
    assert is_integer(ex.improved) and is_integer(ex.worsened) and is_float(ex.expected)
    assert Enum.sum(Enum.map(ex.by_class, & &1.total)) == 160
    assert Enum.map(ex.by_class, & &1.name) == ~w(none one both)
    assert length(ex.rows.improved) == min(ex.improved, 50)
    assert ex.text =~ "160 examples became right"

    # The same through a function, for a model that is not the whole prediction.
    predict = fn params, x, _rows -> Axon.predict(c.model, params, x) end
    by_function = WhatIf.examples(fork, 1, predict, c.x, c.y, classes: ~w(none one both))
    assert by_function == ex

    Fork.close(fork)
    Tycho.stop(:what_if_test)
  end

  test "the examples it changed, with several numbers to predict per row" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {64, 3})
    y = Nx.multiply(x, Nx.tensor([1.0, -2.0, 0.5]))
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3)

    build = fn variant ->
      opt = Polaris.Optimizers.sgd(learning_rate: variant[:learning_rate] || 0.01)
      Axon.Loop.trainer(model, :mean_squared_error, opt, log: 0, seed: 0)
    end

    data = fn variant ->
      {order, _} = Nx.Random.shuffle(Nx.Random.key(variant[:seed] || 0), Nx.iota({64}))
      Stream.zip(Nx.to_batched(Nx.take(x, order), 16), Nx.to_batched(Nx.take(y, order), 16))
    end

    attach = [model: model, loss: :mean_squared_error, validation: {x, y}]
    fork = Fork.start(run: "several", build: build, data: data, attach: attach)
    WhatIf.ask(fork, [learning_rate: 0.2], at: 1, epochs: 2, seeds: 3)

    build.(%{})
    |> Tycho.Axon.attach(run: "several", hyperparams: %{learning_rate: 0.01})
    |> Axon.Loop.run(data.(%{}), Axon.ModelState.empty(), epochs: 2)

    assert WhatIf.await(fork, 1, 120_000).verdict == :helped
    # One score per row, its mean squared error: 20 times the rate learns them all better.
    assert %{kind: :number, n: 64, improved: improved, worsened: 0} =
             WhatIf.examples(fork, 1, model, x, y)

    assert improved > 50
    Fork.close(fork)
    Tycho.stop(:what_if_test)
  end

  test "the rate the training has, without hyperparams; branches that fail are said", c do
    import ExUnit.CaptureLog
    attach = [model: c.model, loss: :categorical_cross_entropy, validation: {c.x, c.y1}]
    fork = Fork.start(run: "rate", build: c.build, data: c.data, attach: attach)
    # Higher than the 0.02 the optimizer has: no word about a lower rate.
    up = WhatIf.ask(fork, [learning_rate: 0.2], at: 0, epochs: 1, seeds: 3)
    down = WhatIf.ask(fork, [learning_rate: 0.002], at: 0, epochs: 1, seeds: 3)
    broken = WhatIf.ask(fork, [learning_rate: "x"], at: 0, epochs: 1, seeds: 3)

    capture_log(fn ->
      c.build.(%{})
      |> Tycho.Axon.attach([run: "rate"] ++ attach)
      |> Axon.Loop.run(c.data, Axon.ModelState.empty(), epochs: 2)

      for e <- [up, down, broken], do: WhatIf.await(fork, e.id, 120_000)
    end)

    [hyper] = for e <- Fork.experiments(fork), e.id == up.id, do: e.hyperparams
    assert_in_delta hyper.learning_rate, 0.02, 1.0e-6

    warned? = fn e ->
      Enum.any?(WhatIf.result(fork, e.id).warnings, &(&1 =~ "A lower learning"))
    end

    refute warned?.(up)
    assert warned?.(down) == (WhatIf.result(fork, down.id).verdict == :helped)

    r = WhatIf.result(fork, broken.id)
    assert Enum.any?(r.warnings, &(&1 =~ "3 branches stopped with an error"))

    assert_raise ArgumentError, ~r/stopped with an error/, fn ->
      WhatIf.examples(fork, broken.id, c.model, c.x, c.y1)
    end

    assert_raise ArgumentError, ~r/unknown option/, fn -> WhatIf.result(fork, up.id, foo: 1) end

    assert_raise ArgumentError, ~r/limit:/, fn ->
      WhatIf.examples(fork, up.id, c.model, c.x, c.y1, limit: -1)
    end

    Fork.close(fork)
  end

  test "the questions it refuses", c do
    fork = Fork.start(run: "r", build: c.build, data: c.data)

    assert_raise ArgumentError, ~r/needs a change/, fn -> WhatIf.ask(fork, []) end

    assert_raise ArgumentError, ~r/seeds:/, fn ->
      WhatIf.ask(fork, [learning_rate: 1], seeds: 1)
    end

    assert_raise ArgumentError, ~r/seeds:/, fn ->
      WhatIf.ask(fork, [learning_rate: 1], seeds: [1, 1])
    end

    assert_raise ArgumentError, ~r/epochs:/, fn ->
      WhatIf.ask(fork, [learning_rate: 1], epochs: 0)
    end

    assert_raise ArgumentError, ~r/no branch/, fn ->
      WhatIf.ask(fork, [learning_rate: 1], from: "x")
    end

    assert_raise ArgumentError, ~r/no experiment/, fn -> WhatIf.result(fork, 7) end

    assert_raise ArgumentError, ~r/changes: must be a list/, fn ->
      Tycho.Kino.WhatIf.new(fork, changes: :x)
    end

    Fork.close(fork)
  end

  describe "the verdict" do
    defp experiment(opts \\ []) do
      %{
        id: 1,
        from: "b",
        label: "learning_rate=0.001",
        change: Keyword.get(opts, :change, %{learning_rate: 0.001}),
        epoch: 4,
        epochs: 2,
        seeds: [1, 2, 3],
        hyperparams: %{learning_rate: 0.01},
        at: 4,
        treatment: ["t1", "t2", "t3"],
        placebo: ["p1", "p2", "p3"]
      }
    end

    defp branch(name, role, seed, values, status) do
      history = for {v, i} <- Enum.with_index(values), do: {5 + i, %{"loss" => v}}
      %{name: name, role: role, seed: seed, status: status, history: history}
    end

    defp branches(t, p, status \\ :completed) do
      ([%{name: "b", role: :base, seed: nil, status: :running, history: [{4, %{"loss" => 1.0}}]}] ++
         for {s, i} <- Enum.with_index([1, 2, 3]) do
           [
             branch("t#{s}", :treatment, s, Enum.at(t, i), status),
             branch("p#{s}", :placebo, s, Enum.at(p, i), status)
           ]
         end)
      |> List.flatten()
    end

    test "branches with the change that diverged, none without it: it made it worse" do
      bs =
        branches([[0.5, 0.4], [0.5, 0.4], [0.5, 0.4]], [[0.5, 0.4], [0.5, 0.4], [0.5, 0.41]])
        |> Enum.map(fn
          # As a fork keeps them: the numbers, and the metrics that were not.
          %{name: n} = b when n in ["t1", "t3"] ->
            Map.merge(b, %{history: [{5, %{}}, {6, %{}}], diverged: ["loss"]})

          b ->
            b
        end)

      r = WhatIf.analyze(experiment(), bs)
      assert r.verdict == :hurt and r.diverged == %{treatment: 2, placebo: 0}
      assert r.text =~ "2 of 3 branches with the change diverged"
      assert r.finding.level == "warning"
      refute Enum.any?(r.warnings, &(&1 =~ "did nothing"))
      assert Enum.any?(r.warnings, &(&1 =~ "2 branches diverged"))
    end

    test "the same difference in every pair is not enough by itself" do
      # Accuracies in steps of one example: three pairs one step apart.
      r =
        WhatIf.analyze(
          experiment(),
          branches([[0.5, 0.52], [0.5, 0.52], [0.5, 0.52]], [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]),
          metric: "loss",
          mode: :max
        )

      assert r.interval == {0.020000000000000018, 0.020000000000000018}
      assert r.verdict == :unclear
      assert r.text =~ "one time in 4"
      assert r.finding.title =~ "cannot be told from chance"
    end

    test "helped: every pair lower, beyond the placebo's spread" do
      r =
        WhatIf.analyze(
          experiment(),
          branches([[0.8, 0.6], [0.82, 0.61], [0.79, 0.59]], [
            [0.9, 0.8],
            [0.91, 0.82],
            [0.9, 0.79]
          ])
        )

      assert r.verdict == :helped and r.reached == 6 and r.n == 3 and r.wins == 3
      assert_in_delta r.diff, -0.2033, 1.0e-3
      assert_in_delta r.spread, 0.03, 1.0e-9
      {lo, hi} = r.interval
      assert lo < hi and hi < 0

      assert r.text =~
               "learning_rate=0.001, from epoch 5, lowered the loss by 0.203 after 2 epochs"

      assert r.text =~ "better in 3 of 3 pairs"
      assert r.text =~ "within 0.03 of each other: the effect is 6.78 times that"
      assert [warning] = r.warnings
      assert warning =~ "short-horizon bias"

      assert %{level: "good", title: "What if learning_rate=0.001 from epoch 5: helped"} =
               r.finding

      assert [%{epoch: 5, placebo: %{n: 3}}, %{epoch: 6, base: nil}] = r.curve
    end

    test "hurt, for a metric to raise" do
      e = experiment(change: %{dropout: 0.5})

      bs =
        for b <-
              branches([[0.5, 0.6], [0.52, 0.61], [0.49, 0.62]], [
                [0.7, 0.8],
                [0.71, 0.8],
                [0.7, 0.81]
              ]) do
          %{b | history: Enum.map(b.history, fn {ep, m} -> {ep, %{"accuracy" => m["loss"]}} end)}
        end

      r = WhatIf.analyze(e, bs, metric: :accuracy)
      assert r.verdict == :hurt and r.diff < 0
      assert r.text =~ "lowered the accuracy by 0.193"
      assert [warning] = r.warnings
      assert warning =~ "not at the end of the training"
      assert r.finding.level == "warning"
    end

    test "unclear when the interval holds 0; identical placebos are no chance at all" do
      r =
        WhatIf.analyze(
          experiment(),
          branches([[0.8, 0.7], [0.8, 0.9], [0.8, 0.75]], [[0.8, 0.8], [0.8, 0.8], [0.8, 0.8]])
        )

      assert r.verdict == :unclear and r.spread == 0
      assert r.text =~ "The interval holds 0"
      assert Enum.any?(r.warnings, &(&1 =~ "ended identical"))
      assert r.finding.level == "info"
    end

    test "pending while it waits or trains; diverged branches are left out" do
      waiting = %{experiment() | epoch: nil}
      r = WhatIf.analyze(waiting, branches([[], [], []], [[], [], []]))
      assert r.verdict == :pending and r.status == :waiting and r.finding == nil
      assert r.text =~ "Waiting for the end of epoch"

      running =
        WhatIf.analyze(
          experiment(),
          branches([[0.8], [0.81], [:nan]], [[0.9], [0.9], [0.91]], :running)
        )

      assert running.verdict == :pending and running.status == :running
      assert running.reached == 5 and running.n == 2
      assert running.text =~ "So far, after 1 epoch"
      assert Enum.any?(running.warnings, &(&1 =~ "1 branch diverged (t3)"))

      # While they train, the epoch that the most pairs reached, not the furthest one.
      ahead =
        WhatIf.analyze(
          experiment(),
          branches([[0.8, 0.7], [0.81], [0.8]], [[0.9, 0.85], [0.9], [0.91]], :running)
        )

      assert ahead.reached == 5 and ahead.n == 3

      # The training ended before the epoch asked: the experiment never starts.
      missed =
        WhatIf.analyze(
          %{experiment() | epoch: nil, at: 9},
          Enum.map(branches([[], [], []], [[], [], []]), fn
            %{role: :base} = b -> %{b | status: :completed}
            b -> b
          end)
        )

      assert missed.status == :missed and missed.verdict == :pending and missed.finding == nil
      assert missed.text == "b ended before the end of epoch 10: the experiment did not start."
    end

    test "too few pairs, no pair, and a change that did nothing" do
      # A pair diverged on both sides: 2 left, too few for an interval.
      two =
        WhatIf.analyze(
          experiment(),
          branches([[0.8, 0.6], [0.82, 0.61], [0.8, :nan]], [[0.9, 0.8], [0.9, 0.8], [0.9, :nan]])
        )

      assert two.verdict == :unclear and two.n == 2 and two.finding.level == "info"
      assert two.text =~ "over 2 pairs"
      assert two.text =~ "too few to tell from chance (3 pairs at least)"
      refute two.text =~ ~r/(^|\s)-(\s|$)/

      none =
        WhatIf.analyze(
          experiment(),
          branches([[:nan], [:nan], [:nan]], [[0.9], [0.9], [0.9]])
        )

      # Every branch with the change diverged, none without it.
      assert none.verdict == :hurt and none.n == 0 and none.reached == nil
      assert none.text =~ "3 of 3 branches with the change diverged"

      # The build ignores the change: every treatment ends on its placebo.
      same =
        WhatIf.analyze(
          experiment(change: %{momentum: 0.9}),
          branches([[0.8, 0.7], [0.82, 0.71], [0.79, 0.7]], [
            [0.8, 0.7],
            [0.82, 0.71],
            [0.79, 0.7]
          ])
        )

      assert same.verdict == :unclear and same.diff == 0 and same.interval == {0.0, 0.0}
      assert Enum.any?(same.warnings, &(&1 =~ "Does the training read :momentum"))
      assert Enum.any?(same.warnings, &(&1 =~ "run.hyperparams"))
      assert same.text =~ "left the loss exactly where the placebo had it, in each of the 3 pairs"
      assert same.text =~ "no effect at all"
    end

    # A GAN has two losses, and none is called "loss".
    test "a metric that no branch reports is not a change that chance explains" do
      rename = fn bs ->
        for b <- bs do
          %{
            b
            | history:
                for({e, %{"loss" => v}} <- b.history, do: {e, %{"g_loss" => v, "d_loss" => 1}})
          }
        end
      end

      bs = branches([[0.5, 0.4], [0.5, 0.4], [0.5, 0.4]], [[0.6, 0.5], [0.6, 0.51], [0.6, 0.5]])
      r = WhatIf.analyze(experiment(), rename.(bs))
      assert r.verdict == :unclear and r.n == 0 and r.metric == "loss"
      assert r.text =~ ~s|no branch reports "loss" (they report "d_loss", "g_loss")|
      assert r.text =~ "metric:"
      # Not one for the diagnosis: its fork does not know the metric given to a panel.
      assert r.finding == nil

      # While they train too: they have epochs, and it is not waiting for the first.
      going =
        for b <- rename.(bs), do: if(b.role == :base, do: b, else: %{b | status: :running})

      r = WhatIf.analyze(experiment(), going)
      assert r.verdict == :pending and r.text =~ ~s|no branch reports "loss"|

      assert WhatIf.analyze(experiment(), rename.(bs), metric: "g_loss").verdict == :helped
    end

    # An accuracy in steps of one example, or a score still at 0.
    test "a metric that did not move, in a training that did" do
      with_score = fn bs, score ->
        for b <- bs do
          %{b | history: for({e, m} <- b.history, do: {e, Map.put(m, "score", score.(b))})}
        end
      end

      bs = branches([[0.5, 0.4], [0.5, 0.41], [0.5, 0.4]], [[0.6, 0.5], [0.6, 0.6], [0.6, 0.5]])
      r = WhatIf.analyze(experiment(), with_score.(bs, fn _ -> 0.0 end), metric: "score")
      assert r.verdict == :unclear and r.same
      refute r.text =~ "no effect at all"
      refute Enum.any?(r.warnings, &(&1 =~ "did nothing"))
      refute Enum.any?(r.warnings, &(&1 =~ "seed changes nothing"))
      assert Enum.any?(r.warnings, &(&1 =~ "The change did reach the training: loss differs"))

      # The placebo alone at one value: chance was not measured by this metric.
      moved = with_score.(bs, &if(&1.role == :treatment, do: 0.1 * &1.seed, else: 0.0))
      r = WhatIf.analyze(experiment(), moved, metric: "score")
      refute Enum.any?(r.warnings, &(&1 =~ "seed changes nothing"))
      assert Enum.any?(r.warnings, &(&1 =~ "chance was not measured in it"))
    end
  end

  test "examples moved in every pair, against the pairs swapped" do
    # Scores (right + half the probability of the right class): 3 treatment rows then
    # the 3 placebo rows of the same seeds; 6 examples.
    scores =
      Nx.tensor(
        [
          [1.4, 0.2, 1.4, 1.4, 0.3, 1.2],
          [1.3, 0.25, 1.4, 0.2, 0.3, 1.2],
          [1.45, 0.1, 1.4, 1.4, 0.3, 0.4],
          [0.2, 1.3, 1.3, 0.2, 0.2, 0.3],
          [0.3, 1.2, 1.3, 1.4, 0.2, 0.4],
          [1.1, 1.4, 1.3, 0.2, 0.2, 0.3]
        ],
        type: :f32
      )

    labels = Nx.tensor([0, 1, 1, 2, 0, 2])
    r = WhatIf.changes(scores, 3, labels, classes: ~w(a b c))
    # 0 and 5: up in every pair and right more often; 1 down. 2 and 4 went up in every
    # pair but their answer did not change; 3 went both ways.
    assert r.improved == 2 and r.worsened == 1
    assert r.rows == %{improved: [0, 5], worsened: [1]}
    # Of the 6 ways to swap one or two of the 3 pairs, two move one example (3, which
    # goes both ways, swapped in its second pair or in the other two), none moves 3.
    assert r.swaps == 6 and r.as_many == 0 and r.p == 1 / 7
    assert_in_delta r.expected, 2 / 12, 1.0e-9
    assert r.text =~ "2 of 6 examples became right and 1 became wrong"

    assert [%{name: "a", improved: 1, worsened: 0, total: 2}, %{name: "b", worsened: 1}, _] =
             r.by_class

    # Numbers: minus the squared error, closer in every pair.
    errors =
      Nx.negate(
        Nx.tensor([[1, 5, 2], [2, 6, 2], [1, 4, 3], [3, 1, 2], [4, 2, 2], [5, 2, 2]], type: :f32)
      )

    n = WhatIf.changes(errors, 3, nil)
    assert n.kind == :number and n.improved == 1 and n.worsened == 1
    assert n.text =~ "1 of 3 examples got closer and 1 got further"

    # One pair: nothing to swap.
    one = WhatIf.changes(Nx.tensor([[1.4, 0.2], [0.2, 0.3]]), 1, Nx.tensor([0, 1]))
    assert one.improved == 1 and one.swaps == 0 and one.p == nil
    assert one.text =~ "One pair cannot tell"
    assert_raise ArgumentError, fn -> WhatIf.changes(scores, 2, labels) end
  end

  test "the seed reorders the batches at every epoch and folds the dropout keys" do
    data = Enum.map(1..8, &Nx.tensor(&1))
    order = fn stream -> Enum.map(stream, &Nx.to_number/1) end

    a = WhatIf.reorder(data, 1)
    first = order.(a)
    second = order.(a)
    assert Enum.sort(first) == Enum.to_list(1..8) and first != second

    # The same seed, the same orders, epoch after epoch: a treatment and its placebo.
    b = WhatIf.reorder(data, 1)
    assert order.(b) == first and order.(b) == second
    refute order.(WhatIf.reorder(data, 2)) == first

    ms =
      Axon.ModelState.new(%{
        "dropout_0" => %{"key" => Nx.Random.key(3)},
        "dense_0" => %{"kernel" => Nx.iota({2})}
      })

    ms = %{ms | state: %{"dropout_0" => ["key"]}}
    one = WhatIf.reseed(ms, 1)
    assert one.data["dense_0"] == ms.data["dense_0"]
    refute one.data["dropout_0"]["key"] == ms.data["dropout_0"]["key"]
    assert WhatIf.reseed(ms, 1).data == one.data
    refute WhatIf.reseed(ms, 2).data == one.data
  end
end

defmodule Tycho.Kino.WhatIfTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "the what-if widget asks, follows and shows the examples moved" do
    c = Tycho.WhatIfTest.fixtures()
    fork = Tycho.Fork.start(run: "kw", build: c.build, data: c.data)

    widget =
      Tycho.Kino.WhatIf.new(fork,
        changes: [[learning_rate: 0.002]],
        model: c.model,
        examples: {c.x, c.y1},
        classes: ~w(none one both),
        epochs: 1
      )

    payload = connect(widget)
    assert payload.changes == ["learning_rate=0.002"] and payload.experiments == []
    assert payload.defaults == %{epochs: 1, seeds: 3} and payload.examples
    assert %{name: "kw", status: "waiting"} = payload.base

    # Asked before the training starts: from the end of its first epoch.
    push_event(widget, "ask", %{"change" => 0, "epochs" => 1, "seeds" => 3})
    # A change the widget does not offer does nothing.
    push_event(widget, "ask", %{"change" => 5, "epochs" => 1, "seeds" => 3})
    Process.sleep(100)
    assert [%{id: 1, label: "learning_rate=0.002", epochs: 1}] = Tycho.Fork.experiments(fork)

    c.build.(%{})
    |> Tycho.Axon.attach(run: "kw")
    |> Axon.Loop.run(c.data, Axon.ModelState.empty(), epochs: 3)

    r = Tycho.WhatIf.await(fork, 1, 60_000)
    assert r.status == :done and r.epoch == 0

    assert_broadcast_event(
      widget,
      "update",
      %{experiments: [%{status: "done", examples: %{state: "done", n: 160}}]},
      5000
    )

    [e] = connect(widget).experiments
    assert e.verdict in ~w(helped hurt unclear) and length(e.pairs) == 3
    assert [lo, hi] = e.interval
    assert lo <= hi
    assert Enum.all?(e.pairs, &(is_number(&1.treatment) and is_number(&1.placebo)))

    # The training ended: continuing with the change is refused, quietly.
    push_event(widget, "continue", %{"id" => 1})
    Process.sleep(100)
    assert length(Tycho.Fork.branches(fork)) == 7

    Tycho.Fork.close(fork)
    assert_broadcast_event(widget, "update", %{alive: false, experiments: [_]}, 3000)
  end

  test "the options it refuses" do
    fork = Tycho.Fork.start(run: "kr", build: fn _ -> nil end, data: [])

    assert_raise ArgumentError, ~r/seeds:/, fn -> Tycho.Kino.WhatIf.new(fork, seeds: 1) end
    assert_raise ArgumentError, ~r/epochs:/, fn -> Tycho.Kino.WhatIf.new(fork, epochs: 0) end

    assert_raise ArgumentError, ~r/empty change/, fn ->
      Tycho.Kino.WhatIf.new(fork, changes: [[]])
    end

    assert_raise ArgumentError, ~r/needs model/, fn ->
      Tycho.Kino.WhatIf.new(fork, examples: {Nx.iota({2, 2}), Nx.iota({2})})
    end

    Tycho.Fork.close(fork)
  end
end
