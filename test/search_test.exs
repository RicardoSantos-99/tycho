defmodule Tycho.SearchTest do
  # Not async: searches listen to the global telemetry event.
  use ExUnit.Case, async: false

  alias Tycho.Search

  @space %{
    lr: {:log, 1.0e-4, 1.0e-1},
    units: {:log_int, 4, 64},
    dropout: {:float, 0.0, 0.5},
    layers: {:int, 1, 3},
    optimizer: [:adam, :sgd],
    epochs: 10
  }

  describe "sample/4" do
    for sampler <- [:random, :latin, :halton] do
      test "#{sampler}: every value in range, the same each time" do
        configs = Search.sample(@space, 40, unquote(sampler), 3)
        assert configs == Search.sample(@space, 40, unquote(sampler), 3)
        assert configs != Search.sample(@space, 40, unquote(sampler), 4)
        assert length(configs) == 40

        for c <- configs do
          assert c.lr >= 1.0e-4 and c.lr <= 1.0e-1
          assert is_integer(c.units) and c.units in 4..64
          assert c.dropout >= 0.0 and c.dropout <= 0.5
          assert c.layers in 1..3
          assert c.optimizer in [:adam, :sgd]
          assert c.epochs == 10
        end
      end
    end

    test "log scales spread over the decades" do
      lrs = Search.sample(%{lr: {:log, 1.0e-4, 1.0}}, 400, :random, 1) |> Enum.map(& &1.lr)
      below = Enum.count(lrs, &(&1 < 1.0e-2))
      # Half the decades are below 1e-2, so about half of the samples.
      assert below in 160..240
    end

    test "latin hypercube uses each slice of each range once" do
      configs = Search.sample(%{a: {:float, 0.0, 1.0}, b: {:float, 0.0, 1.0}}, 10, :latin, 7)

      for key <- [:a, :b] do
        slices = configs |> Enum.map(&floor(Map.fetch!(&1, key) * 10)) |> Enum.sort()
        assert slices == Enum.to_list(0..9)
      end
    end

    test "halton: each slice of a prime once, and the dimensions of large primes apart" do
      space = Map.new(1..8, &{:"p#{&1}", {:float, 0.0, 1.0}})

      for seed <- 0..9 do
        configs = Search.sample(space, 10, :halton, seed)

        # p1 to p4 take the primes 2, 3, 5 and 7: their first p points, one per slice.
        for {key, p} <- [p1: 2, p2: 3, p3: 5, p4: 7] do
          slices = configs |> Enum.take(p) |> Enum.map(&floor(Map.fetch!(&1, key) * p))
          assert Enum.sort(slices) == Enum.to_list(0..(p - 1))
        end

        # Unscrambled, 13, 17 and 19 would rise together over 10 points, under half of
        # the range for 19.
        orders =
          for key <- [:p6, :p7, :p8], do: configs |> Enum.map(&Map.fetch!(&1, key)) |> ranks()

        assert length(Enum.uniq(orders)) == 3
      end

      tops =
        for seed <- 0..9,
            do: Search.sample(space, 10, :halton, seed) |> Enum.map(& &1.p8) |> Enum.max()

      assert Enum.count(tops, &(&1 > 0.6)) >= 8
    end

    test "invalid ranges and samplers are refused" do
      assert_raise ArgumentError, ~r/invalid range/, fn ->
        Search.sample(%{lr: {:log, 0.0, 1.0}}, 2)
      end

      assert_raise ArgumentError, ~r/invalid range/, fn ->
        Search.sample(%{x: {:float, 0, :inf}}, 2)
      end

      assert_raise ArgumentError, ~r/sampler/, fn -> Search.sample(%{x: [1, 2]}, 2, :grid) end
      assert_raise ArgumentError, ~r/no choices for :x/, fn -> Search.sample(%{x: []}, 2) end
      assert Search.sample(%{x: {:fixed, []}}, 2) == [%{x: []}, %{x: []}]

      assert_raise ArgumentError, ~r/given twice: a/, fn ->
        Search.sample([a: {:float, 0, 1}, a: [:x, :y]], 2)
      end
    end
  end

  test "run: trials that return their value, the best and the importance" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}, noise: {:float, 0.0, 1.0}, kind: [:a, :b]},
        fn config, _run -> config.x * 10 end,
        trials: 12,
        sampler: :latin,
        max_concurrency: 3
      )

    assert length(result.trials) == 12
    assert Enum.all?(result.trials, &(&1.status == :completed))
    assert result.best.value == Enum.min(Enum.map(result.trials, & &1.value))
    assert result.mode == :min
    assert result.importance["x"] == 1.0
    assert result.importance["noise"] < 0.9
    assert Map.has_key?(result.importance, "kind")

    rows = Search.rows(result)
    assert hd(rows)["trial"] == result.best.trial
    assert hd(rows)["kind"] in ["a", "b"]
    assert Enum.map(rows, & &1["value"]) == Enum.sort(Enum.map(rows, & &1["value"]))
  end

  test "run: the metric comes from the epoch events of the trial's run" do
    result =
      Search.run(
        %{start: {:float, 1.0, 2.0}},
        fn config, run ->
          for epoch <- 0..3 do
            Tycho.emit(
              %{"loss" => 9.0, "validation_loss" => config.start - epoch * 0.1},
              %{type: :epoch, run: run, epoch: epoch}
            )
          end

          :trained
        end,
        trials: 3
      )

    for t <- result.trials do
      assert t.epochs == 4
      assert_in_delta t.value, t.config.start - 0.3, 1.0e-9
      assert length(t.history) == 4
    end
  end

  test "run: maximizes metrics where higher is better" do
    result =
      Search.run(
        %{a: {:float, 0.0, 1.0}},
        fn config, run ->
          Tycho.emit(%{"accuracy" => config.a}, %{type: :epoch, run: run, epoch: 0})
        end,
        trials: 5,
        metric: "accuracy"
      )

    assert result.mode == :max
    assert result.best.value == Enum.max(Enum.map(result.trials, & &1.value))
  end

  test "run: a trial that raises is failed, and the search goes on" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}},
        fn config, _run -> if config.x > 0.5, do: raise("too big"), else: config.x end,
        trials: 8,
        sampler: :latin
      )

    failed = Enum.filter(result.trials, &(&1.status == :failed))
    assert length(failed) == 4
    assert Enum.all?(failed, &(&1.error == "too big" and &1.value == nil))
    assert result.best.status == :completed
  end

  test "run: a training that only checks Tycho.Control is stopped, and not in the next search" do
    # No Axon, no :start event: the names of the trials ("trial 4") are the same in both.
    train = fn config, run ->
      Enum.reduce_while(0..9, nil, fn epoch, _ ->
        Tycho.emit(%{"loss" => config.level}, %{type: :epoch, run: run, epoch: epoch})
        if Tycho.Control.check(run) == :stop, do: {:halt, nil}, else: {:cont, nil}
      end)
    end

    space = %{level: {:float, 0.0, 1.0}}
    first = Search.run(space, train, trials: 10, sampler: :latin, prune: :median)
    pruned = for t <- first.trials, t.status == :pruned, do: t
    assert pruned != [] and Enum.all?(pruned, &(&1.epochs < 10))

    second = Search.run(space, train, trials: 10, sampler: :latin, seed: 1)
    assert Enum.all?(second.trials, &(&1.status == :completed and &1.epochs == 10))
  end

  test "run: the median rule stops the trials that are worse than the others" do
    # Each trial reports a loss that stays at its level, and checks for a stop request
    # each epoch, as Tycho.Axon does.
    result =
      Search.run(
        %{level: {:float, 0.0, 1.0}},
        fn config, run ->
          Tycho.emit(%{}, %{type: :start, run: run, epochs: 20})

          Enum.reduce_while(0..19, nil, fn epoch, _ ->
            Tycho.emit(%{"loss" => config.level}, %{type: :epoch, run: run, epoch: epoch})
            if Tycho.Control.status(run) == :stop, do: {:halt, nil}, else: {:cont, nil}
          end)
        end,
        trials: 10,
        sampler: :latin,
        prune: :median
      )

    pruned = Enum.filter(result.trials, &(&1.status == :pruned))
    completed = Enum.filter(result.trials, &(&1.status == :completed))

    # One trial at a time: from the 4th on, a trial stops (at the warmup, a quarter of its
    # epochs) when its level is above the median of the trials before it.
    levels = Enum.map(result.trials, & &1.config.level)

    expected =
      for i <- 3..9//1,
          level = Enum.at(levels, i),
          level > median(Enum.take(levels, i)),
          do: i + 1

    assert Enum.map(pruned, & &1.trial) == expected
    assert expected != []
    assert Enum.all?(pruned, &(&1.epochs == 5))
    # Only trials worse than an earlier median get stopped: the best one never is.
    assert result.best.status == :completed
    assert Enum.min_by(result.trials, & &1.config.level) in completed
    # Pruned trials still count for the importance.
    assert result.importance["level"] == 1.0
  end

  test "importance: best in the middle of its range, and nothing for what does nothing" do
    space = %{lr: {:log, 1.0e-4, 1.0}, five: [1, 2, 3, 4, 5], flag: {:int, 0, 1}}

    of = fn n, value ->
      for seed <- 1..40 do
        trials =
          for config <- Search.sample(space, n, :random, seed),
              do: %{config: config, value: value.(config), status: :completed}

        Search.importance(trials, space, :min)
      end
    end

    # A rank correlation is about 0 here: too low is as bad as too high.
    middle = of.(20, fn c -> abs(:math.log10(c.lr) + 2) end)
    assert median(Enum.map(middle, & &1["lr"])) > 0.9

    # A fifth of the trials each: the choice alone "explains" much of 8 random ranks.
    :rand.seed(:exsss, {1, 2, 3})
    nothing = of.(8, fn _ -> :rand.uniform() end)
    for name <- ~w(lr five flag), do: assert(median(Enum.map(nothing, & &1[name])) < 0.2)

    # Each trial with its own choice leaves nothing to judge by.
    trials =
      for {five, i} <- Enum.with_index([1, 2, 3, 4, 5]),
          do: %{config: %{lr: 0.1, five: five, flag: 0}, value: i, status: :completed}

    assert Search.importance(trials, space, :min) == %{"lr" => 0.0, "five" => 0.0, "flag" => 0.0}
  end

  test "run: validated every few epochs, the validation loss of the epochs that report it" do
    # x decides the validation loss, y the training loss, which is far lower.
    space = %{x: {:float, 0.0, 1.0}, y: {:float, 0.0, 1.0}}

    train = fn every ->
      fn config, run ->
        Tycho.emit(%{}, %{type: :start, run: run, epochs: 10})

        Enum.reduce_while(0..9, nil, fn epoch, _ ->
          m = %{"loss" => 0.01 * (1 + config.y)}

          m =
            if rem(epoch + 1, every) == 0,
              do: Map.put(m, "validation_loss", 1 + config.x + 1 / (epoch + 1)),
              else: m

          Tycho.emit(m, %{type: :epoch, run: run, epoch: epoch})
          if Tycho.Control.check(run) == :stop, do: {:halt, nil}, else: {:cont, nil}
        end)
      end
    end

    for every <- [2, 10] do
      result = Search.run(space, train.(every), trials: 12, sampler: :latin)
      best = Enum.min_by(result.trials, & &1.config.x)
      assert result.best.trial == best.trial
      assert_in_delta result.best.value, 1 + best.config.x + 0.1, 1.0e-9
      assert length(result.best.history) == div(10, every) and result.best.epochs == 10
      assert result.importance["x"] > 0.9 and result.importance["y"] < 0.5
      assert result.beyond_chance == ["x"]
    end

    # An epoch without a validation loss is not one that failed: no trial stops for it.
    result = Search.run(space, train.(5), trials: 12, prune: :median, prune_warmup: 0.0)
    assert Enum.all?(result.trials, &(&1.status == :completed or &1.epochs >= 5))
    assert Enum.any?(result.trials, &(&1.status == :pruned))
  end

  test "run: a trial without a validation loss, among trials with one, fails" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}},
        fn config, run ->
          m =
            if config.x < 0.5,
              do: %{"loss" => 0.0},
              else: %{"loss" => 0.0, "validation_loss" => config.x}

          Tycho.emit(m, %{type: :epoch, run: run, epoch: 0})
        end,
        trials: 6,
        sampler: :latin
      )

    {without, with} = Enum.split_with(result.trials, &(&1.config.x < 0.5))
    assert Enum.all?(without, &(&1.status == :failed and &1.error =~ "no validation_loss"))
    assert Enum.all?(with, &(&1.status == :completed))
    assert result.best.config.x >= 0.5
  end

  test "run: a training that diverged is failed, never the best, and the worst for importance" do
    result =
      Search.run(
        %{x: {:float, 0.0, 1.0}},
        fn config, run ->
          # High x: the lowest loss of all, then NaN.
          losses = if config.x > 0.7, do: [0.5, 0.01, :nan], else: [0.5, 0.4, 0.3 + config.x / 10]

          for {loss, epoch} <- Enum.with_index(losses),
              do: Tycho.emit(%{"loss" => loss}, %{type: :epoch, run: run, epoch: epoch})
        end,
        trials: 10,
        sampler: :latin
      )

    diverged = Enum.filter(result.trials, &(&1.config.x > 0.7))
    assert diverged != []

    for t <- diverged do
      assert t.status == :failed and t.diverged and t.value == 0.01
      assert t.error == "diverged: loss was not a number from epoch 3 of 3 (0.01 before)"
      assert t.history == [0.5, 0.01, nil]
    end

    assert result.best.config.x < 0.1
    # The higher x, the worse: up to 0.7 by the loss, beyond by diverging.
    assert result.importance["x"] > 0.9
  end

  test "run: a trial that measured nothing says why" do
    space = %{x: {:float, 0.0, 1.0}}

    nothing = Search.run(space, fn _, _ -> :trained end, trials: 2)

    assert Enum.all?(nothing.trials, fn t ->
             t.status == :failed and
               t.error =~ ~s(no epochs under its run name "#{t.run}", and it returned :trained) and
               t.error =~ "run: run in Tycho.Axon.attach/2"
           end)

    elsewhere =
      Search.run(
        space,
        fn c, _ -> Tycho.emit(%{"loss" => c.x}, %{type: :epoch, run: "mine", epoch: 0}) end,
        trials: 2
      )

    assert Enum.all?(elsewhere.trials, &(&1.status == :failed and &1.error =~ "no epochs under"))

    missing =
      Search.run(
        space,
        fn c, run -> Tycho.emit(%{"loss" => c.x}, %{type: :epoch, run: run, epoch: 0}) end,
        trials: 2,
        metric: "accuracy"
      )

    assert Enum.all?(missing.trials, fn t ->
             t.error ==
               ~s[no "accuracy" in its epochs (they had "loss"): give metric: one of those]
           end)

    assert nothing.best == nil and missing.best == nil
  end

  test "run: two searches at once, without an id, hear only their own trials" do
    train = fn offset ->
      fn config, run ->
        Process.sleep(5)
        Tycho.emit(%{"loss" => offset + config.x}, %{type: :epoch, run: run, epoch: 0})
      end
    end

    # Ten times: they start together, and each must see the other.
    for _ <- 1..10 do
      other = Task.async(fn -> Search.run(%{x: {:float, 0.0, 1.0}}, train.(100), trials: 4) end)
      mine = Search.run(%{x: {:float, 0.0, 1.0}}, train.(0), trials: 4)
      other = Task.await(other)

      assert Enum.all?(mine.trials, &(&1.epochs == 1 and &1.value < 100))
      assert Enum.all?(other.trials, &(&1.epochs == 1 and &1.value >= 100))
    end
  end

  test "run: two searches at once under one id are refused, and the id is free after" do
    parent = self()

    slow = fn _config, run ->
      send(parent, {:trial, self()})
      receive do: (:go -> :ok)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: run, epoch: 0})
    end

    first = Task.async(fn -> Search.run(%{x: {:float, 0.0, 1.0}}, slow, trials: 1, id: "s") end)
    assert_receive {:trial, pid}

    assert_raise ArgumentError, ~r/id: "s" is the id of a search running now/, fn ->
      Search.run(%{x: {:float, 0.0, 1.0}}, fn _, _ -> 1 end, trials: 1, id: "s")
    end

    send(pid, :go)
    assert %{trials: [%{value: 1.0}]} = Task.await(first)

    assert %{trials: [_]} =
             Search.run(%{x: {:float, 0.0, 1.0}}, fn _, _ -> 1 end, trials: 1, id: "s")
  end

  test "run: options out of their range are refused" do
    one = fn _, _ -> 1 end

    for n <- [0, -1, 2.5, nil] do
      assert_raise ArgumentError, ~r/trials must be a positive integer/, fn ->
        Search.run(%{x: {:float, 0, 1}}, one, trials: n)
      end
    end

    assert_raise ArgumentError, ~r/prune_warmup must be a share/, fn ->
      Search.run(%{x: {:float, 0, 1}}, one, prune: :median, prune_warmup: 2)
    end
  end

  test "rows: a hyperparameter named like a column keeps its own" do
    result =
      Search.run(%{value: {:float, 0.0, 1.0}, status: [:a]}, fn c, _ -> c.value end, trials: 3)

    for row <- Search.rows(result) do
      assert row["value"] == row["hyperparameter value"]
      assert row["status"] == "completed" and row["hyperparameter status"] == "a"
    end
  end

  test "beyond_chance: what does nothing does not stand out, and -0.0 ties with 0.0" do
    space = %{lr: {:log, 1.0e-4, 1.0}, five: [1, 2, 3, 4, 5], flag: {:int, 0, 1}}
    :rand.seed(:exsss, {4, 5, 6})

    standing =
      for seed <- 1..100 do
        trials =
          for config <- Search.sample(space, 10, :random, seed),
              do: %{config: config, value: :rand.uniform(), status: :completed}

        Search.beyond_chance(trials, space, :min)
      end

    # At 5% for the three together: about 5 searches in 100.
    assert Enum.count(standing, &(&1 != [])) <= 12

    trials =
      for {x, v} <- Enum.zip(1..8, [0.0, -0.0, 0.0, -0.0, 1.0, 1.0, 2.0, 3.0]),
          do: %{config: %{a: x}, value: v, status: :completed}

    # Four trials tied at 0: the first four have the same rank.
    tied =
      for {x, v} <- Enum.zip(1..8, [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0]),
          do: %{config: %{a: x}, value: v, status: :completed}

    assert Search.importance(trials, %{a: {:int, 1, 8}}, :min) ==
             Search.importance(tied, %{a: {:int, 1, 8}}, :min)

    assert Search.importance(trials, %{a: {:int, 1, 8}}, :max) ==
             Search.importance(tied, %{a: {:int, 1, 8}}, :max)
  end

  defp ranks(values) do
    sorted = Enum.sort(values)
    Enum.map(values, fn v -> Enum.find_index(sorted, &(&1 == v)) end)
  end

  defp median(values) do
    sorted = Enum.sort(values)
    n = length(sorted)

    if rem(n, 2) == 1,
      do: Enum.at(sorted, div(n, 2)),
      else: (Enum.at(sorted, div(n, 2) - 1) + Enum.at(sorted, div(n, 2))) / 2
  end
end

defmodule Tycho.Kino.SearchTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "follows a search: the space, the trials as they run, the best" do
    widget = Tycho.Kino.Search.new(id: :search_widget_test)
    data = connect(widget)
    assert data.trials == [] and data.total == 0

    task =
      Task.async(fn ->
        Tycho.Search.run(
          %{lr: {:log, 1.0e-3, 1.0}, act: [:relu, :tanh]},
          fn config, run ->
            for epoch <- 0..2 do
              Tycho.emit(%{"loss" => config.lr * (3 - epoch)}, %{
                type: :epoch,
                run: run,
                epoch: epoch
              })
            end
          end,
          trials: 6,
          id: "s"
        )
      end)

    assert_broadcast_event(widget, "reset", %{total: 6, space: space, mode: :min}, 2000)
    assert Enum.map(space, & &1.name) == ["act", "lr"]
    assert Enum.find(space, &(&1.name == "act")).choices == ["relu", "tanh"]

    result = Task.await(task)
    best = result.best.run

    assert_broadcast_event(widget, "update", %{done: true, best: ^best, label: "loss"}, 2000)

    # A client that connects now gets the whole search.
    data = connect(widget)
    assert length(data.trials) == 6
    trial = Enum.find(data.trials, &(&1.run == best))
    assert trial.status == "completed" and trial.epochs == 3 and length(trial.history) == 3
    assert trial.config["act"] in ["relu", "tanh"]
    assert map_size(data.importance) == 2
    assert is_list(data.beyond_chance)

    Tycho.stop(:search_widget_test)
  end

  test "validated every other epoch: the curves have the validation loss of those epochs" do
    widget = Tycho.Kino.Search.new(id: :search_widget_sparse)
    connect(widget)

    result =
      Tycho.Search.run(
        %{x: {:float, 0.0, 1.0}},
        fn config, run ->
          for epoch <- 0..3 do
            m = %{"loss" => 0.001}

            m =
              if rem(epoch, 2) == 1, do: Map.put(m, "validation_loss", config.x + epoch), else: m

            Tycho.emit(m, %{type: :epoch, run: run, epoch: epoch})
          end
        end,
        trials: 6,
        id: "sparse"
      )

    best = result.best.run

    assert_broadcast_event(
      widget,
      "update",
      %{done: true, best: ^best, label: "validation_loss"},
      2000
    )

    data = connect(widget)

    for t <- data.trials do
      x = t.config["x"]
      assert t.epochs == 4
      assert t.history == [Float.round(x + 1, 5), Float.round(x + 3, 5)]
      assert_in_delta t.value, x + 1, 1.0e-9
    end

    Tycho.stop(:search_widget_sparse)
  end
end
