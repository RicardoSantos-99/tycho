defmodule Tycho.VersusTest do
  use ExUnit.Case, async: true

  import Kino.Test

  alias Tycho.{Seeds, Slices, Versus}

  defp normal, do: :rand.normal()
  defp finding(v, id), do: Enum.find(v.findings, &(&1.id == id))

  # Games of `per` positions, each with its own luck: what one position says, the others of
  # its game repeat. `new` errs `gain` less, and `loss` more where the first column is high.
  defp games(seed, count, per, gain, loss \\ 0.0) do
    :rand.seed(:exsss, {seed, 4, 9})

    rows =
      for g <- 1..count, hard = normal(), luck = 0.4 * normal(), _ <- 1..per do
        [phase, _, _] = x = [:rand.uniform(), :rand.uniform(), :rand.uniform()]
        old = 2 + hard + 0.3 * normal()
        bad = if phase > 0.75, do: loss, else: 0.0
        {x, old, old - gain + bad + luck + 0.5 * normal(), g}
      end

    %{
      x: Nx.tensor(Enum.map(rows, &elem(&1, 0))),
      old: Enum.map(rows, &elem(&1, 1)),
      new: Enum.map(rows, &elem(&1, 2)),
      game: Enum.map(rows, &elem(&1, 3))
    }
  end

  describe "the difference" do
    test "is the second's error less the first's, with the interval of a paired t" do
      a = [3.0, 5, 2, 8, 4, 6, 7, 5]
      b = [2.0, 3, 2, 5, 4.5, 3, 4, 4]
      v = Versus.compare(old: a, new: b)

      diffs = Enum.zip_with(b, a, &(&1 - &2))
      mean = Enum.sum(diffs) / 8
      sd = :math.sqrt(Enum.sum(for(d <- diffs, do: (d - mean) ** 2)) / 7)
      half = Seeds.t_quantile(0.975, 7) * sd / :math.sqrt(8)

      assert v.names == ["old", "new"] and v.n == 8 and v.metric == "mean error"
      assert_in_delta v.diff, mean, 1.0e-9
      {low, high} = v.interval
      assert_in_delta low, mean - half, 1.0e-9
      assert_in_delta high, mean + half, 1.0e-9

      assert v.better == "new" and v.wins == %{rows: [1, 1, 6], groups: nil}
      assert [5.0, 3.4375] == v.errors

      assert [%{row: 4, errors: [4.0, 4.5], diff: 0.5}] = v.examples["old"]
      assert [%{row: 3}, %{row: 5}, %{row: 6}, %{row: 1} | _] = v.examples["new"]
      assert %{level: "good", title: "new does better than old"} = hd(v.findings)
      assert v.text =~ "new does better than old. Its mean error is 1.56 lower"

      # And no more than that: of these two, whatever trained them.
      assert %{id: "two_models", title: title} = Enum.at(v.findings, 1)
      assert title == "That is about these two models, not about how they were trained"
      assert v.text =~ "Trained again with another seed, either could win." and v.runs == nil

      # Ahead on the mean and not on the count: so it says.
      few =
        Versus.compare(
          a: List.duplicate(1, 80),
          b: for(i <- 1..80, do: if(i > 50, do: 0, else: 1.1))
        )

      assert few.better == "b" and few.wins.rows == [50, 0, 30]
      assert few.text =~ "It errs less on fewer examples (30 against 50), but by more."

      # The other way around, the same, mirrored.
      w = Versus.compare(new: b, old: a)
      assert w.diff == -v.diff and w.better == "new" and w.interval == {-high, -low}
      assert hd(w.findings).detail == hd(v.findings).detail
    end

    test "rows of the same group count as one" do
      g = games(1, 30, 20, 0.5)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game})

      # As many rows in each: the interval of the t over the games' means.
      means =
        Enum.zip_with(g.new, g.old, &(&1 - &2))
        |> Enum.chunk_every(20)
        |> Enum.map(&(Enum.sum(&1) / 20))

      mean = Enum.sum(means) / 30
      sd = :math.sqrt(Enum.sum(for(m <- means, do: (m - mean) ** 2)) / 29)
      {low, high} = v.interval
      assert_in_delta v.diff, mean, 1.0e-9
      assert_in_delta high - low, 2 * Seeds.t_quantile(0.975, 29) * sd / :math.sqrt(30), 1.0e-9
      assert v.group == %{name: "game", count: 30}
      assert Enum.sum(v.wins.groups) == 30

      # Told apart, the rows look like far more proof than they are, and that is said.
      alone = Versus.compare(old: g.old, new: g.new)
      {a, b} = alone.interval
      assert b - a < (high - low) / 2
      assert %{level: "warning", hint: "Say which rows" <> _} = finding(alone, "alike")
      refute finding(v, "alike")
    end

    test "groups with the same errors are even, whatever the runs that made them" do
      run = fn counts -> for r <- 1..5, do: Enum.map(counts, &if(r <= &1, do: 1, else: 0)) end
      # The same mistakes in 5 games, on other rows; and 8 games where the first has them all.
      a = List.duplicate([1, 1, 1, 0], 5) ++ List.duplicate([5, 5, 5, 5], 8)
      b = List.duplicate([0, 0, 0, 3], 5) ++ List.duplicate([0, 0, 0, 0], 8)
      game = for g <- 1..13, _ <- 1..4, do: g
      sides = [old: run.(Enum.concat(a)), new: run.(Enum.concat(b))]
      v = Versus.compare(sides, group: {"game", game})
      assert v.wins.groups == [0, 5, 8]
      assert v.text =~ "By game, it is ahead in 8 and behind in 0 (even in 5)."
    end

    test "too few groups for any number of runs to show a difference" do
      :rand.seed(:exsss, {1, 2, 3})

      side = fn p ->
        for _ <- 1..4, do: for(_ <- 1..400, do: if(:rand.uniform() < p, do: 1, else: 0))
      end

      game = for g <- 1..4, _ <- 1..100, do: g
      v = Versus.compare([old: side.(0.5), new: side.(0.2)], group: {"game", game})
      assert v.better == nil
      assert Enum.any?(v.findings, &(to_string(&1[:hint]) =~ "at least 6"))
      refute Enum.any?(v.findings, &(to_string(&1[:hint]) =~ "runs of each to show"))
    end

    test "rows next to each other that go together are told, by blocks of them" do
      # Twenty games of 200 positions in a row, where the game moves how much the second errs.
      # Next rows hardly look alike (a correlation of about 0.03), but 200 of them do: the
      # margin is about twice too narrow.
      :rand.seed(:exsss, {3, 1, 4})
      game = for g <- 0..19, _ <- 1..200, do: g
      shift = for _ <- 0..19, do: 0.25 * normal()
      a = for _ <- game, do: abs(normal())
      b = for g <- game, do: (1 + Enum.at(shift, g)) * abs(normal())
      v = Versus.compare(a: a, b: b)
      assert %{level: "warning", detail: detail} = finding(v, "alike")
      assert detail =~ ~r/varies [\d.]+ times as much from one block of \d+ rows/
      assert detail =~ ~r/the margins here are about [\d.]+ times too narrow/
      refute finding(Versus.compare([a: a, b: b], group: {"game", game}), "alike")

      # Independent rows sorted by class, where the class changes the difference: told without
      # by:, and not with the class given there.
      class = Enum.sort(for _ <- 1..3000, do: :rand.uniform(10) - 1)
      shift = for _ <- 0..9, do: 0.6 * normal()
      a = for _ <- class, do: abs(normal())
      b = for c <- class, do: (1 + Enum.at(shift, c)) * abs(normal())
      assert finding(Versus.compare(a: a, b: b), "alike")
      refute finding(Versus.compare([a: a, b: b], by: [{"class", class}]), "alike")

      # Independent rows, as they come: nothing to tell.
      for seed <- 1..5 do
        :rand.seed(:exsss, {seed, 5, 5})
        a = for _ <- 1..4000, do: abs(normal())
        b = for _ <- 1..4000, do: :math.exp(normal())
        refute finding(Versus.compare(a: a, b: b), "alike")
      end
    end

    test "a difference whose spread rests on a few rows is not a winner" do
      # 1000 transactions, two of them frauds: new errs a little less on all the others, and
      # more on the two. The mean is that of two frauds in a thousand, which another thousand
      # would not have.
      :rand.seed(:exsss, {2, 7, 1})

      old =
        for i <- 1..1000, do: if(i in [10, 500], do: 2.0, else: 0.002 + 0.001 * :rand.uniform())

      new =
        for {e, i} <- Enum.with_index(old, 1),
            do: if(i in [10, 500], do: e + 0.05 + 0.03 * i / 500, else: e - 0.0004)

      v = Versus.compare(old: old, new: new)
      {low, high} = v.interval
      assert high < 0 and low < high
      assert v.better == nil
      assert %{id: "unclear", detail: detail} = hd(v.findings)
      assert detail =~ "rests on about 2 of the 1000 examples"
      assert detail =~ "the interval does not hold"

      # Under 30 rows, the flips of the largest are exact: the rule is not needed.
      small =
        Versus.compare(old: Enum.take(old, 20), new: Enum.map(Enum.take(old, 20), &(&1 - 0.0004)))

      assert small.better == "new"
    end

    test "chance does not make a winner, and 95% intervals hold the truth" do
      runs = 400

      {won, held, won_alone} =
        Enum.reduce(1..runs, {0, 0, 0}, fn seed, {won, held, alone} ->
          g = games(seed, 20, 10, 0.0)
          v = Versus.compare([old: g.old, new: g.new], group: g.game)
          {low, high} = v.interval
          w = Versus.compare(old: g.old, new: g.new)

          {won + if(v.better, do: 1, else: 0), held + if(low <= 0 and high >= 0, do: 1, else: 0),
           alone + if(w.better, do: 1, else: 0)}
        end)

      # 5% of 400 is 20, with a standard deviation of 4.4.
      assert won in 7..35
      assert held in 365..393
      assert won_alone > 100
    end

    test "a few groups prove nothing, however far apart" do
      better = fn n -> Versus.compare(a: List.duplicate(1, n), b: List.duplicate(0, n)).better end
      assert better.(5) == nil
      assert better.(6) == "b"

      g = games(3, 4, 50, 3.0)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game}, x: g.x)
      assert {_, high} = v.interval
      assert high < 0 and v.better == nil
      assert finding(v, "unclear").detail =~ "by game, only 4 differ, too few to tell from chance"
      assert finding(v, "few").title == "Too few groups to say where"

      one = Versus.compare(a: [1], b: [0])
      assert one.interval == nil and one.better == nil and one.diff == -1
      assert finding(one, "unclear").detail =~ "on 1 example. One example proves nothing."
    end

    test "a handful of groups that hold the difference are not proof, nor one far-out row" do
      # 5 of 40 differ by as much, all for one side: 2 ways in 32 give that.
      v =
        Versus.compare(a: List.duplicate(1, 5) ++ List.duplicate(0, 35), b: List.duplicate(0, 40))

      assert v.better == nil
      v = Versus.compare(a: [1000 | List.duplicate(0, 99)], b: List.duplicate(0, 100))
      assert v.better == nil and v.wins.rows == [0, 99, 1]
    end

    test "not clear: how much more data it would take; the same: so it says" do
      g = games(5, 30, 10, 0.03)
      v = Versus.compare([old: g.old, new: g.new], group: {"game", g.game})
      assert v.better == nil
      assert %{id: "unclear", detail: detail, hint: hint} = hd(v.findings)
      assert detail =~ "Chance alone could do it: the 95% interval goes from"
      assert hint =~ "more data" or hint =~ "as much data to show, counted by game"
      # Nothing was said of either: nothing to keep from being read too far.
      refute finding(v, "two_models")

      v = Versus.compare([old: g.old, new: g.old], x: g.x)
      assert v.better == nil and v.diff == 0 and v.found == []
      assert [%{id: "same", title: "The two err the same"}] = v.findings
    end
  end

  describe "where" do
    test "each one does better: groups given and slices found" do
      g = games(7, 60, 40, 0.5, 1.0)

      v =
        Versus.compare([old: g.old, new: g.new],
          x: g.x,
          group: {"game", g.game},
          features: ~w(phase material tempo),
          by: [{:feature, "phase"}],
          metric: "regret"
        )

      assert v.better == "new"
      assert [%{name: "phase", groups: groups}] = v.groupings
      assert Enum.map(groups, & &1.better) == ["new", "new", "new", "old"]
      assert Enum.sum(Enum.map(groups, & &1.count)) == v.n

      for x <- groups, do: assert_in_delta(Enum.at(x.errors, 1) - hd(x.errors), x.diff, 1.0e-9)

      assert %{better: "old", towards: "old", text: "phase ≥ 0.7" <> _} =
               slice = Enum.find(v.found, &(&1.better == "old"))

      assert slice.count == length(slice.rows) and slice.diff > 0.2 and slice.units == 60
      assert Enum.any?(v.found, &(&1.better == "new"))

      assert %{level: "warning", title: "old does better where phase ≥ 0.7" <> _, detail: detail} =
               finding(v, "group_first")

      assert detail =~ "for old against"
      # The slice is the group: told once.
      refute finding(v, "slice_wins_first")
      assert finding(v, "slice_wins_second").title =~ "new is further ahead where"
    end

    test "judged on rows the search did not see" do
      g = games(7, 60, 40, 0.5, 1.0)
      o = [x: g.x, group: {"game", g.game}, features: ~w(phase material tempo), confirm: 0.5]
      v = Versus.compare([old: g.old, new: g.new], o)

      assert v.confirm == 1200
      slice = Enum.find(v.found, &(&1.better == "old"))
      assert %{held: true, better: "old", diff: diff, count: count, rows: rows} = slice.confirm
      assert diff > 0.2 and count == length(rows)
      assert MapSet.disjoint?(MapSet.new(rows), MapSet.new(slice.rows))
      assert finding(v, "slice_wins_first").detail =~ "on the rows kept to check"
    end

    test "an advantage that is the same everywhere is not a slice" do
      for {name, gen, opts} <- [
            # Right and wrong: 12% of the rows go to one, 2% to the other.
            {"classes",
             fn _ ->
               for _ <- 1..400 do
                 case :rand.uniform() do
                   u when u < 0.12 -> {1, 0}
                   u when u < 0.14 -> {0, 1}
                   u when u < 0.3 -> {1, 1}
                   _ -> {0, 0}
                 end
               end
             end, []},
            {"games",
             fn seed ->
               g = games(seed, 40, 10, 0.4)
               Enum.zip(g.old, g.new)
             end, [group: Enum.map(0..399, &div(&1, 10))]}
          ] do
        found =
          Enum.count(1..150, fn seed ->
            :rand.seed(:exsss, {seed, 8, 8})
            {a, b} = seed |> gen.() |> Enum.unzip()
            x = Nx.tensor(for _ <- 1..400, do: [:rand.uniform(), normal(), Enum.random(0..3)])
            v = Versus.compare([old: a, new: b], [x: x] ++ opts)
            assert v.better in ["new", nil]
            v.found != []
          end)

        assert found <= 14, "#{name}: something found in #{found} of 150"
      end
    end

    test "labels need no x; features and functions of a row do" do
      half = {"half", for(i <- 1..200, do: if(i > 100, do: "late", else: "early"))}
      a = for i <- 1..200, do: rem(i, 3)
      b = for i <- 1..200, do: if(i > 100, do: 0, else: 2.5)
      v = Versus.compare([a: a, b: b], by: [half])

      assert [%{name: "half", groups: [%{label: "early", better: "a"}, %{better: "b"}]}] =
               v.groupings

      for opts <- [[by: [feature: 0]], [by: [{"f", &hd/1}]], [group: &hd/1], [features: ["a"]]] do
        assert_raise ArgumentError, ~r/need x:/, fn -> Versus.compare([a: a, b: b], opts) end
      end
    end
  end

  # `count` runs of a training on `rows` examples: what is hard for all, what each seed does
  # (`seed`: how far apart the runs are) and what each does example by example.
  defp trainings(key, count, rows, opts) do
    :rand.seed(:exsss, {key, 3, 8})
    hard = for _ <- 1..rows, do: 3 + normal()
    shared = for _ <- 1..count, do: normal()
    spread = Keyword.get(opts, :seed, 0.1)
    by_row = Keyword.get(opts, :by_row, 0.5)
    alike = Keyword.get(opts, :alike, 0.0)

    for gain <- [0.0, Keyword.get(opts, :gain, 0.0)] do
      for s <- shared do
        luck = spread * (alike * s + :math.sqrt(1 - alike ** 2) * normal())
        for h <- hard, do: h - gain + luck + by_row * normal()
      end
    end
  end

  describe "several runs of each" do
    test "the interval counts the rows and the seeds" do
      [old, new] = trainings(1, 4, 50, gain: 0.3)
      v = Versus.compare([old: old, new: new], paired: true)

      # By hand: the mean difference of each seed, and of each row over the seeds.
      each = Enum.zip_with(old, new, fn a, b -> Enum.zip_with(b, a, &(&1 - &2)) end)
      avg = &(Enum.sum(&1) / length(&1))
      var = fn l -> Enum.sum(for(e <- l, do: (e - avg.(l)) ** 2)) / (length(l) - 1) end
      seeds = Enum.map(each, avg)
      rows = Enum.zip_with(each, avg)
      mean = avg.(seeds)

      # What each seed does example by example, which both means hold.
      cells =
        for {run, m} <- Enum.zip(each, seeds), do: var.(Enum.zip_with(run, rows, &(&1 - &2 - m)))

      both = Enum.sum(for(_ <- [1], c <- cells, do: c)) / 50 / (4 * 3)
      t = &Seeds.t_quantile(0.975, &1)

      half =
        :math.sqrt(t.(49) ** 2 * max(0.0, var.(rows) / 50 - both) + t.(3) ** 2 * var.(seeds) / 4)

      alone = t.(49) * :math.sqrt(var.(rows) / 50)

      assert_in_delta v.diff, mean, 1.0e-9
      {low, high} = v.interval
      assert_in_delta high - low, 2 * max(half, alone), 1.0e-9
      assert %{paired: true, counts: [4, 4], diffs: diffs, interval: {a, b}} = v.runs
      for {d, s} <- Enum.zip(diffs, seeds), do: assert_in_delta(d, s, 1.0e-9)
      assert_in_delta b - a, 2 * alone, 1.0e-9
      assert Enum.sum(v.runs.wins) == 4
      assert [[_, _, _, _], [_, _, _, _]] = v.runs.errors

      # The rows as if only one model of each had been compared: the mean of its runs.
      one = Versus.compare(old: Enum.zip_with(old, avg), new: Enum.zip_with(new, avg))
      assert_in_delta one.diff, v.diff, 1.0e-9
      assert one.runs == nil and one.wins == v.wins
    end

    test "what two models prove of themselves, their trainings may not" do
      {two, three, paired} =
        Enum.reduce(1..200, {0, 0, 0}, fn key, {two, three, paired} ->
          [a, b] = trainings(key, 3, 400, seed: 0.15, by_row: 0.4)
          one = Versus.compare(a: hd(a), b: hd(b)).better
          many = Versus.compare(a: a, b: b)
          seeds = Versus.compare([a: a, b: b], paired: true)
          if many.better, do: assert(many.runs.better == many.better)
          count = fn n, better -> n + if(better, do: 1, else: 0) end
          {count.(two, one), count.(three, many.better), count.(paired, seeds.better)}
        end)

      # The same training on both sides: 5% of 200 is 10, with a standard deviation of 3.
      assert two > 120
      assert three <= 20
      assert paired <= 20
    end

    test "a real difference is still found, and a shared seed helps" do
      found = fn opts ->
        Enum.count(1..60, fn key ->
          [a, b] = trainings(key, 5, 300, seed: 0.3, alike: 0.95, gain: 0.25)
          Versus.compare([a: a, b: b], opts).better == "b"
        end)
      end

      assert found.(paired: true) > 45
      assert found.([]) < 30
    end

    test "sure of these runs and not of others: so it says, and how many would do" do
      # One seed of three goes the other way, as in the case this came from.
      [old, _] = trainings(5, 3, 500, seed: 0.0, by_row: 0.05)
      new = for {run, d} <- Enum.zip(old, [-0.12, -0.06, 0.04]), do: Enum.map(run, &(&1 + d))
      v = Versus.compare([old: old, new: new], paired: true, metric: "regret")

      assert v.better == nil and v.runs.better == "new" and v.runs.wins == [1, 0, 2]

      assert %{id: "seeds", level: "info", title: title, detail: detail, hint: hint} =
               hd(v.findings)

      assert title == "new does better in these runs, but another seed could change it"
      assert detail =~ "on 500 examples, the mean of 3 runs of each"
      assert detail =~ "Seed by seed, new is ahead in 2 of 3: the regret of new goes from 0.12"

      assert detail =~
               "to 0.04 higher. Counting the luck of the seeds, the 95% interval goes from"

      assert hint =~ ~r/it takes about \d+ runs of each to show/
      refute finding(v, "two_models")

      # As many as it says are enough, if the seeds go on like that.
      [_, n] = Regex.run(~r/about (\d+) runs/, hint)
      more = fn runs -> runs |> Stream.cycle() |> Enum.take(String.to_integer(n)) end
      assert Versus.compare([old: more.(old), new: more.(new)], paired: true).better == "new"
    end

    test "two runs are too few, one is none" do
      [old, new] = trainings(2, 2, 200, seed: 0.0, gain: 1.0)
      v = Versus.compare(old: old, new: new)
      assert {_, high} = v.interval
      assert high < 0 and v.better == nil and v.runs.better == "new"
      assert hd(v.findings).detail =~ "Two runs are too few to tell a way of training"
      assert hd(v.findings).hint =~ "about 3 runs of each"

      for {runs, message} <- [{[hd(old)], ~r/^new: one run says nothing about the luck/}],
          do: assert_raise(ArgumentError, message, fn -> Versus.compare(old: old, new: runs) end)

      assert_raise ArgumentError, ~r/^new: there are no runs/, fn ->
        Versus.models([old: {1, 2}, new: []], Nx.iota({4, 2}), Nx.iota({4}))
      end
    end

    test "one model as it is, against the runs of a training" do
      [[old | _], new] = trainings(4, 5, 300, gain: 0.5)
      v = Versus.compare(old: old, new: new)
      assert v.better == "new" and v.runs.counts == [false, 5] and v.runs.diffs == nil
      assert [[_], [_, _, _, _, _]] = v.runs.errors
      assert Enum.sum(v.runs.wins) == 5
      assert v.text =~ "with old as it is and new the mean of 5 runs. The runs of new go from"
      refute finding(v, "two_models")

      # Sure of these runs only: in whose runs, and how many of them it takes.
      [[old | _], far] = trainings(8, 3, 300, seed: 0.0, by_row: 0.05)
      far = for {run, d} <- Enum.zip(far, [0.2, 0.0, 0.1]), do: Enum.map(run, &(&1 + d))
      v = Versus.compare(new: far, old: old)
      assert v.runs.better == "old" and v.better == nil
      assert hd(v.findings).title =~ "old does better than these runs of new, but another seed"
      assert hd(v.findings).hint =~ ~r/about \d+ runs of new to show/

      [a, b] = trainings(4, 5, 300, gain: 0.5)
      v = Versus.compare(old: a, new: Enum.take(b, 3))
      assert v.runs.counts == [5, 3] and Enum.sum(v.runs.wins) == 15
      assert v.text =~ "the mean of 5 runs of old and 3 of new. The runs of old go from"
    end

    test "where: of these runs, unless the seeds prove it too" do
      # Each `new` is bad in its own half: true of each run, not of the training.
      [old, new] = trainings(6, 4, 800, seed: 0.02, by_row: 0.2)
      x = Nx.tensor(for i <- 0..799, do: [rem(i, 2), rem(div(i, 2), 2)])

      bent = fn runs, pushes ->
        for {run, push} <- Enum.zip(runs, pushes) do
          for {e, i} <- Enum.with_index(run), do: e + if(rem(i, 2) == 0, do: push, else: -push)
        end
      end

      o = [x: x, features: ~w(side other), by: [{:feature, "side"}], paired: true]
      luck = Versus.compare([old: old, new: bent.(new, [0.9, -0.3, 0.5, -0.1])], o)
      assert luck.runs.better == nil

      assert [%{groups: [%{better: nil, runs: %{better: "old", wins: [2, 0, 2]}}, other]}] =
               luck.groupings

      assert other.better == nil and other.runs.better == "new"

      assert %{level: "info", title: "In these runs, old does better where side = 0", detail: d} =
               finding(luck, "these_group_first")

      assert d =~ "There, old is ahead in 2 of 4 seeds."
      refute finding(luck, "group_first")
      assert luck.found != [] and Enum.all?(luck.found, &(&1.better == nil))
      # Told once: the slices found are those groups.
      refute Enum.any?(luck.findings, &String.contains?(&1.id, "slice"))

      real = Versus.compare([old: old, new: bent.(new, [0.5, 0.52, 0.48, 0.5])], o)
      assert [%{groups: [%{better: "old"}, %{better: "new"}]}] = real.groupings
      assert finding(real, "group_first").title == "old does better where side = 0"
      assert finding(real, "group_first").detail =~ "There, old is ahead in all 4 seeds."
      refute finding(real, "these_group_first")
    end

    test "rows kept aside do not check a seed" do
      # The luck of these runs is in both halves of the rows.
      [old, new] = trainings(6, 3, 1200, seed: 0.02, by_row: 0.2)
      x = Nx.tensor(for i <- 0..1199, do: [rem(i, 2), rem(div(i, 2), 3)])

      new =
        for {run, push} <- Enum.zip(new, [0.9, 0.1, 0.3]),
            do: for({e, i} <- Enum.with_index(run), do: e + if(rem(i, 2) == 1, do: push, else: 0))

      v = Versus.compare([old: old, new: new], x: x, features: ~w(side other), confirm: 0.5)
      slice = Enum.find(v.found, &(&1.text == "side"))
      assert %{held: true, better: nil, runs: %{better: "old"}} = slice.confirm
      assert slice.better == nil

      assert %{title: "In these runs, old is further ahead where side", detail: detail} =
               finding(v, "these_slice_wins_first")

      assert detail =~ "There, old is ahead in all 9 pairs of runs. That is on the rows kept"
    end

    test "the rows of a game count as one here too" do
      ids = for i <- 0..599, do: div(i, 20)

      won =
        Enum.count(1..150, fn key ->
          [a, b] = trainings(key, 3, 600, seed: 0.05, by_row: 0.1)
          # What each training does in a game, the same in all its runs.
          :rand.seed(:exsss, {key, 1, 1})
          game = for _ <- 0..29, do: 0.4 * normal()
          b = for run <- b, do: Enum.zip_with(run, ids, &(&1 + Enum.at(game, &2)))
          Versus.compare([a: a, b: b], group: ids).better != nil
        end)

      assert won <= 15
    end

    test "mistakes are told" do
      raises = fn message, fun -> assert_raise ArgumentError, message, fun end
      a = [[1, 2], [2, 3]]

      raises.(~r/needs as many runs of each, got: 2 of a and 3 of b/, fn ->
        Versus.compare([a: a, b: a ++ [[0, 1]]], paired: true)
      end)

      raises.(~r/needs several runs of each, got one model of each$/, fn ->
        Versus.compare([a: [1, 2], b: [2, 1]], paired: true)
      end)

      raises.(~r/needs several runs of each, got one model of a$/, fn ->
        Versus.compare([a: [1, 2], b: a], paired: true)
      end)

      # Squares of errors past 1e100 overflow, under 1e-100 vanish: said, not a crash.
      for e <- [1.0e200, 1.0e-160],
          do:
            raises.(~r/between 1.0e-100 and 1.0e100. Multiply them all by a power of ten/, fn ->
              Versus.compare(a: [e, 2 * e, 3 * e], b: [e, e, e])
            end)

      raises.(~r/paired: must be true or false, got: 3/, fn ->
        Versus.compare([a: a, b: a], paired: 3)
      end)

      raises.(~r/one number per row of x \(2\), got: 1/, fn ->
        Versus.compare(a: a, b: [[1, 2], [1]])
      end)

      raises.(~r/one number per row of x \(2\), got: 2/, fn -> Versus.compare(a: [1, 2], b: 2) end)

      raises.(~r/b, run 2: expected \{model, params\}, got: 7/, fn ->
        Versus.models([a: {1, 2}, b: [{1, 2}, 7]], Nx.iota({4, 2}), Nx.iota({4}))
      end)

      # Runs as good on the rows, but summed in another order, are even: 0.1 + 0.2 + 0.3 is
      # not 0.3 + 0.2 + 0.1 to the last bit.
      even =
        Versus.compare(
          [a: List.duplicate([0.1, 0.2, 0.3], 3), b: List.duplicate([0.3, 0.2, 0.1], 3)],
          paired: true
        )

      assert even.runs.wins == [0, 3, 0] and even.runs.diffs == [0.0, 0.0, 0.0]

      apart =
        Versus.compare(
          a: List.duplicate([0.1, 0.2, 0.3], 3),
          b: List.duplicate([0.3, 0.2, 0.1], 3)
        )

      assert apart.runs.wins == [0, 9, 0]

      # Tensors, of one column too, and the same runs on both sides.
      t = for r <- a, do: r |> Nx.tensor() |> Nx.new_axis(1)
      assert %{better: nil, diff: diff, findings: [%{id: "same"}]} = Versus.compare(a: t, b: a)
      assert diff == 0
    end
  end

  describe "models/4" do
    setup do
      :rand.seed(:exsss, {2, 2, 2})
      rows = for _ <- 1..1200, do: [normal(), normal()]
      x = Nx.tensor(rows)
      y = Nx.tensor(for [a, b] <- rows, do: if(a + b > 0, do: 1, else: 0))
      model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, name: "out") |> Axon.softmax()

      params = fn w ->
        %{
          "out" => %{
            "kernel" => Nx.tensor([[-1.0, 1.0], [-w, w]]),
            "bias" => Nx.tensor([0.0, 0.0])
          }
        }
      end

      %{x: x, y: y, model: model, params: params}
    end

    test "the errors of each, as Tycho.Slices measures them", c do
      pair = [old: {c.model, c.params.(0.3)}, new: {c.model, c.params.(0.9)}]
      v = Versus.models(pair, c.x, c.y, features: ~w(a b), classes: ~w(no yes))

      # What Axon.Loop.run/4 returns, given as it is.
      whole = fn {model, params} ->
        {model, %Axon.Loop.State{step_state: %{model_state: params}}}
      end

      states = for {name, one} <- pair, do: {name, whole.(one)}
      assert Versus.models(states, c.x, c.y, classes: ~w(no yes)).errors == v.errors

      assert v.metric == "error rate" and v.rate and v.better == "new"
      assert [%{name: "class", groups: [%{label: "no"}, %{label: "yes"}]}] = v.groupings
      assert v.text =~ "points lower"

      for {name, i} <- [old: 0, new: 1] do
        {model, params} = pair[name]
        probs = Axon.predict(model, Axon.ModelState.new(params), c.x)
        assert_in_delta Slices.find(probs, c.y, c.x, []).error, Enum.at(v.errors, i), 1.0e-9
      end

      # The rows only one of them gets right.
      [only_old, even, only_new] = v.wins.rows
      assert only_old + even + only_new == 1200
      assert_in_delta (only_old - only_new) / 1200, v.diff, 1.0e-9
      assert length(v.examples["new"]) == min(20, only_new)
    end

    test "the group of a class is told once, named or not", c do
      # The bias of one favors class 0 and that of the other class 1.
      lean = fn by -> put_in(c.params.(1.0), ["out", "bias"], Nx.tensor([by, -by])) end
      pair = [old: {c.model, lean.(0.5)}, new: {c.model, lean.(-0.5)}]

      for classes <- [nil, ~w(no yes)] do
        opts = if classes, do: [classes: classes], else: []
        v = Versus.models(pair, c.x, c.y, opts)

        [zero, one] =
          if classes, do: ["class = no", "class = yes"], else: ["class = 0", "class = 1"]

        assert [%{groups: [%{text: ^zero, better: "old"}, %{text: ^one, better: "new"}]}] =
                 v.groupings

        for text <- [zero, one],
            do: assert(length(String.split(v.text, "where #{text}.")) == 2, v.text)
      end
    end

    test "several runs of each, the same as comparing their errors", c do
      old = for w <- [0.25, 0.3, 0.35], do: {c.model, c.params.(w)}
      new = for w <- [0.8, 0.9, 0.85], do: {c.model, c.params.(w)}
      v = Versus.models([old: old, new: new], c.x, c.y, paired: true, features: ~w(a b))
      assert v.better == "new" and v.rate and v.runs.counts == [3, 3] and v.runs.wins == [0, 0, 3]

      errors =
        for side <- [old, new] do
          for {model, params} <- side do
            probs = Axon.predict(model, Axon.ModelState.new(params), c.x)
            Slices.errors(:classification, probs, Nx.to_flat_list(c.y))
          end
        end

      [a, b] = errors
      w = Versus.compare([old: a, new: b], x: c.x, features: ~w(a b), paired: true)
      assert w.rate and w.metric == "error rate"
      assert_in_delta w.diff, v.diff, 1.0e-9
      assert w.interval == v.interval and w.runs == v.runs
    end

    test "two kinds of model, a function and an error of one's own", c do
      f = fn params, x ->
        Nx.sigmoid(Nx.multiply(params.w, Nx.sum(x, axes: [1], keep_axes: true)))
      end

      v =
        Versus.models(
          [{"axon", {c.model, c.params.(0.2)}}, {"sum", {f, %{w: Nx.tensor(4.0)}}}],
          c.x,
          c.y,
          by: [{:feature, 0}],
          error: fn p, t ->
            # The two classes' shares, or the second's alone.
            p = p |> List.wrap() |> List.last()
            -:math.log(max(if(t == 1, do: p, else: 1 - p), 1.0e-9))
          end,
          metric: "log loss",
          limit: 3
        )

      assert v.better == "sum" and v.metric == "log loss" and not v.rate
      assert length(v.examples["sum"]) == 3
    end

    test "a prediction that is not a number is told", c do
      f = fn params, x -> Nx.log(Nx.multiply(params.w, x[[.., 0..0]])) end
      y = c.x[[.., 0..0]]
      pair = [a: {f, %{w: 1.0}}, b: {f, %{w: 2.0}}]

      assert_raise ArgumentError, ~r/^a has no error on \d+ of the 1200 rows/, fn ->
        Versus.models(pair, c.x, y)
      end
    end
  end

  test "mistakes are told" do
    raises = fn message, fun -> assert_raise ArgumentError, message, fun end

    raises.(~r/expects two names with their errors/, fn -> Versus.compare(a: [1]) end)
    raises.(~r/expects two names with their errors/, fn -> Versus.compare(%{a: [1], b: [2]}) end)
    raises.(~r/need different names/, fn -> Versus.compare([{"a", [1]}, {:a, [2]}]) end)
    raises.(~r/one number per row of x \(2\)/, fn -> Versus.compare(a: [1, 2], b: [1]) end)
    raises.(~r/finite numbers, got: nil/, fn -> Versus.compare(a: [1, 2], b: [1, nil]) end)
    raises.(~r/there are no errors/, fn -> Versus.compare(a: [], b: []) end)
    raises.(~r/limit: must be a count/, fn -> Versus.compare([a: [1], b: [2]], limit: -1) end)
    raises.(~r/unknown option/i, fn -> Versus.compare([a: [1], b: [2]], error: 1) end)

    x = Nx.iota({4, 2})
    raises.(~r/per row of x \(4\)/, fn -> Versus.compare([a: [1, 2], b: [1, 2]], x: x) end)

    raises.(~r/a: expected \{model, params\}/, fn ->
      Versus.models([a: 1, b: 2], x, Nx.iota({4}))
    end)
  end

  describe "the widget" do
    setup :configure_livebook_bridge

    test "draws a result: a line for all, for each group and for each slice" do
      g = games(7, 60, 40, 0.5, 1.0)
      o = [x: g.x, group: {"game", g.game}, features: ~w(phase material tempo)]
      v = Versus.compare([old: g.old, new: g.new], [by: [{:feature, 0}], confirm: 0.5] ++ o)
      data = connect(Tycho.Kino.Versus.new(v))

      assert data.names == ["old", "new"] and data.n == 2400 and data.findings == v.findings
      assert [%{title: nil, rows: [all]}, %{title: "by phase", rows: rows}, found] = data.sections
      assert all.diff == v.diff and all.interval == Tuple.to_list(v.interval) and all.units == 60
      assert length(rows) == 4
      assert found.title == "slices found, on the 1200 rows kept to check"
      assert Enum.map(found.rows, & &1.diff) == Enum.map(v.found, & &1.confirm.diff)
      assert Enum.all?(found.rows, &is_boolean(&1.held))
      # It goes to the browser, and into a report, as JSON.
      page = %{id: "v", title: "v", module: Tycho.Kino.Versus, payload: data}
      assert Tycho.Report.page("v", nil, [page]) =~ "slices found, on the 1200 rows"

      plain = connect(Tycho.Kino.Versus.new(Versus.compare(a: [1, 2], b: [1, 2])))
      assert [%{rows: [%{diff: zero}]}] = plain.sections
      assert zero == 0
    end

    test "draws each run, and the interval of these runs" do
      [old, new] = trainings(5, 3, 60, gain: 0.3)

      v =
        Versus.compare([old: old, new: new],
          paired: true,
          by: [{"half", for(i <- 0..59, do: div(i, 30))}]
        )

      data = connect(Tycho.Kino.Versus.new(v))
      assert data.runs == %{paired: true, counts: [3, 3], wins: v.runs.wins}
      assert [%{rows: [all]}, %{rows: [half, _]}] = data.sections
      assert all.dots == Enum.map(v.runs.diffs, &[&1, nil])
      assert all.these == Tuple.to_list(v.runs.interval) and length(half.dots) == 3

      # Apart: each run against the mean of the other side, with whose it is.
      v = Versus.compare(old: old, new: new)
      assert [%{rows: [all]}] = connect(Tycho.Kino.Versus.new(v)).sections
      assert Enum.map(all.dots, &List.last/1) == [0, 0, 0, 1, 1, 1]
      mean = all.dots |> Enum.drop(3) |> Enum.map(&hd/1) |> Enum.sum() |> Kernel./(3)
      assert_in_delta mean, v.diff, 1.0e-9

      # A model as it is has no dot of its own.
      v = Versus.compare(old: hd(old), new: new)
      assert [%{rows: [all]}] = connect(Tycho.Kino.Versus.new(v)).sections
      assert Enum.map(all.dots, &List.last/1) == [1, 1, 1]

      page = %{id: "v", title: "v", module: Tycho.Kino.Versus, payload: data}
      assert Tycho.Report.page("v", nil, [page]) =~ "\"paired\":true"
    end

    test "only a result" do
      assert_raise ArgumentError, ~r/expects a result of Tycho.Versus/, fn ->
        Tycho.Kino.Versus.new(%{})
      end
    end
  end

  test "a small number does not read as 0" do
    # 1 in 400 wrong against 1.5 in 400: rates with an end of the interval near 0.
    a = for i <- 0..399, do: if(i < 60, do: 1, else: 0)
    b = for i <- 0..399, do: if(i < 49 or i in 60..61, do: 1, else: 0)
    v = Versus.compare([a: a, b: b], metric: "error rate")
    {low, high} = v.interval
    text = Enum.map_join(v.findings, " ", & &1.detail)
    assert low < 0 and high < 0
    refute text =~ " 0.0 "

    # With another seed, chance alone makes a slice in 1 of 36.
    :rand.seed(:exsss, {2, 1, 1})
    wide = for _ <- 1..200, do: for(_ <- 1..205, do: :rand.uniform())
    names = for c <- 1..205, do: "c#{c}"
    e = for i <- 0..199, do: rem(i, 7) / 7
    v = Versus.compare([a: e, b: Enum.map(e, &(1 - &1))], x: Nx.tensor(wide), features: names)
    assert finding(v, "even").detail =~ "(one at a time: with over 200 columns, not in pairs)"
  end
end
