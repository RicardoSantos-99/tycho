defmodule Tycho.RegressionTest do
  use ExUnit.Case, async: false

  alias Tycho.Regression

  test "metrics" do
    m = Regression.metrics([1.0, 2.0, 4.0], [1.0, 3.0, 3.0])
    assert m.n == 3
    assert_in_delta m.mse, 2 / 3, 1.0e-9
    assert_in_delta m.rmse, :math.sqrt(2 / 3), 1.0e-9
    assert_in_delta m.mae, 2 / 3, 1.0e-9
    assert_in_delta m.bias, 0.0, 1.0e-9
    assert m.max_error == 1.0
    # Variance of the targets: 8/9 per row, 8/3 in all; squared error 2.
    assert_in_delta m.r2, 1 - 2 / (8 / 3), 1.0e-9

    assert Regression.metrics([:nan, 1.0], [1.0, 1.0]).rmse == nil
    assert Regression.metrics([1.0, 1.0], [2.0, 2.0]).r2 == nil
  end

  test "the worst examples and those whose error grew" do
    targets = [0.0, 1.0, 2.0, 3.0]
    indices = [10, 20, 30, 40]

    # Row 20 is fit at epoch 1, then drifts away; row 40 is never fit.
    epochs = [
      [0.5, 0.0, 2.0, 0.0],
      [0.1, 1.0, 2.0, 0.5],
      [0.0, 2.5, 2.0, 1.0]
    ]

    observations =
      epochs
      |> Enum.with_index()
      |> Enum.map(fn {p, e} -> p |> Regression.observe(targets) |> Map.put(:epoch, e) end)

    result = Regression.analyze(observations, targets, indices)
    assert result.epochs == [0, 1, 2]
    assert [%{epoch: 0}, %{epoch: 1}, %{epoch: 2, rmse: _}] = result.metrics
    assert result.worst |> Enum.take(2) == [40, 20]
    assert result.growing == [20] and result.growing_count == 1

    e = Enum.find(result.examples, &(&1.index == 20))
    assert e.best_error == 0.0 and e.best_epoch == 1 and e.growth == 1.5
    assert e.residual == 1.5 and e.history == [0.0, 1.0, 2.5]
    assert [%{"index" => 40} | _] = Regression.rows(result)
  end

  test "an example right by chance at the start has not grown" do
    targets = [0.0, 1.0, 2.0, 3.0, 4.0]

    # At first it says the average, 2, for all: right for row 2. Then it learns, and is off by
    # 0.5 for row 2 alone, at its best from there on.
    epochs = [[2.0, 2.0, 2.0, 2.0, 2.0] | List.duplicate([0.0, 1.0, 2.5, 3.0, 4.0], 4)]

    observations =
      epochs
      |> Enum.with_index()
      |> Enum.map(fn {p, e} -> p |> Regression.observe(targets) |> Map.put(:epoch, e) end)

    result = Regression.analyze(observations, targets, Enum.to_list(0..4))
    assert result.growing == [] and result.growing_count == 0
    e = Enum.find(result.examples, &(&1.index == 2))
    assert e.best_error == 0.0 and e.best_epoch == 0 and e.growth == 0.0 and e.grown_from == 0.5
  end

  test "a target that inverse: makes infinite says why" do
    y = Nx.tensor([1.0, 500.0])
    assert Regression.targets!(y) == [1.0, 500.0]

    assert_raise ArgumentError, ~r/after inverse:/, fn ->
      Regression.targets!(y, inverse: &Nx.exp/1)
    end
  end

  describe "findings" do
    # A target with two features, spread 0 to 100, and noise of 5 around it.
    defp points(n) do
      :rand.seed(:exsss, {1, 2, 3})

      for _ <- 1..n do
        {p, flag} = {:rand.uniform() * 100, if(:rand.uniform() < 0.4, do: 1.0, else: 0.0)}
        %{p: p, flag: flag, other: :rand.normal(), noise: 5 * :rand.normal()}
      end
    end

    # The findings when the model says `says` and the target is `is`.
    defp found(points, says, is, opts \\ []) do
      x = Nx.tensor(for d <- points, do: [d.flag, d.other])
      opts = Keyword.put_new(opts, :features, ["member", "other"])
      Regression.find(Enum.map(points, says), Enum.map(points, is), x, opts).findings
    end

    defp ids(findings), do: Enum.map(findings, & &1.id)
    defp get(findings, id), do: Enum.find(findings, &(&1.id == id))
    defp mean(list), do: Enum.sum(list) / length(list)

    test "nothing stands out in predictions that only miss the noise" do
      assert [%{id: "sound", level: "good", detail: detail}] =
               found(points(1000), & &1.p, &(&1.p + &1.noise))

      assert detail =~ "or by feature"

      # What was not looked for is not called fine.
      assert [%{id: "sound", level: "info", title: "Too few examples" <> _, detail: detail}] =
               Regression.find([1.0, 2.1, 2.9, 4.0], [1.1, 2.0, 3.0, 3.9]).findings

      assert detail =~ "on 4 examples"
    end

    test "too much or too little on average" do
      f = found(points(500), &(&1.p - 8), &(&1.p + &1.noise))
      assert ["bias"] = ids(f)
      assert hd(f).title == "It says too little on average"
      assert hd(f).hint =~ "split by time"

      # 1 of 20 in a short training is no bias: not more than chance.
      refute "bias" in (points(40) |> found(&(&1.p + 1), &(&1.p + &1.noise)) |> ids())
    end

    test "a log turned back: the model is centered, the inverse is not" do
      # The model says the mean of the log exactly; the target has a long tail around it.
      f =
        found(points(2000), fn d -> d.p / 30 end, fn d -> d.p / 30 + d.noise / 5 end,
          inverse: &Nx.exp/1
        )

      assert %{title: "It says too little on average", hint: hint} = get(f, "bias")
      assert hint =~ "Before inverse: it is about centered"
      # exp(1/2): what the mean of a log-normal is over its median.
      [factor] = Regex.run(~r/predictions by ([\d.]+)/, hint, capture: :all_but_first)
      assert_in_delta String.to_float(factor), :math.exp(0.5), 0.2
    end

    test "holds back, goes too far, bends" do
      is = &(&1.p + &1.noise)
      assert %{level: "warning"} = f = points(500) |> found(&(50 + 0.6 * (&1.p - 50)), is) |> hd()
      assert f.id == "holds_back" and f.title =~ "the high ones too low, the low ones too high"
      assert [%{id: "goes_too_far"}] = found(points(500), &(50 + 1.4 * (&1.p - 50)), is)

      # Right for the low ones, short for the high ones: not "the low ones too high".
      f = found(points(500), &(&1.p * 0.7), is)
      assert get(f, "holds_back").title == "The more it says, the more it is short"

      f = found(points(500), &(&1.p + 0), &(&1.p + 0.02 * (&1.p - 50) ** 2 - 16 + &1.noise))
      assert %{detail: detail} = get(f, "bends")
      assert detail =~ ~r/too little where the prediction < .* or the prediction ≥/
    end

    test "errors that follow a feature" do
      is = &(&1.p + 8 * &1.flag + &1.noise)

      assert %{level: "warning"} =
               f = points(1000) |> found(&(&1.p + 3), is) |> get("feature_pattern")

      assert f.title == "The errors follow member" and f.feature == "member"
      assert f.detail =~ ~r/too little where member = 1, and .* too much where member = 0/

      # Too little in every part: where it is more so, and not "too little where member < ".
      # And of a model that knows nothing, no larger network.
      far = &(&1.p + 100 + 10 * &1.other + &1.noise)
      f = points(1000) |> found(& &1.p, far) |> get("feature_pattern")
      assert f.title == "The errors follow other"

      assert f.detail =~
               ~r/^It says \d+(\.\d+)? too little on average: [\d.]+ (more than that|less) where .*other (<|≥) -?\d/

      refute f.hint =~ "larger network"
      assert f.hint =~ "See first why it does no better than the average."

      # Columns without a name are called as in the widget.
      x = Nx.tensor(for d <- points(1000), do: [d.other, d.flag])
      [says, y] = for f <- [& &1.p, is], do: Enum.map(points(1000), f)

      assert Regression.find(says, y, x).findings |> get("feature_pattern") |> Map.get(:feature) ==
               "x2"

      # Without x, only what the prediction tells.
      assert Regression.find(says, y).findings |> get("feature_pattern") == nil
    end

    test "errors that follow a category are told by its name" do
      # The third season is said 8 too low, and 5 rows each are of two rare ones.
      points = points(1000) |> Enum.with_index()
      season = fn i -> if i < 990, do: rem(i, 4), else: 4 + rem(i, 2) end
      x = Nx.tensor(for {p, i} <- points, do: [p.other, season.(i)])
      y = for {p, i} <- points, do: p.p + p.noise + if(season.(i) == 2, do: 8, else: 0)
      names = ~w(winter spring summer autumn dry wet)
      opts = [features: ~w(other season), categories: %{"season" => names}]

      f = Regression.find(Enum.map(points, fn {p, _} -> p.p end), y, x, opts).findings
      f = get(f, "feature_pattern")
      assert f.title == "The errors follow season" and f.feature == "season"
      assert f.detail =~ ~r/7\.\d+ too little where season = summer\. Knowing season/

      y = for {p, i} <- points, do: p.p + p.noise + if(season.(i) in [0, 2], do: 8, else: 0)
      f = Regression.find(Enum.map(points, fn {p, _} -> p.p + 4 end), y, x, opts).findings
      detail = get(f, "feature_pattern").detail
      assert detail =~ "season = summer or season = winter"
      assert detail =~ "season = autumn or season = spring or season is one of the rarest"
    end

    test "two patterns at once are both told with the errors as they are" do
      data = points(2000)
      is = &(&1.p - 0.2 * (&1.p - 50) + 14 * &1.flag + &1.noise)
      f = found(data, & &1.p, is)
      assert "feature_pattern" in ids(f)
      assert %{detail: detail} = get(f, "goes_too_far")

      # What it says the target is where the prediction is in its highest tenth.
      top = data |> Enum.sort_by(&(-&1.p)) |> Enum.take(200)
      [_, told] = Regex.run(~r/it says the most, .* the target is ([\d.]+); where/, detail)
      assert_in_delta String.to_float(told), mean(Enum.map(top, is)), 0.1
    end

    test "a funnel, a few that hold the error, less than nothing" do
      f = found(points(1000), & &1.p, &(&1.p * (1 + &1.noise / 20)))
      assert [%{id: "funnel", level: "info"}] = f

      data = points(1000)
      far = &if(&1 == Enum.at(data, 17), do: 900.0, else: &1.p + &1.noise)
      f = found(data, & &1.p, far)
      assert %{detail: detail} = get(f, "few_hold_it")
      assert detail =~ "10 of 1000" and detail =~ "row 17" and detail =~ "the target is 900"

      f = found(data, &(&1.p - 4), &abs(&1.p + &1.noise / 5 - 4))
      assert get(f, "below_zero").title == "It says less than 0, and no target is"
    end

    test "an error that leans to no side and is much larger in one place" do
      :rand.seed(:exsss, {7, 8, 9})
      speed = for _ <- 1..1500, do: 30 * :rand.uniform()
      is = for _ <- speed, do: 5 * :rand.normal()

      says =
        Enum.zip_with(speed, is, &(&2 + :rand.normal() * if(&1 < 6, do: 3, else: 0.4)))

      x = Nx.tensor(Enum.map(speed, &[&1, :rand.normal()]), type: :f32)
      f = Regression.find(says, is, x, features: ["speed", "noise"]).findings
      assert %{level: "info", detail: detail, feature: "speed"} = get(f, "larger_where")
      assert detail =~ ~r/where speed < [56]\.?\d*/
      refute get(f, "sound")

      # The same size everywhere: nothing of the kind, and it says how far that goes.
      even = Enum.map(is, &(&1 + :rand.normal()))
      f = Regression.find(even, is, x, features: ["speed", "noise"]).findings
      assert [%{id: "sound", level: "good", detail: detail}] = f
      assert detail =~ "nor a part of them where the error is 2.5 times that of the others"

      # A log turned back makes the large ones larger, and it is even in the log.
      log = Enum.map(speed, &(&1 / 6))
      off = Enum.map(log, &(&1 + :rand.normal() / 5))
      f = Regression.find(off, log, x, inverse: &Nx.exp/1).findings
      refute get(f, "larger_where")
    end

    test "errors without a pattern are not good news when little is explained" do
      :rand.seed(:exsss, {1, 1, 1})
      says = for _ <- 1..1000, do: :rand.normal()
      is = Enum.map(says, &(&1 + 2.5 * :rand.normal()))
      assert [%{id: "sound", level: "info"} = f] = Regression.find(says, is).findings
      assert f.title == "It explains little of the target, and no pattern was found in its errors"
      assert f.detail =~ "Always saying the average has a RMSE of"
    end

    test "an inverse of all the outputs says which it is given" do
      y = Nx.iota({60, 2}, type: :f32)
      inverse = &Nx.add(&1, Nx.tensor([1.0, 2.0]))

      assert_raise ArgumentError, ~r/the 60 values of one output.*mean\[0\]/s, fn ->
        Regression.find(y, y, nil, output: 0, inverse: inverse)
      end
    end

    test "a feature that is one value in most rows is looked at too" do
      # A holiday in 7 of 100 rows, an amount of rain that is 0 in the others, and a flag that
      # few rows do not have.
      for {on, off, said} <- [
            {fn _ -> 1.0 end, 0.0, "where x2 = 1"},
            {fn i -> 1.0 + i end, 0.0, "where x2 ≥ "},
            {fn _ -> 0.0 end, 1.0, "where x2 = 0"}
          ] do
        :rand.seed(:exsss, {4, 5, 6})
        says = for _ <- 1..1000, do: 10 * :rand.normal()
        flag = for i <- 0..999, do: if(rem(i, 14) == 0, do: on.(i), else: off)

        is =
          Enum.zip_with(says, flag, &(&1 + :rand.normal() + if(&2 == off, do: 0, else: 3)))

        t = &Nx.tensor(&1, type: :f32)
        x = t.(Enum.map(flag, &[:rand.normal(), &1]))
        f = get(Tycho.Regression.find(t.(says), t.(is), x).findings, "feature_pattern")
        assert f.title == "The errors follow x2"
        assert f.detail =~ said
      end
    end

    test "an average that is off by less than a finding is told" do
      f = points(5000) |> found(&(&1.p - 0.25), &(&1.p + &1.noise))
      assert %{level: "good", detail: detail} = get(f, "sound")
      refute detail =~ "neither too high"
      assert detail =~ ~r/its mean is 0\.3\d* too low/
    end

    test "targets cut at a value" do
      cut = &min(&1.p + &1.noise, 80.0)
      f = points(1000) |> found(& &1.p, cut) |> get("at_the_cap")
      # There it says more than the cap, not less: nothing the cap hides.
      assert f == nil

      # A model that holds back to fit the rest, as a network trained on them does.
      f = points(1000) |> found(&min(&1.p, 65), cut) |> get("at_the_cap")
      assert f.title == "Much of the error is where the target is 80, its largest value"

      assert f.detail =~
               ~r/\d+ of 1000 examples are at exactly 80, and have \d+% of the squared error/

      assert f.hint =~ "leave them out"

      f =
        points(1000)
        |> found(&max(&1.p, 30), &max(&1.p + &1.noise - 15, 0.0))
        |> get("at_the_cap")

      assert f.title =~ "the target is 0, its smallest value" and f.hint =~ "A mass at zero"
    end

    test "no better than the average; predictions that are not numbers" do
      assert [%{id: "no_better"} = f | _] = found(points(500), fn _ -> 50 end, &(&1.p + &1.noise))
      assert f.title == "It says about the same for every example"
      f = found(points(500), &(50 + 40 * &1.other), &(&1.p + &1.noise))
      assert get(f, "no_better").title == "Worse than always saying the average"

      # A scale from best to worst in the targets here, and from worst to best in training.
      f = points(500) |> found(& &1.p, &(100 - &1.p + &1.noise)) |> get("no_better")
      assert f.level == "warning"
      assert f.title == "It goes the other way: where it says more, the target is less"
      assert f.detail =~ ~r/have a correlation of -0\.9\d\.$/ and f.hint =~ "a minus sign"

      assert [%{id: "not_finite", level: "critical", detail: "1 of 2 are" <> _}] =
               Regression.find(Nx.tensor([:nan, 1.0]), [1.0, 2.0]).findings
    end

    test "of several outputs, which one is told, and how the others do" do
      n = 400
      {p, key} = Nx.Random.normal(Nx.Random.key(1), 0.0, 1.0, shape: {n, 3})
      {e, _} = Nx.Random.normal(key, 0.0, 1.0, shape: {n, 3})
      y = Nx.add(p, Nx.multiply(e, Nx.tensor([0.3, 0.6, 0.9])))

      result = Regression.find(p, y)
      [%{r2_by_output: r2}] = result.metrics

      for j <- 0..2 do
        alone = Regression.find(p[[.., j]], y[[.., j]])
        assert_in_delta Enum.at(r2, j), hd(alone.metrics).r2, 1.0e-9
        refute Map.has_key?(hd(alone.metrics), :r2_by_output)
        refute Enum.any?(alone.findings, &(&1.id == "one_output" or &1.title =~ "Output"))
      end

      one = Enum.find(result.findings, &(&1.id == "one_output"))
      assert one.level == "info"
      assert one.title == "This is one of 3 outputs"
      assert one.detail =~ "of output 0, the first"
      assert one.detail =~ ~r/The best is output 0 .* the worst output 2/
      assert Enum.all?(result.findings -- [one], &String.starts_with?(&1.title, "Output 0: "))

      # Asked for: nothing to warn of, and still named.
      asked = Regression.find(p, y, nil, output: 2)
      assert hd(asked.metrics).r2 == Enum.at(r2, 2)
      refute Enum.any?(asked.findings, &(&1.id == "one_output"))
      assert Enum.all?(asked.findings, &String.starts_with?(&1.title, "Output 2: "))

      # The first is fine, and another is no use.
      lost = Nx.concatenate([p[[.., 0..1]], Nx.reverse(p[[.., 2..2]], axes: [0])], axis: 1)
      warned = Regression.find(lost, y).findings |> hd()
      assert %{id: "one_output", level: "warning"} = warned
      assert warned.title == "1 of the 3 outputs is hardly better than always saying the average"

      # Each in its own units, by an inverse that is of the rows.
      base = Nx.iota({n}, type: :f32)
      moved = Regression.find(p, y, nil, inverse: &Nx.add(&1, base))
      [m] = moved.metrics
      own = Regression.metrics(list(Nx.add(p[[.., 1]], base)), list(Nx.add(y[[.., 1]], base)))
      assert_in_delta Enum.at(m.r2_by_output, 1), own.r2, 1.0e-9

      # Another output without a number does not stop it.
      hole = Nx.put_slice(y, [0, 2], Nx.tensor([[:nan]], type: :f32))
      assert %{metrics: [%{r2_by_output: [a, b, nil]}]} = Regression.find(p, hole)
      assert is_number(a) and is_number(b)
    end

    defp list(t), do: Nx.to_flat_list(t)

    test "few rows do not tell whether it beats the average, and many tell that it hardly does" do
      # The best there is to say: it explains 4% of the variance.
      {says, is} = {&(50 + 2 * &1.other), &(50 + 2 * &1.other + 2 * &1.noise)}

      assert %{level: "info", title: title} = points(120) |> found(says, is) |> get("no_better")
      assert title == "Too few examples to tell if it beats the average"

      assert %{level: "info", title: title} = points(9000) |> found(says, is) |> get("no_better")
      assert title == "Little better than always saying the average"
    end

    test "one absurd value does not make a good model say the same to all, nor a part worse" do
      points = points(1000)
      is = Enum.map(points, &(&1.p + &1.noise))
      says = Enum.map(points, & &1.p)
      x = Nx.tensor(for d <- points, do: [d.other, d.flag])
      wrong = &List.replace_at(&1, 7, 1.0e7)

      for {says, is} <- [{says, wrong.(is)}, {wrong.(says), is}] do
        found = Regression.find(says, is, x).findings
        f = get(found, "no_better")
        assert f.title == "A few examples make it no better than always saying the average"
        assert f.detail =~ "without them its R² is 0.9" and not (f.detail =~ "by chance")
        assert f.hint =~ "Without those few it beats the average"
        assert get(found, "few_hold_it").detail =~ "The worst is row 7"
        refute get(found, "larger_where")
      end

      # One that does say the same to all, with an absurd target too.
      f = Regression.find(Enum.map(says, &(50 + &1 / 1000)), wrong.(is), x).findings
      assert get(f, "no_better").title == "It says about the same for every example"
    end

    test "a target that never varies is told, and no pattern is read in the errors" do
      assert [f] = found(points(200), & &1.p, fn _ -> 4 end)
      assert f.title == "The target is the same in every example"
      assert f.detail =~ "It is 4 in all 200."
    end

    test "nearly all below 0 is not told to be cut at 0" do
      f = found(points(200), &(-20 - &1.p), &(20 + &1.p)) |> get("below_zero")
      assert f.hint =~ "no matter of cutting"
    end

    test "a good model in another unit, or off by a constant, is told to look at that" do
      is = &(&1.p + &1.noise)
      f = found(points(500), &(&1.p + 100), is)
      assert get(f, "no_better").title == "Worse than always saying the average"
      assert get(f, "no_better").hint =~ "without that, its R² would be 0.9"
      assert get(f, "bias").hint =~ "both are in the same unit"

      f = found(points(500), &(&1.p + 6), is)
      refute get(f, "bias").hint =~ "same unit"
    end

    test "no better than the average because of a few examples says so" do
      # Right but for 1% of the targets, written 10 times larger.
      points = points(2000)
      typo = fn d -> if d.other > 2.33, do: 10, else: 1 end

      f =
        points
        |> found(&(1000 + &1.p), &((1000 + &1.p + &1.noise) * typo.(&1)))
        |> get("no_better")

      assert f.level == "warning"

      assert f.detail =~
               ~r/ \d+ examples have \d+% of its squared error: without them its R² is 0\.9/

      assert f.hint =~ "Without those few it beats the average"
    end

    test "a few far-off examples in one corner are not a pattern of that feature" do
      :rand.seed(:exsss, {60, 3, 15})
      x = for _ <- 1..60, do: for(_ <- 1..5, do: :rand.normal())
      says = for [a | _] <- x, do: 2 * a

      # The three with the largest first feature are 15 below what it says, the rest only
      # noise: before, "The errors follow x1", as a warning.
      far = x |> Enum.with_index() |> Enum.sort_by(fn {[a | _], _} -> -a end) |> Enum.take(3)
      far = Enum.map(far, &elem(&1, 1))

      is =
        for {v, i} <- Enum.with_index(says),
            do: v + :rand.normal() - if(i in far, do: 15, else: 0)

      ids = Regression.find(says, is, Nx.tensor(x)).findings |> ids()
      assert ids -- ~w(feature_pattern bends holds_back goes_too_far) == ids
    end

    test "an error that grows with the prediction is no reason to say that it holds back" do
      :rand.seed(:exsss, {5, 6, 7})

      # The mean of a lognormal given x is the best answer there is. A few of its largest
      # errors lean one way or the other, by luck.
      said =
        for _ <- 1..60 do
          {p, y} =
            for(_ <- 1..300, do: :rand.normal())
            |> Enum.map(&{:math.exp(&1 + 0.125), :math.exp(&1 + 0.5 * :rand.normal())})
            |> Enum.unzip()

          Regression.find(p, y).findings |> Enum.map(& &1.id)
        end

      assert Enum.count(said, &("holds_back" in &1 or "goes_too_far" in &1)) <= 3
    end

    test "an error that was lower before" do
      data = points(300)
      y = Enum.map(data, &(&1.p + &1.noise))

      observations =
        for {extra, e} <- Enum.with_index([20, 4, 1, 4, 6, 7, 8, 8]),
            do:
              data
              |> Enum.map(&(&1.p + extra * &1.other))
              |> Regression.observe(y)
              |> Map.put(:epoch, e)

      rows = Enum.to_list(0..299)
      f = Regression.analyze(observations, y, rows).findings
      assert get(f, "error_rose").title == "The error was lower at epoch 3"

      assert get(f, "error_rose").level == "warning"

      assert get(Regression.analyze(Enum.take(observations, 3), y, rows).findings, "error_rose") ==
               nil
    end

    # A rise made by three examples far off: on other rows it often is not there.
    test "an error that rose by a few examples alone is a note" do
      data = points(300)
      y = Enum.map(data, &(&1.p + &1.noise))

      observations =
        for {far, e} <- Enum.with_index([0, 0, 0, 60, 60, 60]) do
          data
          |> Enum.with_index()
          |> Enum.map(fn {d, i} -> d.p + if(i < 3, do: far, else: 0.0) end)
          |> Regression.observe(y)
          |> Map.put(:epoch, e)
        end

      f = get(Regression.analyze(observations, y, Enum.to_list(0..299)).findings, "error_rose")
      assert f.level == "info"
      assert f.title == "The error was lower at epoch 1, on these examples"
      assert f.detail =~ "A few of them make most of the rise"
      assert f.detail =~ ~r/now \(\+\d+%\)/
    end

    test "the error of a training that blew up is told in times" do
      data = points(300)
      y = Enum.map(data, &(&1.p + &1.noise))

      observations =
        for {far, e} <- Enum.with_index([1, 1, 1, 1.0e20, 1.0e20, 1.0e20]) do
          data |> Enum.map(&(&1.p + far)) |> Regression.observe(y) |> Map.put(:epoch, e)
        end

      f = get(Regression.analyze(observations, y, Enum.to_list(0..299)).findings, "error_rose")
      assert f.detail =~ ~r/now \(\d\S* times it\)/
    end

    test "features: needs a name per column" do
      assert_raise ArgumentError, "features: needs 2 names, got 1", fn ->
        found(points(10), & &1.p, & &1.p, features: ["one"])
      end
    end

    test "a feature given alone, not as a column, is looked at" do
      points = points(300)
      x = Nx.tensor(for d <- points, do: d.other)
      f = Regression.find(Enum.map(points, & &1.p), Enum.map(points, &(&1.p + 30 * &1.other)), x)
      assert %{feature: "x1"} = get(f.findings, "feature_pattern")
    end

    test "what a user could get wrong is said in words, not measured as something else" do
      y = Nx.tensor([1.0, 2.0, 3.0])

      assert_raise ArgumentError, "one prediction per target: got 2 and 3 targets", fn ->
        Regression.metrics([1.0, 2.0], [1.0, 2.0, 3.0])
      end

      assert_raise ArgumentError, ~r/takes two lists .* a tensor of shape \{3\}/, fn ->
        Regression.metrics(y, y)
      end

      assert_raise ArgumentError, ~r/^inverse: must give back a value for each value/, fn ->
        Regression.find(y, y, nil, inverse: &Nx.sum/1)
      end

      assert_raise ArgumentError, ~r/^inverse: must be a function of one tensor/, fn ->
        Regression.find(y, y, nil, inverse: :exp)
      end

      assert_raise ArgumentError, ~r/^features: must be the list of their names/, fn ->
        Regression.find(y, y, Nx.new_axis(y, 1), features: "a")
      end

      # Nx before 1.0 has no tensor of 0 rows.
      if empty =
           (try do
              Nx.iota({0}, type: :f32)
            rescue
              _ -> nil
            end) do
        assert_raise ArgumentError, "y has no rows: there is nothing to measure", fn ->
          Regression.find(empty, empty)
        end
      end
    end
  end

  test "follows an Axon training; output and inverse" do
    key = Nx.Random.key(3)
    {x, key} = Nx.Random.uniform(key, -1.0, 1.0, shape: {200, 2})
    {noise, _} = Nx.Random.normal(key, 0.0, 0.05, shape: {200})
    y = x |> Nx.dot(Nx.tensor([2.0, -1.0])) |> Nx.add(0.5) |> Nx.add(noise)
    # The target in the second column, scaled by 10 for training.
    y2 = Nx.stack([Nx.broadcast(0.0, {200}), Nx.divide(y, 10)], axis: 1)

    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2)

    tracker =
      Regression.track(model, x, y2,
        samples: 100,
        output: 1,
        inverse: &Nx.multiply(&1, 10),
        id: :regression_test
      )

    data = Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(y2, 20))

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "reg")
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 8)

    result = Regression.result(tracker)
    Regression.stop(tracker)

    assert length(result.epochs) == 8
    assert length(result.examples) == 100
    first = hd(result.metrics)
    last = List.last(result.metrics)
    assert last.rmse < first.rmse
    assert last.r2 > 0.9
    # In the target's own units: y spans about -3..3.5.
    assert Enum.max(Enum.map(result.examples, & &1.target)) > 2
    assert hd(result.examples).index == 0

    assert_raise ArgumentError, ~r/has 2 columns, there is no output 2/, fn ->
      Regression.track(model, x, y2, output: 2)
    end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Regression.track(model, x, y, colour: 1)
    end
  end

  test "the class of each row is not a number to predict" do
    {x, _} = Nx.Random.normal(Nx.Random.key(2), shape: {40, 3})
    y = Nx.argmax(x, axis: 1)
    # Right every time, and the probability of class 0 is far from the number of the class.
    probs = Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3}))
    refused = ~r/gives 3 numbers for each row, and y has a whole number from 0 to 2/
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3, activation: :softmax)

    for y <- [y, Nx.new_axis(y, 1), Nx.as_type(y, :f32)] do
      assert_raise ArgumentError, refused, fn -> Regression.find(probs, y) end
      assert_raise ArgumentError, refused, fn -> Regression.track(model, x, y) end

      assert_raise ArgumentError, ~r/Tycho.Slices.* gives 3 numbers/, fn ->
        Tycho.Slices.track(model, x, y, task: :regression)
      end
    end

    # Of a function, it is only known once it answers: that epoch is left out, with a warning.
    tracker = Regression.track(fn _params, x -> Nx.multiply(x, 2) end, x, y, run: "classes")

    log =
      ExUnit.CaptureLog.capture_log(fn ->
        Tycho.emit(%{}, %{type: :epoch, run: "classes", epoch: 0, params: %{}})
      end)

    assert log =~ refused
    assert Regression.result(tracker).epochs == []
    Regression.stop(tracker)

    # The first of several numbers, as it is by default, and a class asked for by its output.
    assert Regression.find(x, Nx.multiply(x[[.., 0]], 2)).metrics != nil
    assert Regression.find(probs, y, nil, output: 0).metrics != nil
  end
end

defmodule Tycho.Kino.RegressionTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the predictions epoch by epoch, and follows selections" do
    x = Nx.iota({50, 1}, type: :f32) |> Nx.divide(50)
    y = x |> Nx.multiply(3) |> Nx.reshape({50})
    model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)

    widget =
      Tycho.Kino.Regression.new(model, x, y,
        features: ["size"],
        target: "price",
        id: :regression_widget
      )

    data = connect(widget)
    assert data.n == 50 and data.target == "price" and data.features == ["size"]
    assert length(hd(data.inputs)) == 50 and data.epochs == []

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "regw")
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(x, 10), Nx.to_batched(Nx.new_axis(y, 1), 10)),
      Axon.ModelState.empty(),
      epochs: 3
    )

    assert_broadcast_event(
      widget,
      "update",
      %{epochs: [_ | _], analysis: %{worst: [_ | _]}},
      2000
    )

    Process.sleep(300)
    data = connect(widget)
    assert [%{epoch: 0, predictions: p, metrics: %{rmse: _}} | _] = data.epochs
    assert length(data.epochs) == 3 and length(p) == 50
    assert %{i: _, row: _, best_epoch: _} = hd(data.analysis.worst)

    # What stands out, in words.
    assert [%{id: _, level: _, title: _, detail: _} | _] = data.analysis.findings

    # A row picked in another widget on the same x.
    Tycho.Selection.publish(Tycho.Selection.link(x, []), 7, self())
    assert_broadcast_event(widget, "select", %{row: 7}, 1000)

    Tycho.stop(:regression_widget)
  end

  test "of several numbers a row, says which the charts are of" do
    x = Nx.iota({60, 2}, type: :f32) |> Nx.divide(60)
    y = Nx.multiply(x[[.., 0..0]], Nx.tensor([[1.0, 2.0, 3.0]]))
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3)
    opts = [output: 1, samples: 40, id: :regression_several]
    widget = Tycho.Kino.Regression.new(model, x, y, opts)
    assert %{output: %{index: 1, of: 3}, n: 40} = connect(widget)

    params = Axon.build(model, mode: :inference) |> elem(0) |> then(& &1.(x, %{}))
    Tycho.emit(%{}, %{type: :epoch, run: "several", epoch: 0, params: params})
    assert_broadcast_event(widget, "update", %{epochs: [%{metrics: m}]}, 2000)
    assert m.r2 == Enum.at(m.r2_by_output, 1) and length(m.r2_by_output) == 3
    Tycho.stop(:regression_several)

    one = Tycho.Kino.Regression.new(model, x, y[[.., 0]], id: :regression_several)
    assert %{output: nil} = connect(one)
    Tycho.stop(:regression_several)
  end

  test "the findings of the last epoch are in the recording, which closes with the run" do
    key = Nx.Random.key(4)
    {x, _} = Nx.Random.uniform(key, shape: {200, 2})
    # A square that a line cannot draw.
    y = x[[.., 0]] |> Nx.subtract(0.5) |> Nx.pow(2) |> Nx.multiply(10)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    path = Path.join(System.tmp_dir!(), "regression_#{System.unique_integer([:positive])}.tycho")
    on_exit(fn -> File.rm(path) end)

    widget =
      Tycho.Kino.Regression.new(model, x, y, features: ["a", "b"], id: :rec_widget, run: "rec")

    connect(widget)

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "rec", record: [path: path, git: false])
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(Nx.new_axis(y, 1), 20)),
      Axon.ModelState.empty(),
      epochs: 12
    )

    # As soon as the training returns, with nothing to wait for.
    findings = Tycho.diagnose(path).findings
    Tycho.stop(:rec_widget)

    assert %{epoch: 11, title: "The errors follow a", widget: Tycho.Kino.Regression} =
             Enum.find(findings, &(&1.source == "regression" and &1.id == "feature_pattern"))
  end

  test "follows one training at a time, and says which one it leaves out" do
    x = Nx.iota({10, 1}, type: :f32)
    y = Nx.reshape(x, {10})
    model = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1)
    {init, _} = Axon.build(model)
    params = init.(Nx.template({1, 1}, :f32), Axon.ModelState.empty()).data
    widget = Tycho.Kino.Regression.new(model, x, y, id: :regression_two)
    parent = self()

    train = fn ->
      spawn_link(fn ->
        Tycho.emit(%{}, %{type: :start})
        send(parent, :started)
        receive do: (:go -> :ok)
        Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: params})
        send(parent, :done)
        Process.sleep(:infinity)
      end)
    end

    first = train.()
    assert_receive :started
    second = train.()
    assert_receive :started

    for pid <- [first, second] do
      send(pid, :go)
      assert_receive :done
    end

    Process.sleep(300)
    data = connect(widget)
    assert length(data.epochs) == 1
    assert data.left =~ "A run without a name trains twice at the same time"
    Tycho.stop(:regression_two)
  end
end
