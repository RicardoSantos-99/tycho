defmodule Tycho.DataTest do
  use ExUnit.Case, async: true

  alias Tycho.Data

  # 400 rows of 5 features with planted problems: feature 2 constant, feature 3 on a
  # scale 10,000 times larger, two NaN in feature 4, one extreme value, 10 copied rows
  # (2 of them with the other label), a 9:1 class balance, and a test set with 20 rows
  # taken from training and a shifted mean.
  defp planted do
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {400, 5})

    x =
      x
      |> Nx.put_slice([0, 2], Nx.broadcast(3.0, {400, 1}))
      |> then(&Nx.put_slice(&1, [0, 3], Nx.multiply(&1[[.., 3..3]], 10_000)))
      |> Nx.indexed_put(Nx.tensor([[5, 4], [17, 4]]), Nx.tensor([:nan, :nan], type: :f32))
      |> Nx.indexed_put(Nx.tensor([[42, 0]]), Nx.tensor([40.0]))
      |> then(&Nx.put_slice(&1, [100, 0], &1[20..29]))

    y = Nx.concatenate([Nx.broadcast(0, {360}), Nx.broadcast(1, {40})])
    y = Nx.put_slice(y, [100], Nx.tensor([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]))

    {xt, _} = Nx.Random.normal(key, 1.0, 1.0, shape: {100, 5})
    xt = Nx.put_slice(xt, [0, 0], x[200..219])
    yt = Nx.concatenate([Nx.broadcast(0, {90}), Nx.broadcast(1, {10})])
    {x, y, xt, yt}
  end

  test "finds the planted problems" do
    {x, y, xt, yt} = planted()
    r = Data.check(x, y, test: {xt, yt}, features: ~w(a b c d e), classes: ~w(cat dog))

    ids = Enum.map(r.findings, & &1.id)

    for id <-
          ~w(leakage nan conflicting imbalance duplicates drift outliers scale constant),
        do: assert(id in ids, "missing #{id} in #{inspect(ids)}")

    # Most serious first.
    assert hd(r.findings).level == "critical"

    assert r.leakage.rows == 20
    assert [0, 200] in r.leakage.pairs
    assert r.duplicates.rows == 10 and r.duplicates.conflicting == 2
    assert [20, 100] in r.duplicates.conflicting_examples
    assert find(r, "conflicting").detail =~ "2 groups of identical training rows do not agree"
    one = Data.check(Nx.tensor([[1.0], [1.0], [2.0]]), Nx.tensor([0, 1, 0]))
    assert find(one, "conflicting").detail =~ "1 group of identical training rows does not"

    assert find(one, "duplicates").detail =~
             "1 training row (33.3%) has exactly the values of another one."

    assert [%{name: "cat", train: 358, test: 90}, %{name: "dog", train: 42, test: 10}] =
             r.classes

    c = Enum.find(r.features, &(&1.name == "c"))
    assert c.constant and c.std == 0.0 and c.histogram |> Enum.sum() == 400

    e = Enum.find(r.features, &(&1.name == "e"))
    # NaN are counted over every row: two planted, and nothing copied them.
    assert e.bad == 2
    assert Enum.sum(e.histogram) == 398

    assert hd(r.outliers).row == 42
    assert hd(r.outliers).score > 10

    drifted = Enum.map(r.drift, & &1.name)
    assert "a" in drifted or "b" in drifted
    refute r.image
  end

  test "values that are not numbers, in the test set and in the target too" do
    u = fn shape, seed -> Nx.Random.uniform(Nx.Random.key(seed), shape: shape) |> elem(0) end
    nan = fn t, at -> Nx.indexed_put(t, Nx.tensor([at]), Nx.tensor([:nan], type: :f32)) end
    y = Nx.remainder(Nx.iota({60}), 2)

    r = Data.check(u.({60, 3}, 1), y, test: nan.(u.({20, 3}, 2), [4, 1]))
    refute find(r, "nan")
    assert %{level: "critical", detail: "In feature 1: 1 value in all."} = find(r, "nan_test")
    assert Enum.map(r.features, & &1.test_bad) == [0, 1, 0]

    images = Data.check(u.({60, 5, 5, 1}, 1), y, test: nan.(u.({20, 5, 5, 1}, 2), [4, 1, 1, 0]))
    assert find(images, "nan_test").detail == "1 pixel value is NaN or infinite."
    assert images.pixels.bad == 0 and images.pixels.test_bad == 1

    target =
      Data.check(u.({60, 3}, 1), nan.(u.({60}, 3), [4]), test: {u.({20, 3}, 2), u.({20}, 4)})

    assert find(target, "target_nan").detail == "Those of 1 of the 60 training rows."
    refute find(target, "nan") || find(target, "nan_test")
  end

  test "they are found in every type of number" do
    for type <- [:f64, :f32, :f16, :bf16] do
      x =
        Nx.tensor([[1.0, -2.5], [:nan, 1.0e4], [:infinity, 0.0], [:neg_infinity, 3.0]],
          type: type
        )

      assert Data.check(x).features |> Enum.map(& &1.bad) == [3, 0]
    end

    assert Data.check(Nx.tensor([[1, 2], [3, 4]])).features |> Enum.map(& &1.bad) == [0, 0]
  end

  test "one class only, or a target that never changes" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {60, 3})
    r = Data.check(x, Nx.broadcast(0, {60}), classes: ~w(no yes))
    assert find(r, "one_class").detail == "All 60 training rows are of class no."
    r = Data.check(x, Nx.broadcast(2.5, {60}))
    assert find(r, "target_constant").detail == "All 60 training rows have 2.5."
  end

  test "equal rows of a table with few different values are not called copies" do
    :rand.seed(:exsss, {1, 2, 3})
    # An age group, a sex and a stage: 40 kinds of row, and 300 people.
    people = fn n ->
      for _ <- 1..n, do: [Enum.random(1..5), Enum.random(0..1), Enum.random(1..4)]
    end

    x = people.(300)
    y = for _ <- x, do: Enum.random(0..1)
    r = Data.check(Nx.tensor(x), Nx.tensor(y), test: Nx.tensor(people.(60)))

    for id <- ~w(leakage duplicates conflicting) do
      assert %{level: "info"} = f = find(r, id)
      assert f.hint =~ "Its values repeat, and go together"
    end

    assert find(r, "leakage").title == "Test rows equal to a training one"
    assert r.leakage.by_chance and r.duplicates.by_chance

    # With a column that tells people apart, the same share of equal rows is a copy.
    x = for row <- x, do: row ++ [:rand.normal()]
    test = Enum.take(x, 30) ++ for row <- people.(30), do: row ++ [:rand.normal()]
    r = Data.check(Nx.tensor(x ++ Enum.take(x, 10)), nil, test: Nx.tensor(test))
    assert %{level: "critical"} = find(r, "leakage")
    assert find(r, "duplicates").hint =~ "Copies weigh more"
    refute r.leakage.by_chance or r.duplicates.by_chance
  end

  test "equal rows whose labels are those of any two rows: x and y out of step" do
    :rand.seed(:exsss, {3, 1, 4})
    # 400 kinds of row, each of its own class, and one label in twenty wrong.
    kinds = for _ <- 1..400, do: {[Enum.random(1..9), Enum.random(1..9), :rand.normal()], 0}
    kinds = for {x, _} <- kinds, do: {x, Enum.random(0..3)}
    rows = kinds ++ Enum.take(kinds, 200)
    x = rows |> Enum.map(&elem(&1, 0)) |> Nx.tensor()
    y = Enum.map(rows, &elem(&1, 1))

    wrong =
      for {c, i} <- Enum.with_index(y),
          do: if(i < 200 and rem(i, 20) == 0, do: rem(c + 1, 4), else: c)

    r = Data.check(x, Nx.tensor(wrong))
    assert find(r, "conflicting").title == "Identical rows with different labels"
    assert r.duplicates.agree == nil

    f = x |> Data.check(Nx.tensor(Enum.shuffle(y))) |> find("conflicting")
    assert f.level == "warning" and f.hint =~ "Are x and y in step?"

    assert f.detail =~
             "Of 200 groups of identical training rows, the first two have the same label"

    # A few pairs show nothing.
    r = Data.check(x[0..419], Nx.tensor(Enum.shuffle(Enum.take(y, 420))))
    assert r.duplicates.agree == nil
  end

  test "a feature on another scale in the test set, around the same mean" do
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {600, 3})
    {xt, _} = Nx.Random.normal(key, shape: {150, 3})
    told = &(x |> Data.check(nil, test: &1, features: ~w(a b c)) |> find("spread"))
    refute told.(xt)
    refute told.(Nx.multiply(xt, 1.8))

    assert told.(Nx.multiply(xt, Nx.tensor([1, 10, 1]))).detail =~
             ~r/^1 feature has a standard deviation in the test set far from .*: b \(11.4 against 1.03\)\.$/

    assert told.(Nx.multiply(xt, Nx.tensor([1, 0.1, 0]))).detail =~
             "2 features have a standard deviation"

    assert told.(Nx.multiply(xt, Nx.tensor([1, 1, 0]))).hint =~ "the same value in every test row"
    refute told.(Nx.multiply(xt, Nx.tensor([1, 1, 10]))).hint =~ "the same value"

    # One enormous value there widens the deviation, and not the rows.
    refute told.(Nx.indexed_put(xt, Nx.tensor([[3, 0], [4, 0]]), Nx.tensor([60.0, -60.0])))

    # By chance, with few rows and many features: never in 40 sets.
    refute Enum.any?(1..40, fn seed ->
             {x, key} = Nx.Random.normal(Nx.Random.key(seed), shape: {80, 30})
             {xt, _} = Nx.Random.normal(key, shape: {10, 30})
             find(Data.check(x, nil, test: xt), "spread")
           end)
  end

  describe "numbers that stand for a missing value" do
    # A column of 500 values, those of the first `times` rows replaced by the code.
    defp coded(fun, code, times),
      do: for(i <- 0..499, do: [if(i < times, do: code, else: fun.(i)), rem(i * 7, 500) / 3.1])

    defp code_of(rows, opts \\ []) do
      r = Data.check(Nx.tensor(rows, type: :f32), [features: ~w(a b)] ++ opts)
      assert Enum.at(r.features, 1).code == nil
      {hd(r.features).code, find(r, "missing_code"), r}
    end

    test "the usual ones, one that is far from all, and -1 before a count" do
      age = &(20 + rem(&1 * 13, 60))
      cold = &(rem(&1 * 13, 60) - 30.5)
      year = &(1950 + rem(&1 * 13, 60))

      {code, found, r} = code_of(coded(age, -999, 10))
      assert %{value: -999.0, rows: 10, next: 20.0} = code
      assert found.level == "warning"
      assert found.detail == "a is -999 in 10 rows (2.0%), and no other value is below 20."
      # Said once: they are its extreme values too.
      assert hd(r.features).far == 10 and find(r, "outliers") == nil

      assert {%{value: 9999.0}, %{detail: above}, _} = code_of(coded(age, 9999, 30))
      assert above =~ "no other value is above 79"
      assert {%{value: -999.0}, %{}, _} = code_of(coded(cold, -999, 3))
      assert {%{value: +0.0}, %{level: "warning"}, _} = code_of(coded(year, 0, 5))
      assert {%{value: -1.0}, %{level: "info"}, _} = code_of(coded(age, -1, 5))
      assert {%{value: -999.0}, %{}, _} = code_of(coded(&rem(&1, 2), -999, 5))

      # NaN next to them, and the rows that the sample does not have.
      nan = coded(age, -999, 10) |> List.replace_at(20, [:nan, 1.0])
      assert {%{value: -999.0, rows: 10}, %{}, _} = code_of(nan)
      assert {%{rows: 100, seen: seen}, _, _} = code_of(coded(age, -999, 100), samples: 100)
      assert seen < 100
    end

    test "a 0 far from the others, where nothing is near it, is a note" do
      # Around 72, from 40 to 104: a blood pressure.
      pressure = &(72 + round(16 * :math.sin(&1 * 1.7) + 16 * :math.sin(&1 * 0.9)))
      {code, found, _} = code_of(coded(pressure, 0, 10))
      assert %{value: +0.0, rows: 10, zero: true} = code
      assert found.level == "info" and found.detail =~ "a is 0 in 10 rows (2.0%), and no other"

      # Below zero as well.
      assert {%{value: +0.0, zero: true}, _, _} = code_of(coded(&(-pressure.(&1)), 0, 10))

      # An area that starts at 160 and goes to 1000 (a garage), one that comes close, two rows.
      garage = &(580 + round(210 * :math.sin(&1 * 1.7) + 210 * :math.sin(&1 * 0.9)))

      for {f, times} <- [{garage, 40}, {&(rem(&1 * 13, 60) + 1), 10}, {pressure, 2}],
          do: assert({nil, nil, _} = code_of(coded(f, 0, times)))
    end

    test "not a limit, a rare value, a flag, or a number seen once or twice" do
      age = &(20 + rem(&1 * 13, 79))

      for rows <- [
            coded(age, 99, 10),
            coded(age, -999, 2),
            coded(age, 0, 10),
            coded(&(rem(&1 * 13, 60) - 30.5), -1, 10),
            coded(&(rem(&1 * 13, 60) / 7), -1, 10),
            coded(&(rem(&1, 3) - 1), -1, 3),
            coded(fn _ -> 0 end, 999, 10),
            coded(fn _ -> 0 end, -1, 10)
          ],
          do: assert({nil, nil, _} = code_of(rows))

      # Another value far from the others is still told.
      far = coded(&(20 + rem(&1 * 13, 60)), -999, 3) |> List.replace_at(9, [90_000, 1.0])
      assert {_, _, r} = code_of(far)
      assert find(r, "outliers")
    end
  end

  test "in a feature that is mostly one number, extreme is what is far from the others too" do
    # Ratings of those who saw few films, counts of a rare word, and amounts mostly 0.
    rating =
      &if(rem(&1, 40) == 0, do: Enum.at([-0.6, 0.2, 0.6, 1.0], rem(div(&1, 40), 4)), else: 0)

    count = &if(rem(&1, 50) == 7, do: 1 + rem(&1, 3), else: 0)
    amount = &if(rem(&1, 9) == 0, do: 100 + rem(&1, 11), else: 0)
    rows = fn change -> for i <- 0..999, do: change.(i, [rating.(i), count.(i), amount.(i)]) end
    far = fn rows -> Data.check(Nx.tensor(rows, type: :f32)).features |> Enum.map(& &1.far) end

    clean = rows.(fn _, row -> row end)
    assert far.(clean) == [0, 0, 0]
    assert find(Data.check(Nx.tensor(clean, type: :f32)), "outliers") == nil

    typo = rows.(fn i, [a, b, c] -> if i == 500, do: [50.0, 90, 800], else: [a, b, c] end)
    assert far.(typo) == [1, 1, 1]
    assert find(Data.check(Nx.tensor(typo, type: :f32)), "outliers").level == "warning"
  end

  test "a series of one channel is one measure, and not one for each step" do
    # Quiet most of the time, and loud at a place of its own in each row, as a word is.
    :rand.seed(:exsss, {3, 4, 5})
    loud = for i <- 0..199, into: %{}, do: {i, :rand.uniform(280)}
    at = fn i, t -> if t in loud[i]..(loud[i] + 3), do: 1.0, else: 0.03 end
    sound = for i <- 0..199, do: for(t <- 0..299, do: [at.(i, t) * :rand.normal()])
    r = Data.check(Nx.tensor(sound, type: :f32))
    assert Enum.count(r.features, &(&1.far > 0)) > 100
    assert r.series.far > 100 and find(r, "outliers") == nil

    # A fault in two rows is told once, with the row and the step.
    hum = for i <- 0..199, do: for(t <- 0..299, do: [:math.sin(t / 5 + i)])
    fault = fn rows, i, t, v -> put_in(rows, [Access.at(i), Access.at(t)], [v]) end
    assert find(Data.check(Nx.tensor(hum, type: :f32)), "outliers") == nil
    r = Data.check(Nx.tensor(hum |> fault.(17, 40, 90.0) |> fault.(3, 8, -60.0), type: :f32))
    assert [%{level: "warning", detail: detail}] = Enum.filter(r.findings, &(&1.id == "outliers"))

    assert detail =~
             "2 rows of 200 go more than 6 standard deviations from the mean of the series"

    assert detail =~ "(row 17: 90.0 at step 40,"
  end

  test "a target far from the scale a network starts at" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {300, 3})
    y = x[[.., 0]]
    told = fn y -> x |> Data.check(y, task: :regression) |> find("target_scale") end
    assert %{level: "info", detail: detail} = told.(Nx.add(0.975, Nx.multiply(y, 0.015)))
    assert detail =~ "It is 0.97"
    assert told.(Nx.multiply(y, 20_000))
    assert told.(Nx.add(y, 2_000))
    refute told.(y)
    refute told.(Nx.add(Nx.multiply(y, 5), 20))
  end

  test "how far a target is far goes with the rows, and one huge value is no drift" do
    {y, key} = Nx.Random.normal(Nx.Random.key(4), shape: {10_000})
    x = Nx.iota({10_000, 1})
    r = Data.check(x, y, task: :regression)
    assert Nx.to_number(Nx.reduce_max(Nx.abs(y))) > 3.5
    assert r.target.outliers.limit == 4.9 and r.target.outliers.count == 0
    refute find(r, "target_outliers")

    y = Nx.indexed_put(y, Nx.tensor([[7]]), Nx.tensor([9.0]))

    assert find(Data.check(x, y, task: :regression), "target_outliers").detail =~
             "1 row (less than 0.1%) has a target more than 4.9 robust standard deviations from the median"

    # Of 30 test rows one is 60: its mean moves two deviations, and 29 rows did not.
    {x, _} = Nx.Random.normal(key, shape: {430, 1})
    test = Nx.indexed_put(x[400..429], Nx.tensor([[3, 0]]), Nx.tensor([60.0]))
    refute find(Data.check(x[0..399], nil, test: test), "drift")
  end

  test "a target of whole floats may be an amount, and the hints say so" do
    x = Nx.iota({200, 1})
    rooms = List.duplicate(2.0, 120) ++ List.duplicate(3.0, 70) ++ List.duplicate(4.0, 10)
    said = "If y holds amounts and not classes, say it with task: :regression."
    assert find(Data.check(x, Nx.tensor(rooms)), "imbalance").hint =~ said

    # A column of one number, as a model with one output has them.
    column = Nx.new_axis(Nx.tensor(rooms), 1)
    assert find(Data.check(x, column), "imbalance").hint =~ said

    # Whole numbers that do not count from 0 or 1, as classes do.
    ints = Nx.tensor(Enum.map(rooms, &trunc/1))
    assert find(Data.check(x, ints), "imbalance").hint =~ said
    ints = Nx.subtract(ints, 1)
    refute find(Data.check(x, ints), "imbalance").hint =~ said
    refute find(Data.check(x, column, task: :classification), "imbalance").hint =~ said

    # As many of each: nothing else to say it in.
    even = Nx.tensor(for i <- 0..199, do: [rem(i, 4) + 2.0])
    alone = find(Data.check(x, even), "read_as_classes")
    assert alone.level == "info" and alone.detail =~ "4 different whole numbers, from 2 to 5"
    refute find(Data.check(x, even, task: :regression), "read_as_classes")
    refute find(Data.check(x, Nx.tensor(for i <- 0..199, do: rem(i, 4))), "read_as_classes")
    refute find(Data.check(x, Nx.tensor(rooms), classes: ~w(a b c d e)), "imbalance").hint =~ said
  end

  test "says that whole numbers from 0 with no gap may be the numbers of classes" do
    x = Nx.iota({400, 2}, type: :f32)
    y = Nx.tensor(for i <- 0..399, do: rem(i * 7, 100))
    found = find(Data.check(x, y), "read_as_amounts")
    assert found.detail =~ "100 different whole numbers, from 0 to 99"
    assert found.hint =~ "task: :classification"
    refute find(Data.check(x, y, task: :regression), "read_as_amounts")
    refute find(Data.check(x, y, task: :classification), "read_as_amounts")
    refute find(Data.check(x, Nx.multiply(y, 3)), "read_as_amounts")
    refute find(Data.check(x, Nx.as_type(y, :f32)), "read_as_amounts")
  end

  test "equal rows with targets out of step" do
    :rand.seed(:exsss, {1, 2, 3})
    # 400 wines, each in two rows, with a price that the columns tell or not.
    wines = for _ <- 1..400, do: [:rand.normal(), :rand.normal()]
    x = Nx.tensor(wines ++ wines)
    price = Enum.map(wines ++ wines, fn [a, b] -> a + b + 0.5 * :rand.normal() end)
    check = &Data.check(x, Nx.tensor(&1), task: :regression)

    refute find(check.(price), "conflicting")
    f = find(check.(Enum.shuffle(price)), "conflicting")
    assert f.title == "Identical rows with targets that have nothing in common"
    assert f.detail =~ "Of 400 groups" and f.hint =~ "Are x and y in step?"

    # Too few to tell, and a target that is the same in every row.
    few = Nx.tensor(Enum.take(wines, 20) ++ Enum.take(wines, 20))
    y = Nx.tensor(for _ <- 1..40, do: :rand.normal())
    refute find(Data.check(few, y, task: :regression), "conflicting")
    refute find(check.(List.duplicate(1.5, 800)), "conflicting")
  end

  test "a small test set differs from the training one by chance, and that is not told" do
    ids =
      for seed <- 1..40 do
        {x, key} = Nx.Random.normal(Nx.Random.key(seed), shape: {80, 12})
        {xt, _} = Nx.Random.normal(key, shape: {10, 12})
        r = Data.check(x, x[[.., 0]], test: {xt, xt[[.., 0]]})
        Enum.count(["drift", "target_shift"], &find(r, &1))
      end

    assert Enum.sum(ids) <= 1

    # Half a deviation over many rows, and three over a few, are told.
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {400, 2})
    {xt, _} = Nx.Random.normal(key, 0.7, 1.0, shape: {200, 2})
    far = Data.check(x, x[[.., 0]], test: {xt, xt[[.., 0]]})
    assert find(far, "drift").detail =~ "2 features have a mean"
    assert find(far, "target_shift")
    few = Data.check(x, nil, test: Nx.add(x[0..5], Nx.tensor([3.0, 0.0])))
    assert find(few, "drift").detail =~ "1 feature has a mean"
  end

  test "statistics come from a sample, counts from every row" do
    {x, y, _, _} = planted()
    r = Data.check(x, y, samples: 100)
    assert r.sampled == 100 and r.rows == 400
    # NaN, duplicates and classes still see all 400 rows.
    assert Enum.find(r.features, &(&1.index == 4)).bad == 2
    assert r.duplicates.rows == 10
    assert Enum.map(r.classes, & &1.train) == [358, 42]
    assert r.features |> hd() |> Map.fetch!(:histogram) |> Enum.sum() == 100

    assert Data.check(x, y, samples: :all).sampled == 400
  end

  test "images: pixels as a whole, a mean image per class, outliers by distance" do
    # Class 0 is dark, class 1 bright; one bright image is labeled 0.
    {noise, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {60, 1, 6, 6})
    level = Nx.concatenate([Nx.broadcast(0.1, {30}), Nx.broadcast(0.8, {30})])
    level = Nx.put_slice(level, [7], Nx.tensor([0.95]))
    x = noise |> Nx.multiply(0.1) |> Nx.add(Nx.reshape(level, {60, 1, 1, 1})) |> Nx.multiply(255)
    y = Nx.concatenate([Nx.broadcast(0, {30}), Nx.broadcast(1, {30})])

    r = Data.check(x, y)
    assert r.image == {6, 6, 1, :first}
    assert r.features == []
    assert Enum.sum(r.pixels.histogram) == 60 * 36
    assert length(r.means) == 2
    assert hd(r.outliers).row == 7
    assert "pixel_range" in Enum.map(r.findings, & &1.id)
  end

  describe "what one side has and the other does not" do
    setup do
      {x, key} = Nx.Random.normal(Nx.Random.key(3), shape: {500, 3})
      {xt, _} = Nx.Random.normal(key, shape: {120, 3})
      %{x: x, xt: xt}
    end

    test "a file in the order of its classes, cut in two", %{x: x, xt: xt} do
      y = Nx.tensor(for i <- 0..499, do: if(i < 300, do: 0, else: 1))
      f = find(Data.check(x, y, test: {xt, Nx.broadcast(1, {120})}), "class_shift")
      assert f.level == "warning" and f.hint =~ "in the order of its classes"
      assert f.detail =~ "Class 0 is 60.0% of the training rows and 0.0% of the test's"
      # Two rows of one class are chance.
      refute find(Data.check(x, y, test: {xt[0..1], Nx.tensor([1, 1])}), "class_shift")
    end

    test "a feature that only changes in the test set", %{x: x, xt: xt} do
      more = &Nx.concatenate([&1, Nx.broadcast(&2, {Nx.axis_size(&1, 0), 1})], axis: 1)
      same = find(Data.check(more.(x, 0.0), test: more.(xt, 0.0)), "constant")
      assert same.level == "info" and same.hint =~ "can be dropped"
      f = find(Data.check(more.(x, 0.0), test: more.(xt, 1.0)), "constant")
      assert f.level == "warning"
      assert f.detail =~ "feature 3 always has the same value in the training set, and it has"
    end

    test "decimals are not cut when training has whole numbers", %{xt: xt} do
      {whole, _} = Nx.Random.randint(Nx.Random.key(1), 0, 5, shape: {500, 3})
      test = Nx.abs(xt)
      r = Data.check(whole, test: test)
      mean = Nx.to_number(Nx.mean(test[[.., 0]]))
      assert_in_delta hd(r.features).test_mean, mean, 1.0e-4
      # 2 and 2.0 are the same, and 0.1 is, in f32 and in f64.
      assert Data.check(whole, test: Nx.as_type(whole, :f32)).leakage.rows == 500
      f64 = Nx.tensor([[0.1], [0.2], [0.3]], type: :f64)
      assert Data.check(Nx.as_type(f64, :f32), test: f64).leakage.rows == 3
      assert Data.check(f64, test: Nx.as_type(f64, :f32)).leakage.rows == 3
    end

    test "the targets of the test set are read as those of training", %{x: x, xt: xt} do
      ages = Nx.tensor(for(i <- 0..499, do: 20 + rem(i * 37, 60)), type: :f32)
      few = Nx.tensor(for(i <- 0..19, do: 70 + rem(i, 9)), type: :f32)
      r = Data.check(x, ages, test: {xt[0..19], few})
      assert r.target.test.n == 20 and find(r, "target_shift")

      y = Nx.remainder(Nx.iota({500}), 2)
      yt = Nx.tensor([:nan | for(i <- 1..119, do: rem(i, 2) / 1)])
      r = Data.check(x, y, test: {xt, yt})
      assert Enum.map(r.classes, & &1.test) == [59, 60]
      assert find(r, "target_nan").detail == "Those of 1 of the 120 test rows."
    end
  end

  test "labels that are NaN, that start at 1, and that have no name" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {300, 3})
    nan = Nx.tensor([:nan, :nan | for(i <- 2..299, do: rem(i, 3) / 1)])

    for opts <- [[], [task: :classification], [classes: ~w(a b c)]] do
      r = Data.check(x, nan, opts)
      assert Enum.map(r.classes, & &1.train) == [99, 99, 100]
      assert find(r, "target_nan").detail == "Those of 2 of the 300 training rows."
    end

    none = Data.check(x, Nx.broadcast(Nx.tensor(:nan), {300}), task: :classification)
    assert find(none, "target_nan").detail =~ "300 of the 300"
    assert find(Data.check(x, x[[.., 0]], task: :classification), "several_outputs")

    from_1 = Nx.add(Nx.remainder(Nx.iota({300}), 3), 1)
    r = Data.check(x, from_1, classes: ~w(a b c))
    assert %{level: "critical", detail: detail, hint: hint} = find(r, "labels")

    assert detail ==
             "classes: gives 3 names, from label 0 to 2, and the labels go from 1 to 3: 3 has no name."

    assert hint =~ "Subtract 1 from y"
    assert Enum.map(r.classes, & &1.name) == ["a", "b", "c", "3"]

    signs = Nx.select(Nx.greater(x[[.., 0]], 0), 1, -1)
    r = Data.check(x, signs, classes: ~w(no yes))
    assert find(r, "labels") && Enum.map(r.classes, & &1.name) == ["-1", "no", "yes"]
    refute find(Data.check(x, Nx.subtract(from_1, 1), classes: ~w(a b c)), "labels")
  end

  test "constant is said of every row, and of the values as they are" do
    # A flag that is on in a row the sample leaves out.
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {1000, 2})
    flag = Nx.indexed_put(Nx.broadcast(0.0, {1000, 1}), Nx.tensor([[7, 0]]), Nx.tensor([1.0]))
    never = Nx.broadcast(3.0, {1000, 1})
    r = Data.check(Nx.concatenate([x, flag, never], axis: 1), samples: 50)
    assert find(r, "constant").detail == "feature 3 always has the same value."

    # A minute, in seconds since 1970: f32 goes by steps of 128.
    times = Nx.tensor(for(i <- 0..999, do: [1.7339e9 + i * 0.06, i / 1]), type: :f64)
    f = find(Data.check(times, features: ~w(time i)), "constant")
    assert f.title == "Features that stop changing in f32" and f.detail =~ "time has"
    late = Nx.tensor(for(i <- 0..999, do: [1.7339e9 + i, i / 1]), type: :f64)
    refute find(Data.check(late), "constant")
  end

  test "one equal pair in a table of rounded measures is no copy" do
    # Four lengths in tenths, as of the flowers of Fisher, where one pair is alike.
    :rand.seed(:exsss, {1, 2, 3})
    sizes = [{5.8, 0.4}, {3.0, 0.3}, {4.3, 0.4}, {1.3, 0.2}]
    flower = fn -> for {m, s} <- sizes, do: Float.round(m + s * :rand.normal(), 1) end

    found =
      for _ <- 1..40, do: Data.check(Nx.tensor(for(_ <- 1..150, do: flower.()))).duplicates

    some = Enum.filter(found, &(&1.rows > 0))
    assert length(some) > 5 and Enum.count(some, & &1.by_chance) >= length(some) - 1

    # With decimals that tell them apart, one pair is.
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {150, 4})
    refute Data.check(Nx.concatenate([x, x[0..0]])).duplicates.by_chance
  end

  test "images whose channels are read in the wrong order" do
    key = Nx.Random.key(4)
    {at, _} = Nx.Random.uniform(key, 0.0, 6.0, shape: {20, 1, 1, 3})
    down = Nx.iota({20, 12, 16, 3}, axis: 1) |> Nx.divide(5)
    across = Nx.iota({20, 12, 16, 3}, axis: 2) |> Nx.divide(4)
    last = down |> Nx.add(at) |> Nx.sin() |> Nx.add(Nx.cos(Nx.add(across, at)))
    first = Nx.transpose(last, axes: [0, 3, 1, 2])
    found = &find(Data.check(&1), "channels")

    for right <- [last, first, Nx.as_type(Nx.multiply(Nx.add(last, 2), 60), :u8)],
        do: refute(found.(right))

    assert %{level: "critical"} = f = found.(Nx.reshape(last, {20, 3, 12, 16}))
    assert f.detail =~ "The shape says that the channels come first"
    assert f.hint =~ "Nx.reshape({:auto, 12, 16, 3}) |> Nx.transpose(axes: [0, 3, 1, 2])"

    assert f = found.(Nx.reshape(first, {20, 12, 16, 3}))
    assert f.detail =~ "in the order of images with the channels first"
    assert f.hint =~ "Nx.reshape({:auto, 3, 12, 16}) |> Nx.transpose(axes: [0, 2, 3, 1])"

    # Rows of a file with the channels first, and image: that says they come last.
    flat = Nx.reshape(first, {20, :auto})
    assert find(Data.check(flat, image: {12, 16, 3}), "channels")

    # Noise is as rough either way, and one channel has no order.
    {noise, _} = Nx.Random.uniform(key, shape: {20, 3, 12, 16})
    refute found.(noise)
    refute found.(last[[.., .., .., 0..0]])
  end

  test "images: scaled in one way or another, and not the same on the two sides" do
    {x, key} = Nx.Random.uniform(Nx.Random.key(5), shape: {120, 12, 12, 1})
    {xt, _} = Nx.Random.uniform(key, shape: {40, 12, 12, 1})
    standard = &Nx.divide(Nx.subtract(&1, 0.5), 0.29)
    signs = &Nx.subtract(Nx.multiply(&1, 2), 1)
    bytes = &Nx.as_type(Nx.multiply(&1, 255), :u8)

    for same <- [& &1, standard, signs],
        do: assert(ids(Data.check(same.(x), test: same.(xt))) == [])

    f = find(Data.check(bytes.(x), test: bytes.(xt)), "pixel_range")
    assert f.detail == "Pixel values go from 0 to 254." and f.hint =~ "divide by 255, in the test"

    # The logarithm of a spectrogram is fine as it is; in decibels, the largest is 0.
    log = &Nx.subtract(Nx.multiply(standard.(&1), 2.8), 2.9)
    assert ids(Data.check(log.(x), test: log.(xt))) == []
    decibels = &Nx.multiply(Nx.subtract(&1, 1), 80)
    f = find(Data.check(decibels.(x), test: decibels.(xt)), "pixel_range")
    assert f.hint =~ ~r/take away the mean \(-(39|40|41)\.\d+\) and divide by .* \(2\d\.\d+\)/
    f = find(Data.check(Nx.add(x, 1000), test: Nx.add(xt, 1000)), "pixel_range")
    assert f.hint =~ "take away the mean (1000"

    for {a, b} <- [{bytes, & &1}, {& &1, bytes}, {bytes, standard}, {standard, & &1}] do
      assert %{level: "critical", title: "The test images are on another scale"} =
               find(Data.check(a.(x), test: b.(xt)), "drift")
    end

    # From -1 to 1 and from 0 to 1; and a night.
    assert find(Data.check(signs.(x), test: xt), "drift").detail =~ "lighter"
    dark = find(Data.check(x, test: Nx.multiply(xt, 0.5)), "drift")
    assert dark.level == "warning" and dark.detail =~ "The test images are darker"
    # One dark image in five is chance.
    one = Nx.indexed_put(xt[0..4], Nx.tensor([[0, 0, 0, 0]]), Nx.tensor([0.1]))
    refute find(Data.check(x, test: one), "drift")
  end

  test "a target that follows a feature closely, and columns by chance" do
    {x, key} = Nx.Random.normal(Nx.Random.key(5), shape: {400, 2})
    {noise, _} = Nx.Random.normal(key, shape: {400})
    y = fn share -> Nx.add(x[[.., 0]], Nx.multiply(noise, share)) end
    f = find(Data.check(x, y.(0.25)), "target_leak")
    assert f.level == "warning" and f.title == "Features that almost give the target away"
    assert f.detail =~ "feature 0 (Pearson 0.9" and f.detail =~ "follows the target closely"
    assert f.hint =~ "the score to beat"
    assert find(Data.check(x, y.(0.1)), "target_leak").level == "critical"
    refute find(Data.check(x, y.(0.5)), "target_leak")

    # Of 12 rows and thousands of columns, one follows anything.
    {wide, key} = Nx.Random.normal(Nx.Random.key(6), shape: {12, 20_000})
    {y, _} = Nx.Random.normal(key, shape: {12})
    refute find(Data.check(wide, y), "target_leak")
  end

  test "columns alike with NaN in the same rows" do
    {x, _} = Nx.Random.normal(Nx.Random.key(5), shape: {200, 2})
    x = Nx.indexed_put(x, Nx.tensor([[3, 0], [9, 0]]), Nx.tensor([:nan, :nan], type: :f32))
    twice = Nx.concatenate([x, x[[.., 0..0]]], axis: 1)
    assert Data.check(twice).same_columns == [{"feature 2", "feature 0"}]
    other = Nx.indexed_put(twice, Nx.tensor([[4, 2]]), Nx.tensor([:nan], type: :f32))
    assert Data.check(other).same_columns == []
  end

  test "as long as it has to take, in rows and in columns" do
    # A list looked up once a row (or column) took 156 s for a million rows with classes, and
    # 74 s for 20,000 columns.
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), shape: {120_000, 2})
    y = Nx.remainder(Nx.iota({120_000}), 2)
    {us, _} = :timer.tc(fn -> Data.check(x, y) end)
    assert us < 20_000_000
    {wide, _} = Nx.Random.uniform(Nx.Random.key(5), shape: {20, 12_000})
    {us, _} = :timer.tc(fn -> Data.check(wide, test: wide) end)
    assert us < 10_000_000
  end

  test "integer data and plain labels" do
    x = Nx.tensor([[1, 2], [1, 2], [3, 4], [5, 6]], type: :u8)
    r = Data.check(x)
    assert r.classes == nil
    assert r.duplicates.rows == 1 and r.duplicates.conflicting == 0
    assert Enum.all?(r.features, &(&1.bad == 0))

    assert_raise ArgumentError, ~r/2 names/, fn -> Data.check(x, nil, features: ["a"]) end
    assert_raise ArgumentError, ~r/rows/, fn -> Data.check(x, Nx.tensor([0, 1])) end
  end

  defp ids(report), do: Enum.map(report.findings, & &1.id)
  defp find(report, id), do: Enum.find(report.findings, &(&1.id == id))

  describe "a feature that gives the class away" do
    setup do
      {noise, _} = Nx.Random.normal(Nx.Random.key(8), shape: {600, 3})
      %{noise: noise, names: ["a", "b", "c", "after"]}
    end

    test "two classes: by its AUC, and worse the closer it gets", %{noise: noise, names: names} do
      y = Nx.tensor(for i <- 0..599, do: if(rem(i, 4) == 0, do: 1, else: 0))

      report = fn from_class ->
        x = Nx.concatenate([noise, Nx.new_axis(from_class, 1)], axis: 1)
        Data.check(x, y, features: names, classes: ["stays", "leaves"])
      end

      # A score given after they left, with some noise: 2.7 sd apart.
      r = report.(Nx.add(Nx.multiply(y, 2.7), noise[[.., 0]]))

      assert [%{name: "after", class: class, auc: auc, alone: alone, base: 0.75} | _] =
               r.separations

      assert class in [0, 1] and auc > 0.9 and auc < 0.99 and alone > 0.85
      assert %{level: "warning", title: title, detail: detail} = find(r, "target_leak")
      assert title == "Features that almost give the class away"
      assert detail =~ "(after, AUC 0.9"
      assert detail =~ "Always saying the most common class gets 75.0%."

      r = report.(Nx.multiply(y, 10))

      assert %{level: "critical", title: "Features that give the class away"} =
               find(r, "target_leak")

      # A good feature is not a leak.
      refute "target_leak" in ids(report.(Nx.add(y, noise[[.., 0]])))
    end

    test "each feature against the most common class of the rows where it has a value" do
      y = for i <- 0..599, do: rem(i, 3)
      # The first tells class 0 alone. The second all of them, without an order, and is
      # missing in half of the rows of class 0.
      first = for c <- y, do: if(c == 0, do: 1.0, else: 0.0)

      second =
        for {c, i} <- Enum.with_index(y) do
          k = rem(div(i, 3), 4)
          if c == 0 and k < 2, do: :nan, else: if(rem(k, 2) == 0, do: c, else: 5 - c)
        end

      x = Nx.stack([Nx.tensor(first), Nx.tensor(second, type: :f32)], axis: 1)
      r = Data.check(x, Nx.tensor(y), features: ["first", "second"])

      assert [%{name: "first", base: third}, %{name: "second", base: 0.4, alone: 1.0}] =
               r.separations

      assert_in_delta third, 1 / 3, 1.0e-9

      assert find(r, "target_leak").detail =~
               "Always saying the most common class gets 40.0% of those."
    end

    test "more classes: an index of the class, whose middle has an AUC of 0.5", c do
      y = Nx.tensor(for i <- 0..599, do: rem(i, 3))
      x = Nx.concatenate([c.noise, Nx.new_axis(Nx.multiply(y, 7), 1)], axis: 1)
      r = Data.check(x, y, features: c.names)
      assert hd(r.separations).alone == 1.0
      assert find(r, "target_leak").detail =~ "100.0% of the rows (after)"

      # One class far from the others is an easy class, not a leak.
      far = Nx.multiply(Nx.equal(y, 0), 10)
      x = Nx.concatenate([c.noise, Nx.new_axis(far, 1)], axis: 1)
      refute "target_leak" in ids(Data.check(x, y, features: c.names))
    end
  end

  test "classes with other shares in the test set" do
    labels = fn counts -> Nx.tensor(for {k, c} <- Enum.with_index(counts), _ <- 1..k, do: c) end
    x = fn y -> Nx.iota({Nx.size(y), 2}, type: :f32) end

    check = fn train, test ->
      {y, yt} = {labels.(train), labels.(test)}
      find(Data.check(x.(y), y, test: {x.(yt), yt}), "class_shift")
    end

    assert %{level: "warning", detail: detail} = check.([260, 740], [375, 625])
    assert detail =~ "Class 0 is 26.0% of the training rows and 37.5% of the test's"
    assert %{level: "info"} = check.([2600, 7400], [330, 670])
    # What chance does: between few rows, and between many.
    assert check.([260, 740], [14, 26]) == nil
    assert check.([26_00, 74_00], [275, 725]) == nil
    # Ten classes, split at random.
    assert check.(List.duplicate(100, 10), [12, 8, 10, 14, 6, 9, 11, 10, 13, 7]) == nil
  end

  test "test texts that hold the ids of another text are said, and are no copies" do
    x = Nx.tensor(for i <- 1..60, do: [i, rem(i, 7) + 300, 1, 0, 0])
    text = for i <- 1..60, do: "word#{i} thing#{rem(i, 7)} red"
    other = for i <- 1..20, do: "word#{i} thing#{rem(i, 7)} #{if i > 5, do: "blue", else: "red"}"
    r = Data.check(x, nil, test: x[0..19], text: text, test_text: other)
    assert r.leakage.rows == 5 and r.leakage.merged.rows == 15
    assert %{level: "warning", detail: detail} = find(r, "merged_test")
    assert detail =~ "15 test rows (75.0%) hold the ids of a training text that is another"
    assert detail =~ "“word6 thing6 blue” (test row 5) and “word6 thing6 red” (row 5)"
    r = Data.check(x, nil, test: x[0..19], text: text, test_text: Enum.take(text, 20))
    assert r.leakage.merged.rows == 0 and find(r, "merged_test") == nil
  end

  test "ids of words are names, not measures" do
    # Sentences of 4 to 12 words out of 5000, rare ones far apart, 0 to pad.
    {ids, _} = Nx.Random.uniform(Nx.Random.key(2), shape: {300, 12})
    ids = ids |> Nx.pow(4) |> Nx.multiply(4999) |> Nx.floor() |> Nx.add(1) |> Nx.as_type(:s64)
    length = Nx.tensor(for i <- 0..299, do: [4 + rem(i, 9)])
    x = Nx.select(Nx.less(Nx.iota({300, 12}, axis: 1), length), ids, 0)
    y = Nx.tensor(for i <- 0..299, do: rem(i, 2))

    r = Data.check(x, y, test: {x[0..1], y[0..1]})
    assert r.tokens and r.drift == [] and r.outliers == [] and r.separations == []
    # Copies are still copies.
    assert ids(r) == ["leakage"]

    r = Data.check(x, y, tokens: false)
    refute r.tokens
    assert "outliers" in ids(r)
    refute Data.check(x, y, features: Enum.map(1..12, &"f#{&1}")).tokens
    refute Data.check(Nx.as_type(x, :f32), y).tokens
    # An integer table, each column with its own unit.
    table = Nx.tensor(for i <- 0..299, do: [rem(i, 80), 20_000 + i * 100, rem(i, 5), rem(i, 2)])
    refute Data.check(table, y).tokens

    # A small vocabulary, or letters: with the texts, ids too.
    few = Nx.remainder(x, 60)
    text = for i <- 0..299, do: "text #{i}"
    refute Data.check(few, y).tokens
    r = Data.check(few, y, text: text)
    assert r.tokens and r.outliers == []
    refute Data.check(few, y, text: text, tokens: false).tokens
    refute Data.check(few, y, text: text, features: Enum.map(1..12, &"f#{&1}")).tokens
    # Not the answers of a form, from 0 to 10, with what each one wrote.
    refute Data.check(Nx.remainder(x, 11), y, text: text).tokens

    assert_raise ArgumentError, ~r/tokens: is true or false/, fn ->
      Data.check(x, y, tokens: 5)
    end
  end

  test "what is not worth a word" do
    # A flag that is on in 1 row of 100 is far from its mean, and not an extreme value.
    {noise, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {1000, 1})
    flag = Nx.equal(Nx.remainder(Nx.iota({1000, 1}), 100), 0)
    assert ids(Data.check(Nx.concatenate([noise, flag], axis: 1))) == []

    # A count has many rows at its smallest value, and at the ones next to it.
    counts = Nx.tensor(for i <- 0..999, do: 1 + div(rem(i * 37, 1000), 12))
    refute "target_capped" in ids(Data.check(noise, counts, task: :regression))
    cut = Nx.min(counts, 60)
    assert "target_capped" in ids(Data.check(noise, cut, task: :regression))

    # 3 copies in 1000 test rows do not change the score.
    y = Nx.broadcast(0, {1000})
    {other, _} = Nx.Random.uniform(Nx.Random.key(5), shape: {1000, 1})

    level =
      &find(
        Data.check(noise, y, test: {Nx.put_slice(other, [0, 0], noise[0..(&1 - 1)]), y}),
        "leakage"
      ).level

    assert Enum.map([3, 20, 60], level) == ["info", "warning", "critical"]
  end

  test "a rare class: no certainty from a few rows of it" do
    # The last 14 of 5000 rows are of the rare class, one of them far down the order.
    n = 5000
    y = for i <- 1..n, do: if(i > n - 14, do: 1, else: 0)
    order = for i <- 1..n, do: if(i == n - 5, do: 4500.5, else: i / 1)
    level = fn x, y -> Enum.find(Data.check(x, y).findings, &(&1.id == "target_leak")).level end
    {noise, _} = Nx.Random.normal(Nx.Random.key(3), shape: {n})
    r = Data.check(Nx.stack([Nx.tensor(order), noise], axis: 1), Nx.tensor(y))
    assert hd(r.separations).auc >= 0.99
    assert level.(Nx.stack([Nx.tensor(order), noise], axis: 1), Nx.tensor(y)) == "warning"
    # All of them in order: nothing is loose there.
    assert level.(Nx.stack([Nx.iota({n}), noise], axis: 1), Nx.tensor(y)) == "critical"
  end

  describe "widget" do
    import Kino.Test

    setup :configure_livebook_bridge

    test "checks in the background, then sends the report" do
      {x, y, xt, yt} = planted()
      widget = Tycho.Kino.Data.new(x, y, test: {xt, yt}, features: ~w(a b c d e))

      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert view.rows == 400 and view.test_rows == 100

      assert Enum.find(view.features, &(&1.name == "b")) |> Map.has_key?(:shift) or
               Enum.find(view.features, &(&1.name == "a")) |> Map.has_key?(:shift)

      # Values of the rows the report names, with their labels.
      assert 42 in view.train.rows
      i = Enum.find_index(view.train.rows, &(&1 == 42))
      assert Enum.at(Enum.at(view.train.values, i), 0) == 40.0
      assert view.test.rows |> Enum.member?(0)

      # A later client gets it on connect.
      assert %{status: "done"} = connect(widget)
    end

    test "images: pictures of the rows and of the class means" do
      {x, _} = Nx.Random.uniform(Nx.Random.key(4), shape: {40, 5, 5})
      y = Nx.iota({40}) |> Nx.remainder(4)
      widget = Tycho.Kino.Data.new(x, y)
      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert view.image and view.means.images.w == 5 and length(view.means.classes) == 4
      assert length(view.train.images.data) == length(view.train.rows)
      assert length(view.train.labels) == length(view.train.rows)
    end

    test "a NaN among the labels leaves the other rows their names" do
      {x, _} = Nx.Random.normal(Nx.Random.key(4), shape: {60, 3})
      x = Nx.indexed_put(x, Nx.tensor([[0, 0], [1, 0]]), Nx.tensor([50.0, 60.0]))
      y = Nx.tensor([:nan | for(i <- 1..59, do: rem(i, 2) / 1)])
      widget = Tycho.Kino.Data.new(x, y, classes: ~w(no yes))
      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      named = Map.new(Enum.zip(view.train.rows, view.train.labels))
      assert named[0] == "nan" and named[1] == "yes"

      assert Enum.all?(Map.delete(named, 0), fn {row, name} ->
               name == Enum.at(~w(no yes), rem(row, 2))
             end)
    end

    test "copies beyond those of chance reach the browser, and so does what only the test has" do
      :rand.seed(:exsss, {1, 2, 3})

      row = fn ->
        [Enum.random(20..70), Enum.random(0..1), Enum.random(1..5), Enum.random(1..40), 2]
      end

      rows = for _ <- 1..3000, do: row.()
      test = Enum.take(rows, 120) ++ for(_ <- 1..800, do: row.())
      test = Enum.map(test, &List.replace_at(&1, 4, 3))
      report = Data.check(Nx.tensor(rows)[[.., 0..3]], nil, test: Nx.tensor(test)[[.., 0..3]])
      leak = Enum.find(report.findings, &(&1.id == "leakage"))
      assert report.leakage.expected > 100 and leak.detail =~ "Chance makes about"

      widget = Tycho.Kino.Data.new(Nx.tensor(rows), nil, test: Nx.tensor(test))
      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert %{constant: true, test_min: 3.0, test_max: 3.0} = List.last(view.features)
      # JSON has no tuples.
      refute Enum.any?(view.features, fn f -> Enum.any?(Map.values(f), &is_tuple/1) end)
    end

    test "several labels a row, by their names" do
      {x, _} = Nx.Random.normal(Nx.Random.key(4), shape: {60, 3})
      x = Nx.indexed_put(x, Nx.tensor([[0, 0], [1, 0], [2, 0]]), Nx.tensor([50.0, 60.0, 70.0]))
      y = Nx.tensor(for i <- 0..59, do: [rem(i, 2), div(rem(i, 4), 2)])
      widget = Tycho.Kino.Data.new(x, y, classes: ~w(drama war))
      assert_broadcast_event(widget, "report", %{status: "done"} = view, 5000)
      assert view.classes == nil
      assert Enum.map(view.labels.each, &{&1.name, &1.train}) == [{"drama", 30}, {"war", 30}]
      named = Map.new(Enum.zip(view.train.rows, view.train.labels))
      assert %{0 => "(none)", 1 => "drama", 2 => "war"} = named
      assert Enum.all?(named, fn {row, name} -> rem(row, 4) != 3 or name == "drama, war" end)
    end

    test "wrong arguments raise in the cell; an error in the check is shown" do
      assert_raise ArgumentError, ~r/at least 2 rows/, fn ->
        Tycho.Kino.Data.new(Nx.tensor([[1.0]]))
      end

      assert_raise ArgumentError, ~r/unknown option :tset \(did you mean :test\?\)/, fn ->
        Tycho.Kino.Data.new(Nx.iota({4, 2}), tset: Nx.iota({2, 2}))
      end

      widget = Tycho.Kino.Data.new(Nx.iota({4, 2}), test: Nx.iota({2, 3}))
      assert_broadcast_event(widget, "report", %{status: "error", message: msg}, 5000)
      assert msg =~ "different sizes"
    end
  end

  test "a feature that orders the rows of a rare class, without a rule that gets more right" do
    n = 6000
    y = for i <- 0..(n - 1), do: if(rem(i, 100) == 0, do: 1, else: 0)
    {noise, _} = Nx.Random.normal(Nx.Random.key(1), shape: {n, 2})
    given = noise[[.., 0]] |> Nx.add(Nx.multiply(Nx.tensor(y), 2.6))
    x = Nx.stack([given, noise[[.., 1]]], axis: 1)
    r = Data.check(x, Nx.tensor(y), features: ["V14", "V2"], classes: ["normal", "fraud"])
    f = Enum.find(r.findings, &(&1.id == "target_leak"))
    assert f.detail =~ "in the right order" and f.detail =~ "V14"
    refute f.detail =~ "a rule gets right"
  end

  test "columns that repeat another, and names that repeat" do
    {x, _} = Nx.Random.normal(Nx.Random.key(4), shape: {50, 3})
    x = Nx.concatenate([x, x[[.., 1..1]]], axis: 1)
    r = Data.check(x, features: ["a", "mean", "b", "mean"])
    assert r.same_columns == [{"mean (column 3)", "mean (column 1)"}]
    f = Enum.find(r.findings, &(&1.id == "same_columns"))
    assert f.level == "info" and f.detail =~ "1 column says the same as another"
    assert Data.check(x[[.., 0..2]]).same_columns == []
  end

  test "ids of the test set that training never shows" do
    ids = fn users -> Nx.tensor(for u <- users, m <- 0..9, do: [u, m]) end
    train = ids.(0..39)
    r = Data.check(train, test: ids.(30..49), features: ["user", "movie"])
    assert [%{name: "user", rows: 100, values: 10, share: 0.5}] = r.unseen
    f = Enum.find(r.findings, &(&1.id == "unseen"))
    assert f.level == "warning" and f.title == "Values of user never seen in training"
    assert f.detail =~ "100 of the 200 test rows (50.0%)" and f.hint =~ "embedding"

    # Amounts that hardly repeat are new in every row, and say nothing.
    amounts = &(Nx.iota({200, 1}) |> Nx.multiply(7) |> Nx.add(&1))
    assert Data.check(amounts.(0), test: amounts.(1)).unseen == []

    # In a table of floats, for the columns beside it, an id is an id still; 4.5 is none.
    floats = &Nx.as_type(&1, :f32)

    assert [%{name: "feature 0", rows: 100, values: 10}] =
             Data.check(floats.(train), test: floats.(ids.(30..49))).unseen

    assert Data.check(floats.(train), test: Nx.divide(ids.(30..49), 2)).unseen == []

    # The ages of 80 people hold some that 300 others do not: as many as the training set has
    # of a single person. And most payments are 0, the others all different.
    :rand.seed(:exsss, {1, 2, 3})
    ages = fn n -> for(_ <- 1..n, do: [round(40 + 12 * :rand.normal())]) |> Nx.tensor() end

    paid = fn n ->
      for(_ <- 1..n, do: [max(0, :rand.uniform(6000) - 5000)]) |> Nx.tensor()
    end

    for of <- [ages, paid],
        _ <- 1..30,
        do: assert(Data.check(of.(300), test: of.(80)).unseen == [])

    # Of a text, the words of all the positions together.
    text = fn from -> Nx.iota({200, 5}) |> Nx.remainder(300) |> Nx.add(from) end
    assert [%{name: nil, values: 100}] = Data.check(text.(0), test: text.(100)).unseen
    assert Data.check(text.(0), test: text.(0)).unseen == []
  end

  test "windows of a series are not pictures, and say their step" do
    {x, _} = Nx.Random.normal(Nx.Random.key(5), shape: {60, 24, 2})
    r = Data.check(x, features: ["count", "temp"])
    assert r.image == nil and r.pixels == nil
    assert Enum.take(r.names, 3) == ["count (step 1)", "temp (step 1)", "count (step 2)"]
    assert Data.check(x).names |> Enum.at(3) == "feature 1 (step 2)"
    assert Data.check(x, image: true).image == {24, 2, 1, :last}
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), shape: {60, 8, 8})
    assert Data.check(x).image == {8, 8, 1, :last}
  end
end

defmodule Tycho.DataTargetTest do
  use ExUnit.Case, async: true

  alias Tycho.Data

  # A price from size and age; a cap at 5; a few typos; a leaky column.
  defp data(n, seed) do
    {x, _} = Nx.Random.uniform(Nx.Random.key(seed), 0.0, 1.0, shape: {n, 2})
    {noise, _} = Nx.Random.normal(Nx.Random.key(seed + 1), 0.0, 0.1, shape: {n})
    y = x |> Nx.dot(Nx.tensor([4.0, -1.0])) |> Nx.add(2.0) |> Nx.add(noise) |> Nx.min(5.0)
    {x, y}
  end

  defp find(r, id), do: Enum.find(r.findings, &(&1.id == id))

  test "a numeric target: distribution, cap, far values, leakage, shift" do
    {x, y} = data(600, 1)
    y = y |> Nx.put_slice([0], Nx.tensor([-40.0, -30.0]))
    leak = y |> Nx.multiply(1.01) |> Nx.new_axis(1)
    x = Nx.concatenate([x, leak], axis: 1)
    {xt, yt} = data(200, 7)
    yt = Nx.add(yt, 1.0)
    xt = Nx.concatenate([xt, Nx.new_axis(yt, 1)], axis: 1)

    r = Data.check(x, y, test: {xt, yt}, features: ["size", "age", "assessed"])
    assert r.classes == nil
    t = r.target
    assert t.train.n == 600 and t.test.n == 200
    assert t.train.median > 2 and t.test.mean > t.train.mean
    assert length(t.histogram.train) == 30 and Enum.sum(t.histogram.test) == 200
    assert t.ks > 0.1
    assert t.capped.side == :max and t.capped.value == 5.0 and t.capped.rows >= 5
    assert t.outliers.count >= 2
    assert Enum.map(Enum.take(t.outliers.rows, 2), & &1.row) |> Enum.sort() == [0, 1]
    assert [%{name: "assessed", spearman: s} | _] = t.correlations
    assert s > 0.95
    size = Enum.find(t.correlations, &(&1.name == "size"))
    # Two typos pull Pearson down; ranks do not care.
    assert size.spearman > 0.8 and size.spearman > size.pearson

    ids = Enum.map(r.findings, & &1.id)

    for id <- ~w(target_leak target_capped target_outliers target_shift),
        do: assert(id in ids, "#{id} missing from #{inspect(ids)}")

    assert hd(r.findings).id in ["target_leak", "leakage"]
  end

  test "ties: in the distribution gap, in the ranks, and a mass at zero" do
    # Ratings from 1 to 5, in the same proportions in train and test: no gap, though
    # walking through each run of equal values would find one in its middle.
    ratings = fn n -> Nx.remainder(Nx.iota({n}), 5) |> Nx.add(1) |> Nx.as_type(:f32) end
    {u, _} = Nx.Random.uniform(Nx.Random.key(4), 0.0, 1.0, shape: {200, 1})
    r = Data.check(u, ratings.(200), test: {u[0..49], ratings.(50)}, task: :regression)
    assert r.target.ks < 1.0e-9
    refute "target_shift" in Enum.map(r.findings, & &1.id)

    # A 0/1 feature that splits the target in two: with tied ranks shared, Spearman is
    # √3/2 (0.866); ranking the ties by row position would give 0.75.
    b = Nx.remainder(Nx.iota({200}), 2) |> Nx.as_type(:f32)
    {noise, _} = Nx.Random.uniform(Nx.Random.key(5), 0.0, 0.5, shape: {200})
    r = Data.check(Nx.new_axis(b, 1), Nx.add(b, noise), features: ["owner"])
    assert [%{name: "owner", spearman: s}] = r.target.correlations
    assert_in_delta s, 0.866, 0.01

    # 30% of zeros, then a spread of values: a mass at zero, not a cap.
    i = Nx.iota({200}, type: :f32)
    y = Nx.select(Nx.less(i, 60), 0.0, Nx.divide(i, 10))
    r = Data.check(Nx.new_axis(i, 1), y)
    assert r.target.capped.side == :min and r.target.capped.rows == 60
    zero = Enum.find(r.findings, &(&1.id == "target_capped"))
    assert zero.title =~ "exactly zero" and zero.level == "info"
  end

  test "the task decides when the target looks like classes" do
    x = Nx.iota({100, 2}, type: :f32)
    ratings = Nx.remainder(Nx.iota({100}), 5) |> Nx.add(1)

    assert Data.check(x, ratings).target == nil
    r = Data.check(x, ratings, task: :regression)
    assert r.classes == nil and r.target.train.min == 1.0 and r.target.train.max == 5.0

    assert_raise ArgumentError, ~r/one value per row/, fn ->
      Data.check(x, Nx.iota({100, 2}, type: :f32), task: :regression)
    end

    assert_raise ArgumentError, ~r/task must be/, fn -> Data.check(x, ratings, task: :ranking) end
  end

  describe "who the rows are of" do
    # 60 rows, 3 of each of 20 people; the test set has 10 rows of 5 of them and 5 new.
    defp people do
      {x, key} = Nx.Random.normal(Nx.Random.key(2), shape: {60, 4})
      {xt, _} = Nx.Random.normal(key, shape: {15, 4})
      {x, xt, for(i <- 0..59, do: "p#{div(i, 3)}"), for(i <- 0..14, do: "p#{15 + div(i, 2)}")}
    end

    test "the same person in train and test is the first thing it says" do
      {x, xt, train, test} = people()
      y = Nx.remainder(Nx.iota({60}), 2)
      opts = [test: {xt, Nx.remainder(Nx.iota({15}), 2)}, group: {"person", train}]
      r = Data.check(x, y, opts ++ [test_group: test])

      assert %{name: "person", train: 20, test: 8, shared: 5, shared_rows: 10} = r.groups
      assert [%{id: "group_leakage", level: "critical"} = f | _] = r.findings
      assert f.title == "The same person in train and test"
      assert f.detail =~ "10 of the 15 test rows (66.7%)"
      assert f.detail =~ "5 of the 8 in the test set (p15, p16, p17, p18, p19)"

      # Split by person there is nothing to say, and a row without a label is on its own.
      for labels <- [List.duplicate("new", 15), List.duplicate(nil, 15)] do
        r = Data.check(x, y, opts ++ [test_group: labels])
        assert r.groups.shared == 0
        refute "group_leakage" in Enum.map(r.findings, & &1.id)
      end
    end

    test "labels come as a tensor, a column or a function of the row" do
      {x, xt, _, _} = people()
      ids = Nx.quotient(Nx.iota({60, 1}), 3)
      x = Nx.concatenate([x, ids], axis: 1)
      xt = Nx.concatenate([xt, Nx.broadcast(4, {15, 1})], axis: 1)
      names = ~w(a b c d who)

      for {group, extra, name} <- [
            {Nx.flatten(ids), [test_group: Nx.broadcast(4, {15})], "group"},
            {{:feature, "who"}, [], "who"},
            {{:feature, 4}, [], "who"},
            {&List.last/1, [], "group"},
            {{"person", {:feature, 4}}, [], "person"}
          ] do
        r = Data.check(x, nil, [test: xt, features: names, group: group] ++ extra)
        assert %{name: ^name, train: 20, shared: 1, shared_rows: 15} = r.groups
      end
    end

    test "without a test set it says that the rows go together" do
      {x, _, train, _} = people()
      r = Data.check(x, nil, group: {"person", train})
      f = Enum.find(r.findings, &(&1.id == "grouped"))
      assert f.detail == "60 rows of 20 different ones (person)."

      refute Enum.any?(
               Data.check(x, nil, group: Enum.to_list(1..60)).findings,
               &(&1.id == "grouped")
             )
    end

    # Each person has 25 rows, one label and about one value: a split of whole people moves
    # the means and the classes far more than one of rows does.
    test "a random split by person is not said to be a bad one" do
      make = fn people, from, sick, extra ->
        rows =
          for p <- 1..people, i <- 1..25 do
            {[:math.sin(from + p * 7.3) + extra, :math.sin(i * p * 1.7)],
             if(rem(p * 7, 10) < sick, do: 1, else: 0), "p#{from + p}"}
          end

        {x, y, g} =
          {Enum.map(rows, &elem(&1, 0)), Enum.map(rows, &elem(&1, 1)),
           Enum.map(rows, &elem(&1, 2))}

        {Nx.tensor(x), Nx.tensor(y), g}
      end

      found = fn {x, y, g}, {xt, yt, gt}, opts ->
        opts = if opts[:group] == false, do: [], else: [group: {"person", g}, test_group: gt]
        Data.check(x, y, [test: {xt, yt}] ++ opts).findings
      end

      level = fn findings, id -> Enum.find_value(findings, &(&1.id == id && &1.level)) end
      # 3 in 10 people of 40 are sick, and 5 of 10.
      {train, test} = {make.(40, 0, 3, 0.0), make.(10, 100, 5, 0.45)}

      rows = found.(train, test, group: false)
      assert level.(rows, "class_shift") == "warning"
      assert level.(rows, "drift") == "warning"

      people = found.(train, test, [])
      assert level.(people, "class_shift") == "info"
      f = Enum.find(people, &(&1.id == "class_shift"))
      assert f.detail =~ "a random split by person may do that, with 40 in training and 10 in"
      assert level.(people, "drift") == "info"

      # With 400 and 100 of them, chance does not.
      many = found.(make.(400, 0, 2, 0.0), make.(100, 1000, 6, 1.0), [])
      assert level.(many, "class_shift") == "warning"
      assert level.(many, "drift") == "warning"
    end

    test "a blank name is nobody" do
      {x, xt, train, _} = people()
      blank = &List.replace_at(&1, 0, "")
      new = blank.(for i <- 1..15, do: "new#{i}")

      assert Data.check(x, nil, test: xt, group: blank.(train), test_group: new).groups.shared ==
               0
    end

    test "5 and 5.0 and \"5\" are the same, and NaN is nobody" do
      {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {40, 2})
      who = for i <- 0..39, do: div(i, 4)
      shared = fn a, b -> Data.check(x, test: x, group: a, test_group: b).groups.shared end
      assert shared.(who, Nx.tensor(who, type: :f32)) == 10
      assert shared.(who, Enum.map(who, &to_string/1)) == 10
      assert shared.(who, Enum.map(who, &(&1 + 0.5))) == 0
      nan = Nx.tensor([:nan, :nan | Enum.drop(who, 2)], type: :f32)
      assert shared.(nan, Nx.broadcast(Nx.tensor(:nan), {40})) == 0
    end

    test "what does not fit is refused" do
      {x, xt, train, test} = people()

      refused = fn message, opts ->
        assert_raise(ArgumentError, message, fn -> Data.check(x, nil, opts) end)
      end

      refused.(~r/the test rows need their labels too/, test: xt, group: train)
      refused.(~r/there is no test set/, group: train, test_group: test)
      refused.(~r/group: says it|group: of those of x/, test: xt, test_group: test)

      refused.(~r/test_group: has 60 labels, but there are 15 rows/,
        test: xt,
        group: train,
        test_group: train
      )

      # An id of nine digits is another one in f32.
      refused.(~r/group: numbers this large are rounded in f32/,
        group: Nx.add(Nx.iota({60}, type: :f32), 123_456_789)
      )

      refused.(~r/no feature "who"/, group: {:feature, "who"})
      refused.(~r/expects a label per row/, group: :person)
    end
  end

  test "images almost the same in train and test, apart from exact copies" do
    {mix, _} = Nx.Random.normal(Nx.Random.key(21), shape: {503, 8})

    wave = fn a, b ->
      for(y <- 0..7, x <- 0..7, do: :math.cos(a * y / 3) * :math.cos(b * x / 3))
    end

    waves = Nx.tensor(for a <- 0..2, b <- 0..2, a + b > 0, do: wave.(a, b))
    all = mix |> Nx.dot(waves) |> Nx.multiply(0.1) |> Nx.reshape({503, 8, 8})
    x = all[0..499]
    y = Nx.remainder(Nx.iota({500}), 2)

    # One copy, one brighter with another label, and two that are no one's.
    test = Nx.concatenate([x[4..4], x[5..5] |> Nx.multiply(0.9) |> Nx.add(0.1), all[500..501]])
    r = Data.check(x, y, test: {test, Nx.tensor([0, 0, 1, 1])}, near: true)

    assert r.leakage.pairs == [[0, 4]]
    assert %{rows: 1, searched: 4, of: 4, pairs: [[1, 5, _]], disagree: 1, group: nil} = r.near
    f = Enum.find(r.findings, &(&1.id == "near_copies"))
    assert f.level == "critical"
    assert f.title == "Test images that look almost the same as a training one"
    assert f.detail =~ "or two things that only look alike"
    assert f.detail =~ "1 of the 4 test images (25.0%)"
    assert f.detail =~ "One pair has two different labels"

    # By default only with a backend for it, and never with a NaN, or in a table.
    assert Data.check(x, y, test: test).near == nil
    assert Data.check(Nx.reshape(x, {500, 64}), y, near: true).near == nil
    bad = Nx.indexed_put(x, Nx.tensor([[0, 0, 0]]), Nx.tensor([:nan], type: :f32))
    assert Data.check(bad, y, near: true).near == nil
    assert_raise ArgumentError, ~r/near: is true or false/, fn -> Data.check(x, y, near: :all) end
  end

  test "a table with more columns than rows, and columns too small for f32" do
    {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {30, 40})
    x = Nx.multiply(x, Nx.tensor([1.0e-20, 1.0e-12] ++ List.duplicate(1.0, 38)))
    r = Data.check(x, Nx.remainder(Nx.iota({30}), 2))
    assert Enum.find(r.findings, &(&1.id == "wide")).detail =~ "40 columns for 30 rows"
    assert Enum.find(r.findings, &(&1.id == "scale")).hint =~ "2 features would become 0"

    r = Data.check(x[[.., 5..9]], Nx.remainder(Nx.iota({30}), 2))
    refute Enum.any?(r.findings, &(&1.id in ["wide", "scale"]))
  end

  test "customers who never bought are equal rows, and not copies" do
    :rand.seed(:exsss, {3, 1, 4})
    # Three amounts in cents, all 0 for a third of the customers.
    row = fn i ->
      if rem(i, 3) == 0, do: [0.0, 0.0, 0.0], else: for(_ <- 1..3, do: :rand.uniform() * 900)
    end

    x = Nx.tensor(for(i <- 1..600, do: row.(i)), type: :f32)
    t = Nx.tensor(for(i <- 1..150, do: row.(i)), type: :f32)
    y = Nx.tensor(for i <- 1..600, do: rem(div(i, 7), 2))
    r = Data.check(x, y, test: t)

    assert %{level: "info", detail: detail} = find(r, "leakage")
    assert detail =~ "all of them are the same row, which the training set has 200 times"
    assert %{level: "info"} = find(r, "duplicates")
    assert %{level: "info", hint: hint} = find(r, "conflicting")
    refute hint =~ "mislabeled"

    # Rows of all kinds that are in both are copies.
    r = Data.check(x, y, test: Nx.concatenate([t, x[0..59]]))
    assert %{level: "critical", detail: detail} = find(r, "leakage")
    assert detail =~ "exactly the values of a training row"
  end

  test "a flag that is 1 or blank is no constant, and a rule says of which rows it is" do
    :rand.seed(:exsss, {3, 1, 5})
    coupon = for i <- 1..400, do: if(rem(i, 5) == 0, do: 1.0, else: :nan)
    x = Nx.tensor(for(c <- coupon, do: [c, :rand.normal()]), type: :f32)
    r = Data.check(x, nil, features: ["coupon", "age"])
    assert %{title: "Features with one value, or none", detail: detail} = find(r, "constant")
    assert detail == "coupon is 1.0 or not a number (in 320 rows)."

    # A measure that few have, and that gives those away.
    y = for i <- 1..1000, do: if(rem(i, 3) == 0, do: 1, else: 0)

    lab =
      for {l, i} <- Enum.with_index(y, 1),
          do: if(rem(i, 10) == 0, do: l + :rand.uniform(), else: :nan)

    x = Nx.tensor(for(v <- lab, do: [v, :rand.normal()]), type: :f32)
    detail = find(Data.check(x, Nx.tensor(y), features: ["lab", "age"]), "target_leak").detail
    assert detail =~ "% of the 100 rows that have it (lab, AUC 1.0)"
    assert detail =~ "were left out"
  end

  test "what is said of a target that a few rows, a count or f32 explain" do
    :rand.seed(:exsss, {3, 1, 6})

    check =
      &Data.check(Nx.tensor(Enum.map(&1, fn v -> [v] end), type: :f32), &2, task: :regression)

    normal = fn n, m, s -> for _ <- 1..n, do: m + s * :rand.normal() end
    ids = fn r -> Enum.map(r.findings, & &1.id) end

    # The totals, left at the end of the file.
    {a, b} = {normal.(200, 10, 1), normal.(200, 50, 5)}
    r = check.(a ++ [Enum.sum(a)], Nx.tensor(b ++ [Enum.sum(b)]))
    assert "far_rows" in ids.(r)
    refute "target_leak" in ids.(r)
    refute "target_skew" in ids.(r)
    # One that follows it has the ranks as well.
    assert "target_leak" in ids.(check.(a, Nx.tensor(Enum.map(a, &(&1 * 3)))))

    # Orders of a customer: 1 or more.
    orders = for _ <- 1..2000, do: 1.0 + trunc(:math.exp(1.3 * :rand.normal()))
    r = check.(normal.(2000, 0, 1), Nx.tensor(orders))

    assert %{level: "info", title: "Many targets have the smallest value"} =
             find(r, "target_capped")

    # Seconds since 1970.
    times = Nx.tensor(for(i <- 1..100, do: 1.7e9 + rem(i, 40)), type: :f64)
    assert find(check.(a |> Enum.take(100), times), "target_constant").title =~ "in f32"
  end

  test "named classes are classes, however many" do
    x = Nx.iota({200, 2}, type: :f32)
    y = Nx.remainder(Nx.iota({200}), 50)
    assert Data.check(x, y).classes == nil

    r = Data.check(x, y, classes: for(c <- 0..49, do: "c#{c}"), test: {x, y})
    assert length(r.classes) == 50 and hd(r.classes).name == "c0" and r.target == nil
    assert length(Data.check(x, y, task: :classification).classes) == 50
    # Names for something that is not whole numbers change nothing.
    assert Data.check(x, Nx.divide(y, 7), classes: ["a"]).target
  end
end

defmodule Tycho.DataLabelsTest do
  use ExUnit.Case, async: true

  alias Tycho.Data

  defp ids(report), do: Enum.map(report.findings, & &1.id)
  defp find(report, id), do: Enum.find(report.findings, &(&1.id == id))

  describe "several labels a row" do
    # Each label of `shares` on its own, with features that say nothing of them.
    defp labeled(n, shares, seed) do
      state = :rand.seed_s(:exsss, {seed, 2, 3})

      {rows, _} =
        Enum.map_reduce(1..n, state, fn _, s ->
          Enum.map_reduce(shares, s, fn share, s ->
            {u, s} = :rand.uniform_s(s)
            {if(u < share, do: 1, else: 0), s}
          end)
        end)

      {x, _} = Nx.Random.normal(Nx.Random.key(seed), shape: {n, 4})
      {x, Nx.tensor(rows)}
    end

    @shares [0.4, 0.2, 0.1]

    test "nothing to say of what is as it should be" do
      for seed <- 1..10 do
        {x, y} = labeled(600, @shares, seed)
        test = labeled(150, @shares, seed + 100)
        r = Data.check(x, y, test: test, classes: ~w(a b c))
        assert ids(r) == []
        assert r.classes == nil and r.outputs == nil

        assert Enum.map(r.labels.each, &{&1.name, &1.train, &1.test}) ==
                 Enum.zip([
                   ~w(a b c),
                   y |> Nx.sum(axes: [0]) |> Nx.to_list(),
                   elem(test, 1) |> Nx.sum(axes: [0]) |> Nx.to_list()
                 ])

        a_row = Nx.sum(y, axes: [1])
        assert_in_delta r.labels.a_row, Nx.to_number(Nx.mean(a_row)), 1.0e-6
        assert r.labels.none == Nx.to_number(Nx.sum(Nx.equal(a_row, 0)))
      end
    end

    test "labels that nothing can be learned of" do
      {x, y} = labeled(600, @shares ++ [0.0, 0.0, 1.0, 0.008], 1)
      {xt, yt} = labeled(200, @shares ++ [0.1, 0.0, 1.0, 0.0], 2)
      # The last one is the second again.
      twice = &Nx.concatenate([&1, &1[[.., 1..1]]], axis: 1)
      names = ~w(a b c late never always rare b2)
      r = Data.check(x, twice.(y), test: {xt, twice.(yt)}, classes: names)

      assert ids(r) ==
               ~w(missing_train unused_labels always_labels same_labels rare_labels missing_test)

      assert find(r, "missing_train").detail =~ ~r/^late:/
      assert find(r, "unused_labels").detail =~ ~r/^never:/
      assert find(r, "always_labels").detail =~ ~r/^always:/
      assert find(r, "same_labels").detail =~ ~r/^b2 is on the same \d+ training rows as b\.$/
      assert find(r, "rare_labels").detail =~ ~r/^rare \(\d\)\.$/
      assert find(r, "missing_test").detail =~ ~r/^rare:/
    end

    test "another share of the rows in the test set" do
      {x, y} = labeled(1000, @shares, 1)
      r = Data.check(x, y, test: labeled(300, [0.4, 0.45, 0.1], 2), classes: ~w(a b c))
      assert ids(r) == ["class_shift"]
      assert %{level: "warning", detail: "b is in " <> _} = find(r, "class_shift")
    end

    test "a feature that gives one of them away" do
      {x, y} = labeled(600, @shares, 1)
      given = Nx.add(Nx.multiply(y[[.., 2]], 5), Nx.multiply(x[[.., 1]], 0.5))
      x = Nx.put_slice(x, [0, 1], Nx.new_axis(given, 1))
      r = Data.check(x, y, features: ~w(p q r s), classes: ~w(a b c))
      assert %{level: "critical", detail: detail} = find(r, "target_leak")
      assert detail =~ "(q, for c)"
      assert %{name: "q", class: 2, index: 1, auc: auc} = hd(r.separations)
      assert auc > 0.99
    end

    test "copies are compared by all of their labels" do
      {x, y} = labeled(100, @shares, 1)
      x = Nx.put_slice(x, [50, 0], x[0..9])
      same = Nx.put_slice(y, [50, 0], y[0..9])
      refute "conflicting" in ids(Data.check(x, same))
      other = Nx.put_slice(y, [50, 0], Nx.subtract(1, y[0..9]))
      assert "conflicting" in ids(Data.check(x, other))
    end

    test "what does not fit is refused" do
      {x, y} = labeled(50, @shares, 1)

      assert_raise ArgumentError, ~r/2 names, and y has a column for each of 3/, fn ->
        Data.check(x, y, classes: ["a", "b"])
      end

      assert_raise ArgumentError, ~r/3 columns, a label each, and the test y 2/, fn ->
        Data.check(x, y, test: {x, y[[.., 0..1]]})
      end
    end
  end

  test "a random split of rare classes is not another share of them" do
    :rand.seed(:exsss, {5, 6, 7})

    # Ten classes of a few rows each in thousands, and ten common ones.
    draw = fn n ->
      Nx.tensor(
        for _ <- 1..n do
          if :rand.uniform() < 0.003, do: 9 + :rand.uniform(10), else: :rand.uniform(10) - 1
        end
      )
    end

    x = fn n -> Nx.tensor(for _ <- 1..n, do: [:rand.normal(), :rand.normal()]) end
    ids = fn r -> Enum.map(r.findings, & &1.id) end

    told =
      for _ <- 1..30,
          "class_shift" in ids.(Data.check(x.(2000), draw.(2000), test: {x.(100), draw.(100)})),
          do: 1

    assert length(told) <= 1

    # A test set of three of the classes is.
    y = Nx.remainder(Nx.iota({100}), 3)
    assert "class_shift" in ids.(Data.check(x.(2000), draw.(2000), test: {x.(100), y}))
  end

  test "rows in the order of their answer" do
    :rand.seed(:exsss, {1, 2, 3})
    x = Nx.tensor(for _ <- 1..300, do: [:rand.uniform(), :rand.uniform()])
    sorted = for c <- 0..2, _ <- 1..100, do: c
    ordered = fn y, opts -> Enum.find(Data.check(x, y, opts).findings, &(&1.id == "ordered")) end

    assert %{level: "warning", detail: detail} = ordered.(Nx.tensor(sorted), [])
    assert detail =~ "300 rows are in 3 blocks"
    assert detail =~ "about 200"
    # A few people, each always of one class, one after the other.
    assert ordered.(Nx.tensor(for(p <- 1..15, _ <- 1..20, do: rem(p, 3))), [])

    amounts = for _ <- 1..300, do: :rand.normal()

    assert %{title: "The rows are in the order" <> _} =
             ordered.(Nx.tensor(Enum.sort(amounts)), [])

    for _ <- 1..20, do: refute(ordered.(Nx.tensor(Enum.shuffle(sorted)), []))
    refute ordered.(Nx.tensor(amounts), [])
    # A rare class is far from the next one of it also at random.
    refute ordered.(Nx.tensor(Enum.shuffle([1, 1, 1 | List.duplicate(0, 297)])), [])
  end
end
