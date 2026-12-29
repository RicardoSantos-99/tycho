defmodule Tycho.SlicesTest do
  use ExUnit.Case, async: false

  alias Tycho.Slices

  # Rows [age, inland, noise] and a class; the predictions wrong far more often where
  # age < 2.5 and inland = 1 (60%) than elsewhere (8%).
  defp planted(seed, plant? \\ true) do
    :rand.seed(:exsss, {seed, 2, 3})
    rows = for _ <- 1..3000, do: [:rand.uniform() * 10, Enum.random([0, 1]), :rand.normal()]
    truth = for _ <- rows, do: Enum.random([0, 1, 2])

    predicted =
      for {[age, inland, _], t} <- Enum.zip(rows, truth) do
        p = if plant? and age < 2.5 and inland == 1, do: 0.6, else: 0.08
        if :rand.uniform() < p, do: rem(t + 1, 3), else: t
      end

    {Nx.tensor(rows), Nx.tensor(truth), predicted}
  end

  test "a cut is written so that it takes the same rows as it does" do
    :rand.seed(:exsss, {4, 2, 3})

    for _ <- 1..5_000 do
      # From 0.00001 to 100 thousand, on either side of 0, and as close as a millionth.
      size = 10 ** (:rand.uniform() * 10 - 5)
      below = (:rand.uniform() - 0.5) * size
      cut = below + size * 10 ** (-6 * :rand.uniform())
      {written, ""} = cut |> Slices.edge(below) |> Float.parse()
      assert below < written and written <= cut
    end

    assert Slices.edge(-0.01510145, -0.443) == "-0.0152"
    assert Slices.edge(2.4163, 2.4141) == "2.416"
    assert Slices.edge(30, 29) == "30" and Slices.edge(0.5, nil) == "0.5"

    # A column of few values, standardized: many rows have the cut itself.
    values = Enum.map(1..2000, fn i -> (rem(i * 7, 16) - 7.94) / 2.3 end)
    x = Nx.tensor(Enum.map(values, &[&1]))
    truth = List.duplicate(0, 2000)
    wrong = Enum.map(values, &if(&1 >= 0.02 and :rand.uniform() < 0.6, do: 1, else: 0))
    assert [s | _] = Slices.find(wrong, Nx.tensor(truth), x, features: ["a"]).found
    [_, sign, written] = Regex.run(~r/^a (<|≥) (\S+)$/, s.text)
    {written, ""} = Float.parse(written)

    taken =
      Enum.count(Nx.to_flat_list(x), &if(sign == "<", do: &1 < written, else: &1 >= written))

    assert taken == s.count
  end

  test "finds where the errors concentrate, and nothing in noise" do
    {x, y, predicted} = planted(1)
    r = Slices.find(predicted, y, x, features: ~w(age inland noise), classes: ~w(a b c))

    assert r.task == :classification and r.metric == "error rate" and r.n == 3000
    assert [%{name: "class", labels: ~w(a b c), counts: counts, errors: [_, _, _]}] = r.groupings
    assert Enum.sum(counts) == 3000

    assert [s] = r.found
    assert s.conditions |> Enum.sort() == ["age < 2.415", "inland"]
    assert s.text == "age < 2.415 and inland"
    assert s.count > 300 and s.error > 0.5 and s.lift > 3 and length(s.rows) == s.count

    assert [%{id: "concentrated", level: "warning", title: title}] = r.findings
    assert title =~ "age < 2.415 and inland"

    {x, y, predicted} = planted(2, false)
    r = Slices.find(predicted, y, x)
    assert r.found == []
    assert [%{id: "even", level: "good"}] = r.findings

    # The probabilities work as well as the predicted classes.
    probs = predicted |> Nx.tensor() |> Nx.new_axis(1) |> Nx.equal(Nx.iota({1, 3}))
    assert Slices.find(probs, y, x).error == r.error

    # Nothing is searched on images; the classes are measured.
    images = Nx.broadcast(0.5, {3000, 4, 4, 1})
    r = Slices.find(predicted, y, images, discover: false)
    assert r.found == []
    assert [_] = r.groupings
  end

  test "one column: the probability of class 1, its logit, or the class" do
    y = Nx.tensor(for i <- 0..299, do: rem(i, 3) |> min(1))
    x = Nx.iota({300, 1}, type: :f32)
    # Every class 1 but the first 20 is right, and 10 of the 100 of class 0 are not.
    p =
      for i <- 0..299,
          do: if((rem(i, 3) > 0 and i >= 30) or (rem(i, 3) == 0 and i >= 270), do: 0.9, else: 0.2)

    two = Nx.tensor(for v <- p, do: [1 - v, v])
    expected = Slices.find(two, y, x, discover: false)
    assert_in_delta expected.error, 0.1, 1.0e-9

    logit = fn t -> Nx.log(Nx.divide(t, Nx.subtract(1, t))) end
    column = Nx.tensor(p)

    for given <- [
          column,
          Nx.new_axis(column, 1),
          p,
          Nx.new_axis(logit.(column), 1),
          Nx.greater(column, 0.5),
          Enum.map(p, &round/1)
        ] do
      r = Slices.find(given, y, x, discover: false)
      assert r.error == expected.error and r.groupings == expected.groupings
    end

    # Of three classes, one number is the class.
    y3 = Nx.remainder(Nx.iota({300}), 3)
    assert Slices.find(Nx.new_axis(Nx.as_type(y3, :f32), 1), y3, x, discover: false).error == 0

    assert_raise ArgumentError, ~r/one score per class/, fn ->
      Slices.find(column, y3, x, discover: false)
    end
  end

  test "the loss a classifier is trained with, as the error" do
    y = Nx.tensor([0, 1, 1, 0])
    x = Nx.iota({4, 1}, type: :f32)
    p = Nx.tensor([[0.1], [0.8], [0.3], [0.5]])
    r = Slices.find(p, y, x, error: :log_loss, discover: false)
    expected = -(Enum.sum(Enum.map([0.9, 0.8, 0.3, 0.5], &:math.log/1)) / 4)
    assert_in_delta r.error, expected, 1.0e-6
    assert r.metric == "log loss"

    assert_raise ArgumentError, ~r/needs probabilities/, fn ->
      Slices.find([0, 1, 1, 0], y, x, error: :log_loss)
    end

    assert_raise ArgumentError, ~r/this target is a number/, fn ->
      Slices.find(p, Nx.tensor([0.1, 0.2, 0.3, 0.45]), x, error: :log_loss)
    end
  end

  test "ids of words are not searched by range, the groups given are" do
    :rand.seed(:exsss, {4, 2, 3})
    x = Nx.tensor(for(_ <- 1..1500, do: for(_ <- 1..6, do: :rand.uniform(4000))))
    long = for i <- 0..1499, do: if(rem(i, 2) == 0, do: "long", else: "short")
    old = for i <- 0..1499, do: if(rem(i, 3) == 0, do: "old", else: "new")
    first = x[[.., 0]] |> Nx.to_flat_list()

    # Wrong where the id of the first word is low, and in long old texts.
    wrong =
      for {v, l, o} <- Enum.zip([first, long, old]),
          do:
            if(v < 500 or (l == "long" and o == "old" and :rand.uniform() < 0.8),
              do: 1.0,
              else: 0.0
            )

    by = [{"length", long}, {"site", old}]
    r = Slices.from_errors(wrong, x, by: by)
    assert [%{text: "length = long and site = old"} | _] = r.found
    refute Enum.any?(r.found, &(&1.text =~ "feature"))
    assert Slices.from_errors(wrong, x).found == []
    assert [_ | _] = searched = Slices.from_errors(wrong, x, by: by, discover: true).found
    assert Enum.any?(searched, &(&1.text =~ "feature 0"))
  end

  test "few errors, or a few far larger than the rest, are not a slice by chance alone" do
    # Told by a normal, one search out of five found something here.
    for {name, error} <- [
          rare: fn -> if :rand.uniform() < 0.02, do: 1, else: 0 end,
          far: fn -> :math.exp(1.2 * :rand.normal()) end
        ] do
      found =
        Enum.count(1..150, fn seed ->
          :rand.seed(:exsss, {seed, 3, 4})
          rows = for _ <- 1..500, do: [:rand.uniform(), :rand.normal(), Enum.random(0..3)]
          errors = for _ <- rows, do: error.()
          Slices.from_errors(errors, Nx.tensor(rows)).found != []
        end)

      assert found <= 12, "#{name}: something found in #{found} of 150 searches"
    end

    # And few errors that do go together are still found.
    :rand.seed(:exsss, {5, 3, 4})
    rows = for _ <- 1..2000, do: [:rand.uniform(), :rand.normal(), Enum.random(0..3)]

    errors =
      for [a, _, _] <- rows,
          do: if(:rand.uniform() < if(a < 0.25, do: 0.08, else: 0.005), do: 1, else: 0)

    assert [%{text: "a < 0.2" <> _, lift: lift}] =
             Slices.from_errors(errors, Nx.tensor(rows), features: ~w(a b c)).found

    assert lift > 2
  end

  test "a slice whose error is nearly all of one row says so, and what it is without it" do
    # Really worse where a is high, by half: one absurd value there makes it a hundred times.
    :rand.seed(:exsss, {4, 5, 6})
    rows = for i <- 0..799, do: {rem(i, 4), :rand.uniform(), abs(:rand.normal())}
    x = Nx.tensor(for {a, b, _} <- rows, do: [a, b])
    sizes = for {a, _, e} <- rows, do: if(a == 3, do: 2 * e, else: e)
    find = &Slices.find(Nx.tensor(&1), Nx.broadcast(0.0, {800}), x, &2)
    opts = [features: ["a", "b"], task: :regression]

    slice = fn r -> Enum.find(r.findings, &(&1.id == "concentrated")) end
    even = find.(sizes, opts)
    assert slice.(even).title =~ "a = 3"
    refute slice.(even).detail =~ "alone has"
    refute Map.has_key?(hd(even.found), :few)

    one = find.(List.replace_at(sizes, 7, 50_000.0), opts)
    assert %{level: "info", title: title, detail: detail} = slice.(one)
    assert title =~ "a = 3"
    assert detail =~ "Row 7 alone has"
    assert detail =~ "of its error: without it, 1."
    assert %{few: %{rows: [7], lift: lift}} = hd(one.found)
    assert_in_delta lift, 1.6, 0.2

    f = find.(List.replace_at(sizes, 7, 500.0), [by: [{:feature, 0}]] ++ opts).findings
    assert %{level: "info", detail: detail} = Enum.find(f, &(&1.id == "served_worst"))
    assert detail =~ "(200 examples, a quarter of it or more in one)"
  end

  test "wrong everywhere alike is not good news" do
    :rand.seed(:exsss, {1, 1, 1})
    x = Nx.tensor(for _ <- 1..600, do: [:rand.uniform(), :rand.uniform()])
    y = for _ <- 1..600, do: :rand.uniform(2) - 1
    p = Nx.tensor(for t <- y, do: if(:rand.uniform() < 0.9, do: [t, 1 - t], else: [1 - t, t]))
    even = fn r -> Enum.find(r.findings, &(&1.id == "even")) end

    f = even.(Slices.find(p, Nx.tensor(y), x))
    assert f.level == "info" and f.detail =~ "half of the answers or more"
    f = even.(Slices.find(p, Nx.tensor(Enum.map(y, &(1 - &1))), x))
    assert f.level == "good"

    t = for _ <- 1..600, do: 5.0 * :rand.normal()
    f = even.(Slices.find(Nx.tensor(Enum.map(t, &(&1 + 50))), Nx.tensor(t), x))
    assert f.level == "info" and f.detail =~ "It is far off everywhere: always saying"
  end

  test "of 60 groups one is always the worst, and that is no finding" do
    :rand.seed(:exsss, {1, 2, 3})
    x = Nx.iota({1000, 1})
    group = for i <- 0..999, do: rem(i, 60)

    look = fn rate ->
      errors = for g <- group, do: if(:rand.uniform() < rate.(g), do: 1, else: 0)
      hd(Slices.from_errors(errors, x, by: [{"region", group}], discover: false).findings)
    end

    # Before, two in three of these named some region as served worst.
    found = for _ <- 1..30, do: look.(fn _ -> 0.3 end)
    assert Enum.count(found, &(&1.id == "served_worst")) <= 4

    # It is named as the one that cannot be told.
    unsure = Enum.find(found, &(&1.id == "even" and &1.level == "info"))

    assert unsure.detail =~
             ~r/The worst is region \d+: [\d.]+% in 1[67] examples, too few to tell/

    # One that always fails is told.
    always = look.(&if(&1 == 7, do: 1.0, else: 0.3))
    assert always.id == "served_worst" and always.title =~ "Served worst by region: 7"
  end

  test "a measure given for each row is cut at its quartiles, and names stay names" do
    x = Nx.iota({200, 1}, type: :f32)
    errors = for i <- 0..199, do: if(i < 50, do: 1, else: 0)
    of = &hd(Slices.from_errors(errors, x, by: [&1], discover: false).groupings)

    light = for i <- 0..199, do: if(i == 7, do: nil, else: i / 200 + 0.001)
    g = of.({"brightness", light})
    assert length(g.labels) == 4 and Enum.sum(g.counts) == 199
    assert hd(g.labels) =~ ~r/^brightness < /

    # Whole numbers may be names (a shop, a person), and so may a few versions.
    assert length(of.({"shop", Enum.map(0..199, &div(&1, 2))}).labels) == 100
    assert length(of.({"version", Enum.map(0..199, &(1 + rem(&1, 3) / 10))}).labels) == 3
  end

  test "groups given: features by quartile, by value or by cuts, labels, functions" do
    x = Nx.tensor(for i <- 0..99, do: [i * 1.0, rem(i, 2) * 1.0])
    y = Nx.tensor(for i <- 0..99, do: rem(i, 3))
    predicted = for i <- 0..99, do: if(i < 25, do: 9, else: rem(i, 3))

    r =
      Slices.find(predicted, y, x,
        features: ["size", "odd"],
        by: [
          {:feature, "size"},
          {:feature, 1},
          {:feature, "size", [10, 50]},
          {"half", for(i <- 0..99, do: if(i < 50, do: :low, else: :high))},
          {"first", fn [size, _] -> size < 25 end}
        ],
        discover: false
      )

    [quartiles, odd, cuts, half, first] = r.groupings
    assert quartiles.labels == ["size < 25", "25 ≤ size < 50", "50 ≤ size < 74", "size ≥ 74"]
    assert quartiles.errors == [1.0, 0.0, 0.0, 0.0]
    assert odd.labels == ["odd = 0", "odd = 1"] and odd.counts == [50, 50]

    assert cuts.labels == ["size < 10", "10 ≤ size < 50", "size ≥ 50"] and
             cuts.counts == [10, 40, 50]

    assert half.labels == ["high", "low"] and half.errors == [0.0, 0.5]
    assert first.labels == ["false", "true"] and first.errors == [0.0, 1.0]

    assert [%{id: "served_worst", title: "Served worst by size: size < 25"} | _] = r.findings

    # Regression: by quartile of the target, the absolute error.
    target = Nx.tensor(for i <- 0..99, do: i * 1.0)
    preds = for i <- 0..99, do: if(i >= 75, do: i + 10.0, else: i + 1.0)
    r = Slices.find(Nx.tensor(preds), target, x)
    assert r.task == :regression and r.metric == "mean absolute error"
    # (the last quartile starts at 74, whose error is 1)
    assert [%{name: "target", errors: [1.0, 1.0, 1.0, last]}] = r.groupings
    assert_in_delta last, (25 * 10 + 1) / 26, 1.0e-9

    # The ends of a target are the worst of a model that says all there is to know, too.
    ends = for i <- 0..99, do: div(i, 20) + 1
    r = Slices.find(Nx.tensor(for _ <- ends, do: 3.0), Nx.tensor(ends), x, task: :regression)
    assert %{level: "info", detail: detail} = Enum.find(r.findings, &(&1.id == "served_worst"))
    assert detail =~ "Expected at the ends of a target"

    for {opts, message} <- [
          {[by: [{:feature, "nope"}], features: ["a", "b"]], ~r/no feature named "nope"/},
          {[by: [{:feature, 5}]], ~r/there is no feature 5/},
          {[by: [{"g", [1, 2]}]], ~r/one per row is 100/},
          {[by: [:target]], ~r/needs a regression/},
          {[by: [:whatever]], ~r/by: expects/},
          {[features: ["a"]], ~r/has 1 names/},
          {[min_size: 0], ~r/min_size/},
          {[top: -1], ~r/top:/},
          {[task: :ranking], ~r/task must be/},
          {[bins: 3], ~r/unknown option/}
        ] do
      assert_raise ArgumentError, message, fn -> Slices.find(predicted, y, x, opts) end
    end

    assert_raise ArgumentError, ~r/needs a classification/, fn ->
      Slices.find(preds, target, x, by: [:class])
    end
  end

  describe "categories:" do
    # Of 1000 rows, the errors are in the blue ones; 20 colors have 5 rows each.
    @colors ~w(red green blue) ++ for(i <- 1..20, do: "c#{i}")

    defp colored do
      codes = for i <- 0..999, do: if(i < 900, do: rem(i, 3), else: 3 + rem(i, 20))
      y = for i <- 0..999, do: rem(div(i, 3), 2)

      predicted =
        for {c, y, i} <- Enum.zip([codes, y, 0..999]),
            do: if(c == 2 and rem(i, 9) != 2, do: 1 - y, else: y)

      {Nx.tensor(for({c, i} <- Enum.with_index(codes), do: [i * 1.0, c * 1.0])), Nx.tensor(y),
       predicted}
    end

    test "the slices found and the groups given have their names" do
      {x, y, predicted} = colored()
      opts = [features: ~w(size color), categories: %{"color" => @colors}]

      r = Slices.find(predicted, y, x, [by: [{:feature, "color"}]] ++ opts)
      assert [%{text: "color = blue", count: 300} | _] = r.found
      # The same by the place of the column, or without its name.
      assert Slices.find(predicted, y, x, categories: [{1, @colors}]).found
             |> hd()
             |> Map.get(:text) ==
               "feature 1 = blue"

      assert [%{labels: labels, counts: counts, errors: errors}] = r.groupings
      assert length(labels) == 12 and Enum.sum(counts) == 1000
      assert List.last(labels) == "another color (12 of them)" and List.last(counts) == 60
      assert Enum.at(labels, 0) == "color = blue" and hd(errors) > 0.6
      assert "color = red" in labels and Enum.sum(tl(errors)) == 0.0

      # Cuts given are of the numbers.
      r = Slices.find(predicted, y, x, [by: [{:feature, "color", [2, 3]}]] ++ opts)
      assert [%{labels: ["color < 2", "2 ≤ color < 3", "color ≥ 3"]}] = r.groupings
    end

    test "a number without a name, or no number, is in no category" do
      {x, y, predicted} = colored()
      x = Nx.put_slice(x, [0, 1], Nx.tensor([[:nan], [99.0]]))

      r =
        Slices.find(predicted, y, x,
          categories: %{1 => @colors},
          by: [{:feature, 1}],
          discover: false
        )

      assert [%{counts: counts}] = r.groupings
      assert Enum.sum(counts) == 998
    end

    test "what a user could get wrong is said" do
      {x, y, predicted} = colored()

      for {categories, message} <- [
            {%{"colour" => ["a"]}, ~r/no feature named "colour"; the features are size, color/},
            {%{"color" => "red"}, ~r/expects the names/},
            {:color, ~r/expects a map/}
          ] do
        assert_raise ArgumentError, message, fn ->
          Slices.find(predicted, y, x, features: ~w(size color), categories: categories)
        end
      end

      assert_raise ArgumentError, ~r/give the names with features:/, fn ->
        Slices.find(predicted, y, x, categories: %{"color" => ["a"]})
      end
    end
  end

  test "a group that gets worse while the average improves" do
    x = Nx.tensor(for i <- 0..199, do: [i * 1.0])
    y = Nx.tensor(for i <- 0..199, do: if(i < 40, do: 0, else: 1))
    setup = Slices.setup!(x, y, [classes: ["rare", "common"], discover: false], "test")

    # "rare" is learned, then sacrificed: 40% wrong, down to 5%, back to 45%; the
    # others go from 30% wrong to 2%.
    rare = [0.4, 0.2, 0.05, 0.05, 0.05, 0.2, 0.35, 0.45, 0.45, 0.45]
    common = [0.3, 0.2, 0.1, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.02]

    observations =
      for {{r, c}, epoch} <- Enum.with_index(Enum.zip(rare, common)) do
        errors =
          for i <- 0..199 do
            {rate, k} = if i < 40, do: {r, i}, else: {c, i - 40}
            n = if i < 40, do: 40, else: 160
            if k < round(rate * n), do: 1.0, else: 0.0
          end

        errors |> Slices.observe(setup) |> Map.put(:epoch, epoch)
      end

    result = Slices.analyze(observations, setup)
    assert result.epochs == Enum.to_list(0..9)

    assert [%{id: "got_worse", level: "warning", title: title, detail: detail} | rest] =
             result.findings

    assert title == "rare got worse, more than the average"
    assert detail =~ "went from 5.0% (epochs 3 to 5) to 45.0% (the last 3)"
    assert detail =~ "Meanwhile common (8.1% → 2.3%) improved."
    assert Enum.any?(rest, &(&1.id == "served_worst"))
  end

  test "two classes that trade errors from epoch to epoch did not get worse" do
    x = Nx.tensor(for i <- 0..399, do: [i * 1.0])
    setup = Slices.setup!(x, Nx.tensor(for(i <- 0..399, do: rem(i, 2))), [], "test")

    follow = fn rates ->
      for {{a, b}, epoch} <- Enum.with_index(rates) do
        for(
          i <- 0..399,
          do: if(div(i, 2) < 200 * if(rem(i, 2) == 0, do: a, else: b), do: 1.0, else: 0.0)
        )
        |> Slices.observe(setup)
        |> Map.put(:epoch, epoch)
      end
      |> Slices.analyze(setup)
      |> Map.fetch!(:findings)
      |> Enum.filter(&(&1.id == "got_worse"))
    end

    # The threshold between them moves back and forth: each has had a better epoch.
    swing =
      for e <- 0..19, d = 0.06 * rem(e, 2) + 0.04 * rem(div(e, 3), 2), do: {0.15 + d, 0.25 - d}

    assert follow.(swing) == []

    # It moves once and stays: one paid for the other.
    moved = for e <- 0..19, d = if(e < 12, do: 0.0, else: 0.12), do: {0.1 + d, 0.3 - d}
    assert [f] = follow.(moved)
    assert f.title == "class 0 got worse while the average held"
    assert f.detail =~ "Meanwhile class 1 (30.0% → 18.0%) improved."
    assert f.hint =~ "another threshold"

    # Half a point less over all of it is the same average.
    moved = for e <- 0..19, do: if(e < 12, do: {0.4, 0.6}, else: {0.6, 0.39})
    assert [f] = follow.(moved)
    assert f.title == "class 0 got worse while the average held"

    # What was seen is that both happened, not that one paid for the other.
    assert f.hint =~ "may have improved at its expense"
    assert f.hint =~ "Tycho.Kino.Confusion"
  end

  test "the average that improved by more than luck did not hold" do
    setup =
      Slices.setup!(Nx.iota({2000, 2}), Nx.tensor(for(i <- 0..1999, do: rem(i, 2))), [], "test")

    title = fn {a, b}, {c, d} ->
      for epoch <- 0..9 do
        {p, q} = if epoch < 6, do: {a, b}, else: {c, d}

        for(
          i <- 0..1999,
          do: if(div(i, 2) < 1000 * if(rem(i, 2) == 0, do: p, else: q), do: 1.0, else: 0.0)
        )
        |> Slices.observe(setup)
        |> Map.put(:epoch, epoch)
      end
      |> Slices.analyze(setup)
      |> Map.fetch!(:findings)
      |> Enum.find(&(&1.id == "got_worse"))
      |> Map.fetch!(:title)
    end

    # From 37.6% to 34.0% of 2000: 72 answers.
    assert title.({0.3, 0.452}, {0.4, 0.28}) == "class 0 got worse while the average improved"
    # From 48.3% to 47.8%: 10 of them.
    assert title.({0.43, 0.536}, {0.55, 0.406}) == "class 0 got worse while the average held"
  end

  test "classes that are always wrong stand out of a model that is wrong in most" do
    # Five of ten classes never right, in a model wrong in 78 of 100: none can be worse than
    # that by half of it.
    say = fn bad, other ->
      p =
        for i <- 0..1999, c = div(i, 200) do
          if c in bad or rem(i, 200) < other * 200, do: rem(c + 3, 10), else: c
        end

      probs = Nx.equal(Nx.new_axis(Nx.tensor(p), -1), Nx.iota({10}))
      y = Nx.tensor(for i <- 0..1999, do: div(i, 200))

      Slices.find(probs, y, Nx.broadcast(0.0, {2000, 2}), by: :class, features: ["a", "b"]).findings
    end

    assert f = Enum.find(say.([0, 1, 5, 6, 7], 0.55), &(&1.id == "served_worst"))
    assert f.level == "warning"
    assert f.detail =~ "100.0% (200 examples) against 77.8% overall, and 2 more."
    assert f.hint =~ "look at the model before these"

    # With none far from the average, it says how far it looked.
    assert f = Enum.find(say.([], 0.3), &(&1.id == "even"))
    assert f.detail =~ "much worse than the average (45.0% or more)"
  end

  test "follows an Axon training, and reports to the diagnosis" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), -1.0, 1.0, shape: {400, 2})
    y = Nx.add(Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 0.5)) |> Nx.as_type(:s64)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)

    me = self()

    Tycho.listen(:slices_spy, fn _, meta ->
      if meta[:type] == :findings, do: send(me, {:findings, meta})
    end)

    assert_raise ArgumentError, ~r/have 401 entries, one per row is 400/, fn ->
      Slices.track(model, x, y, by: [{"g", List.duplicate(1, 401)}], samples: 300)
    end

    tracker =
      Slices.track(model, x, y, by: [:class, {:feature, 0}], samples: 300, id: :slices_test)

    # How little of the truth it says, as the error, and half of the rows kept to check.
    doubt =
      Slices.track(model, x, y,
        error: fn probabilities, class -> 1 - Enum.at(probabilities, class) end,
        metric: "doubt",
        confirm: 0.5,
        id: :slices_doubt
      )

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "sl")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 40),
        Nx.to_batched(Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})), 40)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    result = Slices.result(tracker)
    Slices.stop(tracker)
    doubted = Slices.result(doubt)
    Slices.stop(doubt)

    assert doubted.metric == "doubt" and doubted.last.error > 0 and doubted.last.error < 1
    assert doubted.epochs == [0, 1, 2]
    for s <- doubted.found, do: assert(is_boolean(s.confirm.held) and length(s.history) == 3)
    Tycho.stop(:slices_spy)

    assert result.epochs == [0, 1, 2] and result.last.n == 300
    assert [%{name: "class"}, %{name: "feature 0", labels: [_, _, _, _]}] = result.groupings
    assert result.findings != []
    for s <- result.found, do: assert(length(s.history) == 3)

    assert_received {:findings, %{source: "slices", run: "sl", epoch: 0, key: :slices_test}}
    assert_received {:findings, %{source: "slices", epoch: 2, findings: [_ | _]}}
  end

  # `games` of 40 positions: the features and part of the error are the game's, as its
  # positions are alike. With `real?`, the error is 2.5 times larger where a and b are.
  # `shared`: the weight of the game in the error (1 is as much as the position's own).
  defp games(seed, games, real? \\ false, shared \\ 1.0) do
    :rand.seed(:exsss, {seed, 1, 1})

    rows =
      for g <- 1..games,
          f = for(_ <- 1..6, do: :rand.normal()),
          e = :rand.normal(),
          _ <- 1..40 do
        [a, b | _] = x = Enum.map(f, &(&1 + 0.3 * :rand.normal()))
        k = if real? and a > 0.67 and b > 0, do: 2.5, else: 1.0
        {x, k * abs(shared * e + :rand.normal()), "game #{g}"}
      end

    [x, y, games] = for i <- 0..2, do: Enum.map(rows, &elem(&1, i))
    {List.duplicate(0.0, length(y)), Nx.tensor(y), Nx.tensor(x), games}
  end

  defp search(seed, count, opts) do
    {predictions, y, x, games} =
      games(seed, count, Keyword.get(opts, :real, false), Keyword.get(opts, :shared, 1.0))

    opts = if opts[:group], do: [group: {"game", games}], else: []

    Slices.find(predictions, y, x, [task: :regression, by: [], features: ~w(a b c d e f)] ++ opts)
  end

  describe "rows that go together" do
    test "chance looks like a finding until they are said to" do
      false_slices = fn opts -> Enum.count(1..20, &(search(&1, 60, opts).found != [])) end
      # Nothing real in any of the 20 sets.
      assert false_slices.([]) >= 15
      assert false_slices.(group: true) <= 2

      # What is real is still found, under its name.
      found =
        Enum.count(1..20, fn seed ->
          case search(seed, 60, real: true, group: true).found do
            [s | _] -> s.conditions |> Enum.map(&String.first/1) |> Enum.sort() == ["a", "b"]
            [] -> false
          end
        end)

      assert found >= 12
    end

    test "the slice says how many of them it is from" do
      r = search(3, 60, real: true, group: true)
      assert r.group == %{name: "game", count: 60}
      assert [%{units: units, z: z} | _] = r.found
      assert units in 10..40 and z > 3
      assert [%{id: "concentrated", detail: detail} | _] = r.findings
      assert detail =~ "game: #{units} of 60"
      refute detail =~ "group:"
    end

    test "without group:, alike neighbors are told next to what was found" do
      r = Enum.find_value(1..5, &(search(&1, 60, []) |> then(fn r -> r.found != [] && r end)))
      assert r.group == nil and hd(r.found).units == nil
      detail = Enum.find(r.findings, &(&1.id == "concentrated")).detail
      assert detail =~ "Errors next to each other in the data are alike (their mean varies "
      assert detail =~ "say it with group:"

      # A row hardly looks like the next one (a correlation of some 0.1), but forty of them do:
      # it is chance no less.
      weak = 1..12 |> Enum.map(&search(&1, 60, shared: 0.65)) |> Enum.filter(&(&1.found != []))
      told = Enum.count(weak, fn r -> Enum.any?(r.findings, &(&1.detail =~ "with group:")) end)
      assert length(weak) >= 6 and told >= length(weak) - 1

      # Rows sorted by class, which one of the groups says already: nor is that.
      errors = for c <- 0..2, _ <- 1..400, do: c + :rand.normal()
      by = [{"class", for(c <- 0..2, _ <- 1..400, do: c)}]
      target = List.duplicate(0.0, 1200)
      x = Nx.iota({1200, 1})
      sorted = &Slices.find(errors, target, x, task: :regression, metric: :error, by: &1)
      refute Enum.any?(sorted.(by).findings, &(&1.detail =~ "with group:"))

      # Independent rows: nothing is said.
      {x, y, predicted} = planted(1)
      assert [%{detail: detail}] = Slices.find(predicted, y, x, by: []).findings
      refute detail =~ "alike"
    end

    test "too few of them: says that nothing could be told from chance" do
      r = search(1, 8, real: true, group: true)
      assert r.found == []
      assert [%{id: "even", level: "info", detail: detail}] = r.findings
      assert detail =~ "rows from 8 groups only (game)"
    end

    test "every row on its own is the same as no group" do
      {x, y, predicted} = planted(1)
      alone = Slices.find(predicted, y, x, group: Enum.to_list(1..3000))
      unlabeled = Slices.find(predicted, y, x, group: List.duplicate(nil, 3000))
      plain = Slices.find(predicted, y, x)
      assert alone.group.count == 3000 and unlabeled.group.count == 3000

      assert Enum.map(alone.found, & &1.rows) == Enum.map(plain.found, & &1.rows)
      assert Enum.map(unlabeled.found, & &1.z) == Enum.map(alone.found, & &1.z)
    end

    test "a group of by: whose rows are from few of them is not called served worst" do
      # 10 games of 30: every position of one of them wrong, a tenth of the others.
      x = Nx.iota({300, 1}, type: :f32)
      games = for i <- 0..299, do: div(i, 30)
      openings = for g <- games, do: if(g == 4, do: "rare", else: "usual")
      truth = List.duplicate(0, 300)

      predicted =
        for {g, i} <- Enum.with_index(games), do: if(g == 4 or rem(i, 10) == 0, do: 1, else: 0)

      opts = [by: [{"opening", openings}], discover: false, task: :classification]

      assert [%{id: "served_worst"}] = Slices.find(predicted, Nx.tensor(truth), x, opts).findings

      r = Slices.find(predicted, Nx.tensor(truth), x, [group: games] ++ opts)
      assert [%{id: "even"}] = r.findings
      # What is measured does not change.
      assert [%{errors: [1.0, usual]}] = r.groupings
      assert_in_delta usual, 0.1, 1.0e-9
    end

    test "labels as a list, a tensor, a function or a column; with :samples; errors" do
      {predictions, y, x, games} = games(1, 12)
      ids = for "game " <> g <- games, do: String.to_integer(g)
      x = Nx.concatenate([x, ids |> Nx.tensor(type: :f32) |> Nx.new_axis(1)], axis: 1)
      names = ~w(a b c d e f id)
      find = &Slices.find(predictions, y, x, task: :regression, features: names, group: &1)
      r = find.(ids)
      assert r.group == %{name: "group", count: 12}

      for spec <- [Nx.tensor(ids), &List.last/1, {"g", ids}, {:feature, "id"}, {:feature, 6}] do
        assert find.(spec).group.count == 12
        assert Enum.map(find.(spec).found, & &1.z) == Enum.map(r.found, & &1.z)
      end

      assert find.({:feature, "id"}).group.name == "id"

      # A sample of the rows takes the labels of its own.
      {[xs, ys], indices} = Tycho.Args.sample([x, y], 96)
      setup = Slices.setup!(xs, ys, [task: :regression, group: ids], "t", indices)
      assert setup.units.count == 12 and tuple_size(setup.units.of) == 96
      of = for i <- indices, do: Enum.at(ids, i)
      assert of |> Enum.zip(Tuple.to_list(setup.units.of)) |> Enum.uniq() |> length() == 12

      for {spec, message} <- [
            {[1, 2], ~r/"group" have 2 entries, one per row is 480/},
            {{"game", [1]}, ~r/"game" have 1 entries/},
            {List.duplicate("a", 480), ~r/group: every row has the same label/},
            {:class, ~r/group: expects a label per row/},
            {{:feature, "nope"}, ~r/no feature named "nope"/}
          ] do
        assert_raise ArgumentError, message, fn -> find.(spec) end
      end
    end
  end

  describe "errors of your own" do
    # What was lost against a reference that is sometimes beaten: 0.2 on average, and 1
    # more where a > 0.5; half of them negative.
    defp losses(seed) do
      :rand.seed(:exsss, {seed, 5, 5})
      x = for _ <- 1..2000, do: [:rand.uniform(), :rand.uniform()]
      losses = for [a, _] <- x, do: 0.2 + if(a > 0.75, do: 1.0, else: 0.0) + 1.5 * :rand.normal()
      {losses, Nx.tensor(x)}
    end

    test "are measured as they are, the negative ones too" do
      {losses, x} = losses(1)
      mean = Enum.sum(losses) / 2000
      sizes = Enum.sum(Enum.map(losses, &abs/1)) / 2000

      r =
        Slices.from_errors(losses, x, metric: "regret", features: ~w(a b), by: [{:feature, "a"}])

      assert_in_delta r.error, mean, 1.0e-6
      assert r.task == nil and r.metric == "regret"

      # Through find/4 they would lose their sign, and the mean would be that of the sizes.
      inflated = Slices.find(losses, Nx.broadcast(0.0, {2000}), x, task: :regression)
      assert_in_delta inflated.error, sizes, 1.0e-3
      assert sizes > 2 * mean

      assert [%{text: "a ≥ 0.7" <> _, lift: nil, error: error, confirm: nil}] = r.found
      assert_in_delta error, 1.2, 0.15
      assert [%{id: "served_worst", title: "Served worst by a: a ≥ 0.7" <> _}, found] = r.findings
      assert found.id == "concentrated"
      assert found.detail =~ ~r/regret 1\.\d+ against 0\.\d+ overall\./

      # A tensor, with one column, is the same.
      t = Nx.tensor(losses) |> Nx.new_axis(1)
      assert [%{text: "a ≥ 0.7" <> _}] = Slices.from_errors(t, x, features: ~w(a b)).found
    end

    test "an average near 0 or below it does not make every slice stand out" do
      for shift <- [-0.45, -3.0, 5.0], seed <- 1..5 do
        {losses, x} = losses(seed)
        found = Slices.from_errors(Enum.map(losses, &(&1 + shift)), x, features: ~w(a b)).found
        # With errors around 5, 1 more is not a quarter worse.
        if shift == 5.0,
          do: assert(found == []),
          else: assert([%{text: "a ≥ 0.7" <> _}] = found)
      end

      :rand.seed(:exsss, {3, 5, 5})
      noise = for _ <- 1..2000, do: :rand.normal()
      {_, x} = losses(1)
      r = Slices.from_errors(noise, x)
      assert r.found == []
      assert [%{id: "even", detail: detail}] = r.findings
      assert detail =~ "(mean error "
    end

    test "all 0 or 1: a rate" do
      {x, y, predicted} = planted(1)
      wrong = Enum.zip_with(predicted, Nx.to_list(y), &if(&1 == &2, do: 0, else: 1))
      given = Slices.from_errors(wrong, x)
      same = Slices.find(predicted, y, x, by: [])
      assert given.metric == "error rate" and given.found == same.found
      assert given.findings == same.findings
    end

    test "a function of the prediction and the truth" do
      x = Nx.iota({400, 1}, type: :f32)
      y = Nx.broadcast(0.0, {400})
      # Too much in the first quarter, too little in the last.
      predictions =
        for i <- 0..399,
            do:
              (cond do
                 i < 100 -> 2.0
                 i >= 300 -> -2.0
                 true -> 0.1
               end)

      find = &Slices.find(predictions, y, x, [task: :regression, features: ["i"], by: []] ++ &1)

      assert [%{text: "i < " <> _}] = find.(error: fn p, t -> p - t end).found
      assert [%{text: "i ≥ " <> _}] = find.(error: fn p, t -> t - p end).found
      assert ["i < " <> _, "i ≥ " <> _ | _] = Enum.map(find.([]).found, & &1.text)
      assert find.(error: fn p, t -> p - t end, metric: "too much").metric == "too much"

      # A classifier's is given the probabilities and the class.
      probs = Nx.tensor(for i <- 0..399, do: if(i < 100, do: [0.4, 0.6], else: [0.05, 0.95]))
      log_loss = fn p, t -> -:math.log(Enum.at(p, t)) end

      r =
        Slices.find(probs, Nx.broadcast(1, {400}), x,
          error: log_loss,
          features: ["i"],
          by: [:class]
        )

      assert r.metric == "mean error"
      # None is wrong, and still these are worse.
      assert_in_delta r.error, -(0.25 * :math.log(0.6) + 0.75 * :math.log(0.95)), 1.0e-4
      assert [%{text: "i < 100", lift: lift}] = r.found
      assert lift > 2
    end

    test "what cannot be an error is told" do
      x = Nx.iota({40, 1}, type: :f32)
      zeros = List.duplicate(0.0, 40)

      for {fun, message} <- [
            {fn -> Slices.from_errors([1, 2], x) end, ~r/one number per row of x \(40\), got: 2/},
            {fn -> Slices.from_errors(Nx.broadcast(:nan, {40}), x) end,
             ~r/finite numbers, got: :nan/},
            {fn -> Slices.from_errors(zeros, x, by: [:class]) end,
             ~r/by: :class needs the truth/},
            {fn -> Slices.from_errors(zeros, x, task: :regression) end, ~r/unknown option :task/},
            {fn -> Slices.find(zeros, zeros, x, error: :signed) end, ~r/Slices.from_errors/},
            {fn -> Slices.find(zeros, zeros, x, error: fn _, _ -> true end) end,
             ~r/return a number/},
            {fn -> Slices.find(zeros, zeros, x, metric: 3) end, ~r/metric: expects the name/}
          ] do
        assert_raise ArgumentError, message, fun
      end
    end
  end

  describe "confirm:" do
    test "what is real holds on the rows kept aside, whole groups of them" do
      {predictions, y, x, games} = games(3, 100, true)

      opts = [
        task: :regression,
        by: [],
        features: ~w(a b c d e f),
        group: {"game", games},
        confirm: 0.5
      ]

      r = Slices.find(predictions, y, x, opts)

      assert [%{confirm: %{held: true} = there} = s | _] = r.found
      assert s.conditions |> Enum.map(&String.first/1) |> Enum.sort() == ["a", "b"]
      assert there.error > 1.4 * there.overall and there.count == length(there.rows)

      # No game on both sides.
      of = List.to_tuple(games)
      [seen, aside] = for rows <- [s.rows, there.rows], do: MapSet.new(rows, &elem(of, &1))
      assert MapSet.disjoint?(seen, aside)
      assert MapSet.size(seen) == s.units and MapSet.size(aside) == there.units

      assert [%{id: "concentrated", detail: detail}] = r.findings
      assert detail =~ "game: #{s.units} of 50"
      assert detail =~ "Confirmed on the 2000 rows kept to check"
      assert detail =~ "#{there.count} examples; game: #{there.units} of 50"

      # Always the same split.
      assert Slices.find(predictions, y, x, opts).found == r.found
    end

    test "what is not real does not" do
      runs =
        for seed <- 1..20 do
          {predictions, y, x, games} = games(seed, 60)
          Slices.find(predictions, y, x, task: :regression, by: [], group: games, confirm: 0.5)
        end

      assert Enum.count(runs, fn r -> Enum.any?(r.found, & &1.confirm.held) end) <= 1

      assert %{findings: [finding]} =
               Enum.find(
                 runs,
                 &(&1.found != [] and not Enum.any?(&1.found, fn s -> s.confirm.held end))
               )

      assert finding.id == "not_confirmed" and finding.level == "info"

      assert finding.detail =~
               ~r/But on the \d+ rows kept to check: .*no more than chance would do/
    end

    test "split row by row without group:, and wrong shares" do
      {x, y, predicted} = planted(1)
      r = Slices.find(predicted, y, x, confirm: 0.3)
      assert [%{confirm: %{held: true} = there} = s | _] = r.found
      assert there.units == nil and MapSet.disjoint?(MapSet.new(s.rows), MapSet.new(there.rows))
      assert hd(r.findings).detail =~ "Confirmed on the 900 rows kept to check"

      for share <- [0, 1, 1.5, :half, true],
          do:
            assert_raise(ArgumentError, ~r/confirm: expects the share of the rows/, fn ->
              Slices.find(predicted, y, x, confirm: share)
            end)

      # One group with nearly everything: nothing is left to search.
      giant = for i <- 0..2999, do: if(i < 2999, do: "a", else: "b")

      assert_raise ArgumentError, ~r/leaves nothing to search: the rows of each game stay/, fn ->
        Slices.find(predicted, y, x, confirm: 0.9999, group: {"game", giant})
      end
    end
  end

  test "numbers in three significant digits" do
    assert Slices.num(2.4166) == "2.42"
    assert Slices.num(1234.5) == "1235"
    assert Slices.num(0.012345) == "0.0123"
    assert Slices.num(3.0) == "3"
    assert Slices.num(7) == "7"
    assert Slices.num(2.5e7) =~ "e+07"
  end

  # The errors by class of a training: `rates` has a map of class to error rate per epoch.
  defp by_class(counts, rates) do
    y = Enum.flat_map(counts, fn {c, n} -> List.duplicate(c, n) end)
    x = Nx.iota({length(y), 1}, type: :f32)
    setup = Slices.setup!(x, Nx.tensor(y), [discover: false], "test")

    for {rate, epoch} <- Enum.with_index(rates) do
      counts
      |> Enum.flat_map(fn {c, n} ->
        for i <- 0..(n - 1), do: if(i < round(n * rate[c]), do: 1.0, else: 0.0)
      end)
      |> Slices.observe(setup)
      |> Map.put(:epoch, epoch)
    end
    |> Slices.analyze(setup)
    |> Map.fetch!(:findings)
    |> Enum.map(& &1.id)
  end

  test "a class that was the answer to everything did not get worse by learning the others" do
    start = List.duplicate(%{0 => 0.0, 1 => 1.0}, 3)
    learned = List.duplicate(%{0 => 0.05, 1 => 0.4}, 5)
    refute "got_worse" in by_class([{0, 300}, {1, 100}], start ++ learned)

    # It had learned both, and then lost the first.
    both = List.duplicate(%{0 => 0.01, 1 => 0.5}, 3)
    assert "got_worse" in by_class([{0, 300}, {1, 100}], both ++ learned)
  end

  test "all wrong at the end is not a spread of 0: a class of few did not get worse by 1 or 2" do
    rates = List.duplicate(%{0 => 0.1, 1 => 0.97}, 4) ++ List.duplicate(%{0 => 0.1, 1 => 1.0}, 4)
    refute "got_worse" in by_class([{0, 400}, {1, 110}], rates)
  end

  test "what few examples tell, and what they do not" do
    says = fn y, bad, opts ->
      wrong = Enum.zip_with(y, bad, fn c, b -> if b, do: rem(c + 1, 3), else: c end)
      x = Nx.tensor(for i <- 1..length(y), do: [i * 1.0])
      Slices.find(wrong, Nx.tensor(y), x, opts).findings
    end

    # 9 of 9 wrong is no chance, however few they are; 3 of 9 may be.
    y = List.duplicate(0, 150) ++ List.duplicate(1, 150) ++ List.duplicate(2, 9)
    bad = &(for(i <- 1..300, do: rem(i, 20) == 0) ++ for(i <- 1..9, do: i <= &1))
    opts = [classes: ~w(A B C), discover: false]

    assert [%{id: "served_worst", detail: "C: 100.0% (9 examples)" <> _}] =
             says.(y, bad.(9), opts)

    assert [%{id: "even", level: "info", detail: detail}] = says.(y, bad.(2), opts)
    assert detail =~ "The worst is class C: 22.2% in 9 examples, too few to tell."

    # Nothing found where hardly anything could be is not good news.
    y = for i <- 1..39, do: rem(i, 2)

    assert [%{id: "even", level: "info", detail: detail}] =
             says.(y, Enum.map(1..39, &(&1 <= 16)), [])

    assert detail =~ "With 39 examples that is no proof"

    # Of a target, only the ends are expected to be the worst.
    ys = for i <- 1..400, do: i / 4
    x = Nx.tensor(for i <- 1..400, do: [rem(i * 13, 400) * 1.0])

    worst = fn wrong? ->
      preds = for t <- ys, do: if(wrong?.(t), do: t + 30, else: t + 1.0)
      hd(Slices.find(preds, Nx.tensor(ys), x, discover: false).findings).detail
    end

    refute worst.(&(&1 >= 25 and &1 < 50)) =~ "Expected"
    assert worst.(&(&1 >= 75)) =~ "Expected at the ends"
  end

  test "an average that nearly tripled did not hold" do
    setup =
      Slices.setup!(
        Nx.tensor(for i <- 1..1000, do: [i * 1.0]),
        Nx.tensor(List.duplicate(0, 950) ++ List.duplicate(1, 50)),
        [discover: false],
        "x"
      )

    observations =
      for {k, epoch} <- Enum.with_index([10, 10, 10, 10, 10, 27, 27, 28]) do
        (List.duplicate(0.0, 950) ++ for(i <- 1..50, do: if(i <= k, do: 1.0, else: 0.0)))
        |> Slices.observe(setup)
        |> Map.put(:epoch, epoch)
      end

    finding = Enum.find(Slices.analyze(observations, setup).findings, &(&1.id == "got_worse"))
    assert finding.title == "class 1 got worse, more than the average"
  end

  test "what is not searched says why" do
    y = Nx.tensor(for i <- 0..399, do: rem(i, 2))
    why = fn x, opts -> Slices.setup!(x, y, opts, "test").why_not end
    {wide, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {400, 300})
    ids = Nx.tensor(for i <- 0..399, do: for(j <- 0..9, do: rem(i * 7 + j * 131, 5000)))

    assert why.(wide[[.., 0..5]], []) == nil
    assert why.(wide, []) == "wide"
    assert why.(wide, discover: true) == nil
    assert why.(wide[[.., 0..5]], discover: false) == "asked"
    assert why.(Nx.reshape(wide[[.., 0..143]], {400, 1, 12, 12}), []) == "shape"
    assert why.(ids, []) == "ids"
    assert why.(ids, text: List.duplicate("a word", 400)) == nil
  end

  test "a wide table is searched by one condition at a time, when its columns have names" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(8), shape: {300, 240})
    errors = x[[.., 7]] |> Nx.to_flat_list() |> Enum.map(&if(&1 > 0.7, do: 1.0, else: 0.1))
    names = for c <- 0..239, do: "m#{c}"

    r = Slices.from_errors(errors, x, features: names)
    assert [%{text: "m7" <> _}] = r.found
    assert Enum.any?(r.findings, &(&1.id == "concentrated" and &1.title =~ "m7"))
    assert [_ | _] = Slices.from_errors(errors, x, discover: true).found

    even = for i <- 0..299, do: rem(i, 5) / 5
    assert [%{id: "even", detail: detail}] = Slices.from_errors(even, x, features: names).findings
    assert detail =~ "conditions searched (one at a time: with over 200 columns, not in pairs)"

    # Without names nothing is searched, and it says so.
    r = Slices.from_errors(errors, x)
    assert r.found == []
    assert [%{id: "even", detail: detail}] = r.findings
    assert detail =~ "The 240 columns of x were not searched"

    refute hd(Slices.from_errors(even, x[[.., 0..9]]).findings).detail =~
             "columns of x were not searched"
  end

  test "named classes are classes, however many" do
    y = Nx.remainder(Nx.iota({240}), 60)
    x = Nx.iota({240, 1}, type: :f32)
    assert Slices.setup!(x, y, [], "test").task == :regression
    names = for c <- 0..59, do: "c#{c}"
    assert Slices.setup!(x, y, [classes: names], "test").task == :classification
  end

  test "what a user could get wrong is said in words, not measured as something else" do
    {x, y, _} = planted(1)
    labels = Nx.to_list(y)
    probs = Nx.tensor(for c <- labels, do: for(k <- 0..2, do: if(k == c, do: 0.6, else: 0.2)))
    with_label = fn v -> Nx.tensor(List.replace_at(Enum.map(labels, &(&1 * 1.0)), 0, v)) end

    # A -1 or a 1.5 among class labels made it a regression on the first column.
    for v <- [-1.0, 1.5] do
      assert_raise ArgumentError,
                   ~r/not a class \(they are counted from 0\).*task: :regression/,
                   fn ->
                     Slices.find(probs, with_label.(v), x)
                   end
    end

    assert Slices.find(probs[[.., 0]], with_label.(1.5), x, task: :regression).task ==
             :regression

    # A label with no column was counted wrong every time.
    assert_raise ArgumentError, ~r/a label is 3, but the predictions have 3 columns/, fn ->
      Slices.find(probs, Nx.tensor(List.replace_at(labels, 0, 3)), x)
    end

    assert_raise ArgumentError, ~r/a label is 3/, fn ->
      Slices.find(probs, Nx.tensor(List.replace_at(labels, 0, 3)), x, error: :log_loss)
    end

    assert_raise ArgumentError, ~r/the predictions have 100 rows, and x and y have 3000/, fn ->
      Slices.find(probs[0..99], y, x)
    end

    # Nx before 1.0 has no tensor of 0 rows.
    if empty =
         (try do
            Nx.iota({0, 3})
          rescue
            _ -> nil
          end) do
      assert_raise ArgumentError, ~r/x has no rows/, fn ->
        Slices.find([], Nx.iota({0}), empty)
      end
    end

    for {opt, v} <- [features: %{0 => "a"}, classes: %{0 => "a"}] do
      assert_raise ArgumentError, ~r/#{opt}: must be the list of their names/, fn ->
        Slices.find(probs, y, x, [{opt, v}])
      end
    end

    assert_raise ArgumentError, ~r/discover: must be true or false, got: "yes"/, fn ->
      Slices.find(probs, y, x, discover: "yes")
    end
  end
end

defmodule Tycho.Kino.SlicesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the error by group, epoch by epoch, and the slices found" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(5), -1.0, 1.0, shape: {300, 2})
    y = Nx.greater(x[[.., 0]], 0) |> Nx.as_type(:s64)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)

    widget =
      Tycho.Kino.Slices.new(model, x, y,
        classes: ["left", "right"],
        features: ["u", "v"],
        by: [:class, {:feature, "v"}],
        group: {"pair", for(i <- 0..299, do: div(i, 2))},
        id: :slices_widget
      )

    # Too much said of "right" (negative: too little), half of the rows kept to check.
    signed =
      Tycho.Kino.Slices.new(model, x, y,
        error: fn [_, right], truth -> right - truth end,
        confirm: 0.5,
        id: :slices_signed
      )

    data = connect(widget, nil, 5_000)
    assert data.group == %{name: "pair", count: 150} and data.rate and data.confirm == nil
    assert [%{units: [_, _]}, %{units: [_, _, _, _]}] = data.groupings
    assert data.n == 300 and data.metric == "error rate" and data.searched
    assert [%{name: "class", labels: ["left", "right"]}, %{name: "v"}] = data.groupings
    assert data.epochs == [] and data.found == [] and data.conditions > 0

    model
    |> Axon.Loop.trainer(:categorical_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "slw")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 30),
        Nx.to_batched(Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 2})), 30)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    assert_broadcast_event(widget, "update", %{epochs: [_ | _], findings: [_ | _]}, 3000)
    Process.sleep(500)

    data = connect(widget, nil, 5_000)
    assert [%{epoch: 0, error: e, groups: [class, v]} | _] = data.epochs
    assert length(data.epochs) == 3 and is_float(e)
    assert [[_, _], [_, _]] = class
    assert length(v) == 4

    data = connect(signed, nil, 5_000)
    assert data.metric == "mean error" and data.confirm == 150 and not data.rate
    assert [%{signed: true, groups: [[[left, _], [right, _]]]} | _] = data.epochs
    assert left > 0 and right < 0

    assert [%{confirm: %{held: true} = there} | _] = data.found
    refute Map.has_key?(there, :rows)
    assert [%{id: "concentrated"} | _] = Enum.filter(data.findings, &(&1.id != "served_worst"))

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Tycho.Kino.Slices.new(model, x, y, bins: 3)
    end

    Tycho.emit(%{}, %{type: :start, run: "slw"})
    assert_broadcast_event(widget, "reset", %{}, 1000)
    Tycho.stop(:slices_widget)
    Tycho.stop(:slices_signed)
  end

  # With 81 columns there are 100,000 slices to try, and judging all that stand out took longer
  # than the epoch.
  test "only the slices that may be picked are judged" do
    # Columns that go together: where one is high the error is, and so in hundreds of slices.
    {base, key} = Nx.Random.normal(Nx.Random.key(3), shape: {600, 1})
    {noise, key} = Nx.Random.normal(key, shape: {600, 12})
    {e, _} = Nx.Random.normal(key, shape: {600})
    x = Nx.add(base, Nx.multiply(0.5, noise))
    bad = Nx.greater(base[[.., 0]], 0.8)
    errors = Nx.add(Nx.abs(e), Nx.multiply(3, bad)) |> Nx.to_flat_list()
    setup = Tycho.Slices.setup!(x, {:errors, errors}, [], "test")
    assert Tycho.Slices.tried(setup) > 1000

    Code.ensure_loaded!(Tycho.Permutation)
    judged = {Tycho.Permutation, :rows_z, 4}
    :erlang.trace_pattern(judged, true, [:call_count])
    found = Tycho.Slices.discover(errors, setup)
    {:call_count, n} = :erlang.trace_info(judged, :call_count)
    :erlang.trace_pattern(judged, false, [:call_count])

    assert [_ | _] = found
    # (174 when every one that stands out was judged.)
    assert n < 60
  end

  test "a prediction that is not a number has no error, and it is said" do
    p = Nx.tensor([[0.9, 0.1], [:nan, 0.5], [0.2, 0.8]], type: :f32)
    assert Tycho.Slices.errors(:classification, p, [0, 0, 0]) == [0.0, nil, 1.0]

    p = Nx.concatenate([p, Nx.broadcast(0.5, {20, 2})])
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), shape: {23, 2})
    r = Tycho.Slices.find(p, Nx.remainder(Nx.iota({23}), 2), x)
    assert [%{id: "not_finite", level: "critical", detail: "1 of 23 are" <> _}] = r.findings
  end

  test "more than half of the examples served badly is told, though no slice is that large" do
    :rand.seed(:exsss, {1, 2, 3})

    make = fn bad ->
      Enum.unzip(
        for _ <- 1..3000 do
          h = if :rand.uniform() < 0.55, do: 1.0, else: 0.0
          p = if h == 1.0, do: bad, else: 0.03
          {[h, :rand.normal()], if(:rand.uniform() < p, do: 1.0, else: 0.0)}
        end
      )
    end

    {x, errors} = make.(0.3)
    r = Tycho.Slices.from_errors(errors, Nx.tensor(x), features: ["from_b", "age"])
    assert [%{id: "outside", level: "warning", title: title, detail: detail}] = r.findings
    assert title == "Most of the examples are served worse than those where not from_b"
    assert detail =~ ~r/error rate [\d.]+% in the 1\d{3} examples outside of it/

    {x, errors} = make.(0.03)
    r = Tycho.Slices.from_errors(errors, Nx.tensor(x), features: ["from_b", "age"])
    assert [%{id: "even", level: "good"}] = r.findings
  end

  test "a thousand classes are classes, for a model that gives a number for each" do
    model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(60, activation: :softmax)
    x = Nx.iota({240, 4}, type: :f32)
    y = Nx.tensor(for i <- 0..239, do: rem(i, 60))
    {setup, _} = Tycho.Slices.prepare!(model, x, y, [], "Tycho.Slices")
    assert setup.task == :classification
    # Not when it is asked for as a number.
    {setup, _} = Tycho.Slices.prepare!(model, x, y, [output: 0], "Tycho.Slices")
    assert setup.task == :regression
  end
end
