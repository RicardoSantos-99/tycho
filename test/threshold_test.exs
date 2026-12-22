defmodule Tycho.ThresholdTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureLog
  alias Tycho.Threshold

  defp f32(list), do: Nx.tensor(list, type: :f32)

  defp random(seed, n, kind) do
    :rand.seed(:exsss, {seed, 2, 3})

    p =
      for _ <- 1..n do
        u = :rand.uniform()

        case kind do
          :spread -> u
          :ties -> Float.round(u, 1)
          :saturated -> 1 / (1 + :math.exp(-60 * (u - 0.5)))
          :tiny -> u * 1.0e-6
          :none -> :math.pow(10, -10 - 35 * u)
        end
      end

    {f32(p), [1, 0 | for(_ <- 3..n//1, do: if(:rand.uniform() < 0.4, do: 1, else: 0))]}
  end

  # Probabilities right as often as they say, of a class of about 1 in 30.
  defp rare(seed, n) do
    :rand.seed(:exsss, {seed, 5, 5})

    Enum.unzip(
      for _ <- 1..n do
        p = 1 / (1 + :math.exp(5 - 2 * :rand.normal()))
        {p, if(:rand.uniform() < p, do: 1, else: 0)}
      end
    )
  end

  test "counts as a slow count does, with ties, and probabilities of nearly 1 and 0" do
    for kind <- [:spread, :ties, :saturated, :tiny, :none], seed <- 1..25 do
      {p, y} = random(seed, 5 + seed, kind)
      pairs = Enum.zip(Nx.to_flat_list(p), y)
      {yes, no} = Enum.split_with(pairs, &(elem(&1, 1) == 1))
      at = fn rows, t -> Enum.count(rows, &(elem(&1, 0) >= t)) end
      curve = Threshold.curve(p, y)

      assert {curve.n, curve.positives, curve.negatives} ==
               {length(y), length(yes), length(no)}

      for point <- curve.points do
        assert {at.(yes, point.threshold), at.(no, point.threshold)} ==
                 {point.found, point.alarms}

        # The same when Nx compares them, in f32.
        assert p |> Nx.greater_equal(point.threshold) |> Nx.sum() |> Nx.to_number() ==
                 point.found + point.alarms
      end

      above =
        for {a, _} <- yes, {b, _} <- no, do: if(a > b, do: 1, else: if(a == b, do: 0.5, else: 0))

      assert_in_delta curve.auc, Enum.sum(above) / (length(yes) * length(no)), 1.0e-9

      # Every set of answers that a threshold can give.
      all =
        for t <- [2.0 | Enum.map(pairs, &elem(&1, 0))], do: {at.(yes, t), at.(no, t)}

      for {miss, alarm} = cost <- [{1, 1}, {10, 1}, {1, 7}] do
        total = fn {found, alarms} -> miss * (length(yes) - found) + alarm * alarms end
        least = all |> Enum.map(total) |> Enum.min()
        best = Threshold.choose(p, y, cost: cost)
        assert best.cost == total.({best.found, best.alarms})
        assert {best.found, best.alarms} == {at.(yes, best.threshold), at.(no, best.threshold)}
        assert best.cost >= least

        with {low, high} <- best.threshold_range,
             do: assert(low <= best.threshold and min(best.threshold, 1.0) <= high)
      end

      thin = Threshold.thin(curve.points, 3)
      assert length(thin) <= 3 and hd(thin) == hd(curve.points)
      assert List.last(thin) == List.last(curve.points)

      fewest =
        for({f, a} <- all, f >= 0.9 * length(yes), do: a) |> Enum.min()

      assert Threshold.choose(p, y, recall: 0.9).alarms == fewest

      most = for({f, a} <- all, f > 0, f / (f + a) >= 0.6, do: f) |> Enum.max(fn -> nil end)
      assert Threshold.choose(p, y, precision: 0.6)[:found] == most

      most = for({f, a} <- all, f + a <= 0.3 * length(y), do: f) |> Enum.max()
      assert Threshold.choose(p, y, flagged: 0.3).found == most
    end
  end

  test "with a cost, the threshold is that of the costs when the probabilities are right" do
    {p, y} = rare(1, 4000)
    best = Threshold.choose(f32(p), y, cost: {20, 1})
    assert best.by == :curve
    # An alarm is worth it from 1 / 21 on.
    {low, high} = best.threshold_range
    assert low < 1 / 21 and 1 / 21 < high
    assert best.cost < best.current.cost
    assert best.current.threshold == 0.5
    assert best.flagged == best.found + best.alarms
    {from, to} = best.recall_range
    assert from < best.recall and best.recall < to
  end

  test "a range without a limit on a side, and costs at which no answer is worth it" do
    # Six of the class, hardly higher than the others.
    {p, y} =
      {for(i <- 1..60, do: i / 100), for(i <- 1..60, do: if(rem(i, 10) == 7, do: 1, else: 0))}

    none = Threshold.choose(f32(p), y, cost: {1, 1000})
    assert {none.flagged, none.found, none.alarms} == {0, 0, 0}
    assert none.threshold > 0.6 and elem(none.threshold_range, 1) == 1.0
    all = Threshold.choose(f32(p), y, cost: {100_000, 1})
    assert all.flagged >= 54 and elem(all.threshold_range, 0) < 0.07
  end

  test "a weight in the loss moves the threshold and not what it finds" do
    {p, y} = rare(2, 4000)
    weighted = Enum.map(p, &(50 * &1 / (50 * &1 + 1 - &1)))
    plain = Threshold.choose(f32(p), y, cost: {20, 1})
    moved = Threshold.choose(f32(weighted), y, cost: {20, 1})
    assert moved.threshold > 10 * plain.threshold
    assert abs(moved.found - plain.found) <= 2
    assert abs(moved.alarms - plain.alarms) <= 0.1 * plain.alarms + 2
  end

  test "counts when the model is off in a way no smooth curve follows" do
    :rand.seed(:exsss, {3, 3, 3})
    # Between 0.4 and 0.6, nearly never right; right below that.
    {p, y} =
      Enum.unzip(
        for _ <- 1..6000 do
          p = :rand.uniform()
          often = if p > 0.4 and p < 0.9, do: 0.02, else: 0.6
          {p, if(:rand.uniform() < often, do: 1, else: 0)}
        end
      )

    best = Threshold.choose(f32(p), y, cost: {1, 1})
    assert best.by == :count and best.threshold_range == nil
    assert_in_delta best.threshold, 0.9, 0.02
  end

  test "the curve is fitted to the end when b or c is held at 0" do
    logistic = fn z -> 1 / (1 + :math.exp(-z)) end

    # In these, the steps of all three went nowhere, and the fit stopped up to 0.8 short.
    for {seed, {a, b, c}} <- [
          {1, {-2.0, 0.0, 0.9}},
          {4, {-3.0, 1.2, 0.0}},
          {19, {-1.0, 0.05, 1.5}}
        ] do
      :rand.seed(:exsss, {seed, 5, 5})
      p = for _ <- 1..600, do: logistic.(2.5 * :rand.normal() - 1.0)

      y =
        for v <- p do
          chance = logistic.(a + b * :math.log(v) - c * :math.log(1 - v))
          if :rand.uniform() < chance, do: 1, else: 0
        end

      rows = Threshold.sized(%{values: p, hits: y, answers: nil, class: "c"})
      {{a, b, c}, _} = Threshold.fit_of(rows)

      # Where the cross-entropy, with its pull to b = c = 1, is lowest: no way down that the
      # bounds allow.
      {g0, g1, g2} =
        Enum.zip_reduce(p, y, {0.0, b - 1, c - 1}, fn v, hit, {g0, g1, g2} ->
          {u, w} = {:math.log(v), -:math.log(1 - v)}
          r = logistic.(a + b * u + c * w) - hit
          {g0 + r, g1 + r * u, g2 + r * w}
        end)

      assert abs(g0) < 1.0e-3
      if b > 0, do: assert(abs(g1) < 1.0e-3), else: assert(g1 > -1.0e-3)
      if c > 0, do: assert(abs(g2) < 1.0e-3), else: assert(g2 > -1.0e-3)
      assert b == 0 or c == 0
    end
  end

  test "the range holds every threshold the counts cannot tell from the best" do
    {p, y} = rare(4, 2000)
    rows = Threshold.rows!(f32(p), y, [])

    for {miss, alarm} <- [{1, 1}, {10, 1}, {50, 1}, {1000, 1}, {1, 5}],
        best = Threshold.choose(f32(p), y, cost: {miss, alarm}),
        best.by == :curve do
      {low, high} = best.threshold_range
      cost = &(miss * (rows.positives - &1.found) + alarm * &1.alarms)
      points = Threshold.curve_of(rows).points
      lowest = Enum.min_by(points, cost)

      for point <- points,
          d = cost.(point) - cost.(lowest),
          spread =
            miss * miss * abs(point.found - lowest.found) +
              alarm * alarm * abs(point.alarms - lowest.alarms) - d * d / rows.n,
          d <= 1.96 * :math.sqrt(max(spread, 0.0)) do
        assert low <= point.threshold and point.threshold <= high
      end
    end
  end

  test "a curve that meets the cost below 1e-30 does not flag the probabilities of 0" do
    :rand.seed(:exsss, {8, 8, 8})
    logistic = fn z -> 1 / (1 + :math.exp(-z)) end
    s = for _ <- 1..3000, do: 1.6 * :rand.normal()
    y = for v <- s, do: if(:rand.uniform() < logistic.(v - 4), do: 1, else: 0)
    # Weights 40 times too large: most are 0 in f32.
    p = f32(for v <- s, do: logistic.(40 * (v - 4)))
    assert p |> Nx.equal(0) |> Nx.sum() |> Nx.to_number() > 1500

    best = Threshold.choose(p, y, cost: {20, 1})
    assert best.threshold > 0
    assert best.cost < Threshold.at(p, y, 0.0, cost: {20, 1}).cost
  end

  test "reads {n}, {n, 1}, {n, 2}, one-hot labels and logits alike" do
    {p, y} = random(4, 40, :spread)
    curve = Threshold.curve(p, y)
    both = Nx.stack([Nx.subtract(1, p), p], axis: 1)
    assert Threshold.curve(Nx.new_axis(p, 1), y) == curve
    assert Threshold.curve(both, Nx.tensor(y)) == curve
    hot = Nx.equal(Nx.new_axis(Nx.tensor(y), 1), Nx.tensor([[0, 1]]))
    assert Threshold.curve(both, hot) == curve

    logits = Threshold.curve(Nx.log(Nx.divide(p, Nx.subtract(1, p))), y)
    assert Enum.map(logits.points, & &1.alarms) == Enum.map(curve.points, & &1.alarms)
  end

  test "logits that are all 1 as probabilities are still in order" do
    # In f32 the sigmoid of 17 and more is 1: the class was at the top, and tied with others.
    logits = f32([40.0, 30.0, 25.0, 20.0, -1.0, -2.0])
    y = [1, 1, 0, 0, 1, 0]
    assert %{auc: auc, average_precision: ap} = Threshold.curve(logits, y)
    assert_in_delta auc, 7 / 9, 1.0e-9
    assert_in_delta ap, (1 + 1 + 3 / 5) / 3, 1.0e-9

    # As two columns, for the other class, and with an infinite one.
    two = Nx.stack([Nx.negate(logits), logits], axis: 1)
    assert %{auc: ^auc, average_precision: ^ap} = Threshold.curve(two, y)
    assert_in_delta Threshold.curve(logits, y, class: 0).auc, auc, 1.0e-9
    ends = Nx.tensor([:infinity, 30.0, 25.0, 20.0, -1.0, :neg_infinity], type: :f32)
    assert %{auc: ^auc, average_precision: ^ap} = Threshold.curve(ends, y)
  end

  test "an error of each row is said to be no logit, and its share of itself plus 1 is in order" do
    score = f32([0.1, 0.2, 0.3, 0.4, 0.9, 1.5, 30.0, 50.0, 80.0, 0.5])
    y = [0, 0, 0, 0, 0, 1, 0, 1, 1, 0]
    {raw, log} = with_log(fn -> Threshold.curve(score, y) end)
    assert log =~ "These look like scores, not probabilities"
    assert log =~ "Give score / (score + 1)"

    {curve, log} = with_log(fn -> Threshold.curve(Nx.divide(score, Nx.add(score, 1)), y) end)
    refute log =~ "scores"
    assert {curve.auc, curve.average_precision} == {raw.auc, raw.average_precision}

    # The threshold as a score, as the message says.
    best = Threshold.choose(Nx.divide(score, Nx.add(score, 1)), y, recall: 0.6)
    t = best.threshold / (1 - best.threshold)
    assert {best.found, best.alarms} == {2, 0} and t > 30 and t < 50

    # Logits, some below 0, and probabilities are what they were.
    for given <- [Nx.subtract(score, 0.2), Nx.divide(score, 100)] do
      refute capture_log(fn -> Threshold.curve(given, y) end) =~ "scores"
    end
  end

  test "one class of many, by index or name, against what the model answers" do
    probs = f32([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.4, 0.25, 0.35], [0.1, 0.3, 0.6]])
    labels = [0, 1, 2, 2]
    curve = Threshold.curve(probs, labels, class: "c", classes: ~w(a b c))
    assert curve == %{Threshold.curve(probs, labels, class: 2) | class: "c"}
    assert curve.current == %{threshold: nil, found: 1, alarms: 0}
    assert List.last(curve.points) |> Map.take([:found, :alarms]) == %{found: 2, alarms: 0}

    assert_raise ArgumentError, ~r/with 3 classes, class: says which one/, fn ->
      Threshold.curve(probs, labels)
    end

    assert_raise ArgumentError, ~r/one of the names in classes:.*"d"/, fn ->
      Threshold.curve(probs, labels, class: "d", classes: ~w(a b c))
    end
  end

  test "at/4 says what a threshold does, on examples of one class too" do
    point = Threshold.at([0.9, 0.2], [0, 0], 0.5, cost: {10, 2})
    assert {point.found, point.missed, point.alarms, point.cost} == {0, 0, 1, 2}
    assert point.recall == nil and point.recall_range == nil and point.precision == 0.0
    assert Threshold.at([0.4, 0.2], [1, 0], 0.5).precision == nil
  end

  test "move/2 puts the threshold at 0.5 and keeps the shape" do
    {p, _} = random(6, 50, :spread)
    said = Nx.greater(p, 0.13)
    assert Threshold.move(p, 0.13) |> Nx.greater(0.5) == said

    moved = Threshold.move(Nx.new_axis(p, 1), 0.13)
    assert Nx.shape(moved) == {50, 1}

    both = Threshold.move(Nx.stack([Nx.subtract(1, p), p], axis: 1), 0.13)
    assert Nx.shape(both) == {50, 2}
    assert Nx.argmax(both, axis: 1) |> Nx.to_flat_list() == Nx.to_flat_list(said)
    assert_in_delta both |> Nx.sum() |> Nx.to_number(), 50, 1.0e-3

    assert_raise ArgumentError, ~r/two classes, got: \{4, 3\}/, fn ->
      Threshold.move(Nx.broadcast(0.3, {4, 3}), 0.2)
    end

    assert_raise ArgumentError, ~r/between 0 and 1, got: 1/, fn -> Threshold.move(p, 1) end
  end

  test "move/2 reads logits and lists as curve/3 does" do
    {p, y} = random(7, 200, :spread)
    logits = Nx.log(Nx.divide(p, Nx.subtract(1, p)))
    flagged = Threshold.at(p, y, 0.2)

    for given <- [logits, Nx.stack([Nx.multiply(logits, 0), logits], axis: 1), Nx.to_list(p)] do
      moved = Threshold.move(given, 0.2)
      yes = if Nx.rank(moved) == 2, do: moved[[.., 1]], else: moved

      assert yes |> Nx.greater_equal(0.5) |> Nx.sum() |> Nx.to_number() ==
               flagged.found + flagged.alarms
    end

    assert Threshold.move(Nx.as_type(p, :f64), 0.2) |> Nx.type() == {:f, 64}
  end

  test "says what is wrong with what it was given" do
    p = f32([0.9, 0.2, 0.4])

    for {message, call} <- [
          {~r/needs examples of the class and of the others: 0 of the 3/,
           fn -> Threshold.curve(p, [0, 0, 0]) end},
          {~r/did the training diverge/,
           fn -> Threshold.curve(Nx.tensor([0.1, :nan, 0.2]), [0, 1, 0]) end},
          {~r/for each of the 2 labels/, fn -> Threshold.curve(p, [0, 1]) end},
          {~r/takes one of cost/, fn -> Threshold.choose(p, [0, 1, 0], []) end},
          {~r/takes one of cost/,
           fn -> Threshold.choose(p, [0, 1, 0], recall: 0.5, flagged: 0.1) end},
          {~r/cost: takes \{miss, alarm\}/, fn -> Threshold.choose(p, [0, 1, 0], cost: 5) end},
          {~r/cost: takes \{miss, alarm\}/,
           fn -> Threshold.choose(p, [0, 1, 0], cost: {1, 0}) end},
          {~r/recall: takes a share between 0 and 1, got: 90/,
           fn -> Threshold.choose(p, [0, 1, 0], recall: 90) end},
          {~r/no examples/, fn -> Threshold.curve([], []) end},
          {~r/no examples/, fn -> Threshold.at(p, [], 0.5) end},
          {~r/takes a threshold, a number, got: nil/, fn -> Threshold.at(p, [0, 1, 0], nil) end}
        ] do
      assert_raise ArgumentError, message, call
    end

    assert Threshold.choose(f32([0.9, 0.2]), [0, 1], precision: 0.9) == nil
  end
end

if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.ThresholdTest do
    use ExUnit.Case, async: false

    import Kino.Test

    alias Tycho.Threshold

    setup :configure_livebook_bridge

    # The input is the probability itself: "params" moves its log-odds.
    defp data(n) do
      :rand.seed(:exsss, {9, 9, 9})

      {p, y} =
        Enum.unzip(
          for _ <- 1..n do
            p = 1 / (1 + :math.exp(5 - 2 * :rand.normal()))
            {p, if(:rand.uniform() < p, do: 1, else: 0)}
          end
        )

      {Nx.tensor(p, type: :f32), Nx.tensor(y)}
    end

    defp predict(by, x) do
      odds = Nx.multiply(by, Nx.divide(x, Nx.subtract(1, x)))
      Nx.divide(odds, Nx.add(1, odds))
    end

    test "follows the epochs and chooses on request" do
      {x, y} = data(1500)

      widget =
        Tycho.Kino.Threshold.new(&predict/2, x, y,
          classes: ["paid", "fraud"],
          cost: {20, 1},
          run: "t",
          id: :threshold
        )

      data = connect(widget)
      assert {data.class, data.others, data.n, data.rows} == {"fraud", "paid", 1500, 1500}
      assert data.positives == y |> Nx.sum() |> Nx.to_number()
      assert data.goal == [:cost, [20, 1]] and data.epochs == [] and data.index == nil

      Tycho.emit(%{}, %{type: :start, run: "t"})
      assert_broadcast_event(widget, "reset", %{}, 2000)
      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: 1.0, run: "t"})
      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: 5.0, run: "other"})
      Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: 30.0, run: "t"})
      assert_broadcast_event(widget, "epoch", %{view: %{key: 0, epoch: 0} = first}, 2000)
      assert_broadcast_event(widget, "epoch", %{view: %{key: 1, epoch: 1} = second}, 2000)

      curve = Threshold.curve(x, y)
      assert first.average_precision == curve.average_precision and first.auc == curve.auc
      assert first.current == [0.5, curve.current.found, curve.current.alarms]
      best = Threshold.choose(x, y, cost: {20, 1})
      assert first.chosen.point == [best.threshold, best.found, best.alarms]
      assert first.chosen.range == Tuple.to_list(best.threshold_range)
      assert {first.chosen.cost, first.chosen.current_cost} == {best.cost, best.current.cost}
      # The weight of 30 moves the threshold; the order, and so the rest, is the same.
      assert_in_delta second.average_precision, first.average_precision, 1.0e-6
      assert hd(second.chosen.point) > 5 * hd(first.chosen.point)

      push_event(widget, "choose", %{"key" => 1, "goal" => "recall", "values" => [0.9]})

      assert_send_event(widget, "chosen", %{key: 1, goal: "recall", values: [0.9], chosen: chosen})

      moved = Threshold.choose(predict(30.0, x), y, recall: 0.9)
      assert tl(chosen.point) == [moved.found, moved.alarms]
      assert chosen.by == nil and chosen.range == nil

      push_event(widget, "choose", %{"key" => 0, "goal" => "cost", "values" => [0, 1]})
      assert_send_event(widget, "chosen", %{chosen: nil, message: message})
      assert message =~ "cost: takes {miss, alarm}"

      assert length(connect(widget).epochs) == 2
    end

    test "takes as many rows as a rare class needs, and says what goes wrong" do
      n = 30_000
      x = Nx.divide(Nx.add(Nx.iota({n}, type: :f32), 1), n + 2)
      y = Nx.less(Nx.remainder(Nx.iota({n}), 50), 1)
      one = Tycho.Kino.Threshold.new(&predict/2, x, y, id: :rare)
      assert connect(one).n == 15_000
      assert connect(one).class == "class 1"

      other = Tycho.Kino.Threshold.new(&predict/2, x, y, id: :rare_other, class: 0)
      assert %{class: "class 0", others: "class 1", index: 0} = connect(other)

      assert connect(Tycho.Kino.Threshold.new(&predict/2, x, y, id: :rare_few, samples: 500)).n ==
               500

      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: Nx.Constants.nan(), run: "n"})
      assert_broadcast_event(one, "error", %{message: message}, 5000)
      assert message =~ "did the training diverge"
      assert connect(one).error == message

      assert_raise ArgumentError, ~r/Threshold.new\/4: .*0 of the 30000 are of fraud/, fn ->
        Tycho.Kino.Threshold.new(&predict/2, x, Nx.multiply(y, 0), classes: ["paid", "fraud"])
      end

      assert_raise ArgumentError, ~r/recall: takes a share/, fn ->
        Tycho.Kino.Threshold.new(&predict/2, x, y, recall: 90)
      end
    end
  end
end
