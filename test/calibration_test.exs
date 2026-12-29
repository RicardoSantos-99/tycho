defmodule Tycho.CalibrationTest do
  use ExUnit.Case, async: false

  alias Tycho.Calibration

  # True probabilities q of class 1, and labels drawn from them: `honest` is calibrated.
  defp honest(n \\ 3000) do
    key = Nx.Random.key(1)
    {q, key} = Nx.Random.uniform(key, 0.0, 1.0, shape: {n})
    {u, _} = Nx.Random.uniform(key, 0.0, 1.0, shape: {n})
    {Nx.stack([Nx.subtract(1, q), q], axis: 1), Nx.less(u, q) |> Nx.to_flat_list()}
  end

  test "measures by hand" do
    probs = Nx.tensor([[0.95, 0.05], [0.85, 0.15], [0.25, 0.75], [0.35, 0.65]])
    labels = [0, 1, 1, 1]
    m = Calibration.measure(probs, labels, bins: 10)

    # Confidences 0.95 (right), 0.85 (wrong), 0.75 and 0.65 (right).
    assert_in_delta m.accuracy, 0.75, 1.0e-6
    assert_in_delta m.confidence, 0.8, 1.0e-6
    assert_in_delta m.gap, 0.05, 1.0e-6
    assert_in_delta m.ece, (0.05 + 0.85 + 0.25 + 0.35) / 4, 1.0e-6
    assert_in_delta m.mce, 0.85, 1.0e-6

    nll = -Enum.sum(Enum.map([0.95, 0.15, 0.75, 0.65], &:math.log/1)) / 4
    assert_in_delta m.nll, nll, 1.0e-5
    assert_in_delta m.brier, (0.005 + 1.445 + 0.125 + 0.245) / 4, 1.0e-5

    assert length(m.bins) == 10
    assert %{count: 1, right: 0, accuracy: +0.0, from: 0.8} = Enum.at(m.bins, 8)
    assert %{count: 0, confidence: nil, accuracy: nil} = Enum.at(m.bins, 0)
    assert length(m.classes) == 2

    # The probability of class 1: 0.4 on average, for 3 examples of 4.
    c = Calibration.measure(probs, labels, bins: 10, class: 1)
    assert_in_delta c.confidence, 0.4, 1.0e-6
    assert_in_delta c.gap, 0.4 - 0.75, 1.0e-6
    assert %{count: 1, right: 1} = Enum.at(c.bins, 1)
    assert c.classes == nil

    assert_raise ArgumentError, ~r/expected 4 labels/, fn ->
      Calibration.measure(probs, [0, 1])
    end

    assert_raise ArgumentError, ~r/class: must be/, fn ->
      Calibration.measure(probs, labels, class: 2)
    end

    assert_raise ArgumentError, ~r/a label is 2, but the model gives 2 class/, fn ->
      Calibration.measure(probs, [0, 1, 2, 1])
    end

    assert_raise ArgumentError, ~r/bins: must be/, fn ->
      Calibration.measure(probs, labels, bins: 0)
    end

    assert_raise ArgumentError, ~r/NaN/, fn ->
      Calibration.measure(Nx.tensor([[:nan, 0.5], [0.5, 0.5]]), [0, 1])
    end
  end

  test "one column of probabilities, and labels as tensors or one-hot rows" do
    {probs, labels} = honest(200)
    expected = Calibration.measure(probs, labels)
    column = probs[[.., 1..1]]
    onehot = Nx.equal(Nx.new_axis(Nx.tensor(labels), 1), Nx.iota({1, 2}))

    for p <- [column, Nx.flatten(column)],
        y <- [labels, Nx.tensor(labels), Nx.tensor(labels) |> Nx.new_axis(1), onehot] do
      m = Calibration.measure(p, y)
      assert_in_delta m.nll, expected.nll, 1.0e-5
      assert m.accuracy == expected.accuracy
    end

    # Scaled, it keeps its shape, and says the same as the two columns.
    for p <- [column, Nx.flatten(column)] do
      scaled = Calibration.scale(p, 2.0)
      assert Nx.shape(scaled) == Nx.shape(p)
      gap = Nx.subtract(Nx.flatten(scaled), Calibration.scale(probs, 2.0)[[.., 1]])
      assert gap |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number() < 1.0e-5
    end

    assert Calibration.temperature(column, Nx.tensor(labels)).t > 0.5
  end

  test "well on average and far off in one place is not well calibrated" do
    :rand.seed(:exsss, {1, 2, 3})

    # One row in 40 is told 75% and is right one time in ten; the rest is at its word.
    set = fn odd ->
      Enum.unzip(
        for i <- 1..2000 do
          sure = 0.9 + 0.09 * :rand.uniform()
          {says, is} = if rem(i, 40) == 0, do: odd, else: {sure, sure}
          a = rem(i, 3)
          y = if :rand.uniform() < is, do: a, else: rem(a + 1 + rem(div(i, 3), 2), 3)
          {for(k <- 0..2, do: if(k == a, do: says, else: (1 - says) / 2)), y}
        end
      )
    end

    {probs, labels} = set.({0.75, 0.1})
    o = Calibration.observe(Nx.tensor(probs), labels)
    assert o.ece < 0.03
    assert f = Enum.find(o.findings, &(&1.id == "off_place"))
    assert f.level == "warning"
    assert f.title =~ ~r"^Not at its word when it says about 75(\.0)?%$"
    assert f.detail =~ "Of the 50 answers between"
    refute Enum.any?(o.findings, &(&1.id == "calibrated"))

    {probs, labels} = set.({0.75, 0.75})

    assert Enum.any?(
             Calibration.observe(Nx.tensor(probs), labels).findings,
             &(&1.id == "calibrated")
           )
  end

  test "what a model already trained says of itself, in words" do
    {probs, labels} = honest()
    assert [%{id: "calibrated"}] = Calibration.observe(probs, labels).findings
    sharp = Calibration.scale(probs, 0.4)

    assert "overconfident" in Enum.map(
             Calibration.observe(sharp[[.., 1]], labels).findings,
             & &1.id
           )
  end

  test "temperature: finds the sharpening, keeps every prediction" do
    {probs, labels} = honest()
    assert Calibration.measure(probs, labels).ece < 0.03

    # Logits doubled: an overconfident model; temperature 2 undoes it.
    sharp = Calibration.scale(probs, 0.5)
    t = Calibration.temperature(sharp, labels)
    assert_in_delta t.t, 2.0, 0.3
    assert t.ece_scaled < t.ece / 3 and t.nll_scaled < t.nll

    assert Nx.to_flat_list(Nx.argmax(Calibration.scale(sharp, t.t), axis: 1)) ==
             Nx.to_flat_list(Nx.argmax(sharp, axis: 1))
  end

  # An epoch as `observe/3` gives it: the NLL, and what a temperature makes of it.
  defp epoch(e, accuracy, nll, scaled, opts \\ []) do
    gap = Keyword.get(opts, :gap, 0.1)

    %{
      epoch: e,
      n: 1000,
      accuracy: accuracy,
      confidence: accuracy + gap,
      gap: gap,
      ece: abs(gap),
      nll: nll,
      nll_parts: Keyword.get(opts, :parts, List.duplicate(nll, 10)),
      answers: [
        %{class: "a", examples: 500, given: 500, right: round(500 * accuracy), said: nil},
        %{class: "b", examples: 500, given: 500, right: round(500 * accuracy), said: nil}
      ],
      temperature: %{
        t: Keyword.get(opts, :t, 1.0 + e),
        nll: nll,
        nll_scaled: scaled,
        ece: abs(gap),
        ece_scaled: 0.01,
        said: [nil, nil]
      }
    }
  end

  defp outgrew(epochs),
    do: Enum.find(Calibration.analyze(epochs).findings, &(&1.id == "confidence_outgrew"))

  defp ids(epochs), do: Enum.map(Calibration.analyze(epochs).findings, & &1.id)

  test "findings: overconfidence growing over the epochs, and a calibrated model" do
    {probs, labels} = honest(1500)

    # Softer, honest, then sharper and sharper: the accuracy does not move.
    observations =
      [1.3, 1.0, 0.8, 0.6, 0.45]
      |> Enum.with_index()
      |> Enum.map(fn {t, e} ->
        probs |> Calibration.scale(t) |> Calibration.observe(labels) |> Map.put(:epoch, e)
      end)

    r = Calibration.analyze(observations)
    assert r.epochs == [0, 1, 2, 3, 4]
    assert [%{epoch: 0, ece: _, nll: _} | _] = r.metrics
    ids = Enum.map(r.findings, & &1.id)
    assert "confidence_outgrew" in ids and "overconfident" in ids and "temperature" in ids
    outgrew = Enum.find(r.findings, &(&1.id == "confidence_outgrew"))
    assert outgrew.title =~ "epoch 2" and outgrew.level == "warning"
    assert r.temperature.t > 1.5

    # The accuracy fell, but temperature scaling takes back most of the NLL's rise: still
    # confidence. Without that, a rise with falling accuracy is not called so.
    epochs = [epoch(0, 0.88, 0.40, 0.39), epoch(1, 0.88, 0.33, 0.33), epoch(2, 0.85, 0.80, 0.40)]
    assert "confidence_outgrew" in ids(epochs)
    refute "confidence_outgrew" in ids(List.replace_at(epochs, 2, epoch(2, 0.85, 0.80, 0.75)))

    calibrated = Calibration.analyze([Calibration.observe(probs, labels)])
    assert [%{id: "calibrated", level: "good"}] = calibrated.findings
    assert Calibration.analyze([]).findings == []
  end

  test "follows an Axon training" do
    key = Nx.Random.key(7)
    {x, _} = Nx.Random.uniform(key, -1.0, 1.0, shape: {300, 2})
    y = x |> Nx.sum(axes: [1]) |> Nx.greater(0) |> Nx.as_type(:f32)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1, activation: :sigmoid)

    tracker = Calibration.track(model, x, y, samples: 200, bins: 10, id: :calibration_test)

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "cal")
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(x, 30), Nx.to_batched(Nx.new_axis(y, 1), 30)),
      Axon.ModelState.empty(),
      epochs: 4
    )

    result = Calibration.result(tracker)
    Calibration.stop(tracker)

    assert length(result.metrics) == 4
    assert List.last(result.metrics).accuracy > 0.9
    assert length(result.last.bins) == 10 and result.last.n == 200
    assert is_float(result.temperature.t) and result.findings != []

    assert_raise ArgumentError, ~r/bins: must be/, fn ->
      Calibration.track(model, x, y, bins: 1)
    end

    assert_raise ArgumentError, ~r/class labels/, fn ->
      Calibration.track(model, x, Nx.add(y, 0.5))
    end

    assert_raise ArgumentError, ~r/unknown option/, fn ->
      Calibration.track(model, x, y, bin: 3)
    end
  end

  test "an error of each row has no calibration to speak of" do
    # One output that nobody says is a logit, as that of `Axon.layer` with a function.
    fun = fn _params, x -> x end
    x = Nx.tensor(for i <- 1..60, do: [i / 10])
    y = for i <- 1..60, do: if(i > 55, do: 1, else: 0)
    tracker = Calibration.track(fun, x, Nx.tensor(y), id: :calibration_scores, run: "scores")
    Tycho.emit(%{}, %{type: :epoch, run: "scores", epoch: 0, params: %{}})
    assert [%{id: "scores", level: "warning"} = f] = Calibration.result(tracker).findings
    assert f.title == "These look like scores, not probabilities"
    assert f.detail =~ "every row is of class 1"
    assert f.detail =~ "Give score / (score + 1)"

    # Some below 0: logits.
    x = Nx.subtract(x, 3)
    tracker = Calibration.track(fun, x, Nx.tensor(y), id: :calibration_scores, run: "scores")
    Tycho.emit(%{}, %{type: :epoch, run: "scores", epoch: 0, params: %{}})
    refute Enum.any?(Calibration.result(tracker).findings, &(&1.id == "scores"))
    Calibration.stop(tracker)
  end

  # Probabilities that give `given` (a class per row) with a confidence of `p`.
  defp saying(given, k, p) do
    for(c <- given, do: for(j <- 0..(k - 1), do: if(j == c, do: p, else: (1 - p) / (k - 1))))
    |> Nx.tensor()
  end

  test "findings: a model that says the same of everyone is not well calibrated" do
    labels = List.duplicate(0, 67) ++ List.duplicate(1, 20) ++ List.duplicate(2, 13)
    names = ["mole", "melanoma", "other"]
    same = saying(List.duplicate(0, 100), 3, 0.67)

    o = Calibration.observe(same, labels, classes: names)
    assert o.ece < 0.01

    assert %{class: "mole", examples: 67, given: 100, right: 67} = hd(o.answers)
    assert [%{id: "one_answer", level: "warning"} = f] = o.findings
    assert f.title == "The same answer to every example: mole"
    assert f.detail =~ "All 100 got it, and 67 are of it: the accuracy (67.0%)"
    refute f.hint =~ "threshold"

    # Two classes, from a sigmoid: another threshold may be all it takes.
    labels = List.duplicate(0, 90) ++ List.duplicate(1, 10)
    assert [f] = Calibration.observe(Nx.broadcast(0.1, {100, 1}), labels).findings
    assert f.title =~ "class 0" and f.hint =~ "threshold"

    # All the examples of one class: nothing to tell apart.
    ids = &Enum.map(&1.findings, fn f -> f.id end)
    refute "one_answer" in ids.(Calibration.observe(same, List.duplicate(0, 100)))
  end

  test "findings: classes it never answers, and an accuracy no better than the commonest" do
    labels = List.duplicate(0, 60) ++ List.duplicate(1, 25) ++ List.duplicate(2, 15)
    given = List.duplicate(0, 64) ++ List.duplicate(1, 21) ++ List.duplicate(0, 15)
    find = fn obs, id -> Enum.find(obs.findings, &(&1.id == id)) end

    f = saying(given, 3, 0.8) |> Calibration.observe(labels) |> find.("never_answered")
    assert f.title == "Never its answer: class 2"
    assert f.detail =~ "15 examples (15.0%) are of this class"
    assert f.hint =~ "too few of them in training"

    # As common as the others: not for being rare.
    even = for c <- 0..2, _ <- 1..40, do: c
    evened = Enum.map(even, &min(&1, 1)) |> saying(3, 0.8) |> Calibration.observe(even)
    assert find.(evened, "never_answered").hint =~ "Not all of them are rare here"
    assert f.detail =~ "81.0%, and always saying class 0 would be right 60.0% of the time"

    # Fewer than 10 examples of it are no surprise.
    few = List.duplicate(0, 60) ++ List.duplicate(1, 34) ++ List.duplicate(2, 6)
    obs = Calibration.observe(saying(given, 3, 0.8), few)
    refute find.(obs, "never_answered") || find.(obs, "no_better")

    given = List.duplicate(1, 10) ++ List.duplicate(0, 85) ++ List.duplicate(2, 5)
    f = saying(given, 3, 0.8) |> Calibration.observe(labels) |> find.("no_better")
    assert f.title == "Right no more often than always saying class 0"
  end

  test "findings: the temperature says what it changes, and nothing when it changes nothing" do
    say = fn t ->
      last = %{n: 500, ece: 0.1, gap: 0.1, confidence: 0.9, accuracy: 0.8, temperature: t}
      Enum.find(Calibration.findings([], last), &(&1.id == "temperature"))
    end

    t = %{t: 1.9, ece: 0.1, ece_scaled: 0.03, nll: 0.5, nll_scaled: 0.4}
    assert say.(t).title == "Temperature 1.9 would fix most of it"
    assert say.(%{t | ece_scaled: 0.07}).title =~ "part of it"
    cost = say.(%{t | ece_scaled: 0.101})
    assert cost.title =~ "would make its mistakes cost less"
    assert cost.detail =~ "It does not calibrate it"
    assert say.(%{t | ece_scaled: 0.101, nll_scaled: 0.499}) == nil

    # What is well calibrated has nothing to fix.
    last = %{n: 500, ece: 0.029, gap: 0.02, confidence: 0.85, accuracy: 0.83, temperature: nil}
    sound = %{last | temperature: %{t | ece: 0.029, ece_scaled: 0.01}}

    assert ["Temperature 1.9 would bring it closer still", "Well calibrated"] =
             Enum.map(Calibration.findings([], sound), & &1.title)
  end

  test "of a calibrated model with few examples, nothing is said to be off" do
    :rand.seed(:exsss, {1, 2, 3})

    # Two logits a row; the label is drawn from their softmax, and the model says them times s.
    say = fn n, s ->
      rows = for _ <- 1..n, do: {2 * :rand.normal(), 2 * :rand.normal()}
      p = fn {a, b}, s -> 1 / (1 + :math.exp(s * (a - b))) end
      labels = for r <- rows, do: if(:rand.uniform() < p.(r, 1.0), do: 1, else: 0)
      probs = for r <- rows, do: [1 - p.(r, s), p.(r, s)]
      observed = Calibration.observe(Nx.tensor(probs), labels)
      {Enum.map(observed.findings, & &1.id), observed}
    end

    # Before, an ECE of 0.05 on 200 examples was "overconfident" or "off in places".
    off = for _ <- 1..40, {ids, _} = say.(200, 1.0), ids != ["within_chance"], do: ids
    assert Enum.count(off, &(&1 != ["calibrated"])) <= 2

    {["within_chance"], observed} =
      Enum.find(Stream.repeatedly(fn -> say.(200, 1.0) end), &(elem(&1, 0) == ["within_chance"]))

    assert [%{level: "info", title: "Too few examples to tell if it is calibrated"} = f] =
             observed.findings

    assert f.detail =~ "With 200 examples, a model that is right exactly as often as it says"
    assert f.detail =~ ~r/an ECE of about 0\.0\d+, and by bad luck up to 0\.[01]\d+: nothing here/
    assert_in_delta observed.chance.ece, 0.05, 0.02

    # One that is too sure is found with as few.
    found = for _ <- 1..10, {ids, _} = say.(200, 2.5), do: "overconfident" in ids
    assert Enum.count(found, & &1) >= 8
    # And with many examples there is no doubt.
    assert {["calibrated"], _} = say.(5000, 1.0)
  end

  test "findings: stopping early is no advice when the accuracy kept rising" do
    m = fn e, acc, nll -> epoch(e, acc, nll, 0.9) end
    won = outgrew([m.(0, 0.6, 1.4), m.(1, 0.72, 1.2), m.(2, 0.79, 1.5)])
    assert won.detail =~ "stopping there would give up the accuracy won since"
    held = outgrew([m.(0, 0.6, 1.4), m.(1, 0.79, 1.2), m.(2, 0.79, 1.5)])
    assert held.detail =~ "Stopping there, or temperature scaling"
  end

  test "findings: a rise of the NLL that a few rows made, or that is not of the confidence" do
    first = [epoch(0, 0.8, 0.50, 0.50), epoch(1, 0.8, 0.40, 0.40)]
    assert outgrew(first ++ [epoch(2, 0.8, 0.60, 0.42)]).level == "warning"

    # The same rise, from one part of the rows in ten: others could say otherwise.
    few = [2.4 | List.duplicate(0.4, 9)]
    maybe = outgrew(first ++ [epoch(2, 0.8, 0.60, 0.42, parts: few)])
    assert maybe.level == "info"
    assert maybe.title == "Confidence may have outgrown correctness from epoch 2"
    assert maybe.detail =~ "a few of the 1000 examples made most of that rise"

    # In a model that is right as often as it says, that is nothing to tell; when all the
    # rows say it, it is told of the answers it gets wrong, and as a note.
    assert outgrew(first ++ [epoch(2, 0.8, 0.60, 0.42, parts: few, gap: 0.01)]) == nil
    sound = outgrew(first ++ [epoch(2, 0.8, 0.60, 0.42, gap: 0.01)])
    assert sound.level == "info"
    assert sound.detail =~ "its confidence still holds on average"
    assert sound.detail =~ "in the 200 it gets wrong"

    # A widget behind a fast training skips epochs: the lowest may be one of those.
    few = [epoch(0, 0.8, 0.50, 0.50), epoch(8, 0.8, 0.40, 0.40), epoch(16, 0.8, 0.60, 0.42)]
    assert outgrew(few).title =~ "from about epoch 9"
    assert outgrew(few).detail =~ "lowest at epoch 9 (0.400), of the epochs measured, and is"

    # Its probabilities became less extreme, or are not extreme enough: not that.
    assert outgrew(first ++ [epoch(2, 0.8, 0.60, 0.42, t: 0.7)]) == nil

    assert outgrew(
             [epoch(0, 0.8, 0.4, 0.4, t: 3.0)] ++ tl(first) ++ [epoch(2, 0.8, 0.6, 0.42, t: 1.4)]
           ) == nil
  end

  test "the parts of the NLL average to it, and are not given of a few rows" do
    {probs, labels} = honest(200)
    m = Calibration.measure(probs, labels)
    assert length(m.nll_parts) == 10
    assert_in_delta Enum.sum(m.nll_parts) / 10, m.nll, 1.0e-5

    own = for {row, c} <- Enum.zip(Nx.to_list(probs), labels), do: -:math.log(Enum.at(row, c))
    second = own |> Enum.drop(1) |> Enum.take_every(10)
    assert_in_delta Enum.at(m.nll_parts, 1), Enum.sum(second) / 20, 1.0e-4
    assert Calibration.measure(probs[0..18], Enum.take(labels, 19)).nll_parts == nil
  end

  test "findings: no temperature is advised when there is none to find" do
    :rand.seed(:exsss, {5, 5, 5})

    title = fn o ->
      o.findings |> Enum.find(&(&1.id == "temperature")) |> then(&(&1 && &1.title))
    end

    # Right every time and 80% sure: the lower the better, down to 0.
    rows = for i <- 0..299, do: if(rem(i, 2) == 0, do: [0.8, 0.2], else: [0.2, 0.8])
    o = Calibration.observe(Nx.tensor(rows), for(i <- 0..299, do: rem(i, 2)))
    assert o.accuracy == 1.0 and o.temperature.t < 0.1
    assert Enum.map(o.findings, & &1.id) == ["underconfident"]

    # Sure, and no more right than at chance: the best it can do is to say nothing.
    rows = for _ <- 1..600, do: Enum.random([[0.95, 0.05], [0.05, 0.95]])
    o = Calibration.observe(Nx.tensor(rows), for(_ <- 1..600, do: Enum.random([0, 1])))
    assert title.(o) == "No temperature would help"
    assert Enum.find(o.findings, &(&1.id == "temperature")).detail =~ "2 classes gives 0.693"
  end

  test "findings: the two classes one for the other, which is not to have learned nothing" do
    o = observe_answers([{0, 0.9, 300, 30}, {1, 0.9, 700, 60}])
    f = Enum.find(o.findings, &(&1.id == "reversed"))
    assert f.title == "It takes the two classes one for the other"

    assert f.detail ==
             "class 1 is 90.0% of the examples it calls class 0, and only 8.6% of those it calls " <>
               "class 1. The opposite of each answer would be right 91.0% of the time, and it is " <>
               "right 9.0%."

    # Wrong as often as chance is, or always the same answer: not that.
    for a <- [[{0, 0.9, 300, 140}, {1, 0.9, 700, 330}], [{0, 0.9, 300, 30}]] do
      refute Enum.any?(observe_answers(a).findings, &(&1.id == "reversed"))
    end
  end

  test "findings: examples of one class only" do
    o = observe_answers([{0, 0.8, 80, 80}, {1, 0.7, 20, 0}])
    f = Enum.find(o.findings, &(&1.id == "one_label"))
    assert f.title == "Every example is of class 0"
    refute Enum.any?(observe_answers([{0, 0.8, 80, 79}]).findings, &(&1.id == "one_label"))
  end

  test "findings: an answer that is off as all of them are is one for the temperature" do
    off = &Enum.find(&1.findings, fn f -> f.id == "answer_confidence" end)
    # Too sure everywhere, twice as much of the class that is harder.
    o = observe_answers([{0, 0.999, 700, 650}, {1, 0.98, 300, 220}])
    assert Enum.find(o.findings, &(&1.id == "temperature")).title =~ "would fix most of it"
    assert off.(o).hint =~ "the temperature below takes most of it back"

    # Sure of both, and lost: no weight in the loss does that.
    o = observe_answers([{0, 0.9, 500, 300}, {1, 0.9, 500, 200}])
    assert off.(o).hint =~ "no more often than one answer for all"

    # Too sure of one class and right about the other.
    o = observe_answers([{0, 0.9, 700, 630}, {1, 0.9, 300, 180}])
    assert off.(o).hint =~ "A temperature does not"
  end

  test "findings: no better than the commonest, and how much of that is chance" do
    # 56 of 100 are of class 0; the model gets 46 right.
    say = fn scale ->
      observe_answers([{0, 0.7, 50 * scale, 26 * scale}, {1, 0.7, 50 * scale, 20 * scale}])
      |> Map.get(:findings)
      |> Enum.find(&(&1.id == "no_better"))
    end

    assert say.(1).detail =~ "On 100 examples, up to 14.1% either way is chance."
    refute say.(100).detail =~ "is chance"
  end

  test "how often chance does it: the tail of a binomial" do
    # 4 wrong of 10 when it says 90%: 1.28% of the times, and that many either way, twice.
    o = observe_answers([{0, 0.9, 10, 6}])
    assert_in_delta o.chance.gap, 2 * 0.0127952, 1.0e-5
    # As many as expected, none at all, and all of them.
    assert observe_answers([{0, 0.9, 10, 9}]).chance.gap == 1.0
    assert_in_delta observe_answers([{0, 0.9, 10, 10}]).chance.gap, 2 * 0.3486784, 1.0e-5
    assert_in_delta observe_answers([{0, 0.9, 10, 0}]).chance.gap, 2.0e-10, 1.0e-11
  end

  # `count` answers of class `c` said with confidence `p`, `right` of them right.
  defp answered(c, p, count, right) do
    other = rem(c + 1, 2)
    row = if c == 1, do: [1 - p, p], else: [p, 1 - p]
    {List.duplicate(row, count), List.duplicate(c, right) ++ List.duplicate(other, count - right)}
  end

  defp observe_answers(groups, opts \\ []) do
    {rows, labels} =
      groups |> Enum.map(fn {c, p, n, r} -> answered(c, p, n, r) end) |> Enum.unzip()

    Calibration.observe(rows |> Enum.concat() |> Nx.tensor(), Enum.concat(labels), opts)
  end

  test "findings: two classes of several one for the other" do
    # 100 of each of four; the last two called by the name of each other, but for 10.
    calls = for c <- 0..3, i <- 0..99, do: {c, if(c < 2 or i < 10, do: c, else: 5 - c)}
    rows = for {_, a} <- calls, do: for(k <- 0..3, do: if(k == a, do: 0.91, else: 0.03))
    names = ["World", "Sports", "Business", "Sci"]

    find = fn labels ->
      rows
      |> Nx.tensor()
      |> Calibration.observe(labels, classes: names)
      |> Map.fetch!(:findings)
      |> Enum.find(&(&1.id == "reversed"))
    end

    f = find.(Enum.map(calls, &elem(&1, 0)))
    assert f.title == "It takes Business and Sci one for the other"

    assert f.detail ==
             "It calls Sci 90 of the 100 examples of Business, and Business 90 of the 100 of Sci."

    assert f.hint =~ "order of the classes"
    # Right: nothing to say. One taken for another, and not the other way: not that.
    refute find.(Enum.map(calls, &elem(&1, 1)))
    refute find.(Enum.map(calls, fn {_, a} -> if(a == 3, do: 2, else: a) end))
  end

  test "findings: near 100%, two points off are many times the errors it says" do
    # 99.9% sure, and right 97.5% of the time, in both answers.
    o = observe_answers([{0, 0.999, 5000, 4875}, {1, 0.999, 5000, 4875}])
    assert o.ece < 0.03
    refute Enum.any?(o.findings, &(&1.id == "calibrated"))
    f = Enum.find(o.findings, &(&1.id == "wrong_more"))
    assert f.level == "warning"
    assert f.detail =~ "wrong in 0.10% of the answers, and it is in 2.5%"
    assert f.hint =~ "25 times as many errors"

    # Two errors where it says one tell nothing.
    o = observe_answers([{0, 0.998, 500, 498}, {1, 0.998, 500, 498}])
    assert Enum.any?(o.findings, &(&1.id == "calibrated"))
  end

  test "findings: a few examples as right as it says are not a promise" do
    # The interval of 30 right in 30 goes down to 85%.
    o = observe_answers([{0, 0.99, 15, 15}, {1, 0.99, 15, 15}])
    assert [%{id: "calibrated", level: "good"} = f] = o.findings
    assert f.title == "Calibrated on these 30 examples" and f.detail =~ "known to about 8 points"

    o = observe_answers([{0, 0.99, 1000, 990}, {1, 0.99, 1000, 990}])
    assert [%{title: "Well calibrated"}] = o.findings
  end

  test "findings: an accuracy below that of one answer hides nothing" do
    # {class, answer}: the third class is never its answer.
    calls = [{0, 0, 300}, {0, 1, 200}, {1, 1, 100}, {1, 0, 200}, {2, 0, 200}]
    calls = Enum.flat_map(calls, fn {c, a, k} -> List.duplicate({c, a}, k) end)
    rows = for {_, a} <- calls, do: for(k <- 0..2, do: if(k == a, do: 0.4, else: 0.3))
    o = Calibration.observe(Nx.tensor(rows), Enum.map(calls, &elem(&1, 0)))
    f = Enum.find(o.findings, &(&1.id == "never_answered"))
    assert f.detail =~ "The accuracy is 40.0%, and" and not (f.detail =~ "hides")
  end

  test "findings: an answer it holds back on takes nothing for something else" do
    o = observe_answers([{0, 0.7, 1000, 1000}, {1, 0.9, 1000, 900}])
    f = Enum.find(o.findings, &(&1.id == "answer_confidence"))
    assert f.title =~ "Less sure than it could be"
    assert f.hint =~ "right more often there than it says"
    refute f.hint =~ "takes some classes for others"
  end

  test "findings: a rare answer far too sure, that the average hides" do
    # 71% sure of a fraud, and right one time in ten: 2% of the examples.
    o =
      observe_answers([{0, 0.995, 9800, 9751}, {1, 0.71, 200, 20}], classes: ["normal", "fraud"])

    assert o.ece < 0.02
    assert Enum.at(o.answers, 1).right == 20
    assert_in_delta Enum.at(o.answers, 1).said, 0.71, 1.0e-4
    f = Enum.find(o.findings, &(&1.id == "answer_confidence"))
    assert f.level == "warning" and f.title == "Too sure when it answers fraud"
    assert f.detail =~ "71.0% on average, and it is right 10.0% of the 200 times"
    assert f.detail =~ "The average over all 10000 examples hides it"
    assert f.hint =~ "p / (p + w * (1 - p))"
    # It is not to be taken at its word, then.
    refute Enum.any?(o.findings, &(&1.id == "calibrated"))

    # As right as it says: nothing, and a few times is not enough to tell.
    ids = &Enum.map(&1.findings, fn f -> f.id end)
    o = observe_answers([{0, 0.995, 9800, 9751}, {1, 0.71, 200, 140}])
    refute "answer_confidence" in ids.(o)
    assert "calibrated" in ids.(o)
    refute "answer_confidence" in ids.(observe_answers([{0, 0.99, 900, 891}, {1, 0.7, 9, 2}]))
  end

  test "findings: too sure of one answer, not enough of the other" do
    o =
      observe_answers([{0, 0.9, 500, 385}, {1, 0.8, 500, 480}], classes: ["standing", "sitting"])

    f = Enum.find(o.findings, &(&1.id == "answer_confidence"))
    assert f.title == "Too sure when it answers standing, and not enough for sitting"
    assert f.hint =~ "Tycho.Kino.Confusion"
  end

  test "findings: which way a class is mistaken is said as it was counted" do
    # {class, answer, how many}, all of them said with 90%.
    hint = fn calls ->
      calls = Enum.flat_map(calls, fn {c, a, k} -> List.duplicate({c, a}, k) end)
      rows = for {_, a} <- calls, do: for(k <- 0..3, do: if(k == a, do: 0.91, else: 0.03))

      Calibration.observe(Nx.tensor(rows), Enum.map(calls, &elem(&1, 0)),
        classes: ["ant", "bee", "cat", "dog"]
      ).findings
      |> Enum.find(&(&1.id == "answer_confidence"))
      |> Map.fetch!(:hint)
    end

    sure = [{2, 2, 300}, {3, 3, 300}]
    # Bees and dogs are called ants, and no ant is called anything else.
    assert hint.(sure ++ [{0, 0, 200}, {1, 0, 100}, {1, 1, 200}]) =~ "than the other way"

    # As many ants are taken for others as others for ants.
    both =
      hint.(sure ++ [{0, 0, 200}, {0, 1, 40}, {0, 2, 40}, {1, 0, 40}, {3, 0, 40}, {1, 1, 200}])

    refute both =~ "than the other way"
    assert both =~ "Tycho.Kino.Confusion"

    # Two names changed: no training puts them back.
    changed = hint.(sure ++ [{0, 1, 180}, {1, 0, 180}, {0, 0, 20}, {1, 1, 20}])
    assert changed =~ "First the order of the classes"
    refute changed =~ "may settle it"
  end

  test "a rare class of which the rows followed have too few" do
    x = Nx.iota({5000, 1}, type: :f32)
    y = Nx.tensor(for i <- 0..4999, do: if(rem(i, 100) == 7, do: 1, else: 0))
    m = Axon.input("x", shape: {nil, 1}) |> Axon.dense(1, activation: :sigmoid)

    t =
      Calibration.track(m, x, y,
        samples: 500,
        classes: ["normal", "fraud"],
        id: :few_test,
        run: "few"
      )

    few = fn kernel, bias, epoch ->
      layer = %{"kernel" => Nx.tensor([[kernel]]), "bias" => Nx.tensor([bias])}
      meta = %{type: :epoch, epoch: epoch, run: "few", params: %{"dense_0" => layer}}
      Tycho.emit(%{}, meta)
      findings = Calibration.result(t).findings
      {Enum.find(findings, &(&1.id == "few_followed")), Enum.map(findings, & &1.id)}
    end

    # Some rows called fraud, and then none: the model is the same for a rare class not seen.
    {f, ids} = few.(0.01, -45.0, 0)
    assert f.level == "info" and f.title == "Too few followed to judge: fraud"
    assert f.detail =~ "there are 50 in the 5000 given" and f.hint =~ "samples: "
    refute "one_answer" in ids
    assert {%{title: "Too few followed to judge: fraud"}, ids} = few.(0.0, -4.0, 1)
    assert "one_answer" in ids
    Calibration.stop(t)
  end

  test "what cannot be measured says so" do
    probs = [[0.7, 0.3], [0.4, 0.6]]
    say = fn message, fun -> assert_raise ArgumentError, message, fun end
    say.(~r/no predictions/, fn -> Calibration.observe([], []) end)

    say.(~r/a label is -1: the classes are counted from 0/, fn ->
      Calibration.observe(probs, [0, -1])
    end)

    say.(~r/unknown option :bin .did you mean :bins/, fn ->
      Calibration.observe(probs, [0, 1], bin: 5)
    end)

    say.(~r/unknown option/, fn -> Calibration.measure(probs, [0, 1], samples: 5) end)
    say.(~r/unknown option/, fn -> Calibration.temperature(probs, [0, 1], scaled: true) end)

    say.(~r/classes: must be the list/, fn ->
      Calibration.observe(probs, [0, 1], classes: %{0 => "a"})
    end)

    for t <- [0, -1, nil], do: say.(~r/above 0/, fn -> Calibration.scale(probs, t) end)

    # A measure without its temperature is an epoch all the same.
    assert %{temperature: nil, findings: [_ | _]} =
             Calibration.analyze([Calibration.measure(probs, [0, 1])])
  end

  test "an epoch that cannot be measured is left out, and the next ones are followed" do
    import ExUnit.CaptureLog
    x = Nx.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
    y = Nx.tensor([0, 1, 0, 1])
    fun = fn params, x -> x |> Nx.dot(params["kernel"]) |> Nx.add(0.1) end
    good = %{"kernel" => Nx.tensor([[2.0, -2.0], [-2.0, 2.0]])}
    bad = %{"kernel" => Nx.broadcast(Nx.tensor(:nan, type: :f32), {2, 2})}
    emit = &Tycho.emit(%{}, %{type: :epoch, run: "nan", epoch: &1, params: &2})

    opts = [run: "nan"]
    number = fn params, x -> fun.(params, x)[[.., 0..0]] end

    # Of NaN, the regression keeps an epoch without numbers.
    trackers = [
      {Calibration, Calibration.track(fun, x, y, opts), [0, 4, 7]},
      {Tycho.Slices, Tycho.Slices.track(fun, x, y, opts), [0, 4, 7]},
      {Tycho.Regression, Tycho.Regression.track(number, x, Nx.as_type(y, :f32), opts),
       [0, 1, 2, 3, 4, 7]},
      {Tycho.Examples, Tycho.Examples.track(fun, x, y, opts), [0, 4, 7]}
    ]

    log =
      capture_log(fn ->
        emit.(0, good)
        for e <- 1..3, do: emit.(e, bad)
        emit.(4, good)
        emit.(5, nil)
        emit.(6, %{"other" => 1})
        emit.(7, good)
      end)

    for {module, tracker, epochs} <- trackers do
      assert module.result(tracker).epochs == epochs, inspect(module)
      module.stop(tracker)
    end

    # Once a training, and not once an epoch.
    assert log =~ "Tycho.Calibration: epoch 2 could not be measured, and is left out"
    refute log =~ "epoch 3"
    assert log =~ "Tycho.Regression: epoch 7 could not be measured"
  end
end

defmodule Tycho.Kino.CalibrationTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "draws the calibration epoch by epoch" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(2), -1.0, 1.0, shape: {120, 2})
    y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:s32)
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)

    widget =
      Tycho.Kino.Calibration.new(model, x, y,
        classes: ["left", "right", "never"],
        id: :calibration_widget
      )

    data = connect(widget)
    assert data.n == 120 and data.bins == 15 and data.classes == ["left", "right", "never"]
    assert data.epochs == [] and data.findings == []

    model
    |> Axon.Loop.trainer(
      :categorical_cross_entropy,
      Polaris.Optimizers.adam(learning_rate: 0.1),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "calw")
    |> Axon.Loop.run(
      Stream.zip(
        Nx.to_batched(x, 20),
        Nx.to_batched(Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})), 20)
      ),
      Axon.ModelState.empty(),
      epochs: 3
    )

    assert_broadcast_event(widget, "update", %{epochs: [_ | _], findings: [_ | _]}, 3000)
    Process.sleep(400)

    data = connect(widget)
    assert [%{epoch: 0, metrics: %{ece: _, nll: _}, temperature: %{t: _}} = e | _] = data.epochs
    assert length(data.epochs) == 3
    assert length(e.top) == 15 and length(e.by_class) == 3 and length(e.class_ece) == 3
    assert [count, right, _mean] = Enum.find(e.top, fn [c | _] -> c > 0 end)
    assert right <= count

    assert connect(Tycho.Kino.Calibration.new(model, x, y, class: 1, id: :cal_class)).class ==
             1

    Tycho.stop(:cal_class)

    assert_raise ArgumentError, ~r/class: must be/, fn ->
      Tycho.Kino.Calibration.new(model, x, y, class: "dog")
    end

    Tycho.emit(%{}, %{type: :start, run: "calw"})
    assert_broadcast_event(widget, "reset", %{}, 1000)

    Tycho.stop(:calibration_widget)
  end

  test "logits are told from probabilities, with two classes or more as with one column" do
    {logits, _} = Nx.Random.normal(Nx.Random.key(1), 0.0, 2.0, shape: {50, 3})
    labels = Nx.remainder(Nx.iota({50}), 3)
    exp = Nx.exp(logits)
    probs = Nx.divide(exp, Nx.sum(exp, axes: [1], keep_axes: true))

    [a, b] = for p <- [logits, probs], do: Tycho.Calibration.observe(p, labels)
    assert_in_delta a.ece, b.ece, 1.0e-4
    assert_in_delta a.nll, b.nll, 1.0e-4
    assert a.accuracy == b.accuracy

    # Rounded to two places they do not add up to 1, and are still probabilities.
    rounded = probs |> Nx.multiply(100) |> Nx.round() |> Nx.divide(100)
    assert_in_delta Tycho.Calibration.observe(rounded, labels).confidence, b.confidence, 0.01

    # A sigmoid per class: each is its share of the row.
    each = Nx.tensor([[0.9, 0.6, 0.0], [0.2, 0.1, 0.1]])
    assert_in_delta Tycho.Calibration.measure(each, [0, 0]).confidence, (0.6 + 0.5) / 2, 1.0e-6

    assert_raise ArgumentError, ~r/percentages/, fn ->
      Tycho.Calibration.measure(Nx.multiply(probs, 100), labels)
    end

    # One logit, very sure and wrong: its loss, and not that of a probability of 0.
    assert_in_delta Tycho.Calibration.measure(Nx.tensor([[20.0], [-20.0]]), [0, 0]).nll,
                    10,
                    1.0e-4

    assert_in_delta Nx.to_number(
                      Nx.squeeze(Tycho.Calibration.scale(logits[[0..0, 0..2]], 2)[[0, 1]])
                    ),
                    logits[0]
                    |> Nx.divide(2)
                    |> Nx.exp()
                    |> then(&Nx.divide(&1[1], Nx.sum(&1)))
                    |> Nx.to_number(),
                    1.0e-5
  end

  test "observations with no epoch are one after the other" do
    y = for i <- 1..400, do: rem(i, 2)

    # Right 9 times in 10; what it says of itself goes from 85% to all but sure.
    observed = fn sure ->
      for({c, i} <- Enum.with_index(y), do: if(rem(i, 10) == 0, do: 1 - c, else: c))
      |> Enum.map(&if(&1 == 1, do: [1 - sure, sure], else: [sure, 1 - sure]))
      |> Nx.tensor()
      |> Tycho.Calibration.observe(y)
    end

    r = Tycho.Calibration.analyze(Enum.map([0.85, 0.9, 0.99, 0.9999], observed))
    assert r.epochs == [0, 1, 2, 3]
    assert %{title: title} = Enum.find(r.findings, &(&1.id == "confidence_outgrew"))
    assert title =~ "from epoch 2"
  end
end
