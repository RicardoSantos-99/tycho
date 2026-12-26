defmodule Tycho.ExamplesTest do
  use ExUnit.Case, async: false

  alias Tycho.Examples

  test "observe: probability of the label, margin, prediction, confidence" do
    probs = Nx.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    obs = Examples.observe(probs, [0, 1])

    assert Enum.map(obs.p, &Float.round(&1, 4)) == [0.7, 0.3]
    [m0, m1] = obs.margin
    assert_in_delta m0, :math.log(0.7 / 0.2), 1.0e-5
    assert_in_delta m1, :math.log(0.3 / 0.6), 1.0e-5
    assert obs.predicted == [0, 2]
    assert Enum.map(obs.confidence, &Float.round(&1, 4)) == [0.7, 0.6]
  end

  # Observations from one spec per example: a list of {predicted, margin, p, confidence},
  # one per epoch.
  defp observations(specs) do
    epochs = specs |> hd() |> length()

    for e <- 0..(epochs - 1) do
      at = Enum.map(specs, &Enum.at(&1, e))

      %{
        epoch: e,
        predicted: Enum.map(at, &elem(&1, 0)),
        margin: Enum.map(at, &elem(&1, 1)),
        p: Enum.map(at, &elem(&1, 2)),
        confidence: Enum.map(at, &elem(&1, 3))
      }
    end
  end

  # Label 0 for every example; right = {0, +m, p, p}, wrong = {1, -m, p, 1 - p}.
  defp right(m \\ 2.0), do: {0, m, 0.9, 0.9}
  defp wrong(m \\ 2.0, confidence \\ 0.9), do: {1, -m, 1 - confidence, confidence}

  test "analyze sorts each example into its category" do
    specs = [
      # easy: right from the first epoch
      List.duplicate(right(), 10),
      # learned: wrong (barely) for five epochs, then right
      List.duplicate(wrong(0.2, 0.55), 5) ++ List.duplicate(right(), 5),
      # unstable: right, wrong once, right again
      [right(), right(), wrong(0.1, 0.52)] ++ List.duplicate(right(), 7),
      # forgotten: right for a while, wrong (unsure) at the end
      List.duplicate(right(), 7) ++ List.duplicate(wrong(0.1, 0.45), 3),
      # never learned: always wrong, never sure
      List.duplicate(wrong(0.3, 0.4), 10),
      # mislabeled: always confidently another class, by far
      List.duplicate(wrong(3.0), 10),
      # mislabeled too: wrong for eight epochs, memorized in the last two
      List.duplicate(wrong(3.0), 8) ++ List.duplicate(right(1.0), 2),
      # confidently another class, but not by far (its label 37% as likely): no more than
      # a right label that is unlikely would be, where the classes overlap
      List.duplicate(wrong(1.0), 10)
    ]

    result = Examples.analyze(observations(specs), List.duplicate(0, 8), Enum.to_list(100..107))

    assert Enum.map(result.examples, & &1.category) ==
             [
               :easy,
               :learned,
               :unstable,
               :forgotten,
               :never_learned,
               :mislabeled,
               :mislabeled,
               :never_learned
             ]

    [easy, learned, unstable, forgotten, never, _, memorized, _] = result.examples
    assert easy.learned_at == 0 and easy.forgets == 0 and easy.correctness == 1.0
    assert learned.learned_at == 5 and learned.first_right == 5
    assert unstable.forgets == 1 and unstable.learned_at == 3
    assert forgotten.forgets == 1 and forgotten.right == false and forgotten.learned_at == nil
    assert never.first_right == nil
    assert_in_delta memorized.aum, (-3.0 * 8 + 1.0 * 2) / 10, 1.0e-9
    assert memorized.right and memorized.learned_at == 8
    assert easy.index == 100 and length(easy.p) == 10
    assert result.counts.mislabeled == 2 and result.counts.easy == 1
    assert result.epochs == Enum.to_list(0..9)

    # Most suspicious first.
    assert Examples.indices(result, :mislabeled) == [105, 106]
    assert Examples.indices(result, [:never_learned, :forgotten]) == [107, 104, 103]
    rows = Examples.rows(result)
    assert hd(rows)["index"] == 105 and hd(rows)["category"] == "mislabeled"
    assert length(Examples.rows(result, category: :easy)) == 1

    # A higher bar for "confident" turns the unsure ones into never learned.
    strict =
      Examples.analyze(observations(specs), List.duplicate(0, 8), Enum.to_list(0..7),
        confident: 0.95
      )

    assert Enum.at(strict.examples, 5).category == :never_learned
  end

  test "an epoch of NaN says nothing of the examples; a row of NaN is its own" do
    nan = Nx.broadcast(Nx.tensor(:nan, type: :f32), {3, 2})
    good = Nx.tensor([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
    one = Nx.concatenate([good[0..1], nan[0..0]])
    at = fn probs, e -> probs |> Examples.observe([0, 1, 1]) |> Map.put(:epoch, e) end

    # The model broke at the end: what each example was until then.
    until = Enum.map(0..4, &at.(good, &1))
    broken = until ++ [at.(nan, 5), at.(nan, 6)]
    result = Examples.analyze(broken, [0, 1, 1], [0, 1, 2])
    assert result == Examples.analyze(until, [0, 1, 1], [0, 1, 2])
    assert result.epochs == [0, 1, 2, 3, 4] and Enum.all?(result.examples, & &1.right)
    assert Examples.analyze([at.(nan, 0)], [0, 1, 1], [0, 1, 2]).epochs == []

    # One row of x is NaN: no answer, and no suspicion about its label.
    obs = at.(one, 0)
    assert obs.predicted == [0, 1, nil] and List.last(obs.p) == nil and not Examples.broken?(obs)
    e = Examples.analyze([obs, at.(one, 1)], [0, 1, 1], [0, 1, 2]).examples |> List.last()
    assert e.category == :never_learned and e.right == false and e.confidence == nil
  end

  test "observe takes what a model gives: logits, one column, labels as a tensor" do
    probs = Nx.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    expected = Examples.observe(probs, [0, 1])

    for given <- [Nx.log(probs), Nx.add(Nx.log(probs), 3)] do
      obs = Examples.observe(given, Nx.tensor([0, 1]))
      assert Enum.zip_with(obs.p, expected.p, &abs(&1 - &2)) |> Enum.max() < 1.0e-5
      assert obs.predicted == expected.predicted
    end

    # Rounded to two places, or of a sigmoid per class: each its share of the row.
    assert_in_delta hd(Examples.observe(Nx.tensor([[0.33, 0.33]]), [0]).p), 0.5, 1.0e-6

    # The one column of a sigmoid, and its logit.
    one = Examples.observe(Nx.tensor([[0.2], [0.9]]), [0.0, 1.0])
    assert Enum.map(one.p, &Float.round(&1, 4)) == [0.8, 0.9]
    assert one.predicted == [0, 1]

    assert_in_delta hd(Examples.observe(Nx.tensor([[2.0]]), [1]).p),
                    1 / (1 + :math.exp(-2)),
                    1.0e-5

    # A row of NaN does not make the others logits.
    nan = Examples.observe(Nx.tensor([[0.7, 0.2, 0.1], [:nan, :nan, :nan]]), [0, 1])
    assert_in_delta hd(nan.p), 0.7, 1.0e-6

    assert_raise ArgumentError, ~r/percentages/, fn ->
      Examples.observe(Nx.multiply(probs, 100), [0, 1])
    end

    assert_raise ArgumentError, ~r/2 rows of probabilities for 1 labels/, fn ->
      Examples.observe(probs, [0])
    end
  end

  test "options, categories and lengths that are not there raise" do
    obs = [Examples.observe(Nx.tensor([[0.7, 0.3], [0.4, 0.6]]), [0, 1]) |> Map.put(:epoch, 0)]

    for {opts, message} <- [
          {[confident: 2], ~r/confident: must be/},
          {[confident: "a"], ~r/confident: must be/},
          {[easy: 1.5], ~r/easy: must be/},
          {[confidnet: 0.7], ~r/did you mean :confident/}
        ] do
      assert_raise ArgumentError, message, fn -> Examples.analyze(obs, [0, 1], [0, 1], opts) end
    end

    assert_raise ArgumentError, ~r/not of the same examples/, fn ->
      Examples.analyze(obs, [0], [0])
    end

    result = Examples.analyze(obs, [0, 1], [5, 6])
    assert Examples.indices(result, [:easy]) == [5, 6]

    assert_raise ArgumentError, ~r/:mislabelled is not a category/, fn ->
      Examples.indices(result, :mislabelled)
    end

    assert_raise ArgumentError, ~r/"easy" is not a category/, fn ->
      Examples.rows(result, category: "easy")
    end

    assert_raise ArgumentError, ~r/did you mean :category/, fn ->
      Examples.rows(result, catgory: :easy)
    end
  end

  test "a tracker stopped twice, or asked after it stopped" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax)
    x = Nx.iota({6, 2}, type: :f32)
    y = Nx.tensor([0, 1, 0, 1, 0, 1])

    for {track, result, stop, who} <- [
          {fn -> Examples.track(model, x, y) end, &Examples.result/1, &Examples.stop/1,
           "Tycho.Examples"},
          {fn -> Tycho.Calibration.track(model, x, y) end, &Tycho.Calibration.result/1,
           &Tycho.Calibration.stop/1, "Tycho.Calibration"}
        ] do
      tracker = track.()
      assert stop.(tracker) == :ok
      assert stop.(tracker) == :ok

      assert_raise ArgumentError, ~r/#{who}: this tracker was stopped/, fn ->
        result.(tracker)
      end
    end
  end

  test "analyze with no epochs yet" do
    # Nothing measured: no example is learned, or anything else, yet.
    result = Examples.analyze([], [0, 1], [0, 1])
    assert result.epochs == [] and result.examples == [] and result.unlearned == []
    assert Enum.all?(Map.values(result.counts), &(&1 == 0))
  end

  test "continuous targets are refused" do
    assert_raise ArgumentError, ~r/class labels/, fn ->
      Examples.labels!(Nx.tensor([0.5, 1.25, 3.5]))
    end
  end

  test "track follows a real training" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(1), -1.0, 1.0, shape: {200, 2})
    y = x[[.., 0]] |> Nx.greater(0) |> Nx.as_type(:f32) |> Nx.new_axis(1)

    model =
      Axon.input("x", shape: {nil, 2})
      |> Axon.dense(4, activation: :tanh)
      |> Axon.dense(1, activation: :sigmoid)

    tracker = Examples.track(model, x, y, samples: 50, run: "examples test")

    model
    |> Axon.Loop.trainer(:binary_cross_entropy, Polaris.Optimizers.adam(learning_rate: 0.05),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "examples test")
    |> Axon.Loop.run(
      Stream.zip(Nx.to_batched(x, 20), Nx.to_batched(y, 20)),
      Axon.ModelState.empty(),
      epochs: 6
    )

    result = Examples.result(tracker)
    Examples.stop(tracker)

    assert result.epochs == Enum.to_list(0..5)
    assert length(result.examples) == 50
    # Evenly spaced rows of the 200.
    assert hd(result.examples).index == 0 and List.last(result.examples).index == 199
    # A straight cut: most examples end up right.
    assert Enum.count(result.examples, & &1.right) >= 40
  end

  test "examples observed elsewhere: emit/3 and track/1 without a model" do
    tracker = Tycho.Examples.track(run: "elsewhere", id: :examples_elsewhere)
    probs = Nx.tensor([[0.9, 0.1], [0.3, 0.7], [0.6, 0.4]])

    for epoch <- 0..2 do
      Tycho.Examples.emit(probs, Nx.tensor([0, 1, 1]),
        run: "elsewhere",
        epoch: epoch,
        index: [7, 8, 9]
      )
    end

    # Another run, and a malformed event: not followed.
    Tycho.Examples.emit(probs, Nx.tensor([1, 1, 1]), run: "other", epoch: 3)

    Tycho.emit(%{}, %{
      type: :examples,
      run: "elsewhere",
      examples: %{label: [0], p: [0.5, 0.5]}
    })

    result = Tycho.Examples.result(tracker)
    assert result.epochs == [0, 1, 2]
    assert Enum.map(result.examples, & &1.index) == [7, 8, 9]
    assert Enum.map(result.examples, & &1.label) == [0, 1, 1]
    assert Enum.find(result.examples, &(&1.index == 9)).right == false

    # Other examples start over.
    Tycho.Examples.emit(Nx.tensor([[0.2, 0.8]]), Nx.tensor([[0.0, 1.0]]),
      run: "elsewhere",
      epoch: 3
    )

    assert %{epochs: [3], examples: [%{index: 0, label: 1, right: true}]} =
             Tycho.Examples.result(tracker)

    # The one column of a sigmoid: the probability of class 1.
    Tycho.Examples.emit(Nx.tensor([[0.8]]), Nx.tensor([1]), run: "elsewhere", epoch: 4)
    assert %{examples: [%{label: 1, right: true}]} = Tycho.Examples.result(tracker)

    assert_raise ArgumentError, ~r/probs: expected \{2, classes\}/, fn ->
      Tycho.Examples.emit(probs, Nx.tensor([0, 1]))
    end

    assert_raise ArgumentError, ~r/index:/, fn ->
      Tycho.Examples.emit(probs, Nx.tensor([0, 1, 1]), index: [1])
    end

    Tycho.Examples.stop(tracker)
  end

  test "examples observed elsewhere, while the model gives NaN" do
    event = fn p, epoch ->
      n = length(p)
      ex = %{index: Enum.to_list(0..(n - 1)), label: [0, 0], predicted: [0, 0]}
      ex = Map.merge(ex, %{p: p, margin: p, confidence: p})
      Examples.from_event(%{type: :examples, epoch: epoch, examples: ex}) |> elem(2)
    end

    # Python writes NaN as an atom; an argmax of NaN is class 0, which says nothing.
    assert %{p: [0.9, nil], predicted: [0, nil], confidence: [0.9, nil]} = event.([0.9, :nan], 0)
    good = event.([0.9, 0.8], 0)
    all = [good, event.([:nan, :nan], 1), event.([nil, nil], 2)]
    assert Examples.analyze(all, [0, 0], [0, 1]) == Examples.analyze([good], [0, 0], [0, 1])
  end

  test "where the classes overlap, a label less likely than the other is no mistake" do
    # The model is right about all of them: 60% are of one class, and this one is of the other.
    odd = List.duplicate(wrong(0.4, 0.6), 10)
    flipped = List.duplicate(wrong(2.9, 0.95), 10)
    specs = List.duplicate(List.duplicate(right(), 10), 8) ++ [odd, flipped]
    result = Examples.analyze(observations(specs), List.duplicate(0, 10), Enum.to_list(0..9))
    assert Examples.indices(result, :mislabeled) == [9]
    assert Examples.indices(result, :never_learned) == [8]
  end

  test "a class the model has not learned is not a class full of wrong labels" do
    # Class 1 (6 examples) always gets class 0, with confidence; so does one of class 0's
    # examples get class 1.
    labels = List.duplicate(0, 20) ++ List.duplicate(1, 6)
    own = fn i -> if i == 0, do: 0.1, else: if(i < 20, do: 0.9, else: 0.1) end

    probs =
      for {l, i} <- Enum.with_index(labels),
          p = own.(i),
          do: if(l == 0, do: [p, 1 - p], else: [1 - p, p])

    seen =
      for e <- 0..5, do: probs |> Nx.tensor() |> Examples.observe(labels) |> Map.put(:epoch, e)

    r = Examples.analyze(seen, labels, Enum.to_list(0..25))
    assert r.unlearned == [1]
    assert Examples.indices(r, :mislabeled) == [0]
    assert r.counts.never_learned == 6 and r.counts.easy == 19

    # Most of them right: the one that is not is suspicious again.
    labels = List.duplicate(0, 20) ++ [1, 0, 0, 0, 0, 0]

    seen =
      for e <- 0..5, do: probs |> Nx.tensor() |> Examples.observe(labels) |> Map.put(:epoch, e)

    assert Examples.analyze(seen, labels, Enum.to_list(0..25)).unlearned == []
  end
end

defmodule Tycho.Kino.ExamplesTest do
  use ExUnit.Case, async: false

  import Kino.Test

  setup :configure_livebook_bridge

  test "sends every example's probability each epoch, and the categories" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)
    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    {x, _} = Nx.Random.uniform(Nx.Random.key(3), shape: {30, 2})
    y = Nx.iota({30}) |> Nx.remainder(3)

    widget =
      Tycho.Kino.Examples.new(model, x, y,
        samples: 12,
        classes: ["a", "b", "c"],
        features: ["left", "right"],
        id: :examples_widget_test
      )

    data = connect(widget)
    assert data.n == 12 and length(data.indices) == 12
    assert data.features == ["left", "right"]
    assert Enum.map(data.classes, & &1.name) == ["a", "b", "c"]
    assert data.columns == [] and data.stats == nil

    Tycho.emit(%{}, %{type: :start})
    Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: state.data})
    Tycho.emit(%{}, %{type: :epoch, epoch: 1, params: state.data})

    assert_broadcast_event(widget, "update", %{columns: [first, _], stats: stats}, 2000)
    assert first.epoch == 0 and length(first.p) == 12
    assert stats.epochs == 2 and length(stats.category) == 12
    assert Enum.sum(Map.values(stats.counts)) == 12

    # A client that connects later gets the whole history.
    data = connect(widget)
    assert length(data.columns) == 2 and data.stats.epochs == 2

    Tycho.stop(:examples_widget_test)
  end

  test "says how many epochs were left out for coming faster than it predicts" do
    {model, x, y} =
      {Axon.input("x", shape: {nil, 2}) |> Axon.dense(2, activation: :softmax),
       Nx.iota({4, 2}, type: :f32), Nx.tensor([0, 1, 0, 1])}

    {init, _} = Axon.build(model)
    params = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty()).data
    widget = Tycho.Kino.Examples.new(model, x, y, id: :examples_fast_test)

    send_epoch = fn meta, params ->
      Kino.JS.Live.cast(widget, {:event, Map.put(meta, :type, :epoch), self(), params})
    end

    send_epoch.(%{epoch: 0}, params)
    assert connect(widget).error == nil
    send_epoch.(%{epoch: 1, left_out: true}, nil)
    send_epoch.(%{epoch: 2, left_out: true}, nil)
    send_epoch.(%{epoch: 3}, params)

    data = connect(widget)
    assert Enum.map(data.columns, & &1.epoch) == [0, 3]
    assert data.error =~ "2 of them were left out"
    Tycho.stop(:examples_fast_test)
  end

  test "a page that opens in a long training is sent some of the epochs, and what all of them say" do
    widget = Tycho.Kino.Examples.new(run: "long", id: :examples_long_test)
    y = Nx.tensor([0, 1, 1])

    for epoch <- 0..1199 do
      p = if epoch == 700, do: 0.9, else: 0.2
      probs = Nx.tensor([[0.9, 0.1], [1 - p, p], [0.1, 0.9]])
      Tycho.Examples.emit(probs, y, run: "long", epoch: epoch)
    end

    data = connect(widget)
    epochs = Enum.map(data.columns, & &1.epoch)
    assert length(epochs) == 500 and epochs == Enum.sort(epochs)
    assert hd(epochs) == 0 and List.last(epochs) == 1199
    assert data.stats.epochs == 1200
    # Right in one epoch only, which counts even if it is not among those sent.
    assert Enum.at(data.stats.first_right, 1) == 700
    assert Enum.at(data.stats.forgets, 1) == 1
    Tycho.stop(:examples_long_test)
  end

  test "examples observed elsewhere, without a start event, are drawn" do
    widget = Tycho.Kino.Examples.new(run: "seen", id: :examples_seen_test)
    connect(widget)
    probs = Nx.tensor([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])
    y = Nx.tensor([0, 1, 1])
    for epoch <- 0..1, do: Tycho.Examples.emit(probs, y, run: "seen", epoch: epoch)
    assert_broadcast_event(widget, "update", %{columns: [_, _]}, 2000)
    Tycho.stop(:examples_seen_test)
  end

  test "a row of NaN does not turn the probabilities of the others into logits" do
    probs = Nx.tensor([[0.9, 0.1], [0.2, 0.8], [:nan, :nan]])
    o = Tycho.Examples.observe(probs, [0, 1, 0])
    assert_in_delta hd(o.p), 0.9, 1.0e-6
    assert_in_delta Enum.at(o.p, 1), 0.8, 1.0e-6
    assert Enum.at(o.p, 2) == nil

    logits = Nx.tensor([[2.0, -1.0], [:nan, :nan]])

    assert_in_delta hd(Tycho.Examples.observe(logits, [0, 0]).p),
                    1 / (1 + :math.exp(-3.0)),
                    1.0e-6
  end
end
