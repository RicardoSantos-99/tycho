defmodule Tycho.LabelsTest do
  use ExUnit.Case, async: true
  doctest Tycho.Labels

  alias Tycho.Labels

  # Labels that come with their probability: `shares` of the rows have each, and the model says
  # `scale` of the chance there is.
  defp several(n, shares, seed, scale \\ 1.0) do
    state = :rand.seed_s(:exsss, {seed, 5, 6})

    {rows, _} =
      Enum.map_reduce(1..n, state, fn _, state ->
        Enum.map_reduce(shares, state, fn share, s ->
          {z, s} = :rand.normal_s(s)
          {u, s} = :rand.uniform_s(s)
          p = 1 / (1 + :math.exp(-(2 * z + :math.log(share / (1 - share)))))
          {{p * scale, if(u < p, do: 1, else: 0)}, s}
        end)
      end)

    {Nx.tensor(for(r <- rows, do: Enum.map(r, &elem(&1, 0))), type: :f32),
     Nx.tensor(for(r <- rows, do: Enum.map(r, &elem(&1, 1))))}
  end

  defp ids(findings), do: Enum.map(findings, & &1.id)
  defp finding(findings, id), do: Enum.find(findings, &(&1.id == id))

  test "the numbers, by hand" do
    p = Nx.tensor([[0.9, 0.1, 0.7], [0.8, 0.6, 0.2], [0.3, 0.4, 0.1], [0.2, 0.7, 0.4]])
    y = Nx.tensor([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]])
    seen = Labels.measure(p, y, labels: ~w(a b c))

    assert Enum.map(seen.labels, &{&1.name, &1.there, &1.said, &1.found, &1.missed, &1.alarms}) ==
             [{"a", 2, 2, 1, 1, 1}, {"b", 2, 2, 2, 0, 0}, {"c", 0, 1, 0, 0, 1}]

    [a, b, c] = seen.labels
    assert {a.precision, a.recall, a.f1} == {0.5, 0.5, 0.5}
    # Its two rows are the first and the third.
    assert_in_delta a.average_precision, (1 + 2 / 3) / 2, 1.0e-6
    assert_in_delta a.auc, 3 / 4, 1.0e-6
    assert {b.f1, b.average_precision, b.auc} == {1.0, 1.0, 1.0}
    assert {c.precision, c.recall, c.average_precision, c.auc} == {0.0, nil, nil, nil}

    assert {seen.said, seen.there} == {5, 4}
    assert_in_delta seen.precision, 3 / 5, 1.0e-9
    assert_in_delta seen.recall, 3 / 4, 1.0e-9
    assert_in_delta seen.f1, 6 / 9, 1.0e-9
    assert_in_delta seen.macro_f1, (0.5 + 1) / 2, 1.0e-9
    assert_in_delta seen.average_precision, (a.average_precision + 1) / 2, 1.0e-9
    assert_in_delta seen.right, 9 / 12, 1.0e-9
    assert_in_delta seen.always, 8 / 12, 1.0e-9
    assert seen.rows_right == 1 / 4

    # What is documented, and no more.
    assert seen |> Map.keys() |> Enum.sort() ==
             ~w(always auc average_precision f1 labels macro_f1 n precision recall right
                rows_right said there)a

    assert Enum.all?(seen.labels, &(not is_map_key(&1, :points)))
  end

  test "one label, with or without an axis of its own" do
    p = Nx.tensor([[0.9], [0.2], [0.6]])
    y = Nx.tensor([[1], [0], [0]])
    seen = Labels.measure(p, y)
    assert {seen.said, seen.precision, seen.recall} == {2, 0.5, 1.0}
    assert Labels.measure(p[[.., 0]], y[[.., 0]]) == seen
    assert Labels.measure(p, [1, 0, 0]) == seen
  end

  test "a threshold for each label, and logits" do
    p = Nx.tensor([[0.9, 0.1], [0.3, 0.3], [0.2, 0.05]])
    y = [[1, 0], [1, 1], [0, 0]]
    seen = Labels.measure(p, y, threshold: [0.3, 0.2])
    assert {seen.f1, seen.rows_right} == {1.0, 1.0}
    assert Enum.map(seen.labels, & &1.threshold) == [0.3, 0.2]

    logits = Nx.log(Nx.divide(p, Nx.subtract(1, p)))
    assert_in_delta Labels.measure(logits, y).right, Labels.measure(p, y).right, 1.0e-9
    assert Labels.measure(p, y, threshold: 1.01).said == 0
  end

  test "thresholds: the best F1 is near that of the chance there is, on other rows" do
    shares = [0.4, 0.1, 0.05]
    {p, y} = several(1500, shares, 1, 0.4)
    {other_p, other_y} = several(3000, shares, 2, 0.4)
    best = Labels.thresholds(p, y)
    f1 = &Labels.measure(other_p, other_y, threshold: &1).macro_f1

    # The best there is there, tried one by one.
    top =
      for k <- 0..2 do
        for t <- 1..39 do
          Labels.measure(other_p, other_y, threshold: t / 100).labels
          |> Enum.at(k)
          |> Map.get(:f1)
        end
        |> Enum.max()
      end

    assert f1.(best) > Enum.sum(top) / 3 - 0.04
    assert f1.(best) > f1.(0.5) + 0.2

    # The rows that a goal of Tycho.Threshold asks for.
    recall = Labels.thresholds(p, y, recall: 0.9)
    for l <- Labels.measure(p, y, threshold: recall).labels, do: assert(l.recall >= 0.85)
  end

  test "thresholds: half for the labels that the rows say nothing about" do
    {p, _} = several(200, [0.3, 0.3, 0.3, 0.3], 3)
    # One that none has, one that all have, one with a single row, one by chance.
    y = for i <- 0..199, do: [0, 1, if(i == 7, do: 1, else: 0), rem(i, 2)]
    assert Labels.thresholds(p, y) == [0.5, 0.5, 0.5, 0.5]
  end

  describe "findings" do
    test "nothing of a model that answers well" do
      {p, y} = several(600, [0.4, 0.3, 0.5], 4)
      assert Labels.findings(p, y) == []
    end

    test "labels never answered, though their rows come first" do
      {p, y} = several(600, [0.4, 0.1], 5, 0.45)
      said = Labels.findings(p, y, labels: ["dog", "car"])
      assert [:never_said | _] = ids(said)
      never = finding(said, :never_said)
      assert never.title == "2 labels never answered"
      assert never.detail =~ "dog, car: no row gets to the threshold"
      assert never.hint =~ ~r/puts? the rows with dog first: from 0\.\d+ on, it finds \d+ of/
      assert :too_few in ids(said)
      # And with the thresholds it is told of, no more.
      best = Labels.thresholds(p, y)
      refute :never_said in ids(Labels.findings(p, y, threshold: best))
    end

    test "outputs of a softmax, and one class per row" do
      {z, _} = Nx.Random.normal(Nx.Random.key(1), shape: {60, 4})
      p = Nx.divide(Nx.exp(z), Nx.sum(Nx.exp(z), axes: [1], keep_axes: true))
      y = Nx.greater(z, 0.5)
      assert %{level: :critical} = hd(Labels.findings(p, y))
      assert hd(Labels.findings(p, y)).id == :softmax

      one = Nx.equal(Nx.new_axis(Nx.argmax(z, axis: 1), 1), Nx.iota({1, 4}))
      # A softmax is right there: not told to change it and to keep it at once.
      assert :one_class in ids(Labels.findings(p, one))
      refute :softmax in ids(Labels.findings(p, one))
      refute :one_class in ids(Labels.findings(p, y))
    end

    test "sizes that are neither probabilities nor logits: an error, a distance" do
      {p, y} = several(200, [0.3, 0.2], 1)
      # Never below 0, and above 1 for some: as logits, every row would have every label.
      found = p |> Nx.multiply(5) |> Labels.findings(y) |> finding(:scores)
      assert found.level == :critical and found.detail =~ "every label is answered in every row"
      # The way out that it gives, logits, and too few rows to tell.
      score = Nx.multiply(p, 5)
      assert score |> Nx.divide(Nx.add(score, 1)) |> Labels.findings(y) |> finding(:scores) == nil

      assert p |> Nx.subtract(0.5) |> Nx.multiply(9) |> Labels.findings(y) |> finding(:scores) ==
               nil

      assert finding(Labels.findings(score[0..8], y[0..8]), :scores) == nil
    end

    test "a label by chance, one that is not there, and more answers than labels" do
      {p, y} = several(600, [0.4, 0.4, 0.4], 6)
      {q, _} = several(600, [0.4], 7)
      p = Nx.concatenate([p[[.., 0..1]], q], axis: 1)
      chance = finding(Labels.findings(p, y, labels: ~w(a b c)), :by_chance)
      assert chance.title == "1 label no better than chance" and chance.detail =~ "c: the rows"

      none = Nx.multiply(y, Nx.tensor([[1, 1, 0]]))
      assert finding(Labels.findings(p, none), :not_here).detail =~ "label 2: none of the 600"
      # Of a label that no row has, the error is not that of chance.
      refute :by_chance in ids(Labels.findings(p, none))

      many = Labels.findings(p, y, threshold: 0.05)
      assert :too_many in ids(many) and :always_the_same in ids(many)
    end
  end

  test "predictions that are not numbers measure nothing" do
    p = Nx.tensor([[:nan, 0.2], [0.1, 0.9]])
    y = [[1, 0], [0, 1]]
    seen = Labels.measure(p, y)
    assert {seen.right, seen.f1, seen.said, seen.there} == {nil, nil, nil, 2}
    assert Labels.findings(p, y) == []
    assert_raise ArgumentError, ~r/not all numbers/, fn -> Labels.thresholds(p, y) end
  end

  test "what is wrong is said" do
    p = Nx.tensor([[0.1, 0.2], [0.1, 0.9]])
    y = [[1, 0], [0, 1]]
    says = fn message, fun -> assert_raise ArgumentError, message, fun end
    says.(~r/y has a column of 0 and 1/, fn -> Labels.measure(p, [[[1, 0]], [[0, 1]]]) end)
    says.(~r/2 rows of 1 labels.*\{2, 2\}/, fn -> Labels.measure(p, [1, 0]) end)
    says.(~r/other values in it/, fn -> Labels.measure(p, [[1, 2], [0, 1]]) end)
    says.(~r/other values in it/, fn -> Labels.measure(p, [[1, 0.5], [0, 1]]) end)
    says.(~r/2 rows of 2 labels.*\{2, 1\}/, fn -> Labels.measure(p[[.., 0..0]], y) end)
    says.(~r/has 1 names, and y has 2/, fn -> Labels.measure(p, y, labels: ["a"]) end)
    says.(~r/one for each of the 2/, fn -> Labels.measure(p, y, threshold: [0.5]) end)
    says.(~r/one for each of the 2/, fn -> Labels.measure(p, y, threshold: 7) end)
    says.(~r/:thresholds/, fn -> Labels.measure(p, y, thresholds: 0.5) end)
    says.(~r/recall/, fn -> Labels.thresholds(p, y, recall: 7) end)
  end

  describe "the widget" do
    import Kino.Test
    setup :configure_livebook_bridge

    defp model(k \\ 3),
      do: Axon.input("x", shape: {nil, 4}) |> Axon.dense(k, activation: :sigmoid)

    defp params(model) do
      {init, _} = Axon.build(model, seed: 0)
      init.(Nx.template({1, 4}, :f32), Axon.ModelState.empty()).data
    end

    defp rows(n) do
      {x, _} = Nx.Random.normal(Nx.Random.key(3), shape: {n, 4})
      {x, Nx.greater(x[[.., 0..2]], Nx.tensor([[0.0, 0.8, 1.2]]))}
    end

    defp triples(packed) do
      for <<t::float-32-little, f::float-32-little,
            a::float-32-little <- Base.decode64!(packed)>>,
          do: {t, f, a}
    end

    test "sends what measure/3 says of the same rows, and reports from the third epoch" do
      {x, y} = rows(200)
      model = model()
      opts = [labels: ~w(a b c), threshold: [0.5, 0.4, 0.3]]

      widget =
        Tycho.Kino.Labels.new(
          model,
          x,
          y,
          [id: :lb_same, run: "lb", text: &"#{hd(&1)}"] ++ opts
        )

      first = connect(widget, nil, 5_000)
      assert %{n: 200, rows: 200, names: ~w(a b c), epochs: [], last: nil, text: true} = first
      assert first.there == y |> Nx.sum(axes: [0]) |> Nx.to_list()
      assert first.thresholds == [0.5, 0.4, 0.3]
      p = params(model)
      test = self()

      Tycho.listen(:lb_findings, fn _, meta ->
        if meta[:type] == :findings and meta[:source] == "labels", do: send(test, meta)
      end)

      probs = Axon.predict(model, p, x)
      seen = Labels.measure(probs, y, opts)
      findings = Labels.findings(probs, y, opts)
      assert findings != []

      for e <- 0..2 do
        Tycho.emit(%{}, %{type: :epoch, run: "lb", epoch: e, params: p})
        assert_broadcast_event(widget, "update", %{epochs: [%{epoch: ^e} = epoch]} = sent, 2000)
        assert epoch.metrics == Map.drop(seen, [:labels, :n])

        assert epoch.labels ==
                 for(l <- seen.labels, do: [l.said, l.found, l.average_precision, l.auc])

        assert sent.last.findings == findings
        if e < 2, do: refute_received(%{type: :findings})

        # The curve ends where every row that has the label is found.
        for {packed, there} <- Enum.zip(epoch.points, first.there) do
          points = triples(packed)
          assert length(points) <= 40
          assert {t, found, alarms} = List.last(points)
          assert found == there and alarms <= 200 - there and t > 0
        end

        for {best, t, l} <- Enum.zip([sent.last.best, Labels.thresholds(probs, y), seen.labels]),
            best != nil do
          assert best.threshold == t and best.found <= l.there
        end

        # The rows it is most surely wrong on, by their place in x.
        for {wrong, k} <- Enum.with_index(sent.last.wrong) do
          t = Enum.at([0.5, 0.4, 0.3], k)
          has = &Nx.to_number(y[&1][k])
          assert Enum.all?(wrong.missed, &(has.(&1.row) == 1 and &1.p < t and k in &1.labels))
          assert Enum.all?(wrong.alarms, &(has.(&1.row) == 0 and &1.p >= t and k in &1.said))
          assert Enum.map(wrong.missed, & &1.p) == wrong.missed |> Enum.map(& &1.p) |> Enum.sort()

          for r <- wrong.missed ++ wrong.alarms do
            assert r.text == "#{Nx.to_number(x[r.row][0])}"
            assert_in_delta r.p, Nx.to_number(probs[r.row][k]), 1.0e-6
          end
        end
      end

      assert_receive %{type: :findings, epoch: 2, run: "lb", findings: [_ | _]}, 1000
      assert [%{epoch: 0}, %{epoch: 1}, %{epoch: 2}] = connect(widget, nil, 5_000).epochs

      # Another training of the same name starts over (the first epoch did too).
      assert_broadcast_event(widget, "reset", %{}, 2000)
      Tycho.emit(%{}, %{type: :start, run: "lb", epoch: 0})
      assert_broadcast_event(widget, "reset", %{}, 2000)
      assert %{epochs: [], last: nil} = connect(widget, nil, 5_000)
      for id <- [:lb_same, :lb_findings], do: Tycho.stop(id)
    end

    test "a row chosen is chosen in the other widgets, by its place in x" do
      {x, y} = rows(200)
      model = model()
      widget = Tycho.Kino.Labels.new(model, x, y, id: :lb_pick, run: "lp", samples: 50)
      assert %{n: 50, rows: 200, linked: true} = connect(widget, nil, 5_000)
      Tycho.emit(%{}, %{type: :epoch, run: "lp", epoch: 0, params: params(model)})
      assert_broadcast_event(widget, "update", %{last: %{wrong: wrong}}, 2000)
      %{row: row, p: p} = wrong |> Enum.flat_map(& &1.missed) |> hd()
      all = Axon.predict(model, params(model), x)
      assert Enum.any?(Nx.to_flat_list(all[row]), &(abs(&1 - p) < 1.0e-6))

      Tycho.Selection.subscribe(Tycho.Selection.link(x, []))
      push_event(widget, "select", %{"row" => row})
      assert_receive {:tycho_select, ^row}, 1000
      Tycho.Selection.publish(Tycho.Selection.link(x, []), 3)
      assert_broadcast_event(widget, "select", %{row: 3}, 1000)
      Tycho.stop(:lb_pick)
    end

    test "predictions that are not numbers measure nothing, and the next epoch goes on" do
      {x, y} = rows(40)
      model = model()
      widget = Tycho.Kino.Labels.new(model, x, y, id: :lb_nan, run: "ln")
      p = params(model)
      nan = put_in(p, ["dense_0", "bias"], Nx.tensor([:nan, 0.0, 0.0]))
      Tycho.emit(%{}, %{type: :epoch, run: "ln", epoch: 0, params: nan})
      assert_broadcast_event(widget, "update", %{epochs: [epoch], last: last}, 2000)
      assert %{right: nil, f1: nil} = epoch.metrics
      assert last.findings == [] and last.best == [nil, nil, nil]
      # Without a number, it is the next one.
      Tycho.emit(%{}, %{type: :epoch, run: "ln", params: p})
      assert_broadcast_event(widget, "update", %{epochs: [%{epoch: 1, metrics: m}]}, 2000)
      assert is_float(m.right)
      Tycho.stop(:lb_nan)
    end

    test "refuses a model with another number of outputs, and y of one class" do
      {x, y} = rows(40)
      new = &Tycho.Kino.Labels.new/4
      says = fn message, fun -> assert_raise ArgumentError, message, fun end

      says.(~r/y has 3 labels, and the model's output has shape/, fn ->
        new.(model(2), x, y, [])
      end)

      says.(~r/y has 1 label, and the model's output has shape/, fn ->
        new.(model(), x, y[[.., 0]], [])
      end)

      says.(~r/:classes/, fn -> new.(model(), x, y, classes: ~w(a b c)) end)
    end
  end
end
