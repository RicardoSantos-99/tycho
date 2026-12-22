defmodule Tycho.AnomalyTest do
  use ExUnit.Case, async: true
  import Kino.Test
  doctest Tycho.Anomaly

  alias Tycho.Anomaly
  alias Tycho.Kino.Anomaly, as: Panel

  setup :configure_livebook_bridge

  defp normal(shape, seed), do: Nx.Random.normal(Nx.Random.key(seed), shape: shape) |> elem(0)
  defp ids(findings), do: Enum.map(findings, & &1.id)
  defp finding(findings, id), do: Enum.find(findings, &(&1.id == id))
  defp close(a, b, by \\ 1.0e-5), do: assert_in_delta(a, b, by)

  # Four columns tied in twos (the second follows the first, the fourth the third).
  defp tied(n, seed) do
    z = normal({n, 2}, seed)
    e = Nx.multiply(normal({n, 4}, seed + 1), 0.1)

    [z[[.., 0..0]], z[[.., 0..0]], z[[.., 1..1]], z[[.., 1..1]]]
    |> Nx.concatenate(axis: 1)
    |> Nx.add(e)
  end

  # What a model that learned those ties answers: the mean of each two.
  defp by_ties(x) do
    [a, b] = for c <- [0, 2], do: Nx.mean(x[[.., c..(c + 1)]], axes: [1], keep_axes: true)
    Nx.concatenate([a, a, b, b], axis: 1)
  end

  # Rows whose second column does not follow the first.
  defp broken(n, seed), do: tied(n, seed) |> Nx.multiply(Nx.tensor([1, -1, 1, 1]))
  defp said(n, m), do: List.duplicate(0, n) ++ List.duplicate(1, m)

  describe "measure/3" do
    test "the numbers, by hand" do
      x = Nx.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 4.0], [2.0, 4.0], [9.0, 9.0], [1.0, 1.0]])
      copies = Nx.tensor([[1.0, 0.0], [2.0, 0.0], [0.0, 2.0], [2.0, 4.0], [6.0, 9.0], [1.0, 0.0]])
      seen = Anomaly.measure(copies, x, anomalies: [0, 0, 0, 0, 1, 1], features: ["a", "b"])

      # The errors: 0.5, 0, 2, 0 and, of the anomalies, 4.5 and 0.5.
      assert Nx.to_flat_list(Anomaly.errors(copies, x)) == [0.5, 0.0, 2.0, 0.0, 4.5, 0.5]
      assert {seen.n, seen.there, seen.flagged} == {6, 2, 2}
      assert {seen.found, seen.missed, seen.alarms} == {1, 1, 1}
      assert {seen.recall, seen.precision} == {0.5, 0.5}
      close(seen.error, 2.5 / 4)
      # The normal rows vary 1 in the first column and 4 in the second.
      close(seen.copied, 1 - 1.25 / 5)
      # Of the 8 pairs, the first is above all 4, the second above 2 and level with one.
      close(seen.auc, 6.5 / 8)
      # (The two level with each other are taken together.)
      close(seen.average_precision, (1 + 2 / 4) / 2)

      [a, b] = seen.columns
      assert {a.name, b.name, a.column, b.column} == {"a", "b", 0, 1}
      close(a.error, 0.25)
      close(b.error, 1.0)
      close(a.share, 0.2)
      close(a.copied, 0.75)
      close(b.copied, 0.75)
      close(a.times, 4.5 / 0.25)
      close(b.times, 0.5 / 1.0)

      assert {low, high} = seen.auc_range
      assert low < seen.auc and seen.auc < high

      # The distance from the mean of the normal rows, (1, 2).
      far = x |> Nx.subtract(Nx.tensor([1.0, 2.0])) |> Nx.pow(2) |> Nx.mean(axes: [1])
      assert Nx.to_flat_list(far) == [2.5, 2.5, 2.5, 2.5, 56.5, 0.5]
      close(seen.by_mean.auc, 0.5)

      # What is documented, and no more.
      assert seen |> Map.keys() |> Enum.sort() ==
               ~w(alarms auc auc_range average_precision by_mean columns copied error flagged
                  found missed n precision recall shuffled there threshold)a
    end

    test "without anomalies, 1% is flagged, and what needs them is not known" do
      x = normal({300, 3}, 1)
      seen = Anomaly.measure(Nx.multiply(x, 0.5), x)
      assert seen.flagged == 3
      assert Enum.all?(~w(auc auc_range there found recall by_mean)a, &(seen[&1] == nil))
      close(seen.copied, 0.75, 0.01)
      assert Anomaly.measure(Nx.multiply(x, 0.5), x, flagged: 0.1).flagged == 30
    end

    test "the goals of the threshold" do
      # The errors go from 100 down to 1; every tenth is an anomaly, from the highest.
      x = Nx.tensor(for i <- 100..1//-1, do: [:math.sqrt(i)])
      zero = Nx.broadcast(0.0, {100, 1})
      odd = for i <- 0..99, do: if(rem(i, 10) == 0, do: 1, else: 0)
      at = fn opts -> Anomaly.measure(zero, x, [anomalies: odd] ++ opts) end

      assert {at.([]).flagged, at.([]).found} == {10, 1}
      assert {at.(recall: 0.5).found, at.(recall: 0.5).alarms} == {5, 36}
      assert {at.(precision: 0.5).found, at.(precision: 0.5).alarms} == {1, 1}
      assert {at.(threshold: 80.0).found, at.(threshold: 80.0).alarms} == {3, 18}
      assert at.(threshold: 1000).precision == nil
      assert at.(flagged: 0.2).flagged == 20

      # A threshold given back does the same.
      for goal <- [[recall: 0.5], [flagged: 0.2], [cost: {50, 1}]] do
        chosen = at.(goal)
        assert at.(threshold: chosen.threshold).flagged == chosen.flagged
      end
    end

    test "the range of the AUC is wide with few anomalies, even when they all come first" do
      few = Anomaly.measure(Nx.broadcast(0.0, {60, 1}), Nx.iota({60, 1}), anomalies: said(55, 5))

      many =
        Anomaly.measure(Nx.broadcast(0.0, {60, 1}), Nx.iota({60, 1}), anomalies: said(30, 30))

      assert few.auc == 1.0 and many.auc == 1.0
      {low, 1.0} = few.auc_range
      {higher, 1.0} = many.auc_range
      assert low < 0.8
      assert higher > 0.85
    end

    test "a series has a column for each feature, and images none" do
      x = normal({20, 5, 2}, 1)
      copies = Nx.multiply(x, Nx.tensor([1.0, 0.0]))
      seen = Anomaly.measure(copies, x, features: ["pump", "valve"])
      [pump, valve] = seen.columns
      assert {pump.name, pump.share, pump.copied} == {"pump", 0.0, 1.0}
      close(valve.share, 1.0)
      [row] = Anomaly.rows(copies, x, features: ["pump", "valve"], count: 1)
      assert Enum.all?(row.cells |> Enum.take(5), &(&1.name =~ ~r/^valve \(step [1-5]\)$/))

      images = normal({10, 6, 6, 1}, 2)
      assert Anomaly.measure(Nx.multiply(images, 0.5), images).columns == []
      # Any shape with every value of the row does.
      flat = Nx.reshape(Nx.multiply(images, 0.5), {10, 36})
      assert Anomaly.measure(flat, images) == Anomaly.measure(Nx.multiply(images, 0.5), images)
    end

    test "copies that are no numbers" do
      x = normal({10, 3}, 1)
      copies = Nx.put_slice(x, [0, 0], Nx.tensor([[:nan]], type: :f32))
      seen = Anomaly.measure(copies, x, anomalies: said(5, 5))

      assert {seen.n, seen.error, seen.threshold, seen.auc, seen.columns} ==
               {10, nil, nil, nil, []}

      assert [%{level: :critical, id: :not_numbers}] = Anomaly.findings(copies, x)
      assert Anomaly.rows(copies, x) == []
    end

    test "a perfect copy flags nothing, and divides by nothing" do
      x = normal({50, 3}, 1)
      seen = Anomaly.measure(x, x, anomalies: said(40, 10))
      assert {seen.error, seen.copied, seen.auc, seen.flagged} == {0.0, 1.0, 0.5, 0}
      assert Enum.all?(seen.columns, &(&1.share == nil and &1.times == nil))
      assert Anomaly.measure(Nx.broadcast(3.0, {5, 2}), Nx.broadcast(3.0, {5, 2})).copied == nil
    end

    test "what is asked wrongly" do
      x = normal({10, 3}, 1)
      ask = fn opts -> fn -> Anomaly.measure(x, x, opts) end end

      for {opts, says} <- [
            {[anomalies: [1, 0]], ~r/says it of 2 rows, and x has 10/},
            {[anomalies: List.duplicate(2, 10)], ~r/takes 1 for each row that is one/},
            {[anomalies: List.duplicate(0, 10)], ~r/0 of the 10 rows are/},
            {[features: ["a"]], ~r/features: has 1 names, and x 3 columns/},
            {[recall: 0.8], ~r/recall: needs anomalies:/},
            {[threshold: "high"], ~r/threshold: takes an error/},
            {[threshold: 1.0, flagged: 0.1], ~r/not both/},
            {[anomaly: 1], ~r/anomaly/}
          ],
          do: assert_raise(ArgumentError, says, ask.(opts))

      assert_raise ArgumentError, ~r/one score a row, see Tycho.Threshold/, fn ->
        Anomaly.measure(Nx.iota({10}), x)
      end
    end
  end

  test "rows/3 gives the values that do not fit, the worst first" do
    x = Nx.tensor([[1.0, 1.0, 1.0], [1.0, 5.0, 2.0], [1.0, 1.0, 1.5]])
    copies = Nx.broadcast(1.0, {3, 3})
    [first, second] = Anomaly.rows(copies, x, features: ~w(a b c), count: 2, threshold: 1.0)
    assert {first.row, first.flagged, first.anomaly} == {1, true, nil}
    assert {second.row, second.flagged} == {2, false}
    assert Enum.map(first.cells, & &1.name) == ~w(b c a)
    b = hd(first.cells)
    assert {b.value, b.copy} == {5.0, 1.0}
    close(b.share, 16 / 17)
    close(b.times, 16 / (16 / 3))
  end

  test "shuffle/1 keeps the values of each column, and breaks what ties them" do
    x = tied(3000, 1)
    shuffled = Anomaly.shuffle(x)
    assert Nx.shape(shuffled) == {1000, 4}
    assert Anomaly.shuffle(normal({7, 5, 2}, 1)) |> Nx.shape() == {7, 5, 2}

    together = fn x ->
      [a, b] = for c <- 0..1, do: Nx.subtract(x[[.., c]], Nx.mean(x[[.., c]]))
      Nx.to_number(Nx.mean(Nx.multiply(a, b)))
    end

    assert together.(x) > 0.9
    assert abs(together.(shuffled)) < 0.1
  end

  describe "findings/3" do
    test "nothing, of a model that knows the ties and of anomalies that break them" do
      x = Nx.concatenate([tied(500, 1), broken(30, 7)])
      opts = [anomalies: said(500, 30), shuffled: by_ties(Anomaly.shuffle(x))]
      assert Anomaly.findings(by_ties(x), x, opts) == []

      seen = Anomaly.measure(by_ties(x), x, opts)
      assert seen.auc > 0.9 and seen.by_mean.auc < 0.7
      assert seen.shuffled.auc > 0.9
      assert seen.shuffled.by_mean < 0.65
    end

    test "anomalies that are far away are told by the distance from the mean as well" do
      x = Nx.concatenate([tied(500, 1), Nx.multiply(broken(30, 7), 20)])
      found = Anomaly.findings(by_ties(x), x, anomalies: said(500, 30))
      assert ids(found) == [:no_better_than_the_mean]
      assert finding(found, :no_better_than_the_mean).level == :info
    end

    test "anomalies that do not come first, or come last" do
      x = tied(400, 1)
      odd = for i <- 0..399, do: if(rem(i, 10) == 0, do: 1, else: 0)
      assert :by_chance in ids(Anomaly.findings(by_ties(x), x, anomalies: odd))

      simple = Nx.concatenate([tied(300, 1), Nx.multiply(tied(30, 9), 0.01)])
      found = Anomaly.findings(by_ties(simple), simple, anomalies: said(300, 30))
      assert :upside_down in ids(found)
    end

    test "a model that copies anything, and one that copies nothing" do
      x = tied(500, 1)
      nearly = &Nx.multiply(&1, 0.9)
      found = Anomaly.findings(nearly.(x), x, shuffled: nearly.(Anomaly.shuffle(x)))
      assert ids(found) == [:copies_anything]

      zero = &Nx.multiply(&1, 0)
      found = Anomaly.findings(zero.(x), x, shuffled: zero.(Anomaly.shuffle(x)))
      assert ids(found) == [:copies_nothing]
    end

    test "an error of one column, for its scale or for what it is" do
      x = Nx.multiply(tied(300, 1), Nx.tensor([1, 1, 1, 50]))
      [found] = Anomaly.findings(Nx.multiply(x, 0.5), x, features: ~w(a b c amount))
      assert found.id == :one_column
      assert found.detail =~ "of amount, one of 4"
      assert found.hint =~ "standardize"

      x = tied(300, 1)
      copies = Nx.multiply(x, Nx.tensor([1, 1, 1, 0]))
      assert finding(Anomaly.findings(copies, x), :one_column).hint =~ "nothing about"
    end
  end

  # What a training sends of an epoch, as a recording gives it back.
  defp sent(copies, x, opts) do
    me = self()
    id = {:anomaly_sent, make_ref()}

    Tycho.listen(id, fn _, meta -> send(me, {id, meta}) end, run: inspect(id))
    Tycho.Predictions.emit(copies, x, [task: :copies, run: inspect(id)] ++ opts)
    Tycho.stop(id)
    assert_received {^id, event}
    {Tycho.Predictions.from_event!(event), event}
  end

  # The same, but for what f32 rounds.
  defp same(%Nx.Tensor{} = a, %Nx.Tensor{} = b), do: assert(a == b)

  defp same(a, b) when is_map(a) and is_map(b) do
    assert Map.keys(a) == Map.keys(b)
    for {k, v} <- a, do: same(v, b[k])
  end

  defp same(a, b) when is_tuple(a) and is_tuple(b),
    do: same(Tuple.to_list(a), Tuple.to_list(b))

  defp same(a, b) when is_list(a) and is_list(b) do
    assert length(a) == length(b)
    for {a, b} <- Enum.zip(a, b), do: same(a, b)
  end

  defp same(a, b) when is_float(a) and is_float(b),
    do: assert_in_delta(a, b, 1.0e-5 * max(abs(a), 1))

  defp same(a, b), do: assert(a == b)

  describe "what a training sends, without the rows nor the copies" do
    test "says the same as they do" do
      x = Nx.concatenate([tied(300, 1), Nx.multiply(broken(20, 7), 3)])
      odd = said(300, 20)
      copies = by_ties(x)
      shuffled = x |> Anomaly.shuffle() |> by_ties()
      named = [features: ~w(a b c d)]
      {given, event} = sent(copies, x, [anomalies: odd, shuffled: shuffled] ++ named)
      opts = [anomalies: odd, shuffled: shuffled] ++ named

      for goal <- [[], [recall: 0.8], [threshold: 0.3], [cost: {50, 1}]] do
        whole = Anomaly.measure(copies, x, opts ++ goal)
        same(Anomaly.measure(given, goal), whole)
        assert whole.shuffled.auc > 0.8
      end

      # Up to those that were sent.
      same(Anomaly.rows(given, count: 5), Anomaly.rows(copies, x, opts ++ [count: 5]))
      flat = Nx.broadcast(0.0, {320, 4})
      {none, _} = sent(flat, x, anomalies: odd, shuffled: flat)
      found = Anomaly.findings(none)
      assert :copies_nothing in ids(found)
      same(found, Anomaly.findings(flat, x, anomalies: odd, shuffled: flat))

      assert given.outputs |> Nx.shape() == {320, 1}
      assert given.y == Nx.tensor(odd, type: :u8)
      assert given.features == ~w(a b c d)
      assert given.index == Enum.to_list(0..319)
      # The rows of the data that they are.
      {some, _} = sent(copies, x, index: Enum.map(0..319, &(&1 * 3)), rows: 960)
      of = &Enum.map(Anomaly.rows(&1), fn row -> row.row end)
      assert of.(some) == Enum.map(Anomaly.rows(copies, x), &(&1.row * 3))
      # 12 rows of 4 columns at most, of the worst and of the best: not the 320.
      assert byte_size(event.predictions.copies.x) <= 24 * 4 * 4
    end

    test "of images, of steps, and without anomalies" do
      for {shape, names} <- [{{40, 6, 6, 1}, nil}, {{40, 8, 2}, ["pump", "valve"]}] do
        x = normal(shape, 3)
        copies = Nx.multiply(x, 0.7)
        opts = if names, do: [features: names], else: []
        {given, _} = sent(copies, x, opts)
        assert given.y == nil
        assert given.copies.shape == shape
        same(Anomaly.measure(given), Anomaly.measure(copies, x, opts))
        same(Anomaly.rows(given, count: 3), Anomaly.rows(copies, x, opts ++ [count: 3]))
      end
    end

    test "copies that are no numbers, and what is not well formed" do
      x = tied(20, 1)
      copies = Nx.indexed_put(x, Nx.tensor([[3, 1]]), Nx.tensor([:nan]))
      {given, event} = sent(copies, x, [])
      assert Anomaly.measure(given).error == nil
      assert ids(Anomaly.findings(given)) == [:not_numbers]
      assert given.outputs[3][0] |> Nx.to_number() == :nan

      {_, event2} = sent(Nx.multiply(x, 0.5), x, anomalies: said(15, 5))

      for {event, change} <- [
            {event, &Map.delete(&1, :copies)},
            {event2, &%{&1 | y: <<1>>}},
            {event2, &put_in(&1.copies.varies, <<0, 0>>)},
            {event2, &put_in(&1.copies.worst, <<99::32-little>>)},
            {event2, &put_in(&1.copies.x, <<>>)},
            {event2, &put_in(&1.copies.shape, [19, 4])}
          ],
          do:
            assert_raise(ArgumentError, ~r/not as run.predictions sends them/, fn ->
              Tycho.Predictions.from_event!(%{event | predictions: change.(event.predictions)})
            end)
    end

    test "what is asked wrongly" do
      x = tied(20, 1)
      emit = &Tycho.Predictions.emit(x, x, [task: :copies] ++ &1)

      assert_raise ArgumentError, ~r/classes: is not of a model that copies/, fn ->
        emit.(classes: ["a"])
      end

      assert_raise ArgumentError, ~r/anomalies: is of a model that copies/, fn ->
        Tycho.Predictions.emit(x, Nx.iota({20}), anomalies: said(10, 10))
      end
    end
  end

  # A model that is a function: the weights are how much of each column it copies.
  defp copier, do: fn params, x -> Nx.multiply(x, params["dense"]["kernel"]) end
  defp weights(values), do: %{"dense" => %{"kernel" => Nx.tensor(values, type: :f32)}}

  defp follow(widget, run, epochs) do
    Tycho.emit(%{}, %{type: :start, run: run})

    for {values, epoch} <- Enum.with_index(epochs),
        do: Tycho.emit(%{}, %{type: :epoch, run: run, epoch: epoch, params: weights(values)})

    Tycho.emit(%{}, %{type: :done, run: run})
    connect(widget, nil, 5_000)
  end

  defp panel(x, name, opts, epochs) do
    widget = Panel.new(copier(), x, [id: {:anomaly, name}, run: name] ++ opts)
    on_exit(fn -> Tycho.stop({:anomaly, name}) end)
    {widget, follow(widget, name, epochs)}
  end

  # `{threshold, found, alarms}` of what is sent to the page.
  defp points(%{points: text}) do
    for <<t::float-32-little, f::float-32-little, a::float-32-little <- Base.decode64!(text)>>,
      do: {t, round(f), round(a)}
  end

  describe "the panel" do
    test "has the numbers of measure/3 at each epoch" do
      x = Nx.concatenate([tied(300, 1), Nx.multiply(broken(20, 7), 3)])
      odd = said(300, 20)
      epochs = [[0.1, 0.1, 0.1, 0.1], [0.9, 0.5, 0.5, 0.9]]
      {_, data} = panel(x, "numbers", [anomalies: odd, features: ~w(a b c d)], epochs)

      assert {data.n, data.rows, data.there, data.kind} == {320, 320, 20, :columns}
      assert Enum.map(data.epochs, & &1.epoch) == [0, 1]

      for {values, sent} <- Enum.zip(epochs, data.epochs) do
        copies = Nx.multiply(x, Nx.tensor(values, type: :f32))
        seen = Anomaly.measure(copies, x, anomalies: odd)

        for key <- ~w(error copied threshold flagged found alarms auc average_precision)a,
            do: close(sent.metrics[key], seen[key])

        # What a threshold of the chart does is what it does.
        points = points(sent)
        assert {_, 0, 0} = hd(points)
        assert {_, 20, 300} = List.last(points)

        for {t, found, alarms} <- Enum.take_every(points, 9) do
          again = Anomaly.measure(copies, x, anomalies: odd, threshold: t)
          assert {again.found, again.alarms} == {found, alarms}
        end

        assert Enum.sum(sent.bins.normal) == 300
        assert Enum.sum(sent.bins.odd) == 20
      end

      # The columns with most of the error come first.
      assert data.last.columns |> Enum.take(2) |> Enum.map(& &1.name) |> Enum.sort() == ~w(b c)
      rows = data.last.rows
      listed = fn places -> Enum.map(places, &Enum.at(rows.rows, &1)) end
      assert Enum.sort_by(listed.(rows.worst), & &1.error, :desc) == listed.(rows.worst)
      assert Enum.all?(listed.(rows.best), & &1.anomaly)
    end

    test "samples enough rows to have anomalies, and names them by their place in x" do
      x = Nx.iota({5000, 2}, axis: 0, type: :f32)
      {_, data} = panel(x, "sampled", [samples: 100], [[0.5, 0.5]])
      assert {data.n, data.rows, data.there} == {100, 5000, nil}
      # The error grows with the row, and the last one is among those taken.
      assert Enum.at(data.last.rows.rows, hd(data.last.rows.worst)).row > 4900
      assert hd(data.epochs).bins.odd == nil

      odd = for i <- 0..4999, do: if(rem(i, 25) == 0, do: 1, else: 0)
      assert Panel.setup(copier(), x, anomalies: odd).client.n == 5000
      assert Panel.setup(copier(), x, []).client.n == 2000
    end

    test "draws the images, their copies and where they differ" do
      x = normal({12, 6, 6, 1}, 1)
      {_, data} = panel(x, "images", [], [[0.5]])
      assert {data.kind, data.picture} == {:image, %{w: 6, h: 6, c: 1}}
      assert data.last.columns == []
      assert %{x: _, copies: _, away: _} = data.last.rows.drawn
    end

    test "draws the feature of a series that is copied worst" do
      x = normal({12, 8, 2}, 1)
      {_, data} = panel(x, "series", [features: ["pump", "valve"]], [[1.0, 0.5]])
      assert data.kind == :steps
      %{steps: steps, of: drawn} = data.last.rows.drawn
      assert steps == Enum.to_list(0..7)
      assert Enum.all?(drawn, &(&1.name == "valve" and hd(&1.parts).share == 1.0))
      [first | _] = drawn
      for {v, copy} <- Enum.zip(first.x, first.copies), do: close(copy, v / 2)
    end

    test "an epoch that is no number, and the one after it" do
      x = tied(50, 1)
      bad = [:nan, 1.0, 1.0, 1.0]
      {widget, data} = panel(x, "nan", [], [[0.5, 0.5, 0.5, 0.5], bad])

      assert [%{metrics: %{error: e}}, %{metrics: %{error: nil}, bins: nil, points: ""}] =
               data.epochs

      assert is_float(e)
      assert ids(data.last.findings) == [:not_numbers]
      assert data.last.rows == nil

      # A new run starts over.
      data = follow(widget, "nan", [[0.5, 0.5, 0.5, 0.5]])
      assert [%{metrics: %{error: ^e}}] = data.epochs
    end

    test "its findings reach the diagnosis from the third epoch on" do
      me = self()

      Tycho.listen(:anomaly_reported, fn _, meta ->
        if meta[:type] == :findings and meta[:run] == "said", do: send(me, {:said, meta})
      end)

      on_exit(fn -> Tycho.stop(:anomaly_reported) end)
      zero = [0.0, 0.0, 0.0, 0.0]
      panel(tied(50, 1), "said", [], [zero, zero, zero])
      assert_receive {:said, %{source: source, findings: [found]}}, 2000
      assert to_string(source) == "anomaly"
      assert found.id in [:copies_nothing, "copies_nothing"]
    end

    test "says so when the model does not copy its input" do
      model = Axon.input("x", shape: {nil, 4}) |> Axon.dense(2)

      assert_raise ArgumentError, ~r/the model copies its input, an autoencoder/, fn ->
        Panel.new(model, tied(10, 1), id: :anomaly_wrong)
      end

      assert_raise ArgumentError, ~r/needs anomalies:/, fn ->
        Panel.new(copier(), tied(10, 1), recall: 0.8, id: :anomaly_wrong)
      end
    end

    test "a row picked in it is picked in the others, and the other way round" do
      x = tied(30, 1)
      {widget, _} = panel(x, "picked", [link: :anomaly_link], [[0.5, 0.5, 0.5, 0.5]])
      other = Tycho.Selection.link(x, link: :anomaly_link)
      Tycho.Selection.subscribe(other)
      push_event(widget, "select", %{"row" => 7})
      assert_receive {:tycho_select, 7}, 1000
    end
  end
end
