defmodule Tycho.ForecastTest do
  use ExUnit.Case, async: true

  alias Tycho.Forecast

  # A few numbers that look like chance, the same ones every time.
  defp noise(n, seed) do
    state = :rand.seed_s(:exsss, {seed, 2, 3})
    {xs, _} = Enum.map_reduce(1..n, state, fn _, s -> :rand.normal_s(s) end)
    xs
  end

  defp windows(z, b, h, every) do
    z = List.to_tuple(z)
    starts = Enum.to_list(b..(tuple_size(z) - h)//every)
    pick = fn from, to -> Nx.tensor(for(k <- from..to, do: elem(z, k)), type: :f32) end

    {Nx.stack(for s <- starts, do: pick.(s - b, s - 1)),
     Nx.stack(for s <- starts, do: pick.(s, s + h - 1))}
  end

  defp daily(n, seed \\ 1) do
    for {e, k} <- Enum.with_index(noise(n, seed)),
        do: 10 + 3 * :math.sin(2 * :math.pi() * k / 24) + 0.5 * e
  end

  defp ids(r), do: Enum.map(r.findings, & &1.id)
  defp finding(r, id), do: Enum.find(r.findings, &(&1.id == id))

  test "the numbers, by hand" do
    # A series 1 2 4 7 11 16 22, two steps ahead of each row, with two values before.
    past = Nx.tensor([[1, 2], [2, 4], [4, 7], [7, 11]])
    y = Nx.tensor([[4, 7], [7, 11], [11, 16], [16, 22]])
    p = Nx.tensor([[5, 7], [7, 9], [10, 16], [16, 26]])
    r = Forecast.find(p, y, past: past, every: 1)

    assert_in_delta r.metrics.mae, (1 + 0 + 0 + 2 + 1 + 0 + 0 + 4) / 8, 1.0e-6
    assert_in_delta r.metrics.rmse, :math.sqrt((1 + 4 + 1 + 16) / 8), 1.0e-6
    assert_in_delta r.metrics.bias, (1 - 2 - 1 + 4) / 8, 1.0e-6
    assert r.by_step == [0.5, 1.5]

    assert [%{name: "the last value", mae: mae, by_step: [one, two]}] = r.against
    assert_in_delta one, (2 + 3 + 4 + 5) / 4, 1.0e-6
    assert_in_delta two, (5 + 7 + 9 + 11) / 4, 1.0e-6
    assert_in_delta r.metrics.skill, 1 - 1 / mae, 1.0e-6
    assert finding(r, "too_short").detail =~ "4 forecasts"
  end

  test "the past, the steps between rows and the season are found by themselves" do
    {x, y} = windows(daily(700), 48, 12, 3)
    p = Nx.add(y, 0.1)

    r = Forecast.find(p, y, x: x)
    assert {r.every, r.season} == {3, 24}

    assert Enum.map(r.against, & &1.name) == ["the value 24 steps before", "the last value"]

    # As by hand, from the past of each row.
    by_hand = fn guess -> guess |> Nx.subtract(y) |> Nx.abs() |> Nx.mean() |> Nx.to_number() end
    [day, last] = r.against
    assert_in_delta day.mae, by_hand.(x[[.., 24..35]]), 1.0e-5
    assert_in_delta last.mae, by_hand.(x[[.., -1..-1//1]]), 1.0e-5

    # Scaled, and as one column of many.
    scaled = Nx.divide(Nx.subtract(x, 10), 3)
    many = Nx.stack([Nx.multiply(x, 0), scaled, Nx.sin(x)], axis: 2)

    for x <- [scaled, many] do
      s = Forecast.find(p, y, x: x)
      assert_in_delta hd(s.against).mae, day.mae, 1.0e-4
      assert {s.every, s.season} == {3, 24}
    end

    # Rows that overlap say it all but for the first ones.
    alone = Forecast.find(p, y)
    assert {alone.every, alone.season} == {3, 24}
    assert_in_delta hd(alone.against).mae, day.mae, 0.05
  end

  test "a forecast longer than the season goes back as many as it takes" do
    {x, y} = windows(for(k <- 0..400, do: rem(k, 4) * 1.0 + div(k, 4)), 12, 6, 1)
    r = Forecast.find(y, y, x: x, season: 4)
    season = Enum.find(r.against, &(&1.name =~ "4 steps before"))
    # It grows by 1 a turn: one turn before for 4 steps, two for the others.
    assert Enum.map(season.by_step, &Float.round(&1, 4)) == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0]
  end

  test "one step ahead, with y of one number a row" do
    {x, y} = windows(daily(500), 30, 1, 1)
    r = Forecast.find(Nx.add(y, 0.1), Nx.squeeze(y), x: x)
    assert {r.every, r.season, length(r.by_step)} == {1, 24, 1}
    assert "beats" in ids(r)
    refute finding(r, "beats").title =~ "ahead"
  end

  test "rows that do not overlap, with days left out, do not go on into each other" do
    z = daily(24 * 40)
    {x, y} = windows(z, 48, 24, 24)
    kept = Nx.tensor(for i <- 0..(Nx.axis_size(y, 0) - 1), i not in 10..14, do: i)
    {x, y} = {Nx.take(x, kept), Nx.take(y, kept)}
    r = Forecast.find(y, y, x: x)
    assert {r.every, r.season} == {24, 24}
    day = Enum.find(r.against, &(&1.name =~ "24"))
    by_hand = x[[.., 24..47]] |> Nx.subtract(y) |> Nx.abs() |> Nx.mean() |> Nx.to_number()
    assert_in_delta day.mae, by_hand, 1.0e-5
  end

  test "better, worse, and no telling" do
    {x, y} = windows(daily(1000), 48, 12, 1)
    {_, e} = windows(noise(1000, 7), 48, 12, 1)

    better = Forecast.find(Nx.add(y, Nx.multiply(e, 0.2)), y, x: x)
    assert ids(better) == ["beats"]
    assert better.metrics.skill > 0.5

    worse = Forecast.find(Nx.add(y, Nx.multiply(e, 2)), y, x: x)
    assert "loses" in ids(worse)
    assert worse.metrics.skill < 0
    assert finding(worse, "loses").title == "Repeating the value 24 steps before does better"

    # As far off as another one, by other errors.
    {_, e2} = windows(noise(1000, 8), 48, 12, 1)
    other = Nx.add(y, Nx.multiply(e2, 0.2))
    even = Forecast.find(Nx.add(y, Nx.multiply(e, 0.2)), y, x: x, against: [agency: other])
    assert hd(even.against).name == "agency"
    assert "even" in ids(even)
    assert finding(even, "even").title == "Not clearly better than agency"
  end

  test "worse only at some steps ahead" do
    {x, y} = windows(daily(1000), 48, 12, 1)
    {_, e} = windows(noise(1000, 7), 48, 12, 1)
    by = Nx.tensor([1.2, 1.2, 1.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 1.2, 0.1])
    r = Forecast.find(Nx.add(y, Nx.multiply(e, by)), y, x: x, unit: "hour")
    assert "beats" in ids(r)
    assert finding(r, "loses_ahead").title =~ "does better 1 to 3, 11 hours ahead"
  end

  test "what goes wrong with a forecast" do
    n = 1000
    {x, y} = windows(daily(n), 48, 12, 1)
    {_, e} = windows(noise(n, 7), 48, 12, 1)
    e = Nx.multiply(e, 0.3)
    off = fn fun -> elem(windows(Enum.map(0..(n - 1), fun), 48, 12, 1), 1) end
    find = fn error -> Forecast.find(y |> Nx.add(e) |> Nx.add(error), y, x: x) end

    refute Enum.any?(ids(find.(0)), &(&1 != "beats"))
    assert finding(find.(0.5), "bias").title == "It says too much on average"
    assert finding(find.(-0.5), "bias").title == "It says too little on average"
    assert "drift" in ids(find.(off.(&(&1 / n - 0.5))))

    missed = find.(off.(&if(rem(&1, 24) == 8, do: -2.0, else: 0.0)))
    assert finding(missed, "season_missed").title == "It errs the same way every 24 steps"
    # The first value predicted is number 48: the 8 of each day is the 9th from it.
    assert finding(missed, "season_missed").detail =~ "At step 9 of each 24"
    assert finding(missed, "season_missed").detail =~ "too little"
  end

  test "repeating the last value, and inputs that have the answer" do
    walk = 1000 |> noise(3) |> Enum.scan(&(&1 + &2))
    {x, y} = windows(walk, 20, 4, 1)
    last = Nx.broadcast(x[[.., -1..-1//1]], y)
    r = Forecast.find(last, y, x: x)
    assert "repeats_last" in ids(r)
    refute "knows_the_future" in ids(r)

    late = Nx.concatenate([x, y[[.., 0..1]]], axis: 1)
    r = Forecast.find(y, y, x: late, unit: "day")
    assert %{level: "critical", detail: detail} = hd(r.findings)
    assert detail =~ "2 days ahead"
    # What it knows is not taken for the past.
    assert Enum.find(r.against, &(&1.name == "the last value")).mae > 0
  end

  test "the times name the steps, and the points of the season" do
    {x, y} = windows(daily(1000), 48, 12, 1)
    at = &NaiveDateTime.add(~N[2024-01-03 00:00:00], &1 * 3600)
    times = Enum.map(0..(Nx.axis_size(y, 0) - 1), at)
    {_, wrong} = windows(for(k <- 0..999, do: if(rem(k, 24) == 8, do: 3, else: 0)), 48, 12, 1)
    r = Forecast.find(Nx.add(y, wrong), y, x: x, times: times)
    assert hd(r.against).name == "the value 24 hours before"
    assert finding(r, "season_missed").detail =~ "At 08:00 it says"
  end

  test "undoes what was done to the target" do
    {x, y} = windows(daily(500), 48, 6, 1)
    {lx, ly} = {Nx.log(x), Nx.log(y)}
    a = Forecast.find(Nx.add(y, 0.5), y, x: x)
    b = Forecast.find(Nx.log(Nx.add(y, 0.5)), ly, x: lx, inverse: &Nx.exp/1)
    assert_in_delta a.metrics.mae, b.metrics.mae, 1.0e-4
    assert_in_delta hd(a.against).mae, hd(b.against).mae, 1.0e-4
    assert Enum.map(a.against, & &1.name) == Enum.map(b.against, & &1.name)
  end

  test "without a past it says so" do
    y = Nx.tensor(noise(100, 1))
    r = Forecast.find(Nx.add(y, Nx.tensor(noise(100, 2))), y)
    assert r.against == [] and r.metrics.skill == nil
    assert ids(r) == ["nothing_to_beat"]
    # In the order of time, they are one series.
    assert [%{name: "the last value"}] = Forecast.find(y, y, every: 1).against
  end

  test "a series that never changes" do
    y = Nx.broadcast(3.0, {100, 4})
    r = Forecast.find(Nx.add(y, 0.0), y, x: Nx.broadcast(3.0, {100, 8}))
    assert r.metrics.mae == 0.0
    refute "knows_the_future" in ids(r)
  end

  test "refuses what it cannot take" do
    y = Nx.iota({30, 4}, type: :f32)

    for {opts, message} <- [
          {[every: 0], "every:"},
          {[every: 2], "every: 2 does not fit y"},
          {[season: 1], "season:"},
          {[past: Nx.iota({3, 4})], "one row for each"},
          {[against: [a: Nx.iota({30, 3})]], "shape of y"},
          {[against: 3], "against:"},
          {[times: [1, 2]], "times:"},
          {[samples: 0], "samples:"},
          {[inverse: 2], "inverse:"},
          {[inverse: &Nx.sum/1], "inverse:"},
          {[sason: 3], "sason"}
        ] do
      assert_raise ArgumentError, ~r/#{Regex.escape(message)}/, fn ->
        Forecast.find(y, y, opts)
      end
    end

    assert_raise ArgumentError, ~r/output 3/, fn -> Forecast.find(y[[.., 0..2]], y) end
    quantiles = Nx.iota({30, 4, 3})
    assert_raise ArgumentError, ~r/one series at a time/, fn -> Forecast.find(quantiles, y) end
    assert_raise ArgumentError, ~r/diverge/, fn -> Forecast.find(Nx.divide(y, 0), y) end
    assert_raise ArgumentError, ~r/finite/, fn -> Forecast.find(y, Nx.divide(y, 0)) end
  end

  test "the last rows, with samples:" do
    {x, y} = windows(daily(1000), 48, 6, 1)
    n = Nx.axis_size(y, 0)
    some = Forecast.find(Nx.add(y, 0.1), y, x: x, samples: 300)
    cut = &Nx.slice_along_axis(&1, n - 300, 300, axis: 0)
    assert some == Forecast.find(cut.(Nx.add(y, 0.1)), cut.(y), x: cut.(x))
  end

  describe "the widget" do
    import Kino.Test
    setup :configure_livebook_bridge

    defp values(packed), do: for(<<v::binary-4 <- Base.decode64!(packed)>>, do: number(v))
    defp number(<<v::float-32-little>>), do: v
    defp number(_), do: nil

    defp params(model, steps) do
      {init, _} = Axon.build(model, seed: 0)
      init.(Nx.template({1, steps}, :f32), Axon.ModelState.empty()).data
    end

    test "sends what find/3 says of the same rows, and reports from the third epoch" do
      {x, y} = windows(daily(400), 48, 6, 1)
      model = Axon.input("x", shape: {nil, 48}) |> Axon.dense(6)
      opts = [unit: "hour", samples: 200]

      widget =
        Tycho.Kino.Forecast.new(model, x, y, [id: :fc_same, run: "fc", target: "load"] ++ opts)

      first = connect(widget, nil, 5_000)
      n = Nx.axis_size(y, 0)
      assert %{n: 200, drawn: 200, steps: 6, target: "load", season: 24, epochs: []} = first
      assert first.first == n - 200
      close(values(first.truth), y[(n - 200)..-1//1])
      # The past that a page draws is that of the rows it draws.
      assert first.back == 24
      close(values(first.past), x[[(n - 200)..-1//1, -24..-1//1]])

      p = params(model, 48)
      test = self()

      Tycho.listen(:fc_findings, fn _, meta ->
        if meta[:type] == :findings and meta[:source] == "forecast", do: send(test, meta)
      end)

      for e <- 0..2 do
        Tycho.emit(%{}, %{type: :epoch, run: "fc", epoch: e, params: p})
        assert_broadcast_event(widget, "update", %{epochs: [%{epoch: ^e} = epoch]} = sent, 2000)
        predictions = Axon.predict(model, p, x)
        r = Forecast.find(predictions, y, [x: x] ++ opts)
        assert_in_delta epoch.metrics.mae, r.metrics.mae, 1.0e-6
        assert epoch.metrics.by_step == r.by_step
        assert Enum.map(sent.findings, & &1.id) == ids(r)
        close(values(epoch.predictions), predictions[(n - 200)..-1//1])
        if e < 2, do: refute_received(%{type: :findings})
      end

      assert_receive %{type: :findings, epoch: 2, run: "fc", findings: [_ | _]}, 1000
      assert [%{epoch: 0}, %{epoch: 1}, %{epoch: 2}] = connect(widget, nil, 5_000).curve
      for id <- [:fc_same, :fc_findings], do: Tycho.stop(id)
    end

    test "draws the last rows of a long set, and says from which" do
      {x, y} = windows(daily(2600), 30, 24, 1)
      model = Axon.input("x", shape: {nil, 30}) |> Axon.dense(24)
      first = connect(Tycho.Kino.Forecast.new(model, x, y, id: :fc_long), nil, 5_000)
      n = Nx.axis_size(y, 0)
      assert %{n: ^n, drawn: 416} = first
      assert first.first == n - 416 and length(first.along) == 416
      assert length(values(first.truth)) == 416 * 24
      assert Enum.all?(first.against, &(length(values(&1.rows)) == 416 * 24))
      Tycho.stop(:fc_long)
    end

    test "refuses a model that says another number of steps, and options it has not" do
      {x, y} = windows(daily(200), 24, 6, 1)
      model = Axon.input("x", shape: {nil, 24}) |> Axon.dense(5)

      assert_raise ArgumentError, ~r/y has 6 steps a row, and the model's output/, fn ->
        Tycho.Kino.Forecast.new(model, x, y)
      end

      assert_raise ArgumentError, ~r/:x/, fn -> Tycho.Kino.Forecast.new(model, x, y, x: x) end
    end

    test "predictions that are not numbers measure nothing, and the next epoch goes on" do
      {x, y} = windows(daily(200), 24, 1, 1)
      model = Axon.input("x", shape: {nil, 24}) |> Axon.dense(1)
      widget = Tycho.Kino.Forecast.new(model, x, y, id: :fc_nan)
      p = params(model, 24)
      nan = put_in(p, ["dense_0", "bias"], Nx.tensor([:nan]))
      Tycho.emit(%{}, %{type: :epoch, epoch: 0, params: nan})
      assert_broadcast_event(widget, "update", %{epochs: [epoch], findings: []}, 10_000)
      assert %{mae: nil, by_step: nil} = epoch.metrics
      assert Enum.all?(values(epoch.predictions), &(&1 == nil))
      # Without a number, it is the next one.
      Tycho.emit(%{}, %{type: :epoch, params: p})
      assert_broadcast_event(widget, "update", %{epochs: [%{epoch: 1, metrics: m}]}, 10_000)
      assert is_float(m.mae)
      Tycho.stop(:fc_nan)
    end

    defp close(list, tensor) do
      flat = Nx.to_flat_list(tensor)
      assert length(list) == length(flat)
      for {a, b} <- Enum.zip(list, flat), do: assert_in_delta(a, b, 1.0e-4)
    end
  end
end
