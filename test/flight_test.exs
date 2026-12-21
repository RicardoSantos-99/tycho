defmodule Tycho.FlightTest do
  use ExUnit.Case, async: false

  alias Tycho.Flight

  # y = 2·x₀ − x₁ + noise, and one target in the data 40 times too large: row 5 of
  # batch 30 (of 40 batches of 16).
  def data do
    {x, key} = Nx.Random.normal(Nx.Random.key(1), shape: {640, 2})
    {noise, _} = Nx.Random.normal(key, 0.0, 0.05, shape: {640, 1})
    y = x |> Nx.dot(Nx.tensor([[2.0], [-1.0]])) |> Nx.add(noise)
    outlier = 30 * 16 + 5
    y = Nx.put_slice(y, [outlier, 0], Nx.multiply(y[outlier..outlier], 40))
    {x, y, Stream.zip(Nx.to_batched(x, 16), Nx.to_batched(y, 16))}
  end

  def model do
    Axon.input("x", shape: {nil, 2})
    |> Axon.dense(8, activation: :tanh)
    |> Axon.dense(1)
  end

  defmodule DonatedBackend do
    # A tensor whose buffer the compiler has taken, as EXLA's after a donated step.
    defstruct []
    def backend_copy(_, _, _), do: raise("Buffer has been deleted or donated.")
  end

  test "weights donated to the step: the spike says so instead of stopping the training" do
    gone = %{Nx.tensor([1.0]) | data: %DonatedBackend{}}
    step_state = %{model_state: %{"dense_0" => %{"kernel" => gone}}}

    assert {:error, error} = Tycho.Axon.weights_before(step_state)
    assert error =~ "donate_state?: true"

    spike = %{step: 31, epoch: 0, loss: 9.0, median: 1.0, ratio: 9.0, window: []}
    spike = Map.put(spike, :flight, %{index: 30, error: error})
    assert Flight.explained?(spike)

    assert %{examples: nil, batch: 30, text: text} =
             Flight.explain(spike, model(), :mean_squared_error)

    assert text =~ "donate_state?: true"
  end

  test "several labels or numbers a row are not one answer" do
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(3)
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {4, 3})
    state = model |> Axon.build() |> elem(0) |> then(& &1.(x, Axon.ModelState.empty()))
    spike = %{step: 31, epoch: 0, loss: 9.0, median: 1.0, ratio: 9.0, window: []}

    answers = fn y ->
      spike = Map.put(spike, :flight, %{index: 30, batch: {x, y}, model_state: state})
      r = Flight.explain(spike, model, :mean_squared_error)
      r.examples |> Enum.sort_by(& &1.row) |> Enum.map(&{&1.target, is_number(&1.prediction)})
    end

    assert answers.(Nx.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]])) ==
             [{1, true}, {0, true}, {2, true}, {1, true}]

    assert answers.(x) == List.duplicate({nil, false}, 4)
  end

  test "a spike keeps its batch, and the outlier carries the step's gradient" do
    {_x, _y, train} = data()
    model = model()
    collector = Flight.collect(run: "flight", id: :flight_test)
    me = self()

    Tycho.listen(:flight_findings, fn _m, meta ->
      if meta[:type] == :findings and meta[:source] == "flight", do: send(me, {:finding, meta})
    end)

    model
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "flight", flight: [keep: 2])
    |> Axon.Loop.run(Flight.batches(train), Axon.ModelState.empty(), epochs: 3)

    spikes = Flight.spikes(collector)
    # The batch with the outlier, every epoch: step 31 of 40 in each.
    assert [%{step: 31, epoch: 0} | _] = spikes
    assert Enum.all?(spikes, &(rem(&1.step, 40) == 31))
    [first, second | rest] = spikes
    assert first.ratio > 4 and first.loss > 4 * first.median
    assert length(first.window) == 30
    assert %{batch: {%Nx.Tensor{}, %Nx.Tensor{}}, model_state: %Axon.ModelState{}} = first.flight
    assert second.flight != nil
    # Beyond keep: no batch, no weights.
    assert Enum.all?(rest, &(&1.flight == nil))

    assert_receive {:finding, %{findings: [%{id: "loss_spike", title: "Loss spike at step 31"}]}}

    r = Flight.explain(first, model, :mean_squared_error)
    assert r.n == 16 and length(r.examples) == 16
    assert [%{row: 5, share: share} | _] = r.examples
    assert share > 0.6
    assert r.carry.k == 1
    # Batch 30 of the epoch (from 0): row 30 * 16 + 5 of the data, which is not shuffled.
    assert r.batch == 30
    assert [a, b] = hd(r.examples).input
    {x, y, _} = data()
    assert_in_delta a, Nx.to_number(x[485][0]), 1.0e-6
    assert_in_delta b, Nx.to_number(x[485][1]), 1.0e-6
    assert_in_delta hd(r.examples).target, Nx.to_number(y[485][0]), 1.0e-4
    assert_in_delta Enum.sum(Enum.map(r.examples, & &1.share)), 1.0, 1.0e-3
    assert %{target: target, prediction: prediction} = hd(r.examples)
    assert is_float(target) and is_float(prediction) and abs(target) > 10
    assert [%{name: _, norm: _} | _] = r.layers
    assert r.text =~ "At step 31 (epoch 1) the loss of the batch was"
    assert r.text =~ "1 of its 16 examples carries"
    assert r.text =~ "row 5 alone"

    # Beyond keep, it says why there is nothing to take apart.
    assert %{examples: nil, text: text} =
             Flight.explain(List.last(spikes), model, :mean_squared_error)

    assert text =~ "keep"

    # The same with a loss given as a function, and a limit.
    mse = fn y, p -> Nx.mean(Nx.pow(Nx.subtract(y, p), 2)) end
    f = Flight.explain(first, model, mse, limit: 3)
    assert [%{row: 5} | _] = f.examples
    assert length(f.examples) == 3

    Tycho.stop(:flight_test)
    Tycho.stop(:flight_findings)
  end

  test "without batches/1 the spike is found, but not its batch; a recording keeps them",
       %{} do
    {_x, _y, train} = data()
    dir = Path.join(System.tmp_dir!(), "tycho_flight_test")
    File.rm_rf!(dir)
    path = Path.join(dir, "f.tycho")
    # A batch left by an earlier training in this process is not this training's.
    {x, y, _} = data()
    Process.put({Tycho.Flight, :batch}, {7, {x[0..1], y[0..1]}})

    model()
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(run: "flight2", flight: true, record: path)
    |> Axon.Loop.run(train, Axon.ModelState.empty(), epochs: 1)

    assert [%{step: 31, flight: %{batch: nil, model_state: %Axon.ModelState{}}} = s] =
             Flight.spikes(path)

    assert Flight.explain(s, model(), :mean_squared_error).text =~ "Tycho.Flight.batches/1"
    assert Process.get({Tycho.Flight, :batch}) == nil

    assert_raise ArgumentError, ~r/limit:/, fn ->
      Flight.explain(s, model(), :mean_squared_error, limit: 0)
    end

    File.rm_rf!(dir)
  end

  test "a breakpoint on a spike pauses the training right after its step" do
    {_x, _y, train} = data()
    Tycho.Control.reset("fb")
    me = self()

    Tycho.listen(:flight_break, fn _m, meta ->
      case meta do
        %{type: :step, run: "fb"} -> send(me, {:step, meta.step})
        %{type: :change, change: :break, run: "fb"} -> send(me, {:break, meta})
        %{type: :checkpoint, run: "fb"} -> send(me, {:checkpoint, meta.reason})
        _ -> :ok
      end
    end)

    Tycho.Diagnosis.act(%{"loss_spike" => :break}, run: "fb", id: :flight_act)

    training =
      Task.async(fn ->
        model()
        |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01),
          log: 0,
          seed: 0
        )
        |> Tycho.Axon.attach(run: "fb", flight: true, every: 1)
        |> Axon.Loop.run(Flight.batches(train), Axon.ModelState.empty(), epochs: 2)
      end)

    assert_receive {:break, %{finding: "loss_spike", title: "Loss spike at step 31"}}, 30_000
    assert_receive {:checkpoint, "loss_spike"}, 5_000
    Process.sleep(300)
    assert Tycho.Control.status("fb") == :pause
    assert Enum.max(steps([])) == 31

    # The second spike (step 71) does not break again: an action is taken once a run.
    Tycho.Control.request("fb", :resume)
    Task.await(training, 60_000)
    assert Enum.max(steps([])) == 80
    refute_received {:break, _}

    Tycho.stop(:flight_break)
    Tycho.stop(:flight_act)
    Tycho.Control.reset("fb")
  end

  defp steps(acc) do
    receive do
      {:step, s} -> steps([s | acc])
    after
      0 -> acc
    end
  end

  test "a gradient too large to square still has its shares" do
    {x, _} = Nx.Random.normal(Nx.Random.key(1), shape: {8, 3})
    x = Nx.indexed_put(x, Nx.tensor([[4, 0]]), Nx.tensor([1.0e25]))
    y = Nx.broadcast(0.0, {8, 1})
    model = Axon.input("x", shape: {nil, 3}) |> Axon.dense(1)
    kernel = Nx.broadcast(1.0, {3, 1})
    state = Axon.ModelState.new(%{"dense_0" => %{"kernel" => kernel, "bias" => Nx.tensor([0.0])}})

    spike = fn x ->
      flight = %{batch: {x, y}, index: 1, model_state: state}

      %{
        run: nil,
        epoch: 0,
        step: 9,
        median: 1.0,
        ratio: 9.0,
        loss: 9.0,
        window: [],
        flight: flight
      }
    end

    r = Flight.explain(spike.(x), model, :mean_absolute_error)
    assert [%{row: 4, share: share, norm: norm} | _] = r.examples
    assert_in_delta share, 1.0, 1.0e-5
    assert_in_delta norm / 1.0e25, 1.0, 1.0e-5
    assert [%{name: "dense_0", norm: norm}] = r.layers
    assert_in_delta norm / 1.0e25, 1.0, 1.0e-5

    broken = Nx.indexed_put(x, Nx.tensor([[4, 0]]), Nx.tensor([:nan]))

    assert_raise ArgumentError, ~r/gradient is not all numbers/, fn ->
      Flight.explain(spike.(broken), model, :mean_absolute_error)
    end

    # One taken apart in Python, as an older version of the package sends it.
    shares =
      for {s, i} <- Enum.with_index([:nan, 0.5]), do: %{row: i, index: nil, loss: 1.0, share: s}

    x = %{n: 2, examples: shares, median_loss: 1.0, layers: [%{name: "d", norm: :infinity}]}
    r = Flight.explain(%{spike.(y) | flight: %{index: 1, explained: x}})
    assert [%{row: 1}, %{row: 0, share: +0.0}] = r.examples
  end

  # A loop whose step loss is given: Axon's running mean of it, as a trainer keeps.
  defp replay(losses, run) do
    step = fn b, %{i: i, loss: l} = s ->
      %{s | i: Nx.add(i, 1), loss: Nx.divide(Nx.add(Nx.multiply(l, i), b), Nx.add(i, 1))}
    end

    collector = Flight.collect(run: run, id: {:flight_replay, run})

    Axon.Loop.loop(step, fn _, _ -> %{i: Nx.tensor(0), loss: Nx.tensor(0.0)} end)
    |> Tycho.Axon.attach(run: run, flight: true)
    |> Axon.Loop.run(Enum.map(losses, &Nx.tensor/1), %{}, epochs: 1)

    Flight.spikes(collector)
  end

  test "a batch with a hard example now and then is not a spike; a step far above them is" do
    # A classifier late in training: most batches 0.02, one in seven 0.1 (5 times the
    # median, the usual), and one step at 2.
    losses =
      for k <- 1..200, do: if(k == 150, do: 2.0, else: if(rem(k, 7) == 0, do: 0.1, else: 0.02))

    assert [spike] = replay(losses, "skewed")
    assert spike.step == 150
    assert_in_delta spike.ratio, 100.0, 1.0e-3
    # A loop without weights in its state: the spike says so, and the training goes on.
    assert spike.flight.error =~ "the loop keeps no weights in its state"
  end

  test "the options it refuses" do
    loop =
      Axon.Loop.trainer(model(), :mean_squared_error, :adam, log: 0, seed: 0)

    assert_raise ArgumentError, ~r/factor/, fn ->
      Tycho.Axon.attach(loop, flight: [factor: 0.5])
    end

    assert_raise ArgumentError, ~r/keep: must be an integer of 0 or more/, fn ->
      Tycho.Axon.attach(loop, flight: [keep: -1])
    end

    # The rule needs 20 steps before it: a shorter window would never find a spike.
    assert_raise ArgumentError, ~r/window: must be an integer of 20 or more, got: 19/, fn ->
      Tycho.Axon.attach(loop, flight: [window: 19])
    end

    assert %Axon.Loop{} = Tycho.Axon.attach(loop, flight: [keep: 0, window: 20])

    assert_raise ArgumentError, ~r/flight: expects/, fn ->
      Tycho.Axon.attach(loop, flight: 3)
    end
  end
end

defmodule Tycho.Kino.FlightTest do
  use ExUnit.Case, async: false

  import Kino.Test

  alias Tycho.FlightTest, as: F

  setup :configure_livebook_bridge

  defp train(attach, data) do
    F.model()
    |> Axon.Loop.trainer(:mean_squared_error, Polaris.Optimizers.adam(learning_rate: 0.01),
      log: 0,
      seed: 0
    )
    |> Tycho.Axon.attach(attach)
    |> Axon.Loop.run(data, Axon.ModelState.empty(), epochs: 2)
  end

  test "the widget follows the spikes and takes each apart" do
    {_x, _y, train} = F.data()

    widget =
      Tycho.Kino.Flight.new(
        run: "kf",
        model: F.model(),
        loss: :mean_squared_error,
        id: :kino_flight_test
      )

    assert %{spikes: [], live: true, model: true, run: "kf"} = connect(widget)
    train([run: "kf", flight: [keep: 1]], Tycho.Flight.batches(train))

    assert_broadcast_event(
      widget,
      "update",
      %{spikes: [_, %{explain: %{state: "none"}} | _]},
      10_000
    )

    [first, second | _] = connect(widget).spikes

    assert %{step: 31, epoch: 0, batch: 30, kept: true, explain: %{state: "done", n: 16} = x} =
             first

    assert [%{row: 5} | _] = x.examples
    assert x.carry.k == 1 and length(first.window) == 30
    assert %{step: 71, kept: false, explain: %{text: text}} = second
    assert text =~ "keep"

    Tycho.stop(:kino_flight_test)
  end

  test "the spikes of a recording, and the options it refuses" do
    {_x, _y, train} = F.data()
    dir = Path.join(System.tmp_dir!(), "tycho_kino_flight_test")
    File.rm_rf!(dir)
    path = Path.join(dir, "k.tycho")
    train([run: "kr", flight: true, record: path], Tycho.Flight.batches(train))

    widget =
      Tycho.Kino.Flight.new(recording: path, model: F.model(), loss: :mean_squared_error)

    assert %{live: false, spikes: [_, _]} = connect(widget)

    assert_broadcast_event(
      widget,
      "update",
      %{spikes: [%{explain: %{state: "done"}}, %{explain: %{state: "done"}}]},
      10_000
    )

    # Only the spikes of the run asked; none without model, nothing taken apart.
    assert %{spikes: []} = connect(Tycho.Kino.Flight.new(recording: path, run: "other"))

    assert %{spikes: [%{explain: %{state: "model"}}, _], model: false} =
             connect(Tycho.Kino.Flight.new(recording: path))

    assert_raise ArgumentError, ~r/go together/, fn ->
      Tycho.Kino.Flight.new(model: F.model())
    end

    assert_raise ArgumentError, ~r/recording:/, fn -> Tycho.Kino.Flight.new(recording: 3) end
    File.rm_rf!(dir)
  end

  test "spikes taken apart where they trained (a training in Python)" do
    example = fn row, loss, share ->
      %{
        row: row,
        index: 40 + row,
        loss: loss,
        share: share,
        norm: share * 3,
        target: 1.0,
        prediction: 1.1,
        input: [row * 1.0]
      }
    end

    explained = %{
      n: 4,
      examples: [
        example.(0, 0.1, 0.05),
        example.(1, 30.0, 0.9),
        example.(2, 0.2, 0.03),
        example.(3, 50.0, 0.02)
      ],
      median_loss: 0.2,
      layers: [%{name: "0", norm: 0.5}, %{name: "2", norm: 2.0}]
    }

    widget = Tycho.Kino.Flight.new(run: "pyfl", id: :kino_flight_python)
    assert %{spikes: [], model: false} = connect(widget)

    for {step, flight} <- [
          {31, %{index: 30, explained: explained}},
          {40, %{index: 4, error: "no batch: give batch=(x, y) to run.step()"}},
          {50, %{index: 9}},
          {60, nil}
        ] do
      Tycho.emit(%{"loss" => 9.0}, %{
        type: :spike,
        run: "pyfl",
        epoch: 0,
        step: step,
        median: 1.0,
        ratio: 9.0,
        window: [1.0, 1.1],
        flight: flight
      })
    end

    assert_broadcast_event(widget, "update", %{spikes: [_, _, _, _]}, 5000)
    assert %{model: false, spikes: [a, b, c, d]} = connect(widget)

    assert %{kept: true, batch: 30, explain: %{state: "done", n: 4} = x} = a
    assert [%{row: 1, index: 41, share: 0.9} | _] = x.examples
    assert x.carry == %{k: 1, share: 0.9} and hd(x.layers).name == "2"

    assert x.text ==
             "At step 31 (epoch 1) the loss of the batch was 9× the median of the steps " <>
               "before. 1 of its 4 examples carries 90% of that step's gradient: example 41 " <>
               "alone 90%, with a loss of 30 where the median example of the batch has 0.2. " <>
               "The example with the largest loss, example 43 (50), carries 2% of the " <>
               "step's gradient."

    assert %{kept: false, explain: %{state: "none", text: "The examples of this step" <> _}} = b
    assert b.explain.text =~ "no batch: give batch=(x, y) to run.step()."
    assert %{kept: false, explain: %{state: "none", text: text}} = c
    assert text =~ "did not take this step apart"
    assert %{kept: false, explain: %{state: "none", text: text}} = d
    assert text =~ "keep"

    # explain/4 (with Axon) says the same of them, and explain/2 limits as it does.
    spike =
      Tycho.Flight.spike(%{"loss" => 9.0}, %{
        step: 31,
        epoch: 0,
        median: 1.0,
        ratio: 9.0,
        flight: %{explained: explained}
      })

    assert Tycho.Flight.explain(spike, F.model(), :mean_squared_error).text =~ "example 41"
    assert [%{index: 41}] = Tycho.Flight.explain(spike, limit: 1).examples
    assert_raise ArgumentError, ~r/limit/, fn -> Tycho.Flight.explain(spike, limit: 0) end

    Tycho.stop(:kino_flight_python)

    # Without a model, a kept Axon spike asks for one, while one beyond keep says why.
    axon = Tycho.Kino.Flight.new(run: "axfl", id: :kino_flight_axon)
    kept = %{batch: {Nx.tensor([[1.0]]), Nx.tensor([[1.0]])}, index: 0, model_state: %{}}

    for {step, flight} <- [{31, kept}, {40, nil}] do
      Tycho.emit(%{"loss" => 9.0}, %{
        type: :spike,
        run: "axfl",
        epoch: 0,
        step: step,
        median: 1.0,
        ratio: 9.0,
        window: [],
        flight: flight
      })
    end

    assert_broadcast_event(axon, "update", %{spikes: [_, _]}, 5000)

    assert %{spikes: [%{explain: %{state: "model"}}, %{explain: %{state: "none"}}]} =
             connect(axon)

    Tycho.stop(:kino_flight_axon)
  end

  test "a few examples of a large batch carry the step, many of a small one spread it" do
    spike = fn n, shares ->
      examples =
        for {share, row} <- Enum.with_index(shares ++ List.duplicate(0.0, n - length(shares))),
            do: %{row: row, index: nil, loss: 1.0 + share, share: share, norm: 1.0}

      Tycho.Flight.explain(%{
        step: 9,
        epoch: 0,
        loss: 5.0,
        median: 1.0,
        ratio: 5.0,
        flight: %{index: 3, explained: %{n: n, examples: examples, median_loss: 1.0, layers: []}}
      })
    end

    # 3 of 128 carry half: few, though more than 2.
    assert spike.(128, [0.2, 0.18, 0.15, 0.1]).text =~
             "It takes 3 of its 128 examples to carry half of that step's gradient (53%): " <>
               "row 0, the largest share, 20%, with a loss of 1.2"

    assert spike.(8, [0.2, 0.2, 0.2, 0.2, 0.2]).text =~
             "No few examples explain it: it takes 3 of the 8"

    assert spike.(32, [0.4, 0.3]).text =~ "2 of its 32 examples carry 70%"
  end

  test "targets given as class indices are shown by their names" do
    model = Axon.input("x", shape: {nil, 2}) |> Axon.dense(3, activation: :softmax)
    {init, _} = Axon.build(model, seed: 0)
    state = init.(Nx.template({1, 2}, :f32), Axon.ModelState.empty())
    x = Nx.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.5]])
    y = Nx.tensor([[0], [1], [2], [1]])

    spike = %{
      step: 7,
      epoch: 0,
      loss: 3.0,
      median: 0.5,
      ratio: 6.0,
      flight: %{batch: {x, y}, model_state: state}
    }

    loss = fn y, p ->
      Axon.Losses.categorical_cross_entropy(y, p, sparse: true, reduction: :mean)
    end

    r = Tycho.Flight.explain(spike, model, loss, classes: [:a, :b, :c])
    assert Enum.all?(r.examples, &(&1.target in ~w(a b c) and &1.prediction in ~w(a b c)))
    assert Enum.find(r.examples, &(&1.row == 2)).target == "c"
    assert_in_delta Enum.sum(Enum.map(r.examples, & &1.share)), 1.0, 1.0e-3
  end
end
