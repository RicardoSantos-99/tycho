defmodule Tycho.BreakpointTest do
  use ExUnit.Case, async: false

  alias Tycho.{Diagnosis, Fork, WhatIf}

  test "a finding breaks at the end of its epoch, and a what-if starts from there" do
    {x, _} = Nx.Random.uniform(Nx.Random.key(4), -1.0, 1.0, shape: {160, 2})
    y = Nx.add(Nx.greater(x[[.., 0]], 0), Nx.greater(x[[.., 1]], 0))
    y1 = Nx.equal(Nx.new_axis(y, 1), Nx.iota({1, 3})) |> Nx.as_type(:f32)

    c = %{
      data: Stream.zip(Nx.to_batched(x, 32), Nx.to_batched(y1, 32)),
      model:
        Axon.input("x", shape: {nil, 2})
        |> Axon.dense(12, activation: :tanh)
        # Without a seed, the first loss is at times 5% above those that follow it.
        |> Axon.dropout(rate: 0.2, seed: 2)
        |> Axon.dense(3, activation: :softmax)
    }

    Tycho.Control.reset("bp")

    # A learning rate so small that the loss stays flat: a plateau after a few epochs.
    build = fn v ->
      optimizer = Polaris.Optimizers.adam(learning_rate: v[:learning_rate] || 1.0e-9)
      Axon.Loop.trainer(c.model, :categorical_cross_entropy, optimizer, log: 0, seed: 0)
    end

    me = self()

    Tycho.listen(:breakpoint_test, fn _m, meta ->
      case meta do
        %{type: :epoch, run: "bp"} -> send(me, {:epoch, meta.epoch})
        %{type: :change, change: :break} -> send(me, {:break, meta})
        %{type: :checkpoint, run: "bp"} -> send(me, {:checkpoint, meta.epoch, meta.reason})
        _ -> :ok
      end
    end)

    fork = Fork.start(run: "bp", build: build, data: c.data)

    Diagnosis.act(
      %{"plateau" => [:break, {:what_if, fork, [learning_rate: 0.02], seeds: 2, epochs: 1}]},
      run: "bp",
      id: :breakpoint_act
    )

    training =
      Task.async(fn ->
        build.(%{})
        |> Tycho.Axon.attach(run: "bp")
        |> Axon.Loop.run(c.data, Axon.ModelState.empty(), epochs: 12)
      end)

    assert_receive {:break, %{finding: "plateau", run: "bp", epoch: e, title: title}}, 30_000
    assert title =~ "still where it started"
    assert_receive {:checkpoint, ^e, "plateau"}, 5_000

    # The experiment ran from the end of epoch e while the training waited there.
    r = WhatIf.await(fork, 1, 60_000)
    assert r.status == :done and r.epoch == e and r.reached == e + 1
    assert Tycho.Control.status("bp") == :pause
    epochs = collect_epochs([])
    assert Enum.max(epochs) == e
    refute_received {:epoch, _}

    # Resumed: it trains to the end.
    Tycho.Control.request("bp", :resume)
    Task.await(training, 60_000)
    assert_receive {:epoch, 11}, 1_000
    assert hd(Fork.branches(fork)).status == :completed

    Fork.close(fork)
    Tycho.stop(:breakpoint_test)
    Tycho.stop(:breakpoint_act)
    Tycho.Control.reset("bp")
  end

  test "the actions it takes and the ones it refuses" do
    fork = spawn(fn -> :ok end)

    on =
      Diagnosis.actions!(%{
        "plateau" => [:break, {:what_if, fork, [learning_rate: 0.1]}],
        "nan" => {:what_if, fork, %{dropout: 0.2}, seeds: 5}
      })

    assert on["plateau"] == [:break, {:what_if, fork, [learning_rate: 0.1]}]

    assert_raise ArgumentError, ~r/needs a change/, fn ->
      Diagnosis.actions!(%{"x" => {:what_if, fork, []}})
    end

    assert_raise ArgumentError, ~r/an action is/, fn ->
      Diagnosis.actions!(%{"x" => [:break, :explode]})
    end

    # :break keeps a checkpoint, pauses, and says why; a fork that is gone is ignored.
    Tycho.Control.reset("bp2")
    me = self()

    Tycho.listen(:breakpoint_unit, fn _m, meta ->
      if meta[:type] == :change, do: send(me, {:change, meta})
    end)

    finding = %{
      type: :findings,
      source: "test",
      findings: [%{id: "plateau", level: "info", title: "Plateau"}],
      run: "bp2",
      epoch: 3
    }

    Diagnosis.step_acting(Diagnosis.new(), MapSet.new(), on, "bp2", %{}, finding)
    assert Tycho.Control.status("bp2") == :pause
    assert Tycho.Control.take_changes("bp2") == [{:checkpoint, "plateau"}]
    assert_receive {:change, %{change: :break, run: "bp2", epoch: 3, title: "Plateau"}}

    Tycho.stop(:breakpoint_unit)
    Tycho.Control.reset("bp2")
  end

  test "Progress shows the breakpoint and offers to resume" do
    s = Tycho.Kino.Progress.fresh(nil)
    s = Tycho.Kino.Progress.apply_event(s, 0, %{}, %{type: :start, epochs: 9, run: "p"})

    s =
      Tycho.Kino.Progress.apply_event(s, 1, %{}, %{
        type: :change,
        change: :break,
        title: "Plateau",
        epoch: 4,
        run: "p"
      })

    v = Tycho.Kino.Progress.view(s, 1)
    assert v.control == "pause"
    assert [%{at: "end of epoch 5", text: "paused at a breakpoint: Plateau"}] = v.changes
  end

  defp collect_epochs(acc) do
    receive do
      {:epoch, e} -> collect_epochs([e | acc])
    after
      200 -> acc
    end
  end
end
