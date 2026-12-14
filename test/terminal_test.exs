defmodule Tycho.TerminalTest do
  use ExUnit.Case, async: false

  alias Tycho.Terminal

  setup do
    {:ok, device} = StringIO.open("")
    on_exit(fn -> Terminal.stop(:terminal_test) end)
    %{device: device}
  end

  defp output(device), do: device |> StringIO.contents() |> elem(1)

  defp run(name, losses, opts \\ []) do
    hyper = [lr: 0.1]

    Tycho.emit(%{}, %{
      type: :start,
      run: name,
      epochs: 3,
      hyperparams: hyper,
      params_count: 1234
    })

    for {loss, e} <- Enum.with_index(losses) do
      Tycho.emit(%{"loss" => loss}, %{type: :step, run: name, epoch: e, step: e * 4 + 2})

      Tycho.emit(
        %{"loss" => loss, "accuracy" => 1 - loss, "validation_loss" => loss + 0.05},
        %{type: :epoch, run: name, epoch: e, step: e * 4 + 4}
      )
    end

    status = Keyword.get(opts, :status, :completed)
    Tycho.emit(%{}, %{type: :done, run: name, status: status, epoch: length(losses) - 1})
  end

  test "a line per change made while it trains", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "lr", epochs: 3})
    at = %{type: :change, run: "lr", epoch: 1, step: 9}
    Tycho.emit(%{}, Map.merge(at, %{change: :learning_rate, value: 5.0e-4, previous: 1.0e-3}))
    Tycho.emit(%{}, Map.merge(at, %{change: :checkpoint, reason: "overfitting"}))
    Tycho.emit(%{}, Map.merge(at, %{change: :learning_rate, error: "cannot change"}))
    Tycho.emit(%{}, Map.merge(at, %{change: :fork, variants: [[a: 1], [a: 2]]}))
    Tycho.emit(%{}, Map.merge(at, %{change: :something_new}))

    assert output(device) |> String.split("\n", trim: true) |> tl() == [
             "↳ learning rate 0.001 → 0.0005  epoch 2, step 9",
             "↳ checkpoint (overfitting)  epoch 2, step 9",
             "↳ cannot change  epoch 2, step 9",
             "↳ forked into 2 branches  epoch 2, step 9"
           ]
  end

  test "a line per epoch, and a last line with the best", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    run("adam", [0.9, 0.5, 0.6])
    out = output(device)
    lines = String.split(out, "\n", trim: true)

    assert hd(lines) == "▶ adam · 3 epochs · 1.2 k parameters · lr=0.1"

    assert Enum.at(lines, 1) =~
             ~r/^✓ epoch 1\/3  loss 0\.9000 ▄  accuracy 0\.1000  val_loss 0\.9500  \d+ ms  ETA/

    assert Enum.at(lines, 3) =~ "loss 0.6000 █▁▃"
    # No ETA after the last epoch.
    refute Enum.at(lines, 3) =~ "ETA"

    assert List.last(lines) =~
             ~r/^■ adam completed in \d+ ms · best val_loss 0\.5500 \(epoch 1\)$/

    # Without progress, steps print nothing; without color, no escapes.
    refute out =~ "\e"
    assert length(lines) == 5
  end

  test "progress bar, problems, runs and stop", %{device: device} do
    {:ok, pid} =
      Terminal.start(id: :terminal_test, device: device, color: true, progress: true, run: "b")

    # Another run: not this terminal's.
    run("a", [0.5])
    assert output(device) == ""

    Tycho.emit(%{}, %{type: :start, run: "b", epochs: 2})
    Tycho.emit(%{"loss" => 0.5}, %{type: :step, run: "b", epoch: 0, step: 1})
    Tycho.emit(%{"loss" => :nan}, %{type: :step, run: "b", epoch: 0, step: 2})
    Tycho.emit(%{"loss" => 0.4}, %{type: :epoch, run: "b", epoch: 0, step: 2})
    Tycho.emit(%{}, %{type: :done, run: "b", status: :halted, epoch: 0})

    out = output(device)
    # The bar, redrawn in place.
    assert out =~ "\r\e[2K  epoch 1/2"
    assert out =~ "loss 0.5000"
    # NaN: the problem, once, with what to do.
    assert [_] = Regex.scan(~r/✗ critical/, out)
    assert out =~ "step 2 (epoch 0) · loss became NaN or infinite"
    assert out =~ "lower the learning rate"
    assert out =~ "b halted in"
    assert out =~ IO.ANSI.green()

    # Starting again with the same id replaces it.
    {:ok, other} = Terminal.start(id: :terminal_test, device: device)
    refute Process.alive?(pid)
    assert :ok = Terminal.stop(other)
    refute Process.alive?(other)
    refute Enum.any?(:telemetry.list_handlers([]), &(&1.id == :terminal_test))
  end

  test "options are checked" do
    assert_raise ArgumentError, ~r/unknown option/, fn -> Terminal.start(colour: false) end
  end

  test "the time left leaves out the first epoch, which carries the compilation", %{
    device: device
  } do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "eta", epochs: 10})
    Process.sleep(400)

    for e <- 0..3 do
      if e > 0, do: Process.sleep(20)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "eta", epoch: e})
    end

    [last] = output(device) |> String.split("\n", trim: true) |> Enum.take(-1)
    [_, eta] = Regex.run(~r/ETA (\d+) ms/, last)
    # 6 epochs of about 20 ms; with the first in the mean it was about 650 ms.
    assert String.to_integer(eta) < 300
  end

  test "a generation is one line, also with the weights of its best", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    topology = Axon.input("x", shape: {nil, 2}) |> Axon.dense(1)
    size = Tycho.Genetic.size(topology)

    for g <- 0..2,
        do:
          Tycho.Genetic.generation(g, [1.0, 2.0],
            population: Nx.iota({2, size}, type: :f32),
            topology: topology,
            run: "ga"
          )

    lines = output(device) |> String.split("\n", trim: true)
    assert length(lines) == 3
    assert Enum.all?(lines, &String.starts_with?(&1, "✓ generation"))
  end
end
