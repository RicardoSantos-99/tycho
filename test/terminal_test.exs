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
             ~r/^■ adam completed in \d+ ms · best val_loss 0\.5500 \(epoch 2\)$/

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
    # Its epoch counted from 1, as the lines count them.
    assert out =~ "step 2 (epoch 1) · loss became NaN or infinite"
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

    {:ok, closed} = StringIO.open("")
    StringIO.close(closed)

    for {opts, message} <- [
          {[metrics: "loss"], ~r/metrics: is a list of metric names, got: "loss"/},
          {[metrics: [1]], ~r/metrics: is a list of metric names/},
          {[progress: "yes"], ~r/progress: is true or false/},
          {[color: 1], ~r/color: is true or false/},
          {[health: :nope], ~r/health: is true or false/},
          {[device: :nope], ~r/device: is :stdio, :stderr, or an IO device that is running/},
          {[device: closed], ~r/device: is :stdio/},
          {[device: 42], ~r/device: is :stdio/}
        ] do
      assert_raise ArgumentError, message, fn -> Terminal.start([id: :terminal_test] ++ opts) end
    end

    # A terminal that has ended: stopped again, nothing to do.
    {:ok, device} = StringIO.open("")
    {:ok, pid} = Terminal.start(id: :terminal_test, device: device)
    Terminal.stop(:terminal_test)
    assert Terminal.stop(pid) == :ok
  end

  test "a device that goes away: the training goes on, without it" do
    {:ok, device} = StringIO.open("")
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "gone", epochs: 3})
    StringIO.close(device)

    log =
      ExUnit.CaptureLog.capture_log(fn ->
        for e <- 0..2, do: Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "gone", epoch: e})
        Tycho.emit(%{}, %{type: :done, run: "gone", epoch: 2})
      end)

    assert [_] = Regex.scan(~r/cannot write to #PID<[\d.]+> any more/, log)
    refute Enum.any?(:telemetry.list_handlers([]), &(&1.id == :terminal_test))
  end

  test "a recording read at once: the times are the training's", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    at = System.os_time(:millisecond) - 10_000
    Tycho.emit(%{}, %{type: :start, run: "old", epochs: 3, emitted_at: at})

    for e <- 0..2,
        do:
          Tycho.emit(%{"loss" => 1.0}, %{
            type: :epoch,
            run: "old",
            epoch: e,
            emitted_at: at + 2000 * (e + 1)
          })

    change = %{
      change: :learning_rate,
      value: 7.290000000000001e-5,
      previous: 4.5000000000000004e-4
    }

    Tycho.emit(%{}, Map.merge(change, %{type: :change, run: "old", epoch: 2, step: 9}))
    Tycho.emit(%{}, %{type: :done, run: "old", epoch: 2, emitted_at: at + 6500})
    lines = output(device) |> String.split("\n", trim: true)

    assert Enum.at(lines, 1) =~ ~r/^✓ epoch 1\/3  loss 1\.0000 ▄  2\.0 s  ETA 4\.0 s$/
    assert Enum.at(lines, 4) =~ "learning rate 4.5e-4 → 7.29e-5"
    assert List.last(lines) =~ "old completed in 6.5 s"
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

  test "a run resumed from a checkpoint: the time left of the epochs ahead", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "resumed", epoch: 6, epochs: 10})

    for e <- 6..9 do
      Process.sleep(30)
      Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "resumed", epoch: e})
    end

    lines = output(device) |> String.split("\n", trim: true)
    assert Enum.at(lines, 1) =~ "epoch 7/10"
    # Two epochs ahead after the 8th, of about 30 ms each (it said six: 180 ms).
    [_, eta] = Regex.run(~r/ETA (\d+) ms/, Enum.at(lines, 2))
    assert String.to_integer(eta) in 40..120
    # Nothing ahead after the last.
    refute Enum.at(lines, 4) =~ "ETA"
  end

  test "a training of a name that was there has nothing of the first", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)

    train = fn start, first, losses ->
      if start, do: Tycho.emit(%{}, Map.merge(%{type: :start, run: "a", epochs: 4}, start))

      for {loss, e} <- Enum.with_index(losses, first),
          do: Tycho.emit(%{"loss" => loss}, %{type: :epoch, run: "a", epoch: e, step: 4 * e + 4})

      Tycho.emit(%{}, %{type: :done, run: "a"})
      device |> output() |> String.split("\n", trim: true) |> List.last()
    end

    assert train.(%{}, 0, [0.9, 0.1, :nan]) =~
             "best loss 0.1000 (epoch 2) · loss NaN from epoch 3"

    last = train.(%{}, 0, [0.8, 0.5, 0.6])
    assert last =~ "best loss 0.5000 (epoch 2)"
    refute last =~ "NaN"
    # The drawing of the losses starts again too.
    assert output(device) =~ ~r/epoch 1\/4  loss 0.8000 .  /u

    # One that goes on from an epoch has those before it, and not those it does again.
    assert train.(%{epoch: 1}, 1, [0.7]) =~ "best loss 0.7000 (epoch 2)"
    assert train.(%{epoch: 2}, 2, [0.75]) =~ "best loss 0.7000 (epoch 2)"

    # A loop that does not say it starts.
    assert train.(nil, 0, [0.95, 0.9]) =~ "best loss 0.9000 (epoch 2)"
  end

  test "a resumed run has its bar from its first epoch's end", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: true)
    Tycho.emit(%{}, %{type: :start, run: "resumed", epoch: 4, epochs: 10})
    # Steps count from the start of the training: 16 an epoch.
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, run: "resumed", epoch: 4, step: 66})
    Tycho.emit(%{"loss" => 1.0}, %{type: :epoch, run: "resumed", epoch: 4, step: 80})
    Process.sleep(110)
    Tycho.emit(%{"loss" => 1.0}, %{type: :step, run: "resumed", epoch: 5, step: 88})
    # A step is not waited for: the done event is, after it.
    Tycho.emit(%{}, %{type: :done, run: "resumed", epoch: 5})
    bars = for part <- String.split(output(device), "\r\e[2K"), part =~ ~r/^  epoch/, do: part

    # Before the end of its first epoch, how many steps an epoch has is not known yet.
    assert [first, second] = bars
    assert first =~ ~r/^  epoch 5\/10  step 66  /
    assert second =~ ~r/^  epoch 6\/10  █{12}░{12} 50%  step 88  /u
  end

  test "NaN and infinities, and the last line says what was lost", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "nan", epochs: 3})
    Tycho.emit(%{"loss" => 0.5, "validation_loss" => 0.6}, %{type: :epoch, run: "nan", epoch: 0})

    Tycho.emit(%{"loss" => :nan, "validation_loss" => :infinity}, %{
      type: :epoch,
      run: "nan",
      epoch: 1
    })

    Tycho.emit(%{"loss" => :nan, "validation_loss" => 0.7}, %{type: :epoch, run: "nan", epoch: 2})
    Tycho.emit(%{}, %{type: :done, run: "nan", epoch: 2})
    lines = output(device) |> String.split("\n", trim: true) |> Enum.filter(&(&1 =~ ~r/^[✓■]/u))

    assert Enum.at(lines, 1) =~ ~r/^✓ epoch 2\/3  loss NaN ▄  val_loss ∞  /
    # The validation loss came back: only the loss is lost, from the second epoch.
    assert List.last(lines) =~
             ~r/^■ nan completed in \d+ ms · best val_loss 0\.6000 \(epoch 1\) · loss NaN from epoch 2$/
  end

  test "a loss that could not be read: the limit it is below, and no best", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "u", epochs: 3})
    Tycho.emit(%{"loss" => 5.0, "accuracy" => 0.5}, %{type: :epoch, run: "u", epoch: 0})
    unread = %{type: :epoch, run: "u", epoch: 1, unread: %{"loss" => 13.0}}
    Tycho.emit(%{"accuracy" => 0.6}, unread)
    Tycho.emit(%{"loss" => 6.0, "accuracy" => 0.4}, %{type: :epoch, run: "u", epoch: 2})
    Tycho.emit(%{}, %{type: :done, run: "u", epoch: 2})
    lines = output(device) |> String.split("\n", trim: true) |> Enum.filter(&(&1 =~ ~r/^[✓■]/u))
    assert Enum.at(lines, 1) =~ ~r/^✓ epoch 2\/3  loss < 13\.0\d*  accuracy 0\.6000  /
    assert List.last(lines) =~ ~r/ · best accuracy 0\.6000 \(epoch 2\)$/
  end

  test "two runs at once: each line says whose it is", %{device: device} do
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: false)
    Tycho.emit(%{}, %{type: :start, run: "a", epochs: 2})
    Tycho.emit(%{"loss" => 0.5}, %{type: :epoch, run: "a", epoch: 0})
    Tycho.emit(%{}, %{type: :start, run: "b", epochs: 2})
    Tycho.emit(%{"loss" => 0.4}, %{type: :epoch, run: "b", epoch: 0})
    Tycho.emit(%{"loss" => 0.3}, %{type: :epoch, run: "a", epoch: 1})
    Tycho.emit(%{}, %{type: :done, run: "a", epoch: 1})
    Tycho.emit(%{"loss" => 0.2}, %{type: :epoch, run: "b", epoch: 1})
    Tycho.emit(%{}, %{type: :done, run: "b", epoch: 1})

    lines = output(device) |> String.split("\n", trim: true)

    assert Enum.map(lines, &(&1 |> String.split("  ") |> hd())) == [
             "▶ a · 2 epochs",
             # Alone, as yet.
             "✓ epoch 1/2",
             "▶ b · 2 epochs",
             "✓ b · epoch 1/2",
             "✓ a · epoch 2/2",
             "■ a completed in " <> String.slice(Enum.at(lines, 5), 17..-1//1),
             # Alone again.
             "✓ epoch 2/2",
             "■ b completed in " <> String.slice(Enum.at(lines, 7), 17..-1//1)
           ]
  end

  defmodule Narrow do
    # A terminal 40 columns wide.
    def start, do: spawn(fn -> loop("") end)

    defp loop(text) do
      receive do
        {:io_request, from, ref, {:put_chars, _, chars}} ->
          send(from, {:io_reply, ref, :ok})
          loop(text <> IO.chardata_to_string(chars))

        {:io_request, from, ref, {:get_geometry, :columns}} ->
          send(from, {:io_reply, ref, 40})
          loop(text)

        {:io_request, from, ref, :getopts} ->
          send(from, {:io_reply, ref, [encoding: :unicode]})
          loop(text)

        {:io_request, from, ref, _} ->
          send(from, {:io_reply, ref, {:error, :request}})
          loop(text)

        {:text, from} ->
          send(from, {:text, text})
          loop(text)
      end
    end
  end

  test "on a narrow terminal the bar stays within one row" do
    device = Narrow.start()
    {:ok, _} = Terminal.start(id: :terminal_test, device: device, color: false, progress: true)
    Tycho.emit(%{}, %{type: :start, run: "narrow", epochs: 3, iterations: 100})
    Tycho.emit(%{"loss" => 0.123456}, %{type: :step, run: "narrow", epoch: 0, step: 50})
    Tycho.emit(%{"loss" => 0.1}, %{type: :epoch, run: "narrow", epoch: 0, step: 100})
    send(device, {:text, self()})
    assert_receive {:text, text}

    [bar] = for part <- String.split(text, "\r\e[2K"), part =~ "░", do: part
    assert String.length(bar) <= 39
    assert bar =~ "epoch 1/3  "
    assert bar =~ " 50%"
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

    # The evolution's start, then one line per generation.
    assert ["▶ ga" | lines] = output(device) |> String.split("\n", trim: true)
    assert length(lines) == 3
    assert Enum.all?(lines, &String.starts_with?(&1, "✓ generation"))
  end
end
