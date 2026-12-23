defmodule Tycho.BusyTest do
  use ExUnit.Case, async: false

  alias Tycho.Busy

  # What a widget of another test was computing may go on after it.
  setup do
    quiet(System.monotonic_time())
  end

  defp quiet(from) do
    Process.sleep(20)
    now = System.monotonic_time()
    if Busy.overlap(from, now) > 0, do: quiet(now), else: :ok
  end

  # Times of their own, far from what other tests take note of.
  defp at,
    do:
      System.monotonic_time() + 1_000_000_000_000 + System.unique_integer([:positive]) * 1_000_000

  test "the time others were at it, counted once, and not one's own" do
    t = at()
    other = spawn(fn -> :ok end)
    assert Busy.overlap(t, t + 100) == 0

    Busy.note(t + 10, t + 30, other)
    Busy.note(t + 20, t + 40, spawn(fn -> :ok end))
    Busy.note(t + 90, t + 200, other)
    Busy.note(t, t + 100)
    assert Busy.overlap(t, t + 100) == 30 + 10
    assert Busy.overlap(t + 25, t + 35) == 10
    assert Busy.overlap(t + 40, t + 90) == 0
  end

  test "the last ones stay, however many" do
    t = at()
    other = spawn(fn -> :ok end)
    for i <- 1..10_000, do: Busy.note(t + 10 * i, t + 10 * i + 5, other)
    assert Busy.overlap(t + 99_000, t + 100_000) == 100 * 5
    # Older ones are forgotten, and nothing breaks.
    assert Busy.overlap(t, t + 1000) == 0
  end

  test "what the training lost: above the steps that were free, up to the time they were at it" do
    # 10 free steps of 1 + 10; 4 held ones of 3 + 20.
    assert Busy.lost({10, 10, 100}, {4, 12, 80}, 1000) == {8, 40}
    assert Busy.lost({10, 10, 100}, {4, 12, 80}, 24) == {4, 20}
    # Held and no slower; nothing to compare with; none held.
    assert Busy.lost({10, 10, 100}, {4, 4, 40}, 1000) == {0, 0}
    assert Busy.lost({4, 4, 40}, {4, 12, 80}, 1000) == {0, 0}
    assert Busy.lost({10, 10, 100}, {0, 0, 0}, 0) == {0, 0}
  end

  test "the predictions of the widgets are taken note of" do
    t = System.monotonic_time()

    Task.await(
      Task.async(fn ->
        run = Tycho.Predict.run(fn _params, x -> Process.sleep(5) && x end)
        run.(%{}, Nx.iota({4, 2}, type: :f32))
      end)
    )

    assert Busy.overlap(t, System.monotonic_time()) >=
             System.convert_time_unit(5, :millisecond, :native)
  end

  test "one that goes on is seen before it ends, and not once its process is killed" do
    test = self()
    long = fn -> send(test, :on) && Process.sleep(:infinity) end
    {pid, ref} = spawn_monitor(fn -> Busy.run(long) end)
    assert_receive :on
    from = System.monotonic_time()
    Process.sleep(5)
    to = System.monotonic_time()
    assert Busy.overlap(from, to) == to - from
    # Up to now: what is to come is of nobody.
    assert Busy.overlap(at(), at()) == 0
    # Not one's own: only the other's counts, once.
    Busy.run(fn -> assert Busy.overlap(from, to) == to - from end)
    Process.exit(pid, :kill)
    assert_receive {:DOWN, ^ref, _, _, _}
    assert Busy.overlap(from, to) == 0
  end

  test "one that fails leaves nothing behind" do
    test = self()

    task =
      Task.async(fn ->
        catch_error(Busy.run(fn -> raise "no" end))
        send(test, :failed)
        Process.sleep(50)
      end)

    assert_receive :failed
    from = System.monotonic_time()
    Process.sleep(2)
    assert Busy.overlap(from, System.monotonic_time()) == 0
    Task.await(task)
  end
end
