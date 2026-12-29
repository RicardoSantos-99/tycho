defmodule Tycho.Kino.RelayTest do
  use ExUnit.Case, async: true

  alias Tycho.Kino.{Histograms, Relay}

  # A widget that takes `delay` ms per message and keeps what it got.
  defmodule Slow do
    use Kino.JS
    use Kino.JS.Live

    asset "main.js" do
      "export function init() {}"
    end

    @impl true
    def init(delay, ctx), do: {:ok, assign(ctx, delay: delay, seen: [])}

    @impl true
    def handle_connect(ctx), do: {:ok, nil, ctx}

    @impl true
    def handle_cast(message, ctx) do
      Process.sleep(ctx.assigns.delay)
      {:noreply, update(ctx, :seen, &[message | &1])}
    end

    @impl true
    def handle_call(:seen, _from, ctx), do: {:reply, Enum.reverse(ctx.assigns.seen), ctx}
  end

  # A widget that takes its time with an epoch, and says when the run's are all handled.
  defmodule Reports do
    use Kino.JS
    use Kino.JS.Live

    asset "main.js" do
      "export function init() {}"
    end

    @impl true
    def init(_, ctx), do: {:ok, assign(ctx, handled: 0)}

    @impl true
    def handle_connect(ctx), do: {:ok, nil, ctx}

    @impl true
    def handle_cast({:epoch, _}, ctx) do
      Process.sleep(20)
      {:noreply, update(ctx, :handled, &(&1 + 1))}
    end

    def handle_cast({:finish, ref}, ctx) do
      Relay.finished(ref)
      {:noreply, ctx}
    end

    @impl true
    def handle_call(:handled, _from, ctx), do: {:reply, ctx.assigns.handled, ctx}
  end

  defp seen_until(widget, done?) do
    Enum.reduce_while(1..500, nil, fn _, _ ->
      seen = Kino.JS.Live.call(widget, :seen)
      if done?.(seen), do: {:halt, seen}, else: {:cont, Process.sleep(10)}
    end) || flunk("the widget never got there: #{inspect(Kino.JS.Live.call(widget, :seen))}")
  end

  test "a widget slower than the epochs skips some, evenly, holds no backlog, ends on the last" do
    widget = Kino.JS.Live.new(Slow, 20)
    relay = Relay.start(widget)

    Relay.cast(relay, :start)
    for e <- 0..199, do: Relay.cast(relay, {:epoch, e}, :epoch)
    Relay.cast(relay, :done)

    # Sent all at once; the widget has at most one epoch, the messages without a key before
    # it and the request after it waiting.
    {:message_queue_len, waiting} = Process.info(widget.pid, :message_queue_len)
    assert waiting <= 3

    seen = seen_until(widget, &(List.last(&1) == :done))
    epochs = for {:epoch, e} <- seen, do: e

    # In order, the messages without a key all there, the first epochs and the last too.
    assert [:start, {:epoch, 0} | _] = seen
    assert List.last(epochs) == 199
    assert epochs == Enum.sort(epochs) and length(epochs) in 20..30
    gaps = Enum.zip_with(tl(epochs), epochs, &(&1 - &2))
    assert Enum.max(gaps) <= 16 and Enum.at(epochs, 2) <= 32
  end

  test "as many wait as the widget has time for, and as memory allows" do
    run = fn message, opts ->
      widget = Kino.JS.Live.new(Slow, 20)
      relay = Relay.start(widget, opts)
      for e <- 0..99, do: Relay.cast(relay, message.(e), :epoch)
      seen = seen_until(widget, &(&1 |> List.last({nil, nil}) |> elem(1) == 99))
      length(seen)
    end

    # 100 ms are some 5 of 20 ms, known from the second one on; the first one is not counted.
    assert run.(&{:epoch, &1}, behind: 100) in 3..8
    weights = %{"dense" => %{"kernel" => Nx.broadcast(0.0, {1000})}}
    assert run.(&{weights, &1}, bytes: 12_000) in 3..6
    # Weights larger than that: only the last ones.
    assert run.(&{weights, &1}, bytes: 100) in 2..4
  end

  test "each key keeps its own newest; a widget that keeps up gets everything" do
    widget = Kino.JS.Live.new(Slow, 30)
    relay = Relay.start(widget)

    for e <- 0..40, run <- ["a", "b"], do: Relay.cast(relay, {run, e}, {:epoch, run})
    seen = seen_until(widget, &({"a", 40} in &1 and {"b", 40} in &1))
    assert length(seen) <= 28
    for run <- ["a", "b"], do: assert(Enum.count(seen, &(elem(&1, 0) == run)) >= 8)

    fast = Kino.JS.Live.new(Slow, 0)
    relay = Relay.start(fast)

    # Each one handled before the next: none skipped.
    for e <- 0..9 do
      Relay.cast(relay, {:epoch, e}, :epoch)
      seen_until(fast, &(length(&1) == e + 1))
    end

    assert Kino.JS.Live.call(fast, :seen) == for(e <- 0..9, do: {:epoch, e})
  end

  test "the end of a training waits for the widget, not forever nor for one that is gone" do
    widget = Kino.JS.Live.new(Reports, nil)
    relay = Relay.start(widget)
    for e <- 0..3, do: Relay.cast(relay, {:epoch, e})
    assert Relay.finish(relay) == :ok
    assert Kino.JS.Live.call(widget, :handled) == 4

    # One that does not answer, then one that ended.
    silent = Kino.JS.Live.new(Slow, 0)
    relay = Relay.start(silent)
    assert Relay.finish(relay, 20) == :ok
    ref = Process.monitor(relay)
    Process.exit(silent.pid, :kill)
    assert_receive {:DOWN, ^ref, :process, ^relay, _}
    assert Relay.finish(relay) == :ok
    refute_received _
  end

  test "the relay ends with its widget" do
    widget = Kino.JS.Live.new(Slow, 0)
    relay = Relay.start(widget)
    ref = Process.monitor(relay)
    Process.exit(widget.pid, :kill)
    assert_receive {:DOWN, ^ref, :process, ^relay, _}
  end

  test "the epochs between two snapshots, and a change told per epoch" do
    assert Relay.gap(7, 3) == 4
    assert Relay.gap(4, 3) == 1
    assert Relay.gap(0, nil) == 1
    assert Relay.gap(nil, 3) == 1

    before = %{"d" => %{"kernel" => Nx.tensor([[1.0, 0.0], [0.0, 1.0]])}}
    later = %{"d" => %{"kernel" => Nx.tensor([[1.0, 0.0], [0.0, 2.0]])}}
    assigns = %{layers: [], measure: nil, previous: %{}, group: false}
    {_, kernels} = Histograms.snapshot(0, before, nil, assigns)
    assigns = Map.merge(assigns, %{previous: kernels, previous_epoch: 0})

    {next, _} = Histograms.snapshot(1, later, nil, assigns)
    {skipped, _} = Histograms.snapshot(4, later, nil, assigns)
    [%{weights: %{change: one}}] = next.layers
    [%{weights: %{change: four}}] = skipped.layers
    assert one > 0
    assert_in_delta four, one / 4, 1.0e-9
  end

  test "a widget that needs every event gets it without the weights when too many wait" do
    meta = %{type: :epoch, epoch: 1, params: %{"a" => Nx.iota({100}, type: :f32)}}
    scale = Relay.scale(1000)

    assert Relay.load(scale, meta) == meta
    assert Relay.load(scale, meta) == meta
    assert %{params: nil, left_out: true, epoch: 1} = Relay.load(scale, meta)
    # Nothing to leave out of an event that has none.
    assert Relay.load(scale, %{type: :step}) == %{type: :step}

    Relay.unload(scale, meta)
    assert Relay.load(scale, meta) == meta

    # Larger than the limit by itself, it goes when nothing else waits.
    large = put_in(meta.params["a"], Nx.iota({1000}, type: :f32))
    assert Relay.load(Relay.scale(1000), large) == large
  end

  test "in a report it waits for the widget, and leaves nothing out" do
    meta = %{type: :epoch, epoch: 1, params: %{"a" => Nx.iota({200}, type: :f32)}}
    {scale, []} = Relay.held(fn -> Relay.scale(1000) end, 60)
    assert Relay.load(scale, meta) == meta

    spawn_link(fn ->
      Process.sleep(50)
      Relay.unload(scale, meta)
    end)

    assert Relay.load(scale, meta) == meta
  end

  test "a report of weights too large to wait together has the first epoch and the last" do
    epochs = fn count, most, bytes ->
      {{widget, relay}, relays} =
        Relay.held(
          fn ->
            widget = Kino.JS.Live.new(Slow, 0)
            {widget, Relay.start(widget, bytes: bytes)}
          end,
          most,
          count
        )

      for e <- 0..(count - 1) do
        Relay.cast(relay, {:start, e})
        Relay.cast(relay, {:epoch, e, Nx.broadcast(0.0, {100})}, :epoch)
        Relay.sync(relays)
      end

      Relay.release(relays)
      seen = Kino.JS.Live.call(widget, :seen)
      # What has no key all arrives, in its place.
      assert for({:start, e} <- seen, do: e) == Enum.to_list(0..(count - 1))
      assert seen == Enum.sort_by(seen, &{elem(&1, 1), elem(&1, 0) == :epoch})
      for {:epoch, e, _} <- seen, do: e
    end

    # 400 bytes an epoch, and room for one and a half.
    assert epochs.(5, 60, 600) == [0, 1, 2, 3, 4]
    assert epochs.(1, 60, 100) == [0]
    assert epochs.(12, 4, 600) == [0, 4, 8, 11]
    # Going through all of them would take too long: 10 times the limit.
    assert epochs.(41, 60, 200) == [0, 10, 20, 30, 40]
    # They fit: the limit is the count.
    assert [0 | _] = kept = epochs.(12, 4, 1_000_000)
    assert length(kept) == 4 and List.last(kept) == 11
  end
end
