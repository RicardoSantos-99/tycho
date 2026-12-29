if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Relay do
    @moduledoc false

    # Stands between a training and a widget whose work on an epoch (summaries,
    # predictions, a projection) may take longer than the epoch itself.
    #
    # The widget gets the messages one at a time, in the order they were sent. A widget that
    # keeps up sees them all. Behind it, those sent with a key (the weights of a run after an
    # epoch) wait, and not all of them: as many as it can handle in two seconds, 24 at most
    # and no more than 64 MB, evenly spaced, the last one always there. So a widget behind the
    # training skips epochs, but knows the way and not only the two ends, and is done shortly
    # after it.
    @most 24
    @behind 2_000
    @bytes 64_000_000

    # For a report, how many times that limit is gone through in all: about half a minute.
    @read_factor 10

    # Read by Tycho.emit/2, which is there without Kino too.
    @waited {Tycho, :waited}

    @doc false
    # `opts` has other limits, for the tests: `:most`, `:behind` (ms) and `:bytes`; and
    # `:asks`, for a widget that works on an epoch a piece at a time, answering its pages in
    # between: it says itself when it is done, as in `finish/2`.
    def start(%Kino.JS.Live{pid: pid} = widget, opts \\ []) do
      held = Process.get({__MODULE__, :held})
      opts = if held, do: Keyword.put(opts, :most, elem(held, 0)), else: opts
      {asks, opts} = Keyword.pop(opts, :asks, false)
      limits = Map.merge(%{most: @most, behind: @behind, bytes: @bytes}, Map.new(opts))

      relay =
        spawn(fn ->
          ref = Process.monitor(pid)

          loop(%{
            widget: widget,
            asks: asks,
            ref: ref,
            limits: limits,
            # Newest first, as %{key, message, at, bytes}; `at` counts the messages.
            waiting: [],
            at: 0,
            # The last one sent of each key, and how long the widget took with the last few.
            sent: %{},
            times: [],
            busy: nil,
            held: held != nil,
            # In a report, how many epochs it has, and how many of each key came.
            total: if(held, do: elem(held, 2), else: 0),
            came: %{}
          })
        end)

      if held, do: Process.put({__MODULE__, :held}, put_elem(held, 1, [relay | elem(held, 1)]))
      relay
    end

    @doc """
    Runs `fun`, and returns its result and the relays of the widgets made in it, which hold
    what they are sent until `release/1`: thinned as when the widget is behind, to `most`
    of a key at most, and no more. For `Tycho.Report`, which feeds a widget a whole
    recording and then asks it what it shows: the same recording gives the same report, and
    a long one does not make it heavy.

    The weights of a large network do not all fit in the memory: past the limit of bytes the
    widget gets the oldest ones at once, of `total` epochs those that make `most`, or fewer when
    going through them would take minutes: the first and the last always.
    Then who feeds the widgets waits with `sync/1`, or what they are sent fills the memory all
    the same.
    """
    def held(fun, most, total \\ 0) do
      Process.put({__MODULE__, :held}, {most, [], total})

      try do
        result = fun.()
        {result, elem(Process.get({__MODULE__, :held}), 1)}
      after
        Process.delete({__MODULE__, :held})
      end
    end

    @doc "Sends the widgets what their relays held, and returns once they have handled it."
    def release(relays, timeout \\ 60_000) do
      refs =
        for relay <- relays do
          ref = Process.monitor(relay, alias: :reply_demonitor)
          send(relay, {:release, ref})
          ref
        end

      for ref <- refs do
        receive do
          {^ref, :released} -> :ok
          {:DOWN, ^ref, :process, _, _} -> :ok
        after
          timeout -> Process.demonitor(ref, [:flush])
        end
      end

      :ok
    end

    @doc "Returns once the relays have taken in what they were sent."
    def sync(relays) do
      for relay <- relays do
        ref = Process.monitor(relay, alias: :reply_demonitor)
        send(relay, {:sync, ref})

        receive do
          {^ref, :synced} -> :ok
          {:DOWN, ^ref, :process, _, _} -> :ok
        end
      end

      :ok
    end

    @doc "Sends `message` to the widget; with a `key`, it may be left out for later ones."
    def cast(relay, message, key \\ nil) do
      send(relay, {:cast, message, key})
      :ok
    end

    @doc """
    At the end of a training: waits (up to `timeout` ms) until the widget has handled what
    was sent to it and reported what it found, so that the findings of the last epoch are in
    the recording, which closes when the run ends. The widget gets `{:finish, ref}` and
    answers with `finished/1`.
    """
    def finish(relay, timeout \\ 10_000) do
      started = System.monotonic_time(:millisecond)
      finish_within(relay, timeout)
      # What the training waited here comes after its last epoch, whose timing is out already:
      # Tycho.emit/2 says it once every widget is done.
      waited = System.monotonic_time(:millisecond) - started
      Process.put(@waited, Process.get(@waited, 0) + waited)
      :ok
    end

    defp finish_within(relay, timeout) do
      ref = Process.monitor(relay, alias: :reply_demonitor)
      cast(relay, {:finish, ref})

      receive do
        {^ref, :finished} -> :ok
        {:DOWN, ^ref, :process, _, _} -> :ok
      after
        timeout ->
          Process.demonitor(ref, [:flush])
          :ok
      end
    end

    def finished(ref) do
      send(ref, {ref, :finished})
      :ok
    end

    defp loop(%{ref: ref, busy: busy} = s) do
      receive do
        # Nobody trains: the widget finishes when it is released.
        {:cast, {:finish, from} = message, nil} when s.held ->
          finished(from)
          s |> hold(message, nil) |> loop()

        {:cast, message, key} ->
          s |> hold(message, key) |> thin() |> flush() |> loop()

        {:handled, ^busy, ms} ->
          %{s | busy: nil} |> took(ms) |> thin() |> flush() |> loop()

        {:release, from} ->
          s |> released(from) |> loop()

        {:sync, from} ->
          send(from, {from, :synced})
          loop(s)

        {:DOWN, ^ref, :process, _, _} ->
          :ok
      end
    end

    defp released(s, from) do
      for m <- Enum.reverse(s.waiting), do: Kino.JS.Live.cast(s.widget, m.message)
      handled(s.widget, s.asks)
      send(from, {from, :released})
      %{s | waiting: [], held: false}
    end

    # Returns once the widget has handled what was sent to it before.
    defp handled(widget, true) do
      ref = Process.monitor(widget.pid, alias: :reply_demonitor)
      Kino.JS.Live.cast(widget, {:finish, ref})

      receive do
        {^ref, :finished} -> :ok
        {:DOWN, ^ref, :process, _, _} -> :ok
      end
    end

    defp handled(widget, false) do
      :sys.statistics(widget.pid, :get, :infinity)
    catch
      :exit, _ -> :ok
    end

    defp hold(s, message, key) do
      nth = Map.get(s.came, key, 0)
      bytes = if key, do: bytes(message), else: 0
      one = %{key: key, message: message, at: s.at, bytes: bytes, nth: nth}
      %{s | waiting: [one | s.waiting], at: s.at + 1, came: Map.put(s.came, key, nth + 1)}
    end

    # The first time includes compiling, and says little of the next ones.
    defp took(s, nil), do: s
    defp took(s, ms), do: %{s | times: [ms | Enum.take(s.times, 3)]}

    # Of a report: nothing is behind, and the first epoch is the one the others are compared
    # with. The last one is not known to be the last until the end, so it waits.
    defp thin(%{held: true} = s) do
      keyed = Enum.filter(s.waiting, & &1.key)

      cond do
        keyed |> Enum.map(& &1.bytes) |> Enum.sum() > s.limits.bytes and match?([_, _ | _], keyed) ->
          s |> early(List.last(keyed)) |> thin()

        length(keyed) > s.limits.most ->
          case least(keyed, s.sent) do
            {_gap, one} -> thin(%{s | waiting: List.delete(s.waiting, one)})
            nil -> s
          end

        true ->
          s
      end
    end

    # Leaves out the ones whose neighbors are the closest, until the rest is within limits.
    defp thin(s) do
      keyed = Enum.filter(s.waiting, & &1.key)
      bytes = keyed |> Enum.map(& &1.bytes) |> Enum.sum()

      with true <- length(keyed) > most(s) or bytes > s.limits.bytes,
           {_gap, one} <- least(keyed, s.sent) do
        thin(%{s | waiting: List.delete(s.waiting, one)})
      else
        _ -> s
      end
    end

    # The oldest with a key, after what came before it, or left out.
    defp early(s, one) do
      if rem(one.nth, every(s, one.bytes)) == 0 do
        {before, rest} = s.waiting |> Enum.reverse() |> Enum.split_while(&(&1.at <= one.at))
        for m <- before, do: Kino.JS.Live.cast(s.widget, m.message)
        handled(s.widget, s.asks)
        %{s | waiting: Enum.reverse(rest), sent: Map.put(s.sent, one.key, one.at)}
      else
        %{s | waiting: List.delete(s.waiting, one)}
      end
    end

    # Of how many epochs one is sent, the last aside.
    defp every(%{total: total, limits: limits}, bytes) do
      most = limits.most |> min(div(@read_factor * limits.bytes, max(bytes, 1))) |> max(2)
      max(1, ceil((total - 1) / (most - 1)))
    end

    defp most(%{limits: limits, times: [_, _ | _] = times}) do
      time = times |> Enum.drop(-1) |> Enum.min()
      min(limits.most, div(limits.behind, max(time, 1)))
    end

    defp most(s), do: s.limits.most

    # The last one of each key always stays, and the first goes after all the others: until
    # it was sent there is nothing before it.
    defp least(keyed, sent) do
      keyed
      |> Enum.group_by(& &1.key)
      |> Enum.flat_map(fn {key, [last | rest]} -> gaps(last, rest, sent[key]) end)
      |> Enum.min_by(fn {gap, one} -> {gap, -one.at} end, fn -> nil end)
    end

    defp gaps(_next, [], _sent), do: []

    defp gaps(next, [one | rest], sent) do
      gap =
        case {rest, sent} do
          {[before | _], _} -> next.at - before.at
          {[], nil} -> :first
          {[], at} -> next.at - at
        end

      # (In the order of terms, :first comes after any number.)
      [{gap, one} | gaps(one, rest, sent)]
    end

    # The next one goes alone, after those without a key that came before it. Then a request
    # the widget answers only once it has handled them: a process takes its messages in
    # order, and the order is kept only between two processes, hence the same one for both.
    defp flush(%{held: true} = s), do: s

    defp flush(%{busy: nil, waiting: [_ | _]} = s) do
      {plain, rest} = s.waiting |> Enum.reverse() |> Enum.split_while(&(&1.key == nil))
      {one, rest} = Enum.split(rest, 1)
      %{widget: widget, asks: asks} = s
      messages = for m <- plain ++ one, do: m.message
      me = self()
      busy = make_ref()

      spawn(fn ->
        started = System.monotonic_time(:millisecond)
        for message <- messages, do: Kino.JS.Live.cast(widget, message)
        handled(widget, asks)

        ms = if one != [], do: System.monotonic_time(:millisecond) - started
        send(me, {:handled, busy, ms})
      end)

      sent = for m <- one, into: s.sent, do: {m.key, m.at}
      %{s | waiting: Enum.reverse(rest), busy: busy, sent: sent}
    end

    defp flush(s), do: s

    # Of the tensors in a message.
    defp bytes(%Nx.Tensor{} = t), do: Nx.byte_size(t)
    defp bytes(%_{} = struct), do: struct |> Map.from_struct() |> bytes()
    defp bytes(%{} = map), do: map |> Map.values() |> Enum.map(&bytes/1) |> Enum.sum()
    defp bytes(t) when is_tuple(t), do: t |> Tuple.to_list() |> Enum.map(&bytes/1) |> Enum.sum()
    defp bytes(b) when is_binary(b), do: byte_size(b)
    defp bytes(_), do: 0

    @waiting 256_000_000

    @doc """
    For a widget that needs every event, and hence has no relay: how many bytes of weights
    wait in its queue. `load/2` counts those of an event about to be sent, and leaves them out
    when the widget is behind and what waits would be more than `limit`, or a training faster than
    the widget would fill the memory; `unload/2`, called by the widget, when it handled them.
    Fed a recording by `Tycho.Report` nobody trains, and it waits for the widget instead.
    """
    def scale(limit \\ @waiting),
      do: {:atomics.new(1, []), limit, Process.get({__MODULE__, :held}) != nil}

    @doc "The event to send: without its weights, and with `left_out: true`, when they do not fit."
    def load({waiting, limit, waits?}, %{params: params} = meta) when params != nil do
      n = bytes(params)
      # (A minute at most: the widget may be gone.)
      tries = if waits?, do: 6_000, else: 0

      if room?(waiting, limit - n, tries) do
        :atomics.add(waiting, 1, n)
        meta
      else
        Map.merge(meta, %{params: nil, left_out: true})
      end
    end

    def load(_scale, meta), do: meta

    defp room?(waiting, room, tries) do
      there = :atomics.get(waiting, 1)

      cond do
        there <= max(room, 0) ->
          true

        tries == 0 ->
          false

        true ->
          Process.sleep(10)
          room?(waiting, room, tries - 1)
      end
    end

    def unload({waiting, _, _}, %{params: params}) when params != nil,
      do: :atomics.sub(waiting, 1, bytes(params))

    def unload(_scale, _meta), do: :ok

    @doc """
    The epochs from `previous` to `epoch`: more than one when the widget skipped some, so
    that a change since the epoch before can be told per epoch.
    """
    def gap(epoch, previous) when is_integer(epoch) and is_integer(previous) and epoch > previous,
      do: epoch - previous

    def gap(_epoch, _previous), do: 1
  end
end
