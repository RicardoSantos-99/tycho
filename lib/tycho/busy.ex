defmodule Tycho.Busy do
  @moduledoc false
  # When the widgets were running a model. With a compiler such as EXLA the device does one
  # computation at a time, and a training waits for theirs: in its steps, or in cutting the
  # next batch. Neither its data nor its model is slow then.
  #
  # The last computations are kept in a ring of `{from, to, who}` that any process writes to,
  # without a process or a table that would have to be started and could end. Those going on now
  # are in places of their own, `{who, from}`: one that lasts hundreds of steps is in the way of
  # each of them, and not of the last only.

  @slots 4096
  # Entries are written as they end, but by several processes: a few may be out of order.
  @old 16
  # Computations at the same time; of one more than these, only the end is seen. How many there
  # are now comes before their places: a training looks at each step, and most have none.
  @running 64
  @how_many 2 + 3 * @slots
  @first_running @how_many + 1
  @never 0x7FFFFFFFFFFFFFFF

  @doc "Runs `fun`, a computation of a widget, and takes note of when it ran."
  def run(fun) do
    began = System.monotonic_time()
    place = begin(ring(), began, pid_number(self()), 0)

    try do
      result = fun.()
      note(began, System.monotonic_time())
      result
    after
      if place, do: free(ring(), place, pid_number(self()))
    end
  end

  # A place is taken by its `who` and has no time until then: nobody reads that of the one before.
  defp begin(_ring, _began, _me, @running), do: nil

  defp begin(ring, began, me, i) do
    place = @first_running + 2 * i

    case :atomics.compare_exchange(ring, place, 0, me) do
      :ok ->
        :atomics.put(ring, place + 1, began)
        :atomics.add(ring, @how_many, 1)
        place

      _taken ->
        begin(ring, began, me, i + 1)
    end
  end

  defp free(ring, place, who) do
    :atomics.put(ring, place + 1, @never)

    if :atomics.compare_exchange(ring, place, who, 0) == :ok,
      do: :atomics.sub(ring, @how_many, 1)
  end

  # `{from, to, who}` of those going on, up to now. A process that was killed did not free its place.
  defp running(ring, to),
    do:
      if(:atomics.get(ring, @how_many) > 0,
        do: running(ring, min(to, System.monotonic_time()), pid_number(self())),
        else: []
      )

  defp running(ring, to, me) do
    for i <- 0..(@running - 1),
        place = @first_running + 2 * i,
        who = :atomics.get(ring, place),
        who != 0 and who != me,
        from = :atomics.get(ring, place + 1),
        from < to,
        Process.alive?(pid(who)) or (free(ring, place, who) && false),
        do: {from, to, who}
  end

  # A local pid as a number, and back.
  @ids 0x10000000

  defp pid_number(pid) do
    [_, id, serial] = pid |> :erlang.pid_to_list() |> :string.lexemes(~c"<.>")
    List.to_integer(id) + @ids * List.to_integer(serial)
  end

  defp pid(number), do: :c.pid(0, rem(number, @ids), div(number, @ids))

  @doc false
  def note(from, to, who \\ self()) do
    ring = ring()
    at = 2 + 3 * rem(:atomics.add_get(ring, 1, 1) - 1, @slots)
    :atomics.put(ring, at, from)
    :atomics.put(ring, at + 1, to)
    :atomics.put(ring, at + 2, :erlang.phash2(who))
  end

  @doc "How much of the time `from` to `to` (native units) other processes were at it."
  def overlap(from, to) do
    ring = ring()
    last = :atomics.get(ring, 1)
    me = :erlang.phash2(self())

    ring
    |> read(last, max(last - @slots, 0), from, @old, [])
    |> Enum.filter(fn {a, b, who} -> who != me and a < to and b > from end)
    |> Enum.concat(running(ring, to))
    |> Enum.sort()
    |> Enum.reduce({0, from}, fn {a, b, _}, {sum, reached} ->
      a = max(a, reached)
      b = min(b, to)
      if b > a, do: {sum + b - a, b}, else: {sum, reached}
    end)
    |> elem(0)
  end

  defp read(_ring, n, stop, _from, old, acc) when n <= stop or old == 0, do: acc

  defp read(ring, n, stop, from, old, acc) do
    at = 2 + 3 * rem(n - 1, @slots)
    [a, b, who] = for i <- 0..2, do: :atomics.get(ring, at + i)

    if b > from,
      do: read(ring, n - 1, stop, from, @old, [{a, b, who} | acc]),
      else: read(ring, n - 1, stop, from, old - 1, acc)
  end

  defp ring do
    case :persistent_term.get(__MODULE__, nil) do
      nil ->
        ring = :atomics.new(@how_many + 2 * @running, signed: true)
        for i <- 0..(@running - 1), do: :atomics.put(ring, @first_running + 2 * i + 1, @never)
        :persistent_term.put(__MODULE__, ring)
        ring

      ring ->
        ring
    end
  end

  ## What the training lost to them

  # Of the steps taken while a widget ran a model, what they took above the others, and no
  # more than the time the widgets were at it. `free` and `held` are `{steps, data, compute}`,
  # `over` that time. Gives `{from the data, from the compute}`; nothing until a few steps
  # were free to compare with.
  @few 5

  @doc false
  def lost({n, _, _}, {m, _, _}, _over) when n < @few or m == 0, do: {0, 0}

  def lost({n, data, compute}, {m, held_data, held_compute}, over) do
    data = max(held_data - m * data / n, 0)
    compute = max(held_compute - m * compute / n, 0)
    all = data + compute
    share = if all > over, do: over / all, else: 1
    {round(data * share), round(compute * share)}
  end
end
