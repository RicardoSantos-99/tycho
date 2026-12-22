defmodule Tycho.Busy do
  @moduledoc false
  # When the widgets were running a model. With a compiler such as EXLA the device does one
  # computation at a time, and a training waits for theirs: in its steps, or in cutting the
  # next batch. Neither its data nor its model is slow then.
  #
  # The last computations are kept in a ring of `{from, to, who}` that any process writes to,
  # without a process or a table that would have to be started and could end.

  @slots 4096
  # Entries are written as they end, but by several processes: a few may be out of order.
  @old 16

  @doc "Runs `fun`, a computation of a widget, and takes note of when it ran."
  def run(fun) do
    began = System.monotonic_time()
    result = fun.()
    note(began, System.monotonic_time())
    result
  end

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
        ring = :atomics.new(1 + 3 * @slots, signed: true)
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
