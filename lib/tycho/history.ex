defmodule Tycho.History do
  @moduledoc false
  # Snapshot history for widgets with an epoch slider. Instead of dropping the oldest
  # snapshots, it thins the older half (keeping the first one), so the slider still covers
  # the whole training with bounded memory. Stored newest first; network.js has the same
  # rule for the browser side.

  def push(history, snap, max) do
    history = [snap | history]
    if length(history) > max, do: thin(history), else: history
  end

  def thin(history) do
    chrono = Enum.reverse(history)
    n = length(chrono)
    half = div(n, 2)
    {old, recent} = Enum.split(chrono, half)

    old =
      old
      |> Enum.with_index()
      |> Enum.filter(fn {_, i} -> i == 0 or rem(i, 2) == 0 end)
      |> Enum.map(&elem(&1, 0))

    Enum.reverse(old ++ recent)
  end

  # How many snapshots to keep, `least` at least.
  def budget(numbers_per_snapshot, total \\ 4_000_000, least \\ 20) do
    (total / max(numbers_per_snapshot, 1)) |> trunc() |> max(least) |> min(500)
  end
end
