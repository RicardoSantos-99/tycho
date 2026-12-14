defmodule Tycho.TimeLeft do
  @moduledoc false
  # The time left of a training, the same in the Progress widget and in the terminal: the
  # epochs ahead take as long as the last ones did.
  #
  # The mean of the last five epochs, without the first one once there is a second: the
  # first carries the compilation (6 s of a 7 s training with Axon on EXLA, against 45 ms
  # for each of the next ones), and the last ones follow a training that slows down. Measured
  # in item 17 against five other ways (the mean of all, of all but the first, the median of
  # the last five...): none did better on even, random, periodic, growing and slowing epochs.

  @window 5

  @doc """
  Milliseconds left for `left` epochs, from `ends`, the times the epochs ended (newest first,
  without the time paused) and `started`, when the training started. `nil` when it cannot
  tell yet.
  """
  def estimate(ends, started, left) when is_integer(left) and left >= 0 do
    case per_epoch(ends, started) do
      nil -> nil
      per -> max(0, round(left * per))
    end
  end

  def estimate(_ends, _started, _left), do: nil

  @doc "How many end times are worth keeping."
  def kept, do: @window + 1

  defp per_epoch([last | _] = ends, _started) when length(ends) >= 2 do
    window = Enum.take(ends, @window + 1)
    (last - List.last(window)) / (length(window) - 1)
  end

  defp per_epoch([last], started) when is_integer(started) and last >= started,
    do: last - started

  defp per_epoch(_ends, _started), do: nil
end
