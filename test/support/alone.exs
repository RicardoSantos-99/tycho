defmodule Tycho.Alone do
  # For the tests of time. The widgets of earlier tests are still there, follow any training,
  # and run their models at each of its epochs: time that is rightly said to be of widgets.

  # Lets nobody else follow the trainings, and waits for the computations under way.
  def alone do
    for %{id: id} <- :telemetry.list_handlers(Tycho.event()), do: :telemetry.detach(id)
    quiet(100)
  end

  # Until 200 ms go by without any, for 20 s at most.
  defp quiet(0), do: :ok

  defp quiet(tries) do
    began = System.monotonic_time()
    Process.sleep(200)
    if Tycho.Busy.overlap(began, System.monotonic_time()) > 0, do: quiet(tries - 1), else: :ok
  end
end
