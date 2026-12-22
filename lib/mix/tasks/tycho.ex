defmodule Mix.Tasks.Tycho do
  @shortdoc "Follows, reports and diagnoses recorded trainings"
  @moduledoc """
  The recordings of trainings, from a shell. See `Tycho.CLI`.

      mix tycho watch runs
      mix tycho report runs/adam.tycho
      mix tycho diagnose runs/adam.tycho
      mix tycho runs runs
  """
  use Mix.Task

  @impl true
  def run(argv) do
    # The project's code, and none of its processes: only what the widgets of a report need.
    Mix.Task.run("app.config")
    {:ok, _} = Application.ensure_all_started(:telemetry)
    if Code.ensure_loaded?(Kino), do: {:ok, _} = Application.ensure_all_started(:kino)
    Tycho.CLI.main(argv)
  end
end
