defmodule Tycho.Follow do
  @moduledoc false
  # What the trackers do with an epoch they cannot measure (weights that became NaN, or
  # those of another model): they say so, once per training, and go on with the next one. An
  # error would take their listener away for good, and the next training would not be seen.
  require Logger

  def start(id), do: Process.delete({__MODULE__, id})

  # What a tracker has gathered: after stop/1 there is nothing left to ask.
  def get(agent, fun, who) do
    Agent.get(agent, fun)
  catch
    :exit, _ ->
      raise ArgumentError, "#{who}: this tracker was stopped: take result/1 before stop/1"
  end

  # Twice is the same as once.
  def stop(id, agent) do
    Tycho.stop(id)

    try do
      Agent.stop(agent)
    catch
      :exit, _ -> :ok
    end
  end

  def epoch(id, who, meta, measure) do
    measure.()
    :ok
  rescue
    error ->
      unless Process.put({__MODULE__, id}, true) do
        Logger.warning(
          "#{who}: #{name(meta[:epoch])} could not be measured, and is left out: " <>
            Exception.message(error)
        )
      end

      :ok
  end

  # Counted from 1, as the panels count them.
  defp name(e) when is_integer(e), do: "epoch #{e + 1}"
  defp name(_), do: "an epoch"
end
