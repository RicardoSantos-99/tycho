defmodule Tycho.Kino.Follow do
  @moduledoc false
  # Which training a widget shows, when it shows one at a time: the one it follows, until it
  # ends. Another that trains meanwhile is left out, and the widget says so once.
  #
  # A training cut short (a cell stopped, a crash) never says that it ended: it counts as
  # training only while the process its events came from is alive, and not once that process
  # starts another. One left out stays out until it, or another, starts.
  #
  # Two trainings under the same name (or both without one) are told apart by their process:
  # another process with the name of the one followed, while that one trains, is a second
  # training, left out as well.

  @doc "Nothing followed yet."
  def new, do: %{run: nil, pid: nil, active: false, left: [], twins: []}

  @doc """
  What to do with an event that `pid` sent:

    * `{:clear, f}`: of another training than the one shown, which goes from the widget;
    * `{:goes_on, f}`: the start of the same one, going on from an epoch;
    * `{:keep, f}`: of the one followed;
    * `{:leave, f, name}`: of one that is left out, `name` (of the run, or `{:twin, run}`
      for a second training under the name of the one followed) the first time and `nil`
      after it.
  """
  def event(f, meta, pid) do
    run = Map.get(meta, :run)
    type = Map.get(meta, :type)
    named = f.pid != nil and run == f.run
    twin = named and pid != f.pid and (pid in f.twins or (f.active and alive?(f.pid)))
    same = named and not twin

    cond do
      # Findings, pauses and the like come from other processes too: they say nothing of
      # which training is on.
      type not in [:start, :step, :epoch] ->
        if named and pid not in f.twins,
          do: {:keep, %{f | active: f.active and type != :done}},
          else: {:leave, f, nil}

      twin and type != :start and pid in f.twins ->
        {:leave, f, nil}

      twin and f.active and alive?(f.pid) ->
        new = pid not in f.twins
        {:leave, %{f | twins: Enum.uniq([pid | f.twins])}, if(new, do: {:twin, run})}

      not same and type != :start and run in f.left ->
        {:leave, f, nil}

      not same and f.active and alive?(f.pid) and not (type == :start and pid == f.pid) ->
        new = run not in f.left
        {:leave, %{f | left: Enum.uniq([run | f.left])}, if(new, do: name(run))}

      type == :start and same and goes_on?(meta) ->
        {:goes_on, %{f | pid: pid, active: true}}

      type == :start or not same ->
        {:clear, %{new() | run: run, pid: pid, active: true}}

      true ->
        {:keep, %{f | pid: pid}}
    end
  end

  @doc "Whether a training starts from where another stopped (a resumed state)."
  def goes_on?(meta), do: is_integer(meta[:epoch]) and meta[:epoch] > 0

  @doc "How a widget says that `name` is not in it."
  def left_out({:twin, run}, _f) do
    "#{name(run)} trains twice at the same time, and the second is not shown here: this " <>
      "widget follows one training (give each its own run: name)."
  end

  def left_out(name, f) do
    "#{name} trains at the same time as #{name(f.run)}, and is not shown here: this " <>
      "widget follows one training (run: picks which)."
  end

  defp name(nil), do: "A run without a name"
  defp name(run), do: to_string(run)

  # A training in another node is taken as alive: it says when it ends, or its listener does.
  defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
  defp alive?(_), do: true
end
