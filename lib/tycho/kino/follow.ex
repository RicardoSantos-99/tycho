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
  #
  # A loop written by hand may never say that it starts: it is another training when its epochs
  # or, once one has ended, its steps go back.
  #
  # One that starts after the one followed ended takes its place: the earlier ones are kept by
  # name in `before`, for a widget to say that it shows the latest (a recording replayed, or
  # several trainings in a row).

  @doc "Nothing followed yet."
  def new do
    %{
      run: nil,
      pid: nil,
      active: false,
      left: [],
      twins: [],
      before: [],
      # Whether it said that it starts, and its last step and epoch.
      started: false,
      step: nil,
      epoch: nil,
      # Whether an epoch of it has ended.
      ended: false
    }
  end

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
        {:goes_on, at(%{f | pid: pid, active: true, started: true}, meta)}

      type == :start or not same or again?(f, meta) ->
        f = %{new() | run: run, pid: pid, active: true, before: before(f, run)}
        {:clear, at(%{f | started: type == :start}, meta)}

      true ->
        {:keep, at(%{f | pid: pid}, meta)}
    end
  end

  defp at(f, %{type: :start} = meta), do: %{f | step: meta[:step], epoch: meta[:epoch]}

  defp at(f, meta) do
    ended = f.ended or meta.type == :epoch
    %{f | step: meta[:step] || f.step, epoch: meta[:epoch] || f.epoch, ended: ended}
  end

  @doc """
  Whether an event is of another training than the one it has the name of, which did not say
  that it starts. `seen` is that one: whether it is `:active` (has not ended) and `:started`
  (said so), and its last `:step` and `:epoch`. The steps alone do not tell while it is active:
  a loop may count them from 1 in each epoch.
  """
  def again?(seen, meta) do
    cond do
      seen.active and seen.started -> false
      back?(meta[:epoch], seen.epoch) -> true
      true -> not seen.active and back?(meta[:step], seen.step)
    end
  end

  defp back?(now, last), do: is_integer(now) and is_integer(last) and now < last

  defp before(%{pid: nil} = f, _run), do: f.before
  defp before(f, run), do: before(f.before, f.run, run)

  @doc """
  The trainings followed before `new`, the latest last, when `old` (followed until now) gives
  its place to it: one trained again counts once.
  """
  def before(list, old, new),
    do: Enum.reject(list, &(&1 in [old, new])) ++ List.delete([old], new)

  @doc """
  What a widget that shows one training at a time says when others came before it: which
  one it shows, and that the earlier ones (by name, up to four) are not in it. `nil` when it
  followed only one.
  """
  def shown(%{before: []}), do: nil

  def shown(f) do
    {names, verb} =
      case Enum.map(f.before, &named/1) do
        [one] -> {one, "is"}
        # A search is dozens of them.
        many when length(many) > 4 -> {"#{length(many)} others", "are"}
        many -> {Enum.join(Enum.drop(many, -1), ", ") <> " and " <> List.last(many), "are"}
      end

    "Shows #{named(f.run)}, the latest training: #{names} before it #{verb} not shown " <>
      "here (run: picks one)."
  end

  @doc """
  Whether a training starts from where another stopped (a resumed state): from an epoch, or
  from a step in the middle of the first one.
  """
  def goes_on?(meta) do
    is_integer(meta[:epoch]) and
      (meta[:epoch] > 0 or (is_integer(meta[:step]) and meta[:step] > 0))
  end

  @doc "How a widget says that `name` is not in it."
  def left_out({:twin, run}, _f) do
    "#{name(run)} trains twice at the same time, and the second is not shown here: this " <>
      "widget follows one training (give each its own run: name)."
  end

  def left_out(name, f) do
    "#{name} trains at the same time as #{name(f.run)}, and is not shown here: this " <>
      "widget follows one training (run: picks which)."
  end

  # The one function here that needs Kino: the rest compiles, and is tested, without it.
  if Code.ensure_loaded?(Kino.JS.Live) do
    @doc """
    When the training followed ends (the `meta` of its `:done`) and the widget has none of its
    epochs (`none?`), what it says in place of waiting for the first: that there was none, or
    that they came without what it draws (`unsent`: the weights, or something else). Sent to
    the page as "ended", and kept in `:ended` for a page opened later. Otherwise `ctx` as it
    was.
    """
    def ended(ctx, meta, none?, unsent \\ nil)

    def ended(ctx, %{type: :done}, true, unsent) do
      text = name(ctx.assigns.follow.run) <> " ended" <> why(ctx.assigns, unsent)
      Kino.JS.Live.Context.broadcast_event(ctx, "ended", text)
      Kino.JS.Live.Context.assign(ctx, ended: text)
    end

    def ended(ctx, _meta, _none?, _unsent), do: ctx

    defp why(%{follow: %{ended: false}}, _), do: " before the end of its first epoch."

    # The error is there, with what was wrong.
    defp why(%{error: error}, _) when error != nil,
      do: ", and none of its epochs could be shown."

    defp why(_, nil),
      do:
        ", and sent no weights, so there is nothing to draw of its epochs: see params: of " <>
          "Tycho.Axon.attach/2 or of Tycho.Loop."

    defp why(_, unsent), do: ", and sent #{unsent}: there is nothing to draw of its epochs."
  end

  defp named(nil), do: "a run without a name"
  defp named(run), do: to_string(run)

  defp name(nil), do: "A run without a name"
  defp name(run), do: to_string(run)

  # A training in another node is taken as alive: it says when it ends, or its listener does.
  defp alive?(pid) when node(pid) == node(), do: Process.alive?(pid)
  defp alive?(_), do: true
end
