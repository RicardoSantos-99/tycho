defmodule Tycho.Control do
  @moduledoc """
  Pause, resume and stop a training from outside of it, such as from the buttons of
  `Tycho.Kino.Progress`.

  `Tycho.Axon.attach/2` checks it on every iteration. A hand-written loop (a genetic
  algorithm, a perceptron) calls `check/1` itself, and emits a `:start` event first, which
  clears a Stop asked of the previous training of that name:

      Tycho.emit(%{}, %{type: :start, run: "evolution"})

      Enum.reduce_while(1..1000, population, fn g, pop ->
        if Tycho.Control.check("evolution") == :stop do
          {:halt, pop}
        else
          {:cont, next_generation(pop)}
        end
      end)

  (Or it is a `Tycho.Loop`, which does both and can be forked too.)

  Runs are identified by the same name given to `run:` (or `nil`); `:big` and `"big"`
  are the same run. Two trainings at the same time with the same name (or both without
  one) are one run here: a Stop stops both.

  A training followed from another machine (`Tycho.Remote`) gets the requests too, and says
  when it is held and when it goes on (a `:change` event, `:pause` and then `:resume`): a pause
  asked where it trains shows where it is followed.

  ## Changes

  Besides pausing and stopping, `change/2` asks a running training to change something
  (`Tycho.Axon.attach/2` applies them between two steps, a `Tycho.Loop` between two epochs):

    * `{:learning_rate, x}`: the learning rate becomes `x`; `{:learning_rate_by, f}`
      multiplies it by `f`. For an optimizer of `Polaris.Optimizers` built with a
      constant learning rate (not a schedule), or a `Tycho.Loop` with a `:learning_rate` in
      its `:hyperparams`;
    * `:checkpoint`: keep the training's state now (see `Tycho.Checkpoint`);
      `{:checkpoint, reason}` with the reason it is listed under (an atom or a string).

  (A training in Python also takes the experiments that `Tycho.WhatIf.ask/3` sends
  it, and the changes it adopts from them.)

  A change asked before the training starts is not kept for it: the start of a run
  clears what was asked of the previous one.

  Each change is applied once, even when it reaches the training by two ways (a node and
  its recording's `.control` file), and each applied change goes out as a `:change`
  event, so the curves and the recording say when it happened.
  """

  @poll 100

  @doc """
  Asks the run to `:pause`, `:resume` (continue) or `:stop`: here, and in the trainings
  followed with `Tycho.Remote`.
  """
  def request(run, action) when action in [:pause, :resume, :stop] do
    apply_request(run, action)
    Tycho.Remote.relay(run, action)
  end

  def request(_run, action),
    do:
      raise(
        ArgumentError,
        "Tycho.Control.request/2: the action is :pause, :resume or :stop, got: #{inspect(action)}"
      )

  @doc false
  # The request on this node only (what a relayed request does when it arrives).
  def apply_request(run, action) when action in [:pause, :resume, :stop] do
    state = if action == :resume, do: :run, else: action
    :persistent_term.put(key(run), state)
    :ok
  end

  def apply_request(run, {:change, id, change}) do
    changes = :persistent_term.get(changes_key(run), [])

    unless List.keymember?(changes, id, 0),
      do: :persistent_term.put(changes_key(run), changes ++ [{id, change}])

    :ok
  end

  @doc """
  Asks the run to change something while it trains (see "Changes" above): here, and in
  the trainings followed with `Tycho.Remote`. Returns `:ok`; the change is applied at
  the next step of the run, if it is running.
  """
  def change(run, change) do
    check_change!(change)
    request = {:change, :crypto.strong_rand_bytes(8), change}
    apply_request(run, request)
    unless match?({:fork, _, _, _, _}, change), do: Tycho.Remote.relay(run, request)
    :ok
  end

  @doc false
  def check_change!({:learning_rate, x}) when is_number(x) and x > 0, do: :ok
  def check_change!({:learning_rate_by, f}) when is_number(f) and f > 0, do: :ok
  def check_change!(:checkpoint), do: :ok
  def check_change!({:checkpoint, reason}) when is_binary(reason) or is_atom(reason), do: :ok

  def check_change!({:fork, pid, _ref, variants, at})
      when is_pid(pid) and is_list(variants) and (at == nil or is_integer(at)),
      do: :ok

  # Of Tycho.WhatIf, to a training that branches itself (in Python).
  def check_change!({kind, %{ref: ref, change: change}})
      when kind in [:what_if, :adopt] and is_binary(ref) and is_map(change),
      do: :ok

  def check_change!(change),
    do:
      raise(
        ArgumentError,
        "a change is {:learning_rate, x}, {:learning_rate_by, factor} (positive numbers) " <>
          "or :checkpoint / {:checkpoint, reason}, got: #{inspect(change)}"
      )

  @doc false
  # What a :change event says, to be marked on a chart; nil for what changes nothing (a checkpoint),
  # or did not happen.
  def told(%{error: _}), do: nil

  def told(%{change: :learning_rate, value: v} = m) when is_number(v) do
    if is_number(m[:previous]),
      do: "learning rate #{number(m.previous)} → #{number(v)}",
      else: "learning rate → #{number(v)}"
  end

  def told(%{change: :break} = m), do: "paused at a breakpoint: #{m[:title]}"
  def told(%{change: :fork, variants: vs}) when is_list(vs), do: "forked into #{length(vs)}"
  def told(_), do: nil

  @doc false
  def number(v) when is_float(v) do
    v
    |> :erlang.float_to_binary([{:scientific, 5}])
    |> String.to_float()
    |> :erlang.float_to_binary([:short])
  end

  def number(v), do: to_string(v)

  @doc false
  def take_changes(run) do
    taken = Process.get({__MODULE__, :taken, key(run)}, MapSet.new())

    new =
      for {id, change} <- :persistent_term.get(changes_key(run), []),
          id not in taken,
          do: {id, change}

    if new != [],
      do:
        Process.put({__MODULE__, :taken, key(run)}, Enum.into(Enum.map(new, &elem(&1, 0)), taken))

    Enum.map(new, &elem(&1, 1))
  end

  @doc "The requested state of a run: `:run`, `:pause` or `:stop`."
  def status(run), do: :persistent_term.get(key(run), :run)

  @doc """
  Clears any request (done when a run starts: by its `:start` event, see `Tycho.emit/2`).

      iex> Tycho.Control.request("doc_run", :pause)
      iex> Tycho.Control.status("doc_run")
      :pause
      iex> Tycho.Control.reset("doc_run")
      iex> Tycho.Control.status("doc_run")
      :run
  """
  def reset(run) do
    :persistent_term.erase(key(run))
    :persistent_term.erase(changes_key(run))
    Process.delete({__MODULE__, :taken, key(run)})
    Process.delete({__MODULE__, :told, key(run)})
    :ok
  end

  @doc """
  Called by the training loop: returns `:stop` if a stop was requested, `:continue`
  otherwise. While the run is paused, it blocks until it is resumed or stopped.
  """
  def check(run), do: check(run, %{})

  @doc false
  # `about`: where the training is, for the events that say it is held.
  def check(run, about) do
    tell(run, about)

    case status(run) do
      :run ->
        :continue

      :stop ->
        :stop

      :pause ->
        hold(@poll)
        check(run, about)
    end
  end

  @doc false
  # Called by the process that trains, each time it looks at what was asked: once as a pause
  # holds it, and once as it goes on, an event says so. (Stopped, its `:done` does.)
  def tell(run, about) do
    told = {__MODULE__, :told, key(run)}

    case {status(run), Process.get(told)} do
      {:pause, nil} ->
        Process.put(told, true)
        held(run, about, :pause)

      {:run, true} ->
        Process.delete(told)
        held(run, about, :resume)

      {:stop, true} ->
        Process.delete(told)

      _ ->
        :ok
    end
  end

  defp held(run, about, change),
    do: Tycho.emit(%{}, Map.merge(about, %{type: :change, change: change, run: run}))

  @doc false
  # A moment of a paused training. How long it was paused goes with its next epoch event
  # (`meta.held`): no one waits for a pause to know how long an epoch takes.
  def hold(ms) do
    began = System.monotonic_time()
    Process.sleep(ms)
    held = System.monotonic_time() - began
    Process.put({__MODULE__, :held}, Process.get({__MODULE__, :held}, 0) + held)
    held
  end

  @doc false
  # The seconds this process was held since it was last asked; nil if it was not.
  def take_held do
    with held when is_integer(held) <- Process.delete({__MODULE__, :held}),
         do: System.convert_time_unit(held, :native, :millisecond) / 1000
  end

  defp key(run) when is_atom(run) and run != nil, do: {__MODULE__, Atom.to_string(run)}
  defp key(run) when is_number(run), do: {__MODULE__, to_string(run)}
  defp key(run), do: {__MODULE__, run}

  defp changes_key(run), do: {__MODULE__, :changes, elem(key(run), 1)}
end
