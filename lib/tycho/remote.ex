defmodule Tycho.Remote do
  @moduledoc """
  A training on another machine, watched from here: its events arrive as if it ran in
  this notebook, so every widget rendered here draws it, and Pause / Stop go back.

  > #### Experimental {: .warning}
  >
  > Its functions and options may still change in a 0.x version.

  ## From a connected node

  The training runs in a distributed node, on the GPU box:

      # on the GPU box
      iex --name train@gpu-box.local --cookie secret -S mix
      # or: elixir --name train@gpu-box.local --cookie secret train.exs

  and the notebook (whose runtime is a node too) follows it:

      Tycho.Kino.Progress.new()
      Tycho.Kino.Health.new()
      Tycho.Remote.follow(:"train@gpu-box.local", cookie: :secret)

  A listener on that node sends each event here, where it is emitted again. If the
  connection drops, it is tried again every two seconds; the events in between are lost
  (unless the training is recorded: see below), and a Pause or Stop pressed meanwhile is
  sent when the node is back (the log says so).

  ## From a recording that is still being written

  A training recorded with `Tycho.record/2` (or `record:` of
  `Tycho.Axon.attach/2`) can be read as its file grows, from a shared folder (NFS,
  sshfs, a synced folder):

      Tycho.Remote.tail("/mnt/gpu-box/runs/big.tycho")

  or through the node, with the path on its disk:

      Tycho.Remote.follow(:"train@gpu-box.local", recording: "runs/big.tycho")

  Reading starts at the beginning of the file's last recording (`from:`), so a notebook
  opened an hour into the training still gets the whole curve; through the node, a
  dropped connection resumes where it left off. A file replaced by another one (deleted
  and recorded again) is read again from its start.

  ## Pause and Stop

  `Tycho.Control.request/2`, which the buttons of `Tycho.Kino.Progress` and the
  automatic stop of `Tycho.Kino.Health` call, reaches the followed trainings: through
  the node, or through `<path>.control`, a file next to the recording that the recorder
  over there reads every half second (`Tycho.Recorder`). Only the runs a follower has
  brought here are controlled through it: pausing a run of this node does not pause one
  with the same name over there. A run renamed with `:as` is controlled by its new name
  here.

  A training in Python waits, at the end of an epoch or after a loss spike, until
  Tycho has decided on it (`Tycho.Diagnosis` breakpoints): `tail/2` answers each
  such event in the control file, once the handlers here have acted on it, after the
  requests they made. See `guides/from_python.md`.

  ## What crosses the network

  Metrics are small. Weights are not: an epoch event carries every parameter of the
  model (and the gradients, if asked for), so by default `follow/2` leaves them on the
  node and sends their count (`:params_count`) instead. What the widgets need decides
  the rest:

    * without weights: `Tycho.Kino.Progress`, `Health` (but for the per-layer
      checks), `Compare`, `Runs`, `Performance`... anything that draws metrics;
    * with them: the widgets that predict or look inside the model, such as
      `Tycho.Kino.Regression`, `Forecast`, `Labels`, `Anomaly`, `Examples`, `Decision`, `Histograms`,
      `GradientFlow`,
      `Landscape`, `Sharpness`. Give `params: true`, or `params: ["dense_0", ...]` for
      only some layers (a widget that predicts or measures the loss needs them all).

  A checkpoint (`Tycho.Checkpoint`) holds the weights and the optimizer's state: only
  `params: true` sends it. Otherwise its event comes without it, so that the widgets
  still see when one was kept.

  `tail/2` reads whatever the file holds (`params: false` to drop the weights after
  reading; record with `params: false` to keep them out of the file).

  ## Options

  Of `follow/2` and `tail/2`:

    * `:run`: only this run; `:as`: the name it takes here (to tell two machines
      apart, or a remote run from a local one with the same name);
    * `:params`: `false` (the default of `follow/2`), `true` (of `tail/2`), or a list
      of layer names;
    * `:from`: for a recording: `:last` (default) starts at its last recording
      session, `:start` at the beginning of the file, `:end` with what is added from now
      on;
    * `:poll`: how often a recording is read, in milliseconds (default 250);
    * `:id`: a follower with the same id replaces the previous one (re-evaluating a
      cell); by default one per node or path.

  ## What the events carry

  Each event emitted here has `:remote`, the node or the path it came from. Read from a
  recording, it also has `:emitted_at`, when it was recorded (milliseconds since 1970):
  a backlog arrives at once, and `Tycho.Kino.Progress` measures the elapsed time and
  the time left with it, not with when it was read.

  ## Options of follow/2 only

  `:cookie`: the node's cookie, if it is not this node's;
  `:recording`: follow that file on the node instead of its live events.
  """

  use GenServer
  require Logger

  @poll 250
  @retry 2_000
  @batch 200

  @doc """
  Follows the trainings of another node: their events are emitted here. Returns the
  follower's pid (see `status/1`, `stop/1`). Raises when the node cannot be reached.
  """
  def follow(node, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(cookie recording run as params from poll id)a,
      "Tycho.Remote.follow/2"
    )

    who = "Tycho.Remote.follow/2"

    unless (is_atom(node) and node not in [nil, true, false, :""]) or
             (is_binary(node) and node != ""),
           do:
             raise(
               ArgumentError,
               "#{who} takes a node's name, as :\"train@gpu-box.local\", got: #{inspect(node)}"
             )

    node = if is_binary(node), do: String.to_atom(node), else: node

    if node == node(),
      do:
        raise(
          ArgumentError,
          "#{who}: #{node} is this node: its trainings are here already (following it would " <>
            "send every event twice)"
        )

    unless is_nil(opts[:cookie]) or is_atom(opts[:cookie]) or is_binary(opts[:cookie]),
      do:
        raise(
          ArgumentError,
          "#{who}: cookie: is an atom or a string, got: #{inspect(opts[:cookie])}"
        )

    unless is_nil(opts[:recording]) or (is_binary(opts[:recording]) and opts[:recording] != ""),
      do:
        raise(
          ArgumentError,
          "#{who}: recording: is the path of a recording on that node, got: " <>
            inspect(opts[:recording])
        )

    check!(opts, who)
    connect!(node, opts[:cookie])
    if path = opts[:recording], do: recording!(node, path, who)

    start(
      {:node, node, opts[:recording]},
      Keyword.put_new(opts, :params, false),
      {__MODULE__, node, opts[:recording]}
    )
  end

  @doc """
  Follows a recording as it is written: its events are emitted here. Returns the
  follower's pid. The file need not exist yet.
  """
  def tail(path, opts \\ []) do
    who = "Tycho.Remote.tail/2"
    Tycho.Args.options!(opts, ~w(run as params from poll id)a, who)

    unless is_binary(path) and path != "",
      do: raise(ArgumentError, "#{who} takes the path of a recording, got: #{inspect(path)}")

    path = Path.expand(path)
    check!(opts, who)

    matches = if File.exists?(path), do: [], else: Path.wildcard(path)

    if matches != [],
      do:
        raise(
          ArgumentError,
          "#{who} follows one recording; #{path} matches #{length(matches)} files: follow each"
        )

    recording!(node(), path, who)

    start({:file, path}, Keyword.put_new(opts, :params, true), {__MODULE__, path})
  end

  @doc "Stops following (a follower's pid or its `:id`)."
  def stop(pid) when is_pid(pid) do
    if Process.alive?(pid), do: GenServer.stop(pid)
    :ok
  catch
    :exit, _ -> :ok
  end

  def stop(id) do
    case Map.get(sources(), id) do
      nil -> :ok
      pid -> stop(pid)
    end
  end

  @doc """
  Where a follower (its pid or its `:id`) stands: `%{source, connected, events, runs}`:
  what it follows, whether the node answers (always `true` for a file), how many events
  it has emitted here, and the names of the runs seen (as named here). `nil` for an id
  that follows nothing.
  """
  def status(pid) when is_pid(pid) do
    GenServer.call(pid, :status)
  catch
    :exit, _ -> nil
  end

  def status(id) do
    case Map.get(sources(), id) do
      nil -> nil
      pid -> status(pid)
    end
  end

  @doc false
  # From Tycho.Control.request/2: every follower decides whether the run is its own.
  def relay(run, action) do
    for {_id, pid} <- sources(), do: send(pid, {:control, run, action})
    :ok
  end

  defp sources, do: :persistent_term.get({__MODULE__, :sources}, %{})

  defp register(id, pid),
    do: :persistent_term.put({__MODULE__, :sources}, Map.put(sources(), id, pid))

  defp unregister(id, pid) do
    if Map.get(sources(), id) == pid,
      do: :persistent_term.put({__MODULE__, :sources}, Map.delete(sources(), id))
  end

  defp connect!(node, cookie) do
    unless Node.alive?() do
      raise ArgumentError,
            "this node is not distributed, so it cannot reach #{node}: start it with --name " <>
              "or --sname (a Livebook runtime already is)"
    end

    if cookie,
      do: Node.set_cookie(node, if(is_binary(cookie), do: String.to_atom(cookie), else: cookie))

    unless node in Node.list() or Node.connect(node) == true do
      raise ArgumentError,
            "could not connect to #{node}: is it running (with --name or --sname), " <>
              "reachable from here, and with the same cookie?"
    end

    unless match?({:module, _}, :erpc.call(node, :code, :ensure_loaded, [__MODULE__], 10_000)) do
      raise ArgumentError,
            "#{node} has no Tycho.Remote: the Tycho there is older than this one"
    end
  end

  defp check!(opts, who) do
    for key <- [:run, :as], name = opts[key], name != nil do
      unless is_binary(name) or (is_atom(name) and not is_boolean(name)),
        do: raise(ArgumentError, "#{who}: #{key}: is the name of a run, got: #{inspect(name)}")
    end

    params = Keyword.get(opts, :params, false)

    unless is_boolean(params) or
             (is_list(params) and params != [] and
                Enum.all?(params, &(is_binary(&1) or is_atom(&1)))),
           do:
             raise(
               ArgumentError,
               "#{who}: params: is true, false or a list of layer names, got: #{inspect(params)}"
             )

    unless Keyword.get(opts, :from, :last) in [:last, :start, :end],
      do:
        raise(
          ArgumentError,
          "#{who}: from: is :last, :start or :end, got: #{inspect(opts[:from])}"
        )

    case Keyword.get(opts, :poll, @poll) do
      poll when is_integer(poll) and poll > 0 ->
        :ok

      poll ->
        raise ArgumentError,
              "#{who}: poll: is how often to read, in milliseconds (an integer > 0), got: " <>
                inspect(poll)
    end
  end

  # A folder, or a file that is not a recording, would be followed forever with nothing to
  # read. A file that is not there yet is fine: the training may not have started.
  defp recording!(node, path, who) do
    case :erpc.call(node, __MODULE__, :__recording__, [path], 10_000) do
      :ok -> :ok
      :folder -> raise ArgumentError, "#{who}: #{path} is a folder: give the recording in it"
      :other -> raise ArgumentError, "#{who}: #{path} is not a recording of Tycho"
    end
  rescue
    # A node with an older Tycho: its forwarder says nothing about the path either.
    e in ErlangError ->
      if match?({:exception, :undef, _}, e.original), do: :ok, else: reraise(e, __STACKTRACE__)
  end

  @doc false
  def __recording__(path) do
    path = Path.expand(path)

    cond do
      File.dir?(path) -> :folder
      not File.exists?(path) -> :ok
      Tycho.Recorder.recording_file?(path) -> :ok
      true -> :other
    end
  rescue
    File.Error -> :ok
  end

  defp start(source, opts, default_id) do
    id = Keyword.get(opts, :id, default_id)
    stop(id)

    case GenServer.start(__MODULE__, {source, id, opts}) do
      {:ok, pid} ->
        pid

      {:error, {%{__exception__: true} = e, _stack}} ->
        raise e

      {:error, reason} ->
        raise ArgumentError, "could not follow #{label(source)}: #{inspect(reason)}"
    end
  end

  defp label({:node, node, nil}), do: to_string(node)
  defp label({:node, node, path}), do: "#{node}:#{path}"
  defp label({:file, path}), do: path

  ## The follower (here)

  @impl true
  def init({source, id, opts}) do
    state = %{
      source: source,
      id: id,
      run: opts[:run],
      as: opts[:as] && to_string(opts[:as]),
      params: Keyword.fetch!(opts, :params),
      from: Keyword.get(opts, :from, :last),
      poll: Keyword.get(opts, :poll, @poll),
      label: label(source),
      events: 0,
      seen: MapSet.new(),
      connected: false,
      forwarder: nil,
      offset: nil,
      mark: nil,
      started: nil,
      pending: []
    }

    case source do
      {:file, path} ->
        offset = start_offset(path, state.from)
        send(self(), :poll)
        register(id, self())
        {:ok, %{state | offset: offset, mark: mark(path, offset), connected: true}}

      {:node, _, _} ->
        case forward(state) do
          {:ok, state} ->
            register(id, self())
            {:ok, state}

          {:error, reason} ->
            {:stop, reason}
        end
    end
  end

  @impl true
  def handle_call(:status, _from, state) do
    {:reply,
     %{
       source: state.label,
       connected: state.connected,
       events: state.events,
       runs: state.seen |> Enum.map(&local_name(state, &1)) |> Enum.uniq()
     }, state}
  end

  @impl true
  def handle_info(:poll, %{source: {:file, path}} = state) do
    from = restart(path, state.offset, state.mark)
    {frames, offset} = Tycho.Recorder.read_frames(path, from, @batch)
    {events, started} = events(frames, state.started)
    events = events |> Enum.filter(&wanted?(state.run, &1)) |> Enum.map(&keep(&1, state.params))
    mark = if offset == state.offset, do: state.mark, else: mark(path, offset)
    state = emit(%{state | offset: offset, mark: mark, started: started}, events)
    decided(state, path, events)
    # A backlog is read at once; then every `poll` milliseconds.
    Process.send_after(self(), :poll, if(length(frames) == @batch, do: 0, else: state.poll))
    {:noreply, state}
  end

  # `resume`: for a recording, where the forwarder has read to and the start of the
  # session it reads (a new forwarder, after a dropped connection, goes on from there).
  def handle_info({:tycho_remote, forwarder, events, resume}, %{forwarder: forwarder} = state) do
    state =
      case resume do
        {offset, started} -> %{state | offset: offset, started: started}
        nil -> state
      end

    {:noreply, emit(state, events)}
  end

  def handle_info({:DOWN, _ref, :process, forwarder, reason}, %{forwarder: forwarder} = state) do
    Logger.warning(
      "Tycho.Remote: lost #{state.label} (#{inspect(reason)}); trying again every #{div(@retry, 1000)} s"
    )

    Process.send_after(self(), :retry, @retry)
    {:noreply, %{state | forwarder: nil, connected: false}}
  end

  def handle_info(:retry, state) do
    {node, _} = node_of(state)

    with true <- Node.connect(node),
         {:ok, state} <- forward(state) do
      Logger.info("Tycho.Remote: following #{state.label} again")
      for {remote, action} <- state.pending, do: control(state.source, remote, action)
      {:noreply, %{state | pending: []}}
    else
      _ ->
        Process.send_after(self(), :retry, @retry)
        {:noreply, state}
    end
  end

  def handle_info({:control, run, action}, state), do: {:noreply, request(state, run, action)}

  def handle_info(_msg, state), do: {:noreply, state}

  # The forwarder monitors this process and cleans up over there when it ends.
  @impl true
  def terminate(_reason, state), do: unregister(state.id, self())

  defp node_of(%{source: {:node, node, path}}), do: {node, path}

  defp start_offset(path, :start), do: offset_or_zero(path, fn _ -> 0 end)
  defp start_offset(path, :last), do: Tycho.Recorder.last_session_offset(path)

  defp start_offset(path, :end), do: Tycho.Recorder.written(path)

  defp offset_or_zero(path, fun) do
    case File.stat(path) do
      {:ok, stat} -> fun.(stat)
      _ -> 0
    end
  end

  defp forward(state) do
    {node, path} = node_of(state)

    opts = [
      run: state.run,
      params: state.params,
      recording: path,
      offset: state.offset,
      started: state.started,
      from: state.from,
      poll: state.poll
    ]

    case :erpc.call(node, __MODULE__, :__forward__, [self(), opts], 10_000) do
      {:ok, pid} ->
        Process.monitor(pid)
        {:ok, %{state | forwarder: pid, connected: true}}

      other ->
        {:error, other}
    end
  catch
    kind, reason -> {:error, {kind, reason}}
  end

  defp emit(state, events) do
    Enum.reduce(events, state, fn {measurements, meta}, state ->
      original = Map.get(meta, :run)
      meta = meta |> Map.put(:remote, state.label)
      meta = if state.as, do: Map.put(meta, :run, state.as), else: meta
      Tycho.relay(measurements, meta)
      %{state | events: state.events + 1, seen: MapSet.put(state.seen, original)}
    end)
  end

  # A training in Python waits for the decisions on the events it numbers (`decide`:
  # the end of an epoch, a loss spike), which the handlers made while they were
  # emitted: the requests they made meanwhile go to the control file first, then the
  # last event decided of each run. Nothing is written for recordings that do not ask.
  defp decided(state, path, events) do
    last =
      for {_m, %{decide: n, run: run}} when is_integer(n) <- events, reduce: %{} do
        acc -> Map.update(acc, run, n, &max(&1, n))
      end

    if last != %{} do
      flush_controls(state)

      for {run, n} <- last do
        Tycho.Recorder.append_control(path, run, {:decided, n})
      end
    end
  rescue
    # A recording that cannot be written next to (read-only): the training does not wait.
    _ -> :ok
  end

  defp flush_controls(state) do
    receive do
      {:control, run, action} -> state |> request(run, action) |> flush_controls()
    after
      0 -> :ok
    end
  end

  # A request made while the node cannot be reached would be lost, and the training go
  # on as if Stop had not been pressed: it waits, and goes as soon as the node is back.
  defp request(%{source: {:node, _, _}, forwarder: nil} = state, run, action) do
    case targets(state, run) do
      [] ->
        state

      remotes ->
        Logger.warning(
          "Tycho.Remote: #{state.label} cannot be reached: #{inspect(action)} for " <>
            "#{inspect(run)} is sent when it is back"
        )

        %{state | pending: state.pending ++ for(remote <- remotes, do: {remote, action})}
    end
  end

  defp request(state, run, action) do
    for remote <- targets(state, run), do: control(state.source, remote, action)
    state
  end

  defp local_name(%{as: nil}, run), do: run
  defp local_name(%{as: as}, _run), do: as

  # The runs over there that a request for `run` (as named here) is for: only runs this
  # follower has brought here (or the one it was told to follow), so a request for a run
  # of this node does not reach the other one.
  defp targets(%{as: nil, run: nil} = state, run),
    do: state.seen |> Enum.filter(&same_run?(&1, run)) |> Enum.take(1)

  defp targets(%{as: nil, run: filter}, run),
    do: if(same_run?(run, filter), do: [filter], else: [])

  defp targets(%{as: as} = state, run) do
    cond do
      not same_run?(run, as) -> []
      state.run != nil -> [state.run]
      true -> MapSet.to_list(state.seen)
    end
  end

  defp same_run?(a, b), do: name(a) == name(b)

  defp name(run) when is_atom(run) and run != nil, do: Atom.to_string(run)
  defp name(run), do: run

  defp control({:file, path}, run, action) do
    Tycho.Recorder.append_control(path, run, action)
  rescue
    e in File.Error ->
      Logger.warning(
        "Tycho.Remote: #{inspect(action)} for #{inspect(run)} could not be written next " <>
          "to the recording: #{Exception.message(e)}"
      )
  end

  defp control({:node, node, path}, run, action) do
    :erpc.cast(node, Tycho.Control, :apply_request, [run, action])
    if path, do: :erpc.cast(node, Tycho.Recorder, :append_control, [path, run, action])
    :ok
  end

  ## The forwarder (on the training's node)

  @doc false
  # Returns once the forwarder listens: an event emitted right after follow/2 returns
  # is not lost.
  def __forward__(receiver, opts) do
    caller = self()
    pid = spawn(fn -> forwarder(receiver, opts, caller) end)

    receive do
      {:ready, ^pid} -> {:ok, pid}
    after
      5_000 -> {:error, :timeout}
    end
  end

  defp forwarder(receiver, opts, caller) do
    ref = Process.monitor(receiver)

    case opts[:recording] do
      nil ->
        id = {__MODULE__, :forward, receiver}
        me = self()
        params = opts[:params]

        Tycho.listen(
          id,
          fn measurements, meta ->
            # Events that came from elsewhere are not sent on (two nodes following each
            # other would echo forever).
            unless Map.has_key?(meta, :remote),
              do: send(me, {:event, {measurements, drop_params(meta, params)}})
          end,
          if(opts[:run], do: [run: opts[:run]], else: [])
        )

        send(caller, {:ready, self()})

        try do
          live(receiver, ref, params)
        after
          Tycho.stop(id)
        end

      path ->
        path = Path.expand(path)
        offset = opts[:offset] || start_offset(path, opts[:from])
        send(caller, {:ready, self()})
        recorded(receiver, ref, path, {offset, mark(path, offset)}, opts, opts[:started])
    end
  end

  defp live(receiver, ref, params) do
    receive do
      {:event, event} ->
        events = [keep(event, params) | more([], @batch - 1, params)]
        send(receiver, {:tycho_remote, self(), events, nil})
        live(receiver, ref, params)

      {:DOWN, ^ref, _, _, _} ->
        :ok
    end
  end

  defp more(acc, 0, _params), do: Enum.reverse(acc)

  defp more(acc, n, params) do
    receive do
      {:event, event} -> more([keep(event, params) | acc], n - 1, params)
    after
      0 -> Enum.reverse(acc)
    end
  end

  defp recorded(receiver, ref, path, {offset, mark}, opts, started) do
    {frames, read_to} = Tycho.Recorder.read_frames(path, restart(path, offset, mark), @batch)
    mark = if read_to == offset, do: mark, else: mark(path, read_to)
    offset = read_to
    {events, started} = events(frames, started)
    events = events |> Enum.filter(&wanted?(opts[:run], &1)) |> Enum.map(&keep(&1, opts[:params]))

    # The offset goes along even without events: a reconnection resumes from it.
    if events != [] or frames != [],
      do: send(receiver, {:tycho_remote, self(), events, {offset, started}})

    wait = if length(frames) == @batch, do: 0, else: opts[:poll] || @poll

    receive do
      {:DOWN, ^ref, _, _, _} -> :ok
    after
      wait -> recorded(receiver, ref, path, {offset, mark}, opts, started)
    end
  end

  # A file that no longer has, just before where reading stopped, the bytes read there was
  # replaced (deleted and recorded again, copied over): read it from the start. Its size
  # alone does not tell when the new one is already longer.
  defp restart(path, offset, mark) do
    case File.stat(path) do
      {:ok, %{size: size}} when size < offset -> replaced(path)
      {:ok, _} when mark != nil -> if mark(path, offset) == mark, do: offset, else: replaced(path)
      _ -> offset
    end
  end

  defp replaced(path) do
    Logger.info("Tycho.Remote: #{path} was replaced: reading it from the start")
    0
  end

  # The last bytes before `offset` (the end of the last frame read).
  defp mark(_path, 0), do: nil

  defp mark(path, offset) do
    n = min(offset, 16)

    case File.open(path, [:read, :binary, :raw]) do
      {:ok, file} ->
        try do
          case :file.pread(file, offset - n, n) do
            {:ok, bytes} -> bytes
            _ -> nil
          end
        after
          File.close(file)
        end

      _ ->
        nil
    end
  end

  ## Events

  # The events among the frames, each with the time it was recorded (`:emitted_at`, in
  # milliseconds since 1970) when its session's header was read: so a backlog read at
  # once keeps its pace for the widgets that measure time.
  defp events(frames, started) do
    Enum.flat_map_reduce(frames, started, fn data, started ->
      case decode(data) do
        {:header, %{started_at: %DateTime{} = at}} ->
          {[], DateTime.to_unix(at, :millisecond)}

        {t, measurements, meta} when is_integer(t) ->
          meta = if started, do: Map.put(meta, :emitted_at, started + t), else: meta
          {[{measurements, meta}], started}

        _ ->
          {[], started}
      end
    end)
  end

  defp decode(data) do
    Tycho.Recorder.decode(data)
  rescue
    _ -> nil
  end

  defp wanted?(nil, _event), do: true
  defp wanted?(run, {_m, meta}), do: same_run?(Map.get(meta, :run), run)

  # Without the weights in the listener, in the training's process: cheap, and nothing
  # large waits in the forwarder's mailbox.
  defp drop_params(meta, false), do: keep({%{}, meta}, false) |> elem(1)
  defp drop_params(meta, _), do: meta

  defp keep({measurements, meta}, true),
    do: {measurements, Tycho.Recorder.portable(meta)}

  defp keep({measurements, meta}, false) do
    meta =
      case meta do
        %{params: %{} = params} ->
          meta
          |> Map.drop([:params, :gradients, :checkpoint])
          |> Map.put_new(:params_count, Tycho.Run.count_params(params))

        _ ->
          Map.drop(meta, [:params, :gradients, :checkpoint])
      end

    {measurements, meta}
  end

  defp keep({measurements, meta}, layers) when is_list(layers) do
    names = Enum.map(layers, &to_string/1)

    # Some layers of a checkpoint would not resume a training: none.
    meta =
      for key <- [:params, :gradients],
          is_map(meta[key]),
          reduce: Map.delete(meta, :checkpoint) do
        meta -> Map.put(meta, key, take_layers(meta[key], names))
      end

    {measurements, Tycho.Recorder.portable(meta)}
  end

  defp take_layers(%{data: data} = state, names) when is_struct(state),
    do: %{state | data: Map.take(data, names)}

  defp take_layers(params, names), do: Map.take(params, names)
end
