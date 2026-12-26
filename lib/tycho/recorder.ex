defmodule Tycho.Recorder do
  @moduledoc """
  Saves training events to a file and plays them back later.

      rec = Tycho.record("runs/adam.tycho", run: "adam", model: model)
      # ... train ...
      Tycho.Recorder.stop(rec)

      # another day, in another notebook: the widgets redraw as if it were training
      Tycho.Kino.Compare.new()
      Tycho.replay("runs/*.tycho")

  The recorder is a listener like any widget: it saves whatever reaches it (steps,
  epochs with parameters and gradients, generations...), with the time of each event,
  so `replay/2` can reproduce the original pace.

  A file can hold several runs: recording to an existing file appends to it.

  ## Format

  A sequence of frames, each a 4-byte big-endian length followed by
  `:erlang.term_to_binary/2` of the frame (compressed, but for the weights of a large model):

    * `{:tycho_recording, 2, info}` starts each recording session: its id, start
      time, run, the model's topology and what describes the run (hyperparameters,
      data, backend, versions, git commit, note, tags; see `Tycho.Run`);
    * `{milliseconds_since_start, measurements, metadata}`, one per event;
    * `{:tycho_summary, id, runs}` when the recorder stops: per run name, its status,
      counts, hyperparameters and history of metrics, so that `Tycho.Runs` can list
      runs without reading their events;
    * `{:tycho_annotation, {id, run}, changes}`, appended at any time by
      `Tycho.Runs.annotate/2`.

  ## Control from elsewhere

  While it records, the recorder reads `<path>.control` every half second: frames
  `{:tycho_control, run, action}` that `Tycho.Remote.tail/2` appends there when a
  Pause or Stop is pressed on a machine that reads the recording. Each one becomes a
  `Tycho.Control` request here.

  A frame that is not all there, as when the node went down or the disk filled up while it
  was written, can only be the last one: it is passed over, and taken off before anything
  else is appended to the file.

  Tensors are stored on `Nx.BinaryBackend`. Recordings of format 1 (header only) are
  read as well; their summary is computed from the events.
  """

  use GenServer
  require Logger

  @version 2

  # Recordings and requests written before the library was renamed (from TrainViz) read
  # the same.
  @recording [:tycho_recording, :train_viz_recording]
  @summary [:tycho_summary, :train_viz_summary]
  @annotation [:tycho_annotation, :train_viz_annotation]
  @control [:tycho_control, :train_viz_control]
  @control_poll 500
  # After the end of the run, the findings that widgets report a moment later (they
  # measure each epoch in their own process): kept until none has come for this long, and
  # for this long at most.
  @late 2_000
  @late_max 30_000
  # Frames larger than this are events with weights: skipped when only listing runs, but for
  # a summary or a header (a long run's summary passes it), told by how the frame begins.
  @small 65_536
  # Frames of weights from this size on are written as they are: compressing them takes a
  # second for each 30 MB and spares 7% of the file.
  @plain 1_000_000
  # Of the weights not written yet, at most this many bytes: past it (a slow disk) the training
  # waits, or it would fill the memory, and wait for all of them when it ends.
  @waiting 256_000_000
  @listed ~w(tycho_recording train_viz_recording tycho_summary train_viz_summary
             tycho_annotation train_viz_annotation)

  @doc """
  Starts recording to `path` (creating its directory). Returns the recorder pid.

  Options:
    * `:run`: only record events of this run;
    * `:params`: keep the parameters and gradients of epoch events (default `true`;
      `false` keeps only the metrics and makes the file much smaller);
    * `:model`: an Axon model or a topology, saved in the header so widgets can be
      built from the recording alone (see `info/1`);
    * `:until`: `:done` (default) stops by itself when the run ends (the `:done`
      event of `Tycho.Axon.attach/2`); when analyses reported findings during the run, once
      those that widgets report a moment after the last epoch are in (until none has come
      for 2 seconds, 30 at most);
      `:stop` waits for `stop/1`;
    * `:id`: listener id (default: one per path);
    * `:hyperparams`, `:note`, `:tags`: describe the run (the hyperparameters given to
      `Tycho.Axon.attach/2` are taken from its events as well);
    * `:data`: the training data (`x` or `{x, y}`): its shapes and a fingerprint are
      saved, to tell later which runs used the same data;
    * `:git`: save the commit of the current folder's git repository and whether it
      had uncommitted changes (default `true`; nothing is saved outside a repository).

  When the recorder stops, it writes a summary of each run (status, metrics by epoch,
  what the events hold), read by `Tycho.Runs`. Recording again with the same `:id` (or to
  the same path) stops the recorder that was there. If the file cannot be written any
  more (a full disk), it says so in the log and stops, with what it has: the training
  goes on.
  """
  def start(path, opts \\ []) do
    Tycho.Args.options!(
      opts,
      ~w(run params model until id hyperparams note tags data git)a,
      "Tycho.record/2"
    )

    unless is_binary(path) and path != "",
      do: raise(ArgumentError, "Tycho.record/2 takes the path of a file, got: #{inspect(path)}")

    if File.dir?(path),
      do:
        raise(
          ArgumentError,
          "Tycho.record/2: #{path} is a folder: give a file in it, as " <>
            "#{inspect(Path.join(path, "run.tycho"))} (record: of a training takes a folder)"
        )

    open(path, opts, nil)
  end

  # What would be taken silently, or fail in the recorder's process with another error.
  defp check!(opts) do
    who = "Tycho.record/2 (or record:)"

    for key <- [:params, :git],
        Keyword.has_key?(opts, key),
        not is_boolean(opts[key]),
        do: raise(ArgumentError, "#{who}: #{key}: is true or false, got: #{inspect(opts[key])}")

    unless Keyword.get(opts, :until, :done) in [:done, :stop],
      do: raise(ArgumentError, "#{who}: until: is :done or :stop, got: #{inspect(opts[:until])}")

    case Keyword.get(opts, :hyperparams, %{}) do
      h when is_map(h) -> :ok
      h when is_list(h) -> Keyword.keyword?(h) || bad!(who, :hyperparams, h)
      h -> bad!(who, :hyperparams, h)
    end

    unless is_nil(opts[:note]) or is_binary(opts[:note]),
      do: raise(ArgumentError, "#{who}: note: is a string, got: #{inspect(opts[:note])}")

    tags = opts |> Keyword.get(:tags, []) |> List.wrap()

    unless Enum.all?(tags, &(is_binary(&1) or (is_atom(&1) and &1 not in [nil, true, false]))),
      do:
        raise(
          ArgumentError,
          "#{who}: tags: are strings or atoms, got: #{inspect(opts[:tags])}"
        )

    case opts[:model] do
      nil ->
        :ok

      %{__struct__: Axon} ->
        :ok

      %{input: %{units: _}, layers: [_ | _]} ->
        :ok

      other ->
        raise ArgumentError,
              "#{who}: model: is an Axon model or a topology, got: #{inspect(other, limit: 5)}"
    end

    with data when data != nil <- opts[:data] do
      parts = if is_tuple(data), do: Tuple.to_list(data), else: [data]

      unless Enum.all?(parts, &(rank(&1) > 0)), do: data!(who, data)
    end
  end

  # The rank of data as a tensor (0 when it is not one).
  defp rank(data) do
    case Tycho.Args.tensor!(data, "data") do
      %Nx.Tensor{shape: shape} -> tuple_size(shape)
      _ -> 0
    end
  rescue
    _ -> 0
  end

  defp data!(who, other),
    do:
      raise(
        ArgumentError,
        "#{who}: data: is the training data, x or {x, y} (tensors), got: #{inspect(other, limit: 5)}"
      )

  defp bad!(who, key, value),
    do:
      raise(
        ArgumentError,
        "#{who}: #{key}: is a map or a keyword list, got: #{inspect(value, limit: 5)}"
      )

  # `owner`: the process that trains, when the recording is of that training only.
  defp open(path, opts, owner) do
    check!(opts)
    mend!(path)
    id = Keyword.get(opts, :id, {__MODULE__, Path.expand(path)})
    # The one before it would stay open, and its run "running", with nothing more to come.
    before = :persistent_term.get({__MODULE__, :id, id}, nil)
    if before && owner, do: GenServer.cast(before, {:again, owner})
    stop(before)

    case GenServer.start(__MODULE__, {path, id, opts, owner}) do
      {:ok, pid} -> pid
      {:error, {%{__exception__: true} = e, _stack}} -> raise e
      {:error, reason} -> raise ArgumentError, "could not record to #{path}: #{inspect(reason)}"
    end
  end

  @doc false
  # The `record:` of a training (Tycho.Axon.attach/2, Tycho.Loop.new/3): `"runs"`,
  # `"runs/adam.tycho"` or `[path: "runs", note: ...]`, with what else the header takes.
  def prepare(record, who, more \\ [])
  def prepare(nothing, _who, _more) when nothing in [nil, false], do: nil
  def prepare(path, _who, more) when is_binary(path), do: {path, more}

  def prepare(record, who, more) when is_list(record) do
    Tycho.Args.options!(record, ~w(path note tags data params git)a, "#{who}, record:")

    path =
      record[:path] || raise ArgumentError, "record: needs a :path (a folder or a .tycho file)"

    {path, Keyword.delete(record, :path) ++ more}
  end

  def prepare(other, _who, _more) do
    raise ArgumentError,
          "record: must be a folder, a .tycho file or a keyword list with :path, got: " <>
            inspect(other)
  end

  @doc false
  # In a folder, each training gets a file named after its run and the time.
  def begin({path, opts}, run, hyperparams) do
    path =
      if String.ends_with?(path, [".tycho", ".tvr"]) do
        path
      else
        stamp = DateTime.utc_now() |> Calendar.strftime("%Y%m%d-%H%M%S-%f")
        Path.join(path, "#{slug(run)}-#{stamp}.tycho")
      end

    open(path, [run: run, hyperparams: hyperparams] ++ opts, self())
  end

  defp slug(nil), do: "run"

  defp slug(run) do
    case run |> to_string() |> String.replace(~r/[^A-Za-z0-9._-]+/, "-") |> String.trim("-") do
      "" -> "run"
      slug -> slug
    end
  end

  @doc "Stops the recorder, after writing everything it received."
  def stop(nil), do: :ok

  def stop(recorder) do
    if Process.alive?(recorder), do: GenServer.stop(recorder)
    :ok
  catch
    :exit, _ -> :ok
  end

  @doc """
  Plays back the events of one or more recordings: a path, a wildcard
  (`"runs/*.tycho"`) or a list of them, one after the other.

  Options:
    * `:speed`: `:instant` (default) emits everything at once; a number reproduces
      the original pace that many times faster (`1` is real time);
    * `:max_gap`: longest pause between two events in milliseconds when replaying
      with `:speed` (default 1000), so a slow evaluation does not freeze the replay;
    * `:only`: only replay the run with this name;
    * `:as`: replay under another run name (e.g. `"adam (yesterday)"`).

  Returns the number of events emitted.
  """
  def replay(paths, opts \\ []) do
    Tycho.Args.options!(opts, ~w(speed max_gap only as)a, "Tycho.replay/2")
    {speed, max_gap} = pace!(opts, "Tycho.replay/2")
    only = Keyword.fetch(opts, :only)
    as = Keyword.fetch(opts, :as)
    for {key, {:ok, name}} <- [only: only, as: as], do: name!(name, key, "Tycho.replay/2")
    paths = expand(paths)

    count =
      Enum.reduce(paths, 0, fn path, count ->
        events =
          Stream.filter(stream(path, timed: speed == :instant), fn {_, _, meta} ->
            match?(:error, only) or {:ok, Map.get(meta, :run)} == only
          end)

        count + play(events, speed, max_gap, as)
      end)

    with {:ok, name} when count == 0 <- only do
      names = for path <- paths, {_, _, meta} <- stream(path), uniq: true, do: meta[:run]

      raise ArgumentError,
            "Tycho.replay/2: no run named #{inspect(name)} in #{Enum.join(paths, ", ")}; " <>
              "the runs there: #{names |> Enum.reject(&is_nil/1) |> Enum.map_join(", ", &inspect/1)}"
    end

    count
  end

  defp name!(name, key, who) do
    unless is_binary(name) or (is_atom(name) and name not in [nil, true, false]),
      do: raise(ArgumentError, "#{who}: #{key}: is the name of a run, got: #{inspect(name)}")
  end

  @doc false
  def replay_run(run, opts) do
    {speed, max_gap} = pace!(opts, "Tycho.Runs.replay/2")
    with {:ok, as} <- Keyword.fetch(opts, :as), do: name!(as, :as, "Tycho.Runs.replay/2")

    run
    |> of_run(timed: speed == :instant)
    |> play(speed, max_gap, Keyword.fetch(opts, :as))
  end

  @doc false
  # The events of a `Tycho.Run`. One that went on in another session (its `:parts`) is one
  # training: without what was done again, the end of the earlier parts and the start of the
  # later ones, and with its steps and its time counted on.
  def of_run(run, opts \\ []) do
    timed = Keyword.get(opts, :timed, false)

    case run.parts do
      [_, _ | _] = parts ->
        first = hd(parts).session
        parts = Map.new(parts, &{&1.session, &1})

        run.path
        |> sessions(timed)
        |> Stream.flat_map(fn {id, event} ->
          case parts do
            %{^id => part} -> of_part(event, run.name, part, id == first)
            _ -> []
          end
        end)
        |> Stream.transform(nil, &rate_of_part/2)

      _ ->
        run.path
        |> stream(session: run.session, timed: timed)
        |> Stream.filter(fn {_, _, meta} -> Map.get(meta, :run) == run.name end)
    end
  end

  defp of_part({t, m, meta}, name, part, first?) do
    type = Map.get(meta, :type)

    cond do
      Map.get(meta, :run) != name or (type == :done and part.until != nil) ->
        []

      type == :start and not first? ->
        [{t && t + part.ms, %{}, {:goes_on, moved(meta, part)}}]

      again?(part, meta) ->
        []

      true ->
        [{t && t + part.ms, m, moved(meta, part)}]
    end
  end

  # (Between two parts nothing trained: that time is not the training's.)
  defp moved(meta, part) do
    for {k, by} <- [emitted_at: -part.gap, step: part.steps], reduce: meta do
      %{^k => at} = meta when is_integer(at) -> %{meta | k => at + by}
      meta -> meta
    end
  end

  # The start of a later part is no start of the training, but it may have another learning
  # rate than the part before it ended with: a change like those made while it trains.
  defp rate_of_part({t, m, {:goes_on, meta}}, was) do
    case Map.get(meta, :learning_rate) do
      now when is_number(now) and is_number(was) and now != was ->
        change =
          meta
          |> Map.take([:run, :epoch, :step, :emitted_at])
          |> Map.merge(%{type: :change, change: :learning_rate, value: now, previous: was})

        {[{t, m, change}], now}

      now ->
        {[], now || was}
    end
  end

  defp rate_of_part({_, _, meta} = event, was) do
    case meta do
      %{type: :start, learning_rate: rate} -> {[event], rate}
      %{type: :change, change: :learning_rate, value: rate} -> {[event], rate}
      _ -> {[event], was}
    end
  end

  # Of an epoch that the next part did again.
  defp again?(%{until: nil}, _meta), do: false

  defp again?(part, meta) do
    case meta do
      %{epoch: epoch, step: step} when epoch == part.until and is_integer(step) ->
        not part.middle or step > part.last

      %{epoch: epoch} when is_integer(epoch) ->
        epoch >= part.until

      %{step: step} when is_integer(step) ->
        step > part.last

      _ ->
        false
    end
  end

  @doc false
  def pace!(opts, who) do
    speed = Keyword.get(opts, :speed, :instant)
    max_gap = Keyword.get(opts, :max_gap, 1000)

    unless speed == :instant or (is_number(speed) and speed > 0),
      do:
        raise(
          ArgumentError,
          "#{who}: speed: is :instant or how many times faster than it was (a number > 0), " <>
            "got: #{inspect(speed)}"
        )

    unless is_number(max_gap) and max_gap >= 0,
      do:
        raise(
          ArgumentError,
          "#{who}: max_gap: is the longest pause in milliseconds (a number >= 0), got: " <>
            inspect(max_gap)
        )

    {speed, max_gap}
  end

  defp play(events, speed, max_gap, as) do
    Process.put({__MODULE__, :playing}, true)

    events
    |> Enum.reduce({0, nil, []}, fn {t, measurements, meta}, {n, previous, runs} ->
      pause(speed, previous, t, max_gap)
      name = Map.get(meta, :run)
      meta = if match?({:ok, _}, as), do: Map.put(meta, :run, elem(as, 1)), else: meta
      names = Enum.uniq([name, meta[:run]]) -- runs
      Enum.each(names, &finished/1)
      Tycho.relay(measurements, meta)
      {n + 1, t, names ++ runs}
    end)
    |> elem(0)
  after
    Process.delete({__MODULE__, :playing})
  end

  # A training that has just ended may still be waiting for its last findings (see `:until`):
  # played back before that, it would be without them, and what the widgets find in the
  # replay would be written as if it were of that training.
  defp finished(run) do
    for {{__MODULE__, :closing, pid}, ^run} <- :persistent_term.get() do
      ref = Process.monitor(pid)

      receive do
        {:DOWN, ^ref, _, _, _} -> :ok
      after
        @late_max + @late -> Process.demonitor(ref, [:flush])
      end
    end
  end

  @doc "All the events of a recording, as `%{t: ms, measurements: m, metadata: meta}`."
  def read(path) do
    path
    |> stream()
    |> Enum.map(fn {t, m, meta} -> %{t: t, measurements: m, metadata: meta} end)
  end

  @doc """
  The headers of a recording (one per recording session appended to the file):
  `%{id: id, started_at: DateTime, run: name | nil, topology: topology | nil, ...}`.
  """
  def info(path) do
    recording!(path)
    for {:header, info} <- scan(path), do: info
  end

  @doc "The run names found in a recording, in order of appearance."
  def runs(path) do
    path |> stream() |> Stream.map(fn {_, _, meta} -> Map.get(meta, :run) end) |> Enum.uniq()
  end

  @doc """
  Events of a recording, lazily, as `{ms, measurements, metadata}`. With
  `session: id`, only the events of that recording session (see `info/1`).
  """
  def stream(path, opts \\ []) do
    session = Keyword.get(opts, :session)

    path
    |> sessions(Keyword.get(opts, :timed, false))
    |> Stream.filter(fn {id, _} -> session in [nil, id] end)
    |> Stream.map(&elem(&1, 1))
  end

  # The events, each with the session it is of. Played back all at once (`timed`), each says
  # when it was recorded (as `Tycho.Remote` does), so the widgets that measure time show the
  # training's, not the replay's.
  defp sessions(path, timed) do
    recording!(path)

    path
    |> frames()
    |> Stream.transform({nil, nil}, fn
      {:header, info}, _ ->
        {[], {info.id, timed && started_ms(info)}}

      {:summary, _, _}, current ->
        {[], current}

      {:annotation, _, _}, current ->
        {[], current}

      {t, m, meta}, {id, started} = current when is_integer(started) and is_integer(t) ->
        {[{id, {t, m, Map.put_new(meta, :emitted_at, started + t)}}], current}

      event, {id, _} = current ->
        {[{id, event}], current}
    end)
  end

  defp started_ms(%{started_at: %DateTime{} = at}), do: DateTime.to_unix(at, :millisecond)
  defp started_ms(_), do: nil

  @doc false
  # Every frame, decoded; events larger than @small (weights) are left out as
  # `:skipped` when `skip: true`. Headers get an `:id` (format 1 had none: the index of
  # the session in the file).
  def scan(path, opts \\ []), do: frames(path, Keyword.get(opts, :skip, true))

  defp frames(path, skip \\ false) do
    Stream.resource(
      fn -> {File.open!(path, [:read, :binary, :raw, :read_ahead]), 0} end,
      fn {file, sessions} ->
        case IO.binread(file, 4) do
          <<size::32>> when skip and size > @small ->
            if listed?(file, size) do
              frame(path, file, size, sessions)
            else
              {:ok, _} = :file.position(file, {:cur, size})
              {[:skipped], {file, sessions}}
            end

          <<size::32>> ->
            frame(path, file, size, sessions)

          _ ->
            {:halt, {file, sessions}}
        end
      end,
      fn {file, _} -> File.close(file) end
    )
  end

  defp frame(path, file, size, sessions) do
    case IO.binread(file, size) do
      data when byte_size(data) == size ->
        case readable(data) && decode(data) do
          nil ->
            damaged(path, file, size)
            {:halt, {file, sessions}}

          {:header, info} ->
            {[{:header, Map.put_new(info, :id, "#{sessions}")}], {file, sessions + 1}}

          frame ->
            {[frame], {file, sessions}}
        end

      _ ->
        {:halt, {file, sessions}}
    end
  end

  # Whether a frame of this size, at the file's position, is a header, a summary or an
  # annotation, by its tag.
  defp listed?(file, size), do: peek(file, size) in @listed
  defp header_frame?(file, size), do: peek(file, size) in ~w(tycho_recording train_viz_recording)

  # The tag of a frame, read from its first bytes (inflated when the term is compressed); the
  # file is left where it was.
  defp peek(file, size) do
    {:ok, at} = :file.position(file, :cur)
    head = IO.binread(file, min(size, 512))
    {:ok, _} = :file.position(file, at)
    if is_binary(head), do: tag(head)
  end

  defp tag(<<131, 80, _::binary>> = head), do: head |> inflated() |> tag()

  defp tag(<<131, 104, 3, t, n::16, name::binary-size(n), _::binary>>) when t in [100, 118],
    do: name

  defp tag(<<131, 104, 3, t, n::8, name::binary-size(n), _::binary>>) when t in [115, 119],
    do: name

  defp tag(_), do: nil

  # The first bytes of a term, inflated when it is compressed; nil when they cannot be.
  defp inflated(<<131, 80, _size::32, deflated::binary>>) do
    z = :zlib.open()

    try do
      :ok = :zlib.inflateInit(z)
      {_, head} = :zlib.safeInflate(z, deflated)
      <<131, IO.iodata_to_binary(head)::binary>>
    catch
      _, _ -> nil
    after
      :zlib.close(z)
    end
  end

  defp inflated(head), do: head

  @doc false
  # Whether a file is a recording (an empty one is: nothing was written to it yet).
  def recording_file?(path) do
    case File.open(path, [:read, :binary, :raw]) do
      {:ok, file} ->
        try do
          {:ok, size} = :file.position(file, :eof)
          size == 0 or header?(file)
        after
          File.close(file)
        end

      {:error, reason} ->
        raise File.Error, reason: reason, path: path, action: "read recording"
    end
  end

  defp recording!(path) do
    unless recording_file?(path),
      do: raise(ArgumentError, "#{path} is not a recording of Tycho")
  end

  defp readable(data) do
    :erlang.binary_to_term(data)
    true
  rescue
    ArgumentError -> nil
  end

  # Once per process and file: a listing reads it more than once.
  defp damaged(path, file, size) do
    {:ok, position} = :file.position(file, :cur)
    from = position - size - 4

    if Process.put({__MODULE__, :damaged, path}, from) != from do
      Logger.warning("#{path} is damaged at byte #{from}: only what comes before it is read")
    end
  end

  # Before appending: a last frame that is not all there would take in what comes after it,
  # and the file could not be read from there on.
  defp mend!(path, tries \\ 20) do
    case ending(path) do
      {:cut, offset, size} ->
        # Someone else may be writing it now.
        Process.sleep(50)

        case ending(path) do
          {:cut, ^offset, ^size} -> cut(path, offset)
          _ when tries > 0 -> mend!(path, tries - 1)
          _ -> :ok
        end

      {:damaged, offset} ->
        raise ArgumentError,
              "#{path} is damaged at byte #{offset}, and nothing can be read after it: " <>
                "record to another file"

      :other ->
        raise ArgumentError, "#{path} is not a recording of Tycho: record to another file"

      _ ->
        :ok
    end
  end

  @doc false
  # Where its last whole frame ends: another may be on its way.
  def written(path) do
    case ending(path) do
      {:cut, offset, _size} -> offset
      nil -> 0
      _ -> File.stat!(path).size
    end
  end

  defp cut(path, offset) do
    File.open!(path, [:read, :write, :binary, :raw], fn file ->
      {:ok, _} = :file.position(file, offset)
      :ok = :file.truncate(file)
    end)
  end

  # How a file ends, by the lengths of its frames.
  defp ending(path) do
    case File.open(path, [:read, :binary, :raw]) do
      {:ok, file} ->
        try do
          {:ok, size} = :file.position(file, :eof)

          cond do
            size == 0 -> :whole
            header?(file) -> ending(file, 0, size)
            true -> :other
          end
        after
          File.close(file)
        end

      {:error, _} ->
        nil
    end
  end

  defp ending(_file, size, size), do: :whole
  defp ending(_file, offset, size) when size - offset < 5, do: {:cut, offset, size}

  # 131 is what every Erlang term starts with.
  defp ending(file, offset, size) do
    case :file.pread(file, offset, 5) do
      {:ok, <<n::32, 131>>} when offset + 4 + n <= size ->
        ending(file, offset + 4 + n, size)

      {:ok, <<_::32, 131>>} ->
        if starts?(file, offset + 4, size), do: {:cut, offset, size}, else: {:damaged, offset}

      _ ->
        {:damaged, offset}
    end
  end

  # Whether a last frame that is not all there is one: what follows it is cut away, and in a
  # damaged file one byte in 256 is a 131 by chance. All of them are tuples of three.
  defp starts?(file, at, size) do
    {:ok, head} = :file.pread(file, at, 512)

    case inflated(head) do
      <<131, 104, 3, _::binary>> -> true
      # Too little of it to tell, and to lose.
      _ -> size - at < 512
    end
  end

  defp header?(file) do
    with {:ok, <<size::32, 131>>} <- :file.pread(file, 0, 5),
         {:ok, data} when byte_size(data) == size <- :file.pread(file, 4, size) do
      readable(data) == true and match?({:header, _}, decode(data))
    else
      _ -> false
    end
  end

  @doc false
  # The complete frames of a file from `offset` (at most `max`), undecoded, and the
  # offset after the last of them: a frame still being written is left for next time.
  def read_frames(path, offset, max \\ 1000) do
    case File.open(path, [:read, :binary, :raw]) do
      {:ok, file} ->
        try do
          {:ok, _} = :file.position(file, offset)
          read_frames(file, offset, max, [])
        after
          File.close(file)
        end

      {:error, _} ->
        {[], offset}
    end
  end

  defp read_frames(_file, offset, 0, acc), do: {Enum.reverse(acc), offset}

  defp read_frames(file, offset, max, acc) do
    with <<size::32>> <- IO.binread(file, 4),
         data when is_binary(data) and byte_size(data) == size <- IO.binread(file, size) do
      read_frames(file, offset + 4 + size, max - 1, [data | acc])
    else
      _ -> {Enum.reverse(acc), offset}
    end
  end

  @doc false
  def last_session_offset(path) do
    case File.open(path, [:read, :binary, :raw, :read_ahead]) do
      {:ok, file} ->
        try do
          last_session_offset(file, 0, 0)
        after
          File.close(file)
        end

      {:error, _} ->
        0
    end
  end

  defp last_session_offset(file, offset, last) do
    case IO.binread(file, 4) do
      <<size::32>> when size > @small ->
        last = if header_frame?(file, size), do: offset, else: last
        {:ok, _} = :file.position(file, {:cur, size})
        last_session_offset(file, offset + 4 + size, last)

      <<size::32>> ->
        case IO.binread(file, size) do
          data when is_binary(data) and byte_size(data) == size ->
            last = if match?({:header, _}, decode(data)), do: offset, else: last
            last_session_offset(file, offset + 4 + size, last)

          _ ->
            last
        end

      _ ->
        last
    end
  end

  @doc false
  def append_control(path, run, action) do
    File.open!(control_path(path), [:append, :binary, :raw], fn file ->
      write(file, {:tycho_control, run, action})
    end)

    :ok
  end

  defp control_path(path), do: path <> ".control"

  @doc false
  def decode(data) do
    case :erlang.binary_to_term(data) do
      {tag, version, info} when tag in @recording and version <= @version ->
        {:header, info}

      {tag, version, _} when tag in @recording ->
        raise "recording format #{version} is newer than this Tycho"

      {tag, id, runs} when tag in @summary ->
        {:summary, id, runs}

      {tag, key, changes} when tag in @annotation ->
        {:annotation, key, changes}

      {t, m, meta} ->
        {t, m, tensors(meta)}
    end
  end

  # The tensors of a recording made with another version of Nx, whose struct had other
  # fields, as those of this one: code compiled for this one reads all of them.
  defp tensors(%Nx.Tensor{} = tensor), do: struct(Nx.Tensor, Map.from_struct(tensor))
  defp tensors(%{} = map), do: :maps.map(fn _, value -> tensors(value) end, map)

  # A list of numbers or of texts (the rows of the validation) has none.
  defp tensors([first | _] = list) when is_map(first) or is_tuple(first) or is_list(first),
    do: Enum.map(list, &tensors/1)

  defp tensors(tuple) when is_tuple(tuple) and tuple_size(tuple) > 0,
    do: tuple |> Tuple.to_list() |> Enum.map(&tensors/1) |> List.to_tuple()

  defp tensors(other), do: other

  @doc false
  def append(path, term) do
    mend!(path)
    File.open!(path, [:append, :binary, :raw], &write(&1, term))
    :ok
  end

  @doc false
  def recording?(id) do
    case :persistent_term.get({__MODULE__, id}, nil) do
      pid when is_pid(pid) -> Process.alive?(pid)
      _ -> false
    end
  end

  defp expand(paths) when is_list(paths), do: Enum.flat_map(paths, &expand/1)

  defp expand(path) do
    case Path.wildcard(path) do
      [] ->
        if File.exists?(path),
          do: [path],
          else: raise(File.Error, reason: :enoent, path: path, action: "read recording")

      list ->
        Enum.sort(list)
    end
  end

  defp pause(:instant, _, _, _), do: :ok
  defp pause(_, nil, _, _), do: :ok

  defp pause(speed, previous, t, max_gap) when is_number(speed) and speed > 0 do
    gap = min((t - previous) / speed, max_gap)
    if gap > 0, do: Process.sleep(round(gap))
  end

  ## Server

  @impl true
  def init({path, id, opts, owner}) do
    File.mkdir_p!(Path.dirname(path))
    file = File.open!(path, [:append, :binary, :raw])
    run = Keyword.get(opts, :run)
    session = 8 |> :crypto.strong_rand_bytes() |> Base.encode16(case: :lower)

    header = %{
      id: session,
      started_at: DateTime.utc_now(),
      run: run,
      topology: topology(Keyword.get(opts, :model)),
      architecture: architecture(Keyword.get(opts, :model)),
      hyperparams: Map.new(Keyword.get(opts, :hyperparams, %{})),
      note: Keyword.get(opts, :note),
      tags: opts |> Keyword.get(:tags, []) |> List.wrap() |> Enum.map(&to_string/1),
      data: data(Keyword.get(opts, :data)),
      backend: inspect(Nx.default_backend()),
      compiler: Nx.Defn.default_options() |> Keyword.get(:compiler) |> inspect(),
      versions: versions(),
      git: if(Keyword.get(opts, :git, true), do: git())
    }

    with {:error, reason} <- write(file, {:tycho_recording, @version, header}) do
      File.close(file)
      mend!(path)
      raise File.Error, reason: reason, path: path, action: "record to"
    end

    :persistent_term.put({__MODULE__, session}, self())
    :persistent_term.put({__MODULE__, :id, id}, self())
    if owner, do: Process.monitor(owner)

    # Requests appended before this recording started are not for it.
    control = control_path(path)

    control_offset =
      case File.stat(control) do
        {:ok, %{size: size}} -> size
        _ -> 0
      end

    Process.send_after(self(), :control, @control_poll)

    me = self()
    keep_params = Keyword.get(opts, :params, true)
    until = Keyword.get(opts, :until, :done)

    me_path = Path.expand(path)
    waiting = :atomics.new(1, [])

    heard = fn
      # Its own events, read back by Tycho.Remote.tail/2 on this node: not again.
      _measurements, %{remote: ^me_path} ->
        :ok

      # Another training with the same name, at the same time, or after this one ended.
      _measurements, %{type: type} = meta
      when type in [:start, :step, :epoch, :done] and owner not in [nil, self()] ->
        if type == :start, do: GenServer.cast(me, {:another, meta[:run]})

      measurements, meta ->
        # What the event holds and the size of the model, before the weights are dropped.
        has = Tycho.Run.has(measurements, meta)
        has = if keep_params, do: has, else: has -- [:params, :gradients]

        meta =
          case meta do
            %{params: %{} = params} when not keep_params ->
              meta
              |> Map.drop([:params, :gradients])
              |> Map.put(:params_count, Tycho.Run.count_params(params))

            _ when not keep_params ->
              Map.drop(meta, [:params, :gradients])

            _ ->
              portable(meta)
          end

        event = {measurements, meta, has}

        # The end of the run is synchronous: when training returns, the file has all of its
        # events (and late findings are added for a moment, see :until).
        if meta[:type] == :done and until == :done,
          do: call(me, {:event, event, :last}),
          else: send_event(me, event, waiting)
    end

    # A recording that is played back is not recorded again: it may be this one.
    Tycho.listen(
      id,
      fn measurements, meta ->
        unless Process.get({__MODULE__, :playing}), do: heard.(measurements, meta)
      end,
      if(run, do: [run: run], else: [])
    )

    {:ok,
     %{
       file: file,
       path: path,
       waiting: waiting,
       id: id,
       owner: owner,
       started: false,
       ended: nil,
       closing: nil,
       reported: false,
       session: session,
       start: System.monotonic_time(:millisecond),
       summary: Tycho.Run.summary_new(),
       control: control,
       control_offset: control_offset
     }}
  end

  @impl true
  def handle_info(:control, state) do
    {frames, offset} = read_frames(state.control, state.control_offset)
    Enum.each(frames, &apply_control/1)
    Process.send_after(self(), :control, @control_poll)
    {:noreply, %{state | control_offset: offset}}
  end

  def handle_info({:close, at}, %{closing: {_run, at, _}} = state), do: {:stop, :normal, state}

  # The training was stopped from outside (the cell was interrupted): no more events. Once
  # it ended, its process may end too: the late findings are still taken.
  def handle_info({:DOWN, _ref, :process, owner, _reason}, %{owner: owner, closing: nil} = state),
    do: {:stop, :normal, %{state | ended: :interrupted}}

  def handle_info(_msg, state), do: {:noreply, state}

  # One request; a frame that does not decode (a run named by an atom this node has
  # never seen, so not one of its runs) is passed over, not read again forever.
  defp apply_control(data) do
    case :erlang.binary_to_term(data, [:safe]) do
      {tag, run, action} when tag in @control and action in [:pause, :resume, :stop] ->
        Tycho.Control.apply_request(run, action)

      {tag, run, {:change, id, change} = action} when tag in @control and is_binary(id) ->
        Tycho.Control.check_change!(change)
        Tycho.Control.apply_request(run, action)

      _ ->
        :ok
    end
  rescue
    ArgumentError -> :ok
  end

  defp call(pid, msg) do
    GenServer.call(pid, msg, :infinity)
  catch
    :exit, _ -> :ok
  end

  @impl true
  # Once another training of the same name starts, the findings are of that one.
  def handle_cast({:another, run}, %{closing: {run, _, _}} = state), do: {:stop, :normal, state}
  def handle_cast({:another, _}, state), do: {:noreply, state}

  def handle_cast({:event, {_, %{type: :start, run: run}, _}}, %{closing: {run, _, _}} = state),
    do: {:stop, :normal, state}

  # After the end of the run, only the findings reported on it.
  def handle_cast({:event, {_, meta, _} = event}, %{closing: {run, _, deadline}} = state) do
    if meta[:type] == :findings and meta[:run] in [run, nil] do
      case record(state, event) do
        {:ok, state} ->
          # Past it, whatever goes on coming.
          if System.monotonic_time(:millisecond) >= deadline,
            do: {:stop, :normal, state},
            else: {:noreply, close_later(state, run, deadline)}

        {:error, state} ->
          {:stop, :normal, state}
      end
    else
      taken(state, meta)
      {:noreply, state}
    end
  end

  # The process that trains starts over: this training raised, and said nothing. The new
  # one has a recorder of its own.
  def handle_cast({:event, {_, %{type: :start}, _}}, %{owner: owner, started: true} = state)
      when owner != nil,
      do: {:stop, :normal, %{state | ended: :interrupted}}

  # The same, recorded to the same file: its recorder comes before the start of the new one.
  def handle_cast({:again, owner}, %{owner: owner, started: true} = state),
    do: {:noreply, %{state | ended: :interrupted}}

  def handle_cast({:again, _}, state), do: {:noreply, state}

  def handle_cast({:event, {_, meta, _} = event}, state) do
    written = record(state, event)
    taken(state, meta)

    case written do
      {:ok, state} -> {:noreply, state}
      {:error, state} -> {:stop, :normal, state}
    end
  end

  @impl true
  # It has ended already: this is the end of another training.
  def handle_call({:event, _, :last}, _from, %{closing: {_, _, _}} = state),
    do: {:reply, :ok, state}

  def handle_call({:event, {_, meta, _} = event, :last}, _from, state) do
    case record(state, event) do
      # Analyses reported findings during the run: those of its last epoch may still come.
      {:ok, %{reported: true} = state} ->
        deadline = System.monotonic_time(:millisecond) + @late_max
        {:reply, :ok, close_later(state, meta[:run], deadline)}

      {_, state} ->
        {:stop, :normal, :ok, state}
    end
  end

  defp send_event(me, {_, meta, _} = event, waiting) do
    n = weights(meta)
    if n > 0, do: wait_for_room(me, waiting, n)
    :atomics.add(waiting, 1, n)
    GenServer.cast(me, {:event, event})
  end

  defp taken(state, meta), do: :atomics.sub(state.waiting, 1, weights(meta))

  defp wait_for_room(me, waiting, n) do
    there = :atomics.get(waiting, 1)

    if there > 0 and there + n > @waiting and Process.alive?(me) do
      Process.sleep(5)
      wait_for_room(me, waiting, n)
    end
  end

  # The bytes of the weights and gradients of an event.
  defp weights(meta), do: tensor_bytes(meta[:params]) + tensor_bytes(meta[:gradients])

  defp tensor_bytes(%Nx.Tensor{} = t), do: Nx.byte_size(t)
  defp tensor_bytes(%_{} = struct), do: struct |> Map.from_struct() |> tensor_bytes()
  defp tensor_bytes(%{} = map), do: map |> Map.values() |> Enum.map(&tensor_bytes/1) |> Enum.sum()
  defp tensor_bytes(_), do: 0

  defp close_later(state, run, deadline) do
    :persistent_term.put({__MODULE__, :closing, self()}, run)
    at = make_ref()
    wait = min(@late, max(deadline - System.monotonic_time(:millisecond), 0))
    Process.send_after(self(), {:close, at}, wait)
    %{state | closing: {run, at, deadline}}
  end

  @impl true
  def terminate(_reason, state) do
    Tycho.stop(state.id)
    runs = Tycho.Run.summary_finish(state.summary)

    runs =
      Map.new(runs, fn {name, run} -> {name, %{run | status: run.status || state.ended}} end)

    written = write(state.file, {:tycho_summary, state.session, runs})
    File.close(state.file)
    if written != :ok, do: mend!(state.path)
    :persistent_term.erase({__MODULE__, state.session})
    :persistent_term.erase({__MODULE__, :closing, self()})

    if :persistent_term.get({__MODULE__, :id, state.id}, nil) == self(),
      do: :persistent_term.erase({__MODULE__, :id, state.id})
  end

  defp record(state, {measurements, meta, has}) do
    t = System.monotonic_time(:millisecond) - state.start

    case write(state.file, {t, measurements, meta}) do
      :ok ->
        summary = Tycho.Run.summary_add(state.summary, t, measurements, meta, has)

        {:ok,
         %{
           state
           | summary: summary,
             started: state.started or meta[:type] == :start,
             reported: state.reported or meta[:type] == :findings
         }}

      {:error, reason} ->
        Logger.error(
          "Tycho stopped recording to #{state.path}: #{:file.format_error(reason)}. " <>
            "The file keeps what it had, and the training goes on."
        )

        mend!(state.path)
        {:error, state}
    end
  end

  defp topology(nil), do: nil

  # Only chains of dense layers have a topology; other models are recorded without it.
  defp topology(model) do
    Tycho.Topology.from(model)
  rescue
    ArgumentError -> nil
  end

  # The map of the layers, for the graph's map view; any Axon model has one.
  defp architecture(model) do
    if Code.ensure_loaded?(Axon) and is_struct(model, Axon),
      do: apply(Tycho.Architecture, :from_axon, [model])
  rescue
    _ -> nil
  end

  defp data(nil), do: nil

  defp data(data) do
    tensors = if is_tuple(data), do: Tuple.to_list(data), else: [data]
    tensors = Enum.map(tensors, &Tycho.Args.tensor!(&1, "data"))
    {:data, fingerprint} = Tycho.Selection.link(hd(tensors), [])
    %{fingerprint: fingerprint, shapes: Enum.map(tensors, &Nx.shape/1)}
  end

  defp versions do
    apps =
      for app <- [:nx, :axon, :exla, :tycho],
          vsn = Application.spec(app, :vsn),
          into: %{},
          do: {app, to_string(vsn)}

    Map.merge(apps, %{elixir: System.version(), otp: System.otp_release()})
  end

  defp git do
    with git when is_binary(git) <- System.find_executable("git"),
         {sha, 0} <- System.cmd(git, ["rev-parse", "HEAD"], stderr_to_stdout: true),
         {status, 0} <- System.cmd(git, ["status", "--porcelain"], stderr_to_stdout: true) do
      %{commit: String.trim(sha), dirty: String.trim(status) != ""}
    else
      _ -> nil
    end
  end

  defp write(file, term) do
    data =
      if plain?(term),
        do: :erlang.term_to_binary(term),
        else: :erlang.term_to_binary(term, compressed: 6)

    :file.write(file, [<<byte_size(data)::32>>, data])
  end

  defp plain?({t, _, %{} = meta}) when is_integer(t), do: weights(meta) >= @plain
  defp plain?(_), do: false

  @doc false
  # Tensors on the binary backend, so the file (or a message to another node) does not
  # depend on EXLA or on a device.
  def portable(%Nx.Tensor{data: %Nx.BinaryBackend{}} = t), do: t
  def portable(%Nx.Tensor{} = t), do: Nx.backend_copy(t, Nx.BinaryBackend)
  def portable(%_{} = struct), do: struct
  def portable(%{} = map), do: Map.new(map, fn {k, v} -> {k, portable(v)} end)
  def portable(list) when is_list(list), do: Enum.map(list, &portable/1)
  def portable(other), do: other
end
