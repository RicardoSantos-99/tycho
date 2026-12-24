defmodule Tycho.Runs do
  @moduledoc """
  The runs recorded in a folder: list them, filter them, compare their configurations,
  annotate them and open them again.

      Tycho.Runs.list("runs")
      #=> [%Tycho.Run{name: "adam 0.01", status: :completed, metrics: %{...}}, ...]

      Tycho.Runs.list("runs", tag: "baseline", status: :completed)
      |> Tycho.Runs.differences()
      #=> %{"lr" => [0.01, 0.1], "optimizer" => [:adam, :adam]}

  A run is one training recorded with `Tycho.record/2`, or with
  `Tycho.Axon.attach(record: "runs")`, which records each training by itself. See
  `Tycho.Run` for what a run carries. Listing reads only the small frames of each
  file (headers and summaries), not the events with weights, so a folder of large
  recordings lists quickly. Recordings made before summaries existed are read in full
  once, and work the same.

  `Tycho.Kino.Runs` shows them as a table, overlays their curves and opens each one
  in the widgets its events allow.
  """

  alias Tycho.{Recorder, Run}

  @doc """
  The runs recorded at `paths`: a folder (its `.tycho` files, in subfolders too), a file,
  a wildcard or a list of them. Most recent first. A file in a folder that is not a
  recording, or cannot be read, is left out and the log says so.

  Filters (all optional, combined):
    * `:status`: one status or a list (see `Tycho.Run`);
    * `:tag`: runs with this tag (or all of these tags, given a list);
    * `:name`: runs whose name contains this string, or matches this regex;
    * `:hyperparams`: runs whose hyperparameters have these values
      (`hyperparams: [optimizer: :adam]`; compared as text, so `0.01` and `"0.01"` match);
    * `:where`: any function of a `Tycho.Run` returning a boolean.
  """
  def list(paths, filters \\ []) do
    Tycho.Args.options!(
      filters,
      ~w(status tag name hyperparams where)a,
      "Tycho.Runs.list/2"
    )

    filters!(filters)

    paths
    |> files()
    |> Enum.flat_map(&listed/1)
    |> Enum.filter(&matches?(&1, filters))
    |> Enum.sort_by(&sort_key/1, :desc)
  end

  defp sort_key(%Run{started_at: nil}), do: 0
  defp sort_key(%Run{started_at: at}), do: DateTime.to_unix(at, :microsecond)

  # A file that cannot be read, or that is not a recording, is left out of a listing, and
  # the log says so.
  defp listed(path) do
    if Recorder.recording_file?(path) do
      read(path)
    else
      require Logger
      Logger.warning("Tycho.Runs: #{path} is not a recording of Tycho: left out")
      []
    end
  rescue
    e in File.Error ->
      require Logger
      Logger.warning("Tycho.Runs: #{Exception.message(e)}: left out")
      []
  end

  @doc false
  def filters!(filters) do
    who = "Tycho.Runs.list/2"

    for {key, value} <- filters do
      ok =
        case key do
          :status -> Enum.all?(List.wrap(value), &((is_atom(&1) and &1 != nil) or is_binary(&1)))
          :tag -> Enum.all?(List.wrap(value), &(is_binary(&1) or (is_atom(&1) and &1 != nil)))
          :name -> is_binary(value) or is_struct(value, Regex)
          :hyperparams -> is_map(value) or Keyword.keyword?(value)
          :where -> is_function(value, 1)
        end

      unless ok and value not in [nil, []] do
        what = %{
          status: "a status (:completed, ...) or a list of them",
          tag: "a tag or a list of tags",
          name: "a string or a regex",
          hyperparams: "a keyword list or a map, as [optimizer: :adam]",
          where: "a function of a Tycho.Run returning true or false"
        }

        raise ArgumentError, "#{who}: #{key}: is #{what[key]}, got: #{inspect(value, limit: 5)}"
      end
    end
  end

  @doc "The runs of one recording file, in the order they were recorded."
  def read(path) do
    frames = Recorder.scan(path)
    sessions = sessions(frames)

    # Sessions without a summary (format 1, or not finished): from their events.
    missing = for s <- sessions, s.summary == nil, do: s.header.id

    computed =
      if missing == [],
        do: %{},
        else: summaries_from_events(path, MapSet.new(missing))

    sessions
    |> Enum.flat_map(fn s ->
      {runs, finished?} =
        case s.summary do
          nil -> {Map.get(computed, s.header.id, %{}), false}
          runs -> {runs, true}
        end

      runs
      |> Enum.reject(fn {_name, r} -> r.events == 0 end)
      |> Enum.sort_by(fn {_name, r} -> r.first_ms end)
      |> Enum.map(fn {_name, summary} = named -> {build(path, s, named, finished?), summary} end)
    end)
    |> Enum.reduce([], &go_on/2)
    |> Enum.reverse()
    |> Enum.map(&elem(&1, 0))
  end

  # A training that goes on from an epoch in another session of the file (the process was
  # killed, the machine went down, it was stopped and resumed the next day) is one run with
  # the latest of its name that got to that epoch.
  defp go_on({run, summary} = this, runs) do
    # A recording from before the summaries said it: as its first epoch does.
    from = Map.get(summary, :from) || (List.first(run.history) || %{epoch: nil}).epoch
    step = Map.get(summary, :from_step) || 0

    index =
      if is_integer(from) and (from > 0 or step > 0) and run.forked_from == nil,
        do:
          Enum.find_index(runs, fn {r, of_r} ->
            r.name == run.name and goes_on?(r, run, from, middle(r, of_r, from, step))
          end)

    if index,
      do: [joined(Enum.at(runs, index), this, from, step) | List.delete_at(runs, index)],
      else: [this | runs]
  end

  # The step it goes on from when that is in the middle of an epoch, as the checkpoints of a
  # long training are: what the earlier one did of that epoch until there counts. Not when it
  # did too little of it: the steps are counted in another way then.
  defp middle(before, of_before, from, step) do
    ended = ended(before, of_before, from)
    if step > ended and 2 * ((before.steps || 0) - ended) >= step - ended, do: step
  end

  defp ended(_before, _of_before, 0), do: 0
  defp ended(run, summary, from), do: Map.get(summary, :ends, %{})[from - 1] || run.steps || 0

  # From the end of the one to the start of the other, each in whole milliseconds as in the
  # clock of the events: the difference rounded once makes it go back 1 ms.
  defp gap(%{started_at: %DateTime{} = a}, %{started_at: %DateTime{} = b}, ms),
    do: DateTime.to_unix(b, :millisecond) - DateTime.to_unix(a, :millisecond) - ms

  defp gap(_, _, _), do: 0

  # A training that ended is not cut short by another one from its middle: that is a second
  # way on from there, and each is a run.
  defp goes_on?(before, run, from, middle) do
    last = Enum.max(for(%{epoch: e} when is_integer(e) <- before.history, do: e), fn -> -1 end)

    before.status != :running and
      if(from == 0, do: middle != nil, else: Enum.any?(before.history, &(&1.epoch == from - 1))) and
      (before.status != :completed or last == from - 1) and
      (before.params == nil or run.params == nil or before.params == run.params)
  end

  defp joined({before, of_before}, {run, summary}, from, step) do
    history = Enum.filter(before.history, &(is_integer(&1.epoch) and &1.epoch < from))
    # The steps may count from 0 again, or go on from those there were.
    middle = middle(before, of_before, from, step)
    done = middle || ended(before, of_before, from)
    first = Map.get(summary, :first_step)
    shift = if first && first <= done, do: done, else: 0
    ms = before.duration_ms || 0
    modes = Map.merge(before.modes, run.modes)
    history = history ++ run.history
    {final, best} = Run.final_and_best(history, modes)

    joined = %{
      run
      | parts:
          Enum.map(before.parts, fn p ->
            # (nil, an atom, is larger than any number.)
            if {from, done - p.steps} < {p.until, p.last},
              do: %{p | until: from, last: done - p.steps, middle: middle != nil},
              else: p
          end) ++
            [%{hd(run.parts) | steps: shift, ms: ms, gap: gap(before, run, ms)}],
        started_at: before.started_at,
        duration_ms: ms + (run.duration_ms || 0),
        epochs: length(history),
        epochs_planned: run.epochs_planned || before.epochs_planned,
        steps: if(run.steps, do: max(run.steps + shift, done), else: before.steps),
        params: run.params || before.params,
        learning_rate: run.learning_rate || before.learning_rate,
        topology: run.topology || before.topology,
        architecture: run.architecture || before.architecture,
        data: run.data || before.data,
        note: run.note || before.note,
        tags: Enum.uniq(before.tags ++ run.tags),
        artifacts: before.artifacts ++ run.artifacts,
        forked_from: before.forked_from,
        events: before.events + run.events,
        hyperparams: Map.merge(before.hyperparams, run.hyperparams),
        modes: modes,
        history: history,
        diverged: Run.diverged(history),
        metrics: final,
        best: best,
        has: Enum.sort(Enum.uniq(before.has ++ run.has))
    }

    ends = for {e, s} <- Map.get(of_before, :ends, %{}), e < from, into: %{}, do: {e, s}

    ends =
      for {e, s} <- Map.get(summary, :ends, %{}), into: ends, do: {e, s + shift}

    {joined, %{summary | history: history} |> Map.put(:ends, ends)}
  end

  defp sessions(frames) do
    {sessions, annotations} =
      Enum.reduce(frames, {[], []}, fn
        {:header, info}, {sessions, notes} ->
          {[%{header: info, summary: nil} | sessions], notes}

        {:summary, id, runs}, {sessions, notes} ->
          {Enum.map(sessions, &if(&1.header.id == id, do: %{&1 | summary: runs}, else: &1)),
           notes}

        {:annotation, key, changes}, {sessions, notes} ->
          {sessions, [{key, changes} | notes]}

        _, acc ->
          acc
      end)

    annotations = Enum.reverse(annotations)

    sessions
    |> Enum.reverse()
    |> Enum.map(fn s ->
      Map.put(
        s,
        :annotations,
        for({{id, name}, c} <- annotations, id == s.header.id, do: {name, c})
      )
    end)
  end

  defp summaries_from_events(path, ids) do
    path
    |> Recorder.scan(skip: false)
    |> Enum.reduce({nil, %{}}, fn
      {:header, info}, {_, acc} ->
        {info.id, acc}

      {t, m, meta}, {id, acc} when is_integer(t) and is_map(meta) ->
        if MapSet.member?(ids, id) do
          run = Map.get(acc, id, Run.summary_new())
          {id, Map.put(acc, id, Run.summary_add(run, t, m, meta, Run.has(m, meta)))}
        else
          {id, acc}
        end

      _, acc ->
        acc
    end)
    |> elem(1)
    |> Map.new(fn {id, acc} -> {id, Run.summary_finish(acc)} end)
  end

  defp build(path, session, {name, summary}, finished?) do
    header = session.header
    # A summary written by an older version says nothing about the modes.
    modes = Map.get(summary, :modes, %{})
    {final, best} = Run.final_and_best(summary.history, modes)

    status =
      cond do
        summary.status != nil -> summary.status
        finished? -> :stopped
        Recorder.recording?(header.id) -> :running
        true -> :interrupted
      end

    started = Map.get(header, :started_at)
    duration = summary.last_ms

    run = %Run{
      key: "#{Path.expand(path)}##{header.id}##{name}",
      name: name,
      path: path,
      session: header.id,
      # Until which epoch and which step it counts (`middle`, that epoch until that step
      # too), from which step, ms and wall clock, and whether its end was written.
      parts: [
        %{
          session: header.id,
          until: nil,
          last: nil,
          middle: false,
          steps: 0,
          ms: 0,
          gap: 0,
          over: summary.status != nil or finished?
        }
      ],
      status: status,
      started_at: started,
      ended_at: started && duration && DateTime.add(started, duration, :millisecond),
      duration_ms: duration,
      epochs: summary.epochs,
      epochs_planned: summary.epochs_planned,
      steps: summary.steps,
      params: summary.params,
      learning_rate: Map.get(summary, :learning_rate),
      paused: Map.get(summary, :paused, false),
      forked_from: Map.get(summary, :forked_from),
      topology: Map.get(header, :topology),
      architecture: Map.get(header, :architecture),
      data: Map.get(header, :data),
      backend: Map.get(header, :backend),
      compiler: Map.get(header, :compiler),
      versions: Map.get(header, :versions),
      git: Map.get(header, :git),
      note: Map.get(header, :note),
      tags: Map.get(header, :tags, []),
      artifacts: [],
      events: summary.events,
      diverged: Run.diverged(summary.history),
      hyperparams: Map.merge(Map.get(header, :hyperparams, %{}), summary.hyperparams),
      modes: modes,
      metrics: final,
      best: best,
      history: summary.history,
      has: summary.has
    }

    Enum.reduce(session.annotations, run, fn {for_name, changes}, run ->
      if for_name == name, do: apply_changes(run, changes), else: run
    end)
  end

  defp apply_changes(run, changes) do
    Enum.reduce(changes, run, fn
      {:note, note}, run -> %{run | note: note}
      {:tags, tags}, run -> %{run | tags: tags}
      {:artifact, artifact}, run -> %{run | artifacts: run.artifacts ++ [artifact]}
      {:modes, modes}, run -> with_modes(run, Map.merge(run.modes, modes))
      _, run -> run
    end)
  end

  defp with_modes(run, modes) do
    {_, best} = Run.final_and_best(run.history, modes)
    %{run | modes: modes, best: best}
  end

  defp matches?(run, filters) do
    Enum.all?(filters, fn
      {:status, status} ->
        to_string(run.status) in Enum.map(List.wrap(status), &to_string/1)

      {:tag, tags} ->
        Enum.all?(List.wrap(tags), &(to_string(&1) in run.tags))

      {:name, %Regex{} = regex} ->
        run.name != nil and Regex.match?(regex, to_string(run.name))

      {:name, part} ->
        run.name != nil and String.contains?(to_string(run.name), to_string(part))

      {:hyperparams, wanted} ->
        Enum.all?(wanted, fn {k, v} ->
          case fetch_hyper(run.hyperparams, k) do
            {:ok, value} -> to_string(value) == to_string(v)
            :error -> false
          end
        end)

      {:where, fun} ->
        fun.(run) == true
    end)
  end

  defp fetch_hyper(hyper, key) do
    case Map.fetch(hyper, key) do
      {:ok, v} ->
        {:ok, v}

      :error ->
        Enum.find_value(hyper, :error, fn {k, v} -> to_string(k) == to_string(key) && {:ok, v} end)
    end
  end

  @doc """
  The hyperparameters whose values differ between `runs`, with each run's value in
  order (`nil` where a run does not have it).

      iex> runs = [
      ...>   %Tycho.Run{hyperparams: %{"lr" => 0.01, "batch" => 32}},
      ...>   %Tycho.Run{hyperparams: %{"lr" => 0.1, "batch" => 32}}
      ...> ]
      iex> Tycho.Runs.differences(runs)
      %{"lr" => [0.01, 0.1]}
  """
  def differences(runs) do
    keys =
      runs |> Enum.flat_map(&Map.keys(&1.hyperparams)) |> Enum.map(&to_string/1) |> Enum.uniq()

    for key <- Enum.sort(keys),
        values = Enum.map(runs, &value(&1.hyperparams, key)),
        values |> Enum.map(&inspect/1) |> Enum.uniq() |> length() > 1,
        into: %{},
        do: {key, values}
  end

  defp value(hyper, key) do
    case fetch_hyper(hyper, key) do
      {:ok, v} -> v
      :error -> nil
    end
  end

  @doc """
  Adds a note, tags or an artifact to a run, by appending to its file (the recording is
  never rewritten; the latest note and tags win). Returns the updated run.

      Tycho.Runs.annotate(run, note: "best so far", tags: ["baseline"])
      Tycho.Runs.annotate(run, artifact: {:checkpoint, "checkpoints/adam.nx"})
      Tycho.Runs.annotate(run, modes: [regret: :min])

  Options: `:note` (a string, `nil` to clear), `:tags` (a list, replacing the run's),
  `:artifact` (`{kind, path}` or `%{kind: ..., path: ...}`), `:modes` (which way its
  metrics are better, for a run recorded without `modes:`; its best epochs follow).
  """
  def annotate(%Run{} = run, changes) do
    who = "Tycho.Runs.annotate/2"
    Tycho.Args.options!(changes, ~w(note tags artifact modes)a, who)

    unless is_binary(run.path) and File.regular?(run.path),
      do:
        raise(
          ArgumentError,
          "#{who}: the file of this run, #{inspect(run.path)}, is not there: " <>
            "a run is annotated in its recording (give one of Tycho.Runs.list/2)"
        )

    changes =
      Enum.map(changes, fn
        {:tags, tags} ->
          tags = List.wrap(tags)

          unless Enum.all?(tags, &(is_binary(&1) or (is_atom(&1) and &1 != nil))),
            do: raise(ArgumentError, "#{who}: tags: are strings or atoms, got: #{inspect(tags)}")

          {:tags, tags |> Enum.map(&to_string/1) |> Enum.uniq()}

        {:artifact, {kind, path}} when is_binary(path) ->
          {:artifact, %{kind: kind, path: path}}

        {:artifact, %{kind: _, path: path} = a} when is_binary(path) ->
          {:artifact, a}

        {:artifact, other} ->
          raise ArgumentError,
                "#{who}: artifact: is {kind, path}, as {:checkpoint, \"best.nx\"}, got: " <>
                  inspect(other)

        {:note, note} ->
          {:note, note && to_string(note)}

        {:modes, modes} ->
          {:modes, Tycho.Metric.modes!(modes, who)}
      end)

    Recorder.append(run.path, {:tycho_annotation, {run.session, run.name}, Map.new(changes)})
    apply_changes(run, changes)
  end

  @doc "The events of a run, as `Tycho.Recorder.read/1` gives them."
  def events(%Run{} = run) do
    run.path
    |> Recorder.stream(session: run.session)
    |> Stream.filter(fn {_, _, meta} -> Map.get(meta, :run) == run.name end)
    |> Enum.map(fn {t, m, meta} -> %{t: t, measurements: m, metadata: meta} end)
  end

  @doc """
  Plays a run (or a list of runs) back to the widgets, as `Tycho.replay/2` does for
  files. Options: `:as` (another run name), `:speed`, `:max_gap`.
  """
  def replay(runs, opts \\ []) do
    Tycho.Args.options!(opts, ~w(as speed max_gap)a, "Tycho.Runs.replay/2")

    runs = List.wrap(runs)
    Recorder.pace!(opts, "Tycho.Runs.replay/2")

    unless Enum.all?(runs, &is_struct(&1, Run)),
      do:
        raise(
          ArgumentError,
          "Tycho.Runs.replay/2 takes runs of Tycho.Runs.list/2, got: #{inspect(runs, limit: 3)}"
        )

    Enum.reduce(runs, 0, fn run, count ->
      count + Recorder.replay_run(run, opts)
    end)
  end

  @doc false
  # The recordings named by paths: files, folders (their .tycho files, and the .tvr
  # files of TrainViz, as the library was named before) or wildcards.
  def files(paths) when is_list(paths), do: Enum.flat_map(paths, &files/1) |> Enum.uniq()

  def files(path) when not is_binary(path),
    do:
      raise(
        ArgumentError,
        "Tycho.Runs.list/2 takes a folder, a file, a wildcard or a list of them, got: " <>
          inspect(path)
      )

  def files(path) do
    cond do
      File.dir?(path) ->
        path
        |> Path.join("**/*.{tycho,tvr}")
        |> Path.wildcard()
        |> Enum.filter(&File.regular?/1)
        |> Enum.sort()

      File.regular?(path) ->
        [path]

      (found = Path.wildcard(path)) != [] ->
        Enum.sort(found)

      true ->
        raise File.Error, reason: :enoent, path: path, action: "list runs in"
    end
  end
end
